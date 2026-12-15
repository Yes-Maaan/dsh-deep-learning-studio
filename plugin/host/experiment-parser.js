import { Notice } from './storage.js'

function fail(reason, action = '请改用仅含静态数据的 JSON 配置。') {
  throw new Notice(`${reason}。${action}`)
}

function keyOf(object, key, index = false) {
  // Project v1 uses slots[].constructor and bindings like "args.0". Keep
  // these as literal keys in the read-only index, never in model options.
  const ordinary=/^[\p{L}_][\p{L}\p{N}_-]{0,127}$/u.test(key)&&!/^(?:__proto__|constructor|prototype)$/i.test(key)
  const indexKey=index&&(key==='constructor'||key.length<=128&&key.includes('.')&&key.split('.').every(part=>
    /^[\p{L}\p{N}_-]+$/u.test(part)&&!/^(?:__proto__|constructor|prototype)$/i.test(part)))
  if (!ordinary&&!indexKey) {
    fail('配置键含危险名称或不支持的字符', '请使用字母或下划线开头的普通字段名。')
  }
  if (Object.hasOwn(object, key)) fail('配置中存在重复键', '请合并同一层的重复字段。')
  return key
}

function literal(value) {
  if (/[\x00\uD800-\uDFFF]/u.test(value)) fail('配置字符串含空字符或无效码点')
  if (/\$[({\w]|\{\{|<%|`|%[A-Za-z_]\w*%/.test(value)) {
    fail('配置含动态插值', '请将表达式替换为确定的值。')
  }
  return value
}

// Only parse a single quoted token with JSON.parse so duplicate keys remain visible.
function inline(text, format, depth, count) {
  const json = format === 'json' || format === 'index', yaml = format === 'yaml'
  let pos = 0
  function space() {
    while (pos < text.length && /[ \t\r\n]/.test(text[pos])) pos++
  }
  function take(char) {
    space()
    if (text[pos] !== char) return false
    pos++
    return true
  }
  function quoted() {
    const start = pos, quote = text[pos++]
    if (quote !== '"' && (json || quote !== "'")) fail('配置字符串或键缺少引号')
    while (pos < text.length) {
      const char = text[pos++]
      if (quote === '"' && char === '\\') {
        if (format === 'toml' && text[pos] === '/') fail('TOML 字符串转义不受支持')
        pos++
      } else if (char === quote) {
        if (quote === "'") {
          if (yaml && text[pos] === "'") { pos++; continue }
          const value = text.slice(start + 1, pos - 1)
          return literal(yaml ? value.replaceAll("''", "'") : value)
        }
        let decoded
        try { decoded = JSON.parse(text.slice(start, pos)) } catch { fail('配置字符串转义无效') }
        return literal(decoded)
      }
    }
    fail('配置字符串缺少结束引号')
  }
  function value(level) {
    count(level)
    if (take('[') || take('{')) {
      const array = text[pos - 1] === '[', end = array ? ']' : '}'
      const result = array ? [] : {}
      if (take(end)) return result
      for (;;) {
        if (array) result.push(value(level + 1))
        else {
          space()
          let key
          const bare = !json && text[pos] !== '"' && text[pos] !== "'"
          if (!bare) key = quoted()
          else {
            const start = pos
            while (pos < text.length && !/[\s:=,{}\[\]]/.test(text[pos])) pos++
            key = text.slice(start, pos)
            if (yaml && ambiguous(key)) fail('YAML 键的类型有歧义')
            if (format === 'toml') tomlKey(key)
          }
          if (!take(format === 'toml' ? '=' : ':')) fail('配置映射缺少键值分隔符')
          if (yaml && bare && !/[ \t]/.test(text[pos])) fail('YAML 行内键值之间缺少空格', '请在冒号后添加空格。')
          result[keyOf(result, key, format === 'index')] = value(level + 1)
        }
        if (take(end)) return result
        if (!take(',')) fail('配置集合缺少逗号或结束括号')
        if (!json && (array || yaml) && take(end)) return result
      }
    }
    if (text[pos] === '"' || text[pos] === "'") return quoted()
    const start = pos
    while (pos < text.length && !/[,\]}\s]/.test(text[pos])) pos++
    const token = text.slice(start, pos)
    if (token === 'true' || token === 'false') return token === 'true'
    if (format !== 'toml' && token === 'null') return null
    if (/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[Ee][+-]?\d+)?$/.test(token)) {
      const n = Number(token)
      if (!Number.isFinite(n) || (Number.isInteger(n) && !Number.isSafeInteger(n)) ||
          (n === 0 && /[1-9]/.test(token.split(/[eE]/)[0]))) fail('配置数值超出安全范围', '请缩小数值范围。')
      return n
    }
    if (yaml && /^[\p{L}_/][\p{L}\p{N}_.\/-]*$/u.test(token) && !ambiguous(token)) return token
    fail('配置值缺失、类型有歧义或语法不受支持', '请将字符串用双引号括起并检查数值格式。')
  }
  const result = value(depth)
  space()
  if (pos !== text.length) fail('配置值后存在多余内容')
  return result
}

const ambiguous = key => /^(?:true|false|null|yes|no|on|off|y|n)$/i.test(key)

function linesOf(text, yaml) {
  const lines = []
  for (let line of text.split(/\r?\n/)) {
    if (yaml && /^ *\t/.test(line)) fail('YAML 缩进含制表符', '请统一使用空格缩进。')
    let quote = ''
    for (let i = 0; i < line.length; i++) {
      const char = line[i]
      if (quote) {
        if (quote === '"' && char === '\\') i++
        else if (quote === char) quote = ''
      } else if (char === '"' || char === "'") quote = char
      else if (char === '#' && (!yaml || !i || /\s/.test(line[i - 1]))) { line = line.slice(0, i); break }
    }
    line = line.trimEnd()
    if (!line) continue
    if (lines.length >= 10000) fail('配置有效行数超过 10000', '请精简配置。')
    const body = line.trimStart()
    lines.push({ indent: line.length - body.length, body })
  }
  if (!lines.length) fail('配置为空', '请选择包含实验设置的配置。')
  return lines
}

function yamlData(lines, count) {
  const mapping = /^([^\s:]+):(?: +|$)/
  const dash = /^-(?: +|$)/
  let index = 0
  function block(indent, depth) {
    count(depth)
    const array = dash.test(lines[index].body), result = array ? [] : {}
    while (index < lines.length && lines[index].indent === indent) {
      const { body } = lines[index++]
      const prefix = (array ? dash : mapping).exec(body)
      if (!prefix) fail('YAML 同层结构不一致或键不受支持')
      const rest = body.slice(prefix[0].length)
      let key = result.length
      if (!array) {
        key = keyOf(result, prefix[1])
        if (ambiguous(key)) fail('YAML 键的类型有歧义')
      }
      // Treat "- name: x" as a sequence item with an indented mapping.
      if (array && mapping.test(rest) && !/^[{["']/.test(rest)) {
        lines[--index] = { indent: indent + prefix[0].length, body: rest }
      } else if (rest) {
        if (/^[&*!]/.test(rest)) fail('YAML 不支持锚点、别名或标签', '请直接填写静态值。')
        result[key] = inline(rest, 'yaml', depth + 1, count)
        continue
      }
      if (!(lines[index]?.indent > indent)) fail('YAML 缺少缩进的子项', '请检查字段值和缩进。')
      result[key] = block(lines[index].indent, depth + 1)
    }
    return result
  }
  if (lines.length === 1 && /^[{[]/.test(lines[0].body)) return inline(lines[0].body, 'yaml', 1, count)
  const data = block(0, 1)
  if (index !== lines.length) fail('YAML 缩进层级不一致', '请对齐同层字段。')
  return data
}

function tomlKey(key) {
  if (!/^[a-zA-Z_][\w-]*$/.test(key)) fail('TOML 裸键不受支持', '请使用英文字母或下划线开头的普通字段名。')
  return key
}

function tomlData(lines, count) {
  const root = {}, tables = new Set([root]), declared = new Set()
  let table = root, depth = 1
  count(depth)
  for (const { body } of lines) {
    if (body.startsWith('[')) {
      if (!/^\[[^\[\]]+\]$/.test(body)) fail('TOML 表头不受支持')
      table = root
      depth = 1
      for (const part of body.slice(1, -1).split('.')) {
        const key = tomlKey(part.trim())
        count(++depth)
        if (!Object.hasOwn(table, key)) {
          table[keyOf(table, key)] = {}
          tables.add(table[key])
        }
        table = table[key]
        if (!tables.has(table)) fail('TOML 表与已有字段冲突')
      }
      if (declared.has(table)) fail('TOML 表重复声明', '请合并同名表。')
      declared.add(table)
    } else {
      const equals = body.indexOf('=')
      if (equals < 1) fail('TOML 字段缺少等号')
      const key = keyOf(table, tomlKey(body.slice(0, equals).trim()))
      table[key] = inline(body.slice(equals + 1), 'toml', depth + 1, count)
    }
  }
  return root
}

export function parseExperiment(file, text) {
  return parseDocument(file, text, false)
}

export function parseProjectIndex(text) {
  return parseDocument('实验项目.json', text, true)
}

function parseDocument(file, text, index) {
  const ext = typeof file === 'string' && /\.(json|ya?ml|toml)$/i.exec(file)?.[1].toLowerCase()
  if (!ext) fail('配置文件扩展名不受支持', '请选择 JSON、YAML 或 TOML 文件。')
  if (typeof text !== 'string' || !text) fail('配置文本为空', '请选择包含实验设置的配置。')
  if (text.length > 262144 || Buffer.byteLength(text) > 262144) fail('配置超过 256 KiB', '请精简配置。')
  if (/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]|\r(?!\n)/.test(text)) fail('配置包含无效字符', '请保存为 UTF-8 文本。')
  let nodes = 0
  function count(depth) {
    if (depth > 32) fail('配置嵌套超过 32 层', '请减少嵌套层数。')
    if (++nodes > 10000) fail('配置节点超过 10000 个', '请精简配置。')
  }
  text = text.replace(/^\uFEFF/, '')
  const data = ext === 'json' ? inline(text, index ? 'index' : 'json', 1, count)
    : ext === 'toml' ? tomlData(linesOf(text, false), count) : yamlData(linesOf(text, true), count)
  if (!data || typeof data !== 'object') fail('配置根节点需要映射或数组')
  return data
}
