import { dlsPythonLine, dlsIsSymbol } from './code.mjs'

// Keep a query local to the supplied source snapshot. A budget failure discards
// the unfinished file, since a later binding could still shadow an earlier one.
const dlsSymbolLimits = { files: 32, chars: 524288, lines: 50000, tokens: 100000, matches: 300, definitions: 64 }

function dlsSymbolScope(parent, type, indent) {
  return { parent, type, indent, names: new Map(), blocked: new Set() }
}

function dlsBind(scope, token, kind) {
  if (!token?.id) return
  token.kind = kind
  token.scope = scope
  if (!scope.names.has(token.name)) scope.names.set(token.name, [])
  scope.names.get(token.name).push(token)
}

function dlsLexical(token) {
  for (let s = token.scope; s; s = s.parent) {
    if (s !== token.scope && s.type === 'class') continue
    if (s.star || s.blocked.has(token.name)) return
    const group = s.names.get(token.name)
    if (group) return group
  }
}

function dlsReceiver(token) {
  if (token?.owner !== undefined || !['self', 'cls'].includes(token?.name)) return
  const group = dlsLexical(token)
  if (group?.length === 1) return group[0].receiver
}

function dlsParseImports(tokens, scope, file) {
  const at = tokens.findIndex(t => t.name === 'import')
  if (at < 0) return
  for (const t of tokens) t.skip = true
  const path = tokens.slice(1, at).map(t => t.name).join('')
  const dots = path.match(/^\.+/)?.[0].length || 0
  const dirs = file.replaceAll('\\', '/').split('/')
  const prefix = dots ? dirs.slice(0, -dots) : []
  const invalid = dots >= dirs.length
  const base = [...prefix, path.slice(dots)].filter(Boolean).join('.')
  const items = tokens.slice(at + 1).filter(t => !['(', ')'].includes(t.name))
  for (let i = 0; i < items.length;) {
    const start = items[i++]
    if (start.name === '*') { scope.star = true; return }
    if (!start.id) return
    let module = start.name
    while (items[i]?.name === '.' && items[i + 1]?.id) {
      module += '.' + items[i + 1].name
      i += 2
    }
    const alias = items[i]?.name === 'as' ? items[++i] : null
    if (alias) i++
    const local = alias || start
    if (invalid) { scope.blocked.add(local.name); return }
    dlsBind(scope, local, '导入')
    local.imported = at ? { module: base, member: start.name } : { module, plain: !alias }
    local.skip = false
    if (at && alias) { start.alias = local; start.skip = false }
    if (items[i++]?.name !== ',') break
  }
}

function dlsSymbolStatement(tokens, stack, indent, file, writes, inline = false) {
  while (stack.length > 1 && stack.at(-1).indent >= indent) stack.pop()
  const scope = stack.at(-1)
  for (const t of tokens) t.scope = scope
  if (tokens[0].name === 'async') tokens = tokens.slice(1)
  const first = tokens[0]?.name
  if (first === 'import' || first === 'from') return dlsParseImports(tokens, scope, file)
  if (!inline && ['if','elif','else','while','for','with','try','except','finally'].includes(first)) {
    const colon = tokens.findIndex(t => !t.depth && t.name === ':')
    if (colon >= 0 && colon + 1 < tokens.length) {
      dlsSymbolStatement(tokens.slice(0, colon), stack, indent, file, writes, true)
      dlsSymbolStatement(tokens.slice(colon + 1), stack, indent, file, writes, true)
      return
    }
  }
  if (first === 'global' || first === 'nonlocal' || first === 'del') {
    for (const t of tokens) if (t.id) scope.blocked.add(t.name)
    return
  }
  // These introduce implicit scopes or captures we cannot model safely.
  if (tokens.some(t => t.name === 'lambda' || (t.name === 'for' && t.depth))) {
    for (const t of tokens) t.skip = true
  }
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]
    if (!t.id) continue
    if (tokens[i - 1]?.name === '.') t.owner = tokens[i - 2] || null
    if (tokens[i + 1]?.name === '=' && tokens[i + 2]?.name !== '=' && t.depth) t.skip = true
    if (tokens[i + 1]?.name === ':' && tokens[i + 2]?.name === '=') scope.blocked.add(t.name)
  }
  if (!inline && (first === 'def' || first === 'class')) {
    const cls = first === 'class', method = scope.type === 'class'
    const name = tokens[1]
    if (!name?.id) return
    dlsBind(scope, name, cls ? '类' : method ? '方法' : '函数')
    const body = name.body = dlsSymbolScope(scope, first, indent)
    const colon = tokens.findIndex(t => !t.depth && t.name === ':')
    if (colon < 0) return
    if (!cls) {
      let param = false, initial = true
      for (const t of tokens.slice(2, colon)) {
        if (t.name === ')' && t.depth === 1) break
        if (t.name === '(' && !t.depth) param = true
        if (t.depth !== 1) continue
        if (t.name === ',') param = true
        else if (param && t.id) {
          dlsBind(body, t, '形参')
          t.skip = false
          if (initial && method) t.receiver = scope
          initial = param = false
        }
      }
    }
    stack.push(body)
    if (colon + 1 < tokens.length) dlsSymbolStatement(tokens.slice(colon + 1), stack, indent + 1, file, writes, true)
    return
  }
  // Only bare names, flat unpacking, and explicit receiver writes are bindings.
  let start = first === 'for' ? 1 : 0
  for (let i = start; i < tokens.length; i++) {
    const t = tokens[i]
    if (t.depth) continue
    if (t.name === 'as' && ['with', 'except'].includes(first)) dlsBind(scope, tokens[i + 1], '赋值')
    const annotation = t.name === ':' && tokens[start]?.id
    if (!annotation && !(first === 'for' && t.name === 'in') &&
        !(t.name === '=' && tokens[i + 1]?.name !== '=' && !['=', '!', '<', '>', ':'].includes(tokens[i - 1]?.name))) continue
    const augmented = ['+', '-', '*', '/', '%', '|', '&', '^', '@'].includes(tokens[i - 1]?.name)
    const target = tokens.slice(start, augmented ? i - 1 : i)
    if (target.length === 3 && target[1].name === '.' && target[2].id) writes.push(target[2])
    else if (target.every((v, j) => j % 2 ? v.name === ',' : v.id)) {
      for (const v of target) dlsBind(scope, v, '赋值')
    }
    if (annotation || first === 'for') break
    start = i + 1
  }
}

function dlsScanSymbols(doc, budget, matches, name) {
  const root = dlsSymbolScope(null, 'module', -1), stack = [root], writes = []
  let quote = '', indent = 0, depth = 0, tokens = []
  for (let line = doc.first; line <= doc.last; line++) {
    const text = doc.line(line)
    if (text.length > 16384) return
    if (!tokens.length) indent = text.match(/^[ \t]*/)[0].replaceAll('\t', '        ').length
    const result = dlsPythonLine(text, quote, true, true)
    quote = result.quote
    for (const part of result.parts) {
      if (part.kind === 'comment' || !part.text.trim()) continue
      if (--budget.tokens < 0 || tokens.length >= 2048 || stack.length > 48) return
      const word = part.kind === 'string' ? '"' : part.text
      if (word === ';' && !depth) {
        if (tokens.length) dlsSymbolStatement(tokens, stack, indent, doc.file, writes)
        // A one-line function or class suite continues past semicolons.
        indent = Math.max(indent, stack.at(-1).indent + 1)
        tokens = []
        continue
      }
      const id = dlsIsSymbol(part)
      const token = { file: doc.file, line, column: part.column, name: word, depth, id }
      tokens.push(token)
      if (id && word === name) matches.push(token)
      if (['(', '[', '{'].includes(word)) depth++
      if ([')', ']', '}'].includes(word)) depth--
    }
    if (tokens.at(-1)?.name === '\\') { tokens.pop(); continue }
    if (!depth && !quote && tokens.length) {
      dlsSymbolStatement(tokens, stack, indent, doc.file, writes)
      tokens = []
    }
  }
  for (const t of writes) {
    const cls = dlsReceiver(t.owner)
    if (cls) dlsBind(cls, t, '属性')
    else t.skip = true
  }
  return root
}

// Follow only explicit imports and named classes. No inference from calls,
// spelling similarities, or the presence of a lone same-name symbol elsewhere.
function dlsResolveSymbol(t, modules, hops = 0) {
  if (!t || t.skip || !t.id || hops > 12) return
  if (t.alias) t = t.alias
  let group
  if (t.owner !== undefined) {
    let owner = t.owner, path = []
    while (owner?.owner && path.length < 12) { path.unshift(owner.name); owner = owner.owner }
    const local = owner?.id && !owner.owner && dlsLexical(owner)
    const ref = local?.length === 1 && local[0].imported
    if (ref && !ref.member && ref.plain && [owner.name, ...path].join('.') === ref.module) {
      group = modules.get(ref.module)?.names.get(t.name)
    } else {
      let source = dlsReceiver(t.owner)
      if (!source) {
        const base = dlsResolveSymbol(t.owner, modules, hops + 1)
        if (base?.length === 1 && base[0].kind === '类') source = base[0].body
        else if (base?.type === 'module') source = base
      }
      group = source?.names.get(t.name)
    }
  } else group = dlsLexical(t)
  if (group?.length !== 1 || !group[0].imported) return group
  const { module, member, plain } = group[0].imported
  const source = modules.get(module)
  if (!member) return plain && module.includes('.') ? undefined : source
  if (source === null || source?.star || source?.blocked.has(member)) return
  const defs = source?.names.get(member)
  if (defs?.length === 1 && defs[0].imported) return dlsResolveSymbol(defs[0], modules, hops + 1)
  return defs || modules.get(module + '.' + member)
}

export function dlsLookupSymbols(docs, hit) {
  const limit = dlsSymbolLimits, modules = new Map(), found = []
  const budget = { ...limit }
  let truncated = docs.length > limit.files
  const current = docs.find(d => d.file === hit.file)
  if (!current) return { definitions: [], matches: [], truncated }
  for (const doc of [current, ...docs.slice(0, limit.files).filter(d => d !== current)].slice(0, limit.files)) {
    const lines = doc.last - doc.first + 1
    if (doc.first !== 1 || doc.text.length > budget.chars || lines > budget.lines) { truncated = true; continue }
    budget.chars -= doc.text.length
    budget.lines -= lines
    const before = found.length
    const root = dlsScanSymbols(doc, budget, found, hit.name)
    if (!root) { truncated = true; found.length = before; continue }
    const key = doc.file.replaceAll('\\', '/').replace(/\.py$/, '').replace(/\/__init__$/, '').replaceAll('/', '.')
    modules.set(key, modules.has(key) ? null : root)
  }
  const selected = found.find(t => t.file === hit.file && t.line === hit.line && t.column === hit.column)
  if (!selected) return { definitions: [], matches: [], truncated }
  const binding = dlsResolveSymbol(selected, modules)
  const defs = Array.isArray(binding) ? binding : []
  const show = ({file, line, column, name, kind}, role) => ({ file, line, column, name, kind: kind || (role === 'same' ? '同名' : '引用'), role })
  truncated ||= defs.length > limit.definitions || found.length > limit.matches
  const definitions = defs.slice(0, limit.definitions).map(t => show(t, 'definition'))
  const visible = found.slice(0, limit.matches)
  if (!visible.includes(selected)) visible[visible.length - 1] = selected
  const matches = visible.map(t => {
    if (!binding || dlsResolveSymbol(t, modules) !== binding) return show(t, 'same')
    return show(t, t.kind ? 'definition' : 'reference')
  })
  for (const d of definitions) if (d.name !== hit.name && matches.length < limit.matches) matches.push(d)
  return { definitions, matches, truncated }
}
