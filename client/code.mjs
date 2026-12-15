import { studioSourceLocations } from './source-index.mjs'
import { dlsLookupSymbols } from './symbols.mjs'

const dlsPyWords = new Set('and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '))
const dlsPyBuiltins = new Set('abs all any bool bytes callable dict enumerate filter float getattr hasattr int isinstance issubclass len list map max min next object open print property range repr reversed round set slice sorted str sum super tuple type zip Exception ValueError RuntimeError TypeError'.split(' '))
const dlsPyToken = /#[^\r\n]*|(?:br|rb|fr|rf|[rbfu])?(?:'''|"""|'|")|(?:0x[\da-f_]+|0b[01_]+|0o[0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:e[+-]?[\d_]+)?j?)|[_\p{ID_Start}][_\p{ID_Continue}]*|\s+|./iuy
const dlsCodePage = 240

// Only carry open triple quotes and escaped line continuations across physical lines.
export function dlsPythonLine(line, quote = '', emit = true, split = false) {
  const parts = []
  let i = 0, previous = '', decorator = false
  while (i < line.length) {
    const from = i
    let kind = '', token = ''
    if (!quote) {
      dlsPyToken.lastIndex = i
      token = dlsPyToken.exec(line)[0]
      i += token.length
      if (token.startsWith('#')) kind = 'comment'
      else if (/["']$/.test(token)) quote = token.match(/["']+$/)[0]
      else if (/^\.?\d/.test(token)) kind = 'number'
      else if (/^[_\p{ID_Start}]/u.test(token)) {
        if (previous === 'def' || previous === 'class') kind = 'definition'
        else if (decorator) kind = 'decorator'
        else if (dlsPyWords.has(token)) kind = 'keyword'
        else if (['True','False','None'].includes(token)) kind = 'constant'
        else if (['self','cls'].includes(token)) kind = 'receiver'
        else if (previous !== '.' && dlsPyBuiltins.has(token)) kind = 'builtin'
        else if (/^\s*\(/.test(line.slice(i))) kind = 'call'
        else if (/^[A-Z]/.test(token)) kind = 'type'
        else if (split) kind = 'identifier'
      } else if (token === '@' && !previous) {
        decorator = true
        kind = 'decorator'
      } else if (/[+\-*/%=<>|&^~@:]/.test(token)) kind = 'operator'
      if (token === '(') decorator = false
      if (token.trim()) previous = token
    }
    if (quote) {
      kind = 'string'
      let continued = false
      while (i < line.length) {
        if (line.startsWith(quote, i)) {
          i += quote.length
          quote = ''
          break
        }
        if (line[i++] === '\\') {
          if (i === line.length) continued = true
          else i++
        }
      }
      if (quote.length === 1 && !continued) quote = ''
    }
    if (emit) {
      const text = line.slice(from, i)
      if (split) parts.push({ kind, text, column: from })
      else if (parts.at(-1)?.kind === kind) parts.at(-1).text += text
      else parts.push({ kind, text })
    }
  }
  return { parts, quote: !line && quote.length === 1 ? '' : quote }
}

// Keep the original separators for citations. DOM offsets are UTF-16, displayed
// columns count code points, with a one-based exclusive end boundary.
export function dlsSourceIndex(data, file, sha256) {
  const full = typeof data?.fullText === 'string'
  const text = full ? data.fullText : data?.text
  const first = full ? 1 : data?.startLine
  if (typeof text !== 'string' || !Number.isSafeInteger(first) || first < 1 || !file || !sha256) throw new Error('缺少可核验的源码或版本信息。')
  // Compact offsets also bound memory for newline-heavy uploads.
  const chunks = [new Uint32Array(4096)]
  let count = 1
  for (const match of text.matchAll(/\r\n?|\n/g)) {
    if (count % 4096 === 0) chunks.push(new Uint32Array(4096))
    chunks.at(-1)[count++ % 4096] = match.index + match[0].length
  }
  function offset(n) {
    const i = n - first
    return i < count ? chunks[Math.floor(i / 4096)]?.[i % 4096] : undefined
  }
  function line(n) {
    const i = n - first
    if (!Number.isSafeInteger(n) || i < 0 || i >= count) return undefined
    return text.slice(offset(n), offset(n + 1)).replace(/[\r\n]+$/, '')
  }
  return { file, sha256, text, first, last: first + count - 1, line, offset }
}

export function dlsSourceSnippet(doc, a, b) {
  if (!a || !b) return null
  if (a.line > b.line || (a.line === b.line && a.offset > b.offset)) [a, b] = [b, a]
  const column = p => {
    const s = doc.line(p.line)
    if (s == null || !Number.isInteger(p.offset) || p.offset < 0 || p.offset > s.length ||
        (/[\uD800-\uDBFF]/.test(s[p.offset - 1]) && /[\uDC00-\uDFFF]/.test(s[p.offset]))) return 0
    let count = 1
    for (const c of s.slice(0, p.offset)) count++
    return count
  }
  const startColumn = column(a), endColumn = column(b)
  if (!startColumn || !endColumn) return null
  const text = doc.text.slice(doc.offset(a.line) + a.offset, doc.offset(b.line) + b.offset)
  return text ? { file: doc.file, line: a.line, startLine: a.line, endLine: b.line, startColumn, endColumn, text, sha256: doc.sha256 } : null
}

export function dlsLineSelection(doc, anchor, n) {
  const first = Math.min(anchor, n), last = Math.max(anchor, n)
  return dlsSourceSnippet(doc, { line: first, offset: 0 }, { line: last, offset: doc.line(last)?.length })
}

export function dlsIsSymbol(part) {
  return ['identifier','receiver','definition','call','type','builtin','decorator'].includes(part.kind) && part.text !== '@'
}

const dlsSymbolChars = 512 * 1024, dlsSymbolFiles = 32

export function dlsSymbolPlan(found, definition) {
  const { definitions, matches } = found
  if (!definition) return { items: matches, label: '同名项' }
  if (definitions.length === 1) return { target: definitions[0] }
  return definitions.length ? { items: definitions, label: '请选择定义候选' } : { items: matches, label: '未确定定义，显示同名项' }
}

export function dlsSymbolHistory(history, origin) {
  return origin ? [...history.slice(-31), origin] : history.slice(0, -1)
}

export function dlsSourcePage(doc, line) {
  return Math.floor((line - doc.first) / dlsCodePage)
}

// A return target is a fresh object. When a declaration and a call share a
// line, prefer the role the user was reading before the jump.
export function dlsSourceRole(loc, definition, sites) {
  const same = other => !!loc && other?.file === loc.file && other.line === loc.line
  const call = sites.find(same)
  if (!same(definition)) return call ? 'call' : null
  if (!call || loc === definition) return 'definition'
  return loc.originRole || (loc.role === 'definition' ? 'definition' : 'call')
}

function dlsVersion(record, file) {
  const files = record.source?.files
  return files && Object.hasOwn(files, file) && file.endsWith('.py') ? files[file] : null
}

// The bridge checks the bytes against the manifest. Keep its expected version
// across the await as well, including when reopening an earlier result.
export async function dlsSymbolDocument(api, record, trusted, doc, site, current) {
  const { file, sha256 } = site
  const valid = () => current() && sha256 && dlsVersion(record, file) === sha256 && dlsVersion(record, doc.file) === doc.sha256
  if (!valid()) return null
  if (file === doc.file) return doc
  if (!trusted) return null
  const data = await api.source(record, file, 1)
  if (!valid() || typeof data?.fullText !== 'string') return null
  if (data.fullText.length > dlsSymbolChars) throw new RangeError('源码超过查找上限。')
  return dlsSourceIndex(data, file, sha256)
}

export async function dlsSearchSource(api, record, trusted, doc, hit, current, definition = false) {
  if (!current() || dlsVersion(record, doc.file) !== doc.sha256) return null
  const files = Object.keys(record.source.files).filter(f => f !== doc.file && dlsVersion(record, f))
  const docs = [doc], total = files.length + 1
  let chars = doc.text.length, lines = doc.last - doc.first + 1
  if (doc.first !== 1 || chars > dlsSymbolChars || lines > 50000) return { limited: true, total }
  // A local binding needs no reads of the other project files. A right-click
  // listing, on the other hand, intentionally includes unrelated names.
  const local = definition && trusted && files.length ? dlsLookupSymbols(docs, hit) : null
  const localOnly = !!local?.definitions.length && local.definitions.every(d => d.kind !== '导入')
  if (trusted && !localOnly) {
    const candidates = files.slice(0, dlsSymbolFiles - 1).map(file => ({ file, sha256: dlsVersion(record, file) }))
    for (const site of candidates) {
      if (!current()) return null
      if (chars >= dlsSymbolChars || lines >= 50000) break
      let next
      try { next = await dlsSymbolDocument(api, record, trusted, doc, site, current) } catch (e) {
        if (dlsVersion(record, site.file) !== site.sha256) return null
        if (e instanceof RangeError) break
        continue
      }
      if (!next) return null
      chars += next.text.length
      lines += next.last
      if (chars > dlsSymbolChars || lines > 50000) break
      docs.push(next)
    }
  }
  if (!current() || docs.some(d => dlsVersion(record, d.file) !== d.sha256)) return null
  const { definitions, matches, truncated } = localOnly ? local : dlsLookupSymbols(docs, hit)
  const byFile = new Map(docs.map(d => [d.file, d]))
  const annotate = item => {
    const source = byFile.get(item.file)
    const columnNumber = Array.from(source.line(item.line).slice(0, item.column)).length + 1
    return { ...item, sha256: source.sha256, columnNumber }
  }
  return { definitions: definitions.map(annotate), matches: matches.map(annotate), truncated, total, count: docs.length, localOnly }
}

function dlsDomPoint(root, node, offset) {
  if (!node || !root.contains(node)) return null
  if (node === root) {
    const row = root.children[offset]
    if (row) return { line: Number(row.dataset.line), offset: 0 }
    return { line: Number(root.lastElementChild.dataset.line), offset: root.lastElementChild.textContent.length }
  }
  const row = (node.nodeType === 1 ? node : node.parentElement)?.closest('[data-line]')
  if (!row || row.parentElement !== root) return null
  const range = root.ownerDocument.createRange()
  range.setStart(row, 0)
  range.setEnd(node, offset)
  return { line: Number(row.dataset.line), offset: range.toString().length }
}

export function createCodeViewer(React, api) {
  const { createElement: h, useState, useRef, useMemo, useEffect, useLayoutEffect } = React
  const t = s => api.t?.(s) || s
  const button = (label, onClick, props) => h('button', { type: 'button', onClick, ...props }, label)
  const bar = (...items) => h('div', { className: 'dls-codeview-bar' }, ...items)
  const title = m => m?.path || m?.type || t('未登记模块')

  function Editor({ doc, site, jump, publish, record, trusted, navigate, back, originRole }) {
    const target = site.line
    const [page, setPage] = useState(dlsSourcePage(doc, target))
    const [selection, setSelection] = useState(null)
    const [search, setSearch] = useState(null)
    const root = useRef(null), viewport = useRef(null), anchor = useRef(null), serial = useRef(0)
    useLayoutEffect(() => () => { serial.current++ }, [doc, record, jump])
    const dismiss = () => { serial.current++; setSearch(null) }
    const fail = () => setSearch({ error: t('无法核验该位置，请重新核验源码。') })
    async function open(item, origin, scope) {
      const id = ++serial.current, current = () => serial.current === id
      viewport.current.focus({ preventScroll: true })
      setSearch({ busy: true })
      try {
        const next = await dlsSymbolDocument(api, record, trusted, doc, item, current)
        if (!current()) return
        if (!next?.line(item.line)?.startsWith(item.name, item.column)) return fail()
        navigate(next, scope ? { ...item, scope } : item, origin)
      } catch { if (current()) fail() }
    }
    async function lookup(e) {
      const word = e.target.closest('[data-symbol]')
      if (!word || !root.current.contains(word)) return
      e.preventDefault()
      e.stopPropagation()
      viewport.current.focus({ preventScroll: true })
      const hit = { file: doc.file, sha256: doc.sha256, line: Number(word.parentElement.dataset.line),
        column: Number(word.dataset.symbol), name: word.textContent }
      if (hit.line === site.line) hit.originRole = originRole
      const id = ++serial.current, current = () => serial.current === id, definition = e.ctrlKey
      setSearch({ busy: true, hit })
      try {
        const found = await dlsSearchSource(api, record, trusted, doc, hit, current, definition)
        if (!current()) return
        if (!found) return fail()
        if (found.limited) return setSearch({ error: t('仅支持完整源码，单次最多查找 524288 个 UTF-16 单元、5 万行。') })
        const plan = dlsSymbolPlan(found, definition)
        const scope = found.localOnly ? t('已定位到当前文件') : `${t('已查')} ${found.count}/${found.total} ${t('个文件')}` +
          (!trusted ? t(' · 仅本地已核验文件') : found.count < found.total ? t(' · 部分文件未核验或超限') : '') +
          (found.truncated ? t(' · 已达分析或结果上限') : '')
        if (plan.target) return open(plan.target, hit, scope)
        setSearch({ hit, scope, ...plan })
      } catch { if (current()) fail() }
    }
    function keyDown(e) {
      if (e.key !== 'Escape') return
      if (!search) return clear()
      e.stopPropagation()
      dismiss()
      viewport.current.focus({ preventScroll: true })
    }
    function panel() {
      if (!search) return null
      const { hit, items, scope } = search
      const label = search.busy ? t('正在核验源码…') : search.error || t(search.label)
      return h('div', { className: 'dls-codeview-results' },
        bar(h('strong', { role: 'status' }, label, hit && ` · ${hit.name}`, items && ` (${items.length})`),
          scope && h('span', null, scope),
          button(search.busy ? t('取消') : t('关闭'), dismiss, { title: 'Esc' })),
        items && h('div', { className: 'dls-codeview-list' }, items.map(item => {
          const role = item.role === 'definition' ? (item.name === hit.name ? t('定义') : t('别名来源')) : item.role === 'reference' ? t('同一绑定引用') : t('仅同名')
          const kind = ['引用','同名'].includes(item.kind) ? '' : ` · ${t(item.kind)}`
          return button(`${role}${kind} · ${item.name} · ${item.file} · L${item.line}:${item.columnNumber}`,
            () => open(item, hit, scope), { key: `${item.file}:${item.line}:${item.column}`, 'data-role': item.role })
        })))
    }
    const first = doc.first + page * dlsCodePage, last = Math.min(doc.last, first + dlsCodePage - 1)
    const quotes = useMemo(() => [''], [doc])
    const rows = useMemo(() => {
      let start = Math.min(page, quotes.length - 1), quote = quotes[start]
      const result = []
      let budget = 24000
      for (let n = doc.first + start * dlsCodePage; n <= last; n++) {
        const text = doc.line(n), visible = n >= first
        const highlighted = visible && text.length <= 24000 && (budget > 0 || n === target)
        const parsed = dlsPythonLine(text, quote, highlighted, true)
        quote = parsed.quote
        if ((n + 1 - doc.first) % dlsCodePage === 0) quotes[(n + 1 - doc.first) / dlsCodePage] = quote
        if (!visible) continue
        budget -= parsed.parts.length
        const content = highlighted ? parsed.parts.map(part => {
          const { text, kind, column } = part
          if (!kind) return text
          const symbol = dlsIsSymbol(part)
          return h('span', { key: column, 'data-token': kind, 'data-symbol': symbol ? column : undefined,
            'data-match': symbol && search?.hit?.name === text || undefined,
            'data-focus': symbol && n === target && site.column === column && site.name === text || undefined }, text)
        }) : text
        result.push(h('div', { key: n, 'data-line': n, 'data-target': n === target,
          'data-selected': !!selection && n>=selection.startLine && n<=selection.endLine }, text ? content : h('br')))
      }
      return result
    }, [first, last, doc, target, site, quotes, page, selection?.startLine, selection?.endLine, search?.hit?.name])
    useLayoutEffect(() => {
      const box = viewport.current, row = root.current.querySelector('[data-target=true]')
      box.scrollTop = row ? row.offsetTop - box.clientHeight * .35 : 0
      const token = row?.querySelector('[data-focus]')
      if (token) {
        box.scrollLeft = Math.max(0, token.offsetLeft - Math.max(root.current.offsetLeft + 8, box.clientWidth * .35))
        box.focus({ preventScroll: true })
      }
    }, [first, jump, target])
    function choose(value) {
      setSelection(value)
      publish.current?.(value)
    }
    function clear() {
      anchor.current = null
      const s = root.current.ownerDocument.getSelection()
      if (s?.anchorNode && root.current.contains(s.anchorNode)) s.removeAllRanges()
      choose(null)
    }
    useEffect(() => {
      const body = root.current, owner = body.ownerDocument
      function capture() {
        const s = owner.getSelection()
        if (!s || !body.contains(s.anchorNode)) return
        if (s.isCollapsed) {
          if (anchor.current == null) choose(null)
          return
        }
        anchor.current = null
        choose(dlsSourceSnippet(doc, dlsDomPoint(body, s.anchorNode, s.anchorOffset), dlsDomPoint(body, s.focusNode, s.focusOffset)))
      }
      owner.addEventListener('selectionchange', capture)
      return () => owner.removeEventListener('selectionchange', capture)
    }, [doc])
    const numbers = []
    for (let n = first; n <= last; n++) {
      const selected = selection && n >= selection.startLine && n <= selection.endLine
      numbers.push(button(String(n), e => {
        const s = root.current.ownerDocument.getSelection()
        if (s?.anchorNode && root.current.contains(s.anchorNode)) s.removeAllRanges()
        if (!e.shiftKey || anchor.current == null) anchor.current = n
        choose(dlsLineSelection(doc, anchor.current, n))
      }, { key: n, 'aria-label': `${t('选择第')} ${n} ${t('行')}`, 'aria-pressed': !!selected, 'data-target': n === target }))
    }
    function turnPage(next) {
      if (search?.busy) dismiss()
      setPage(next)
    }
    return h('div', { className: 'dls-codeview-editor', onKeyDown: keyDown },
      bar(h('span', null, `L${first}–${last} / ${doc.last}`), doc.last >= doc.first + dlsCodePage && h(React.Fragment, null,
        button(t('上一页'), () => turnPage(page - 1), { disabled: !page }), button(t('下一页'), () => turnPage(page + 1), { disabled: last === doc.last })),
        h('span', { role: 'status' }, selection ? `L${selection.startLine}:${selection.startColumn} → L${selection.endLine}:${selection.endColumn}` : t('拖选文字，或点行号后按 Shift 点另一行')),
        button(t('取消选择'), clear, { disabled: !selection && anchor.current == null })),
      bar(back && button(t('返回上一处'), () => open(back)), t('右键查同名 · Ctrl + 右键转到定义 · Esc 关闭'), !search && site.scope),
      panel(),
      h('div', { className: 'dls-codeview-viewport', ref: viewport, tabIndex: 0, 'aria-label': t('已核验源码') },
        h('div', { className: 'dls-codeview-gutter' }, numbers),
        h('div', { className: 'dls-codeview-text', ref: root, onContextMenu: lookup,
          onPointerDown: e => { if (e.button === 0 && !e.shiftKey) clear() } }, rows)))
  }

  function VerifiedFile({ record, loc, trusted, jump, publish, selectionKey, prepared, navigate, back, originRole }) {
    const [result, show] = useState(null)
    const request = useRef(0)
    const hash = record.source?.files?.[loc.file]
    async function load(file) {
      const id = ++request.current
      show({ busy: true })
      publish.current?.(null)
      try {
        if (!hash || dlsVersion(record, loc.file) !== hash) throw new Error(t('缺少可核验的源码或版本信息。'))
        const data = file ? await api.localSource(record, loc, file) : await api.source(record, loc.file, 1)
        if (id !== request.current) return
        if (hash !== dlsVersion(record, loc.file)) throw new Error(t('源码版本不一致。'))
        const doc = dlsSourceIndex(data, loc.file, hash)
        if (doc.line(loc.line) == null) throw new Error(t('源码行号不匹配。'))
        show({ doc })
      } catch (e) {
        if (id === request.current) show({ error: String(e.message || e) })
      }
    }
    useLayoutEffect(() => {
      if (prepared?.file === loc.file && prepared.sha256 === hash) show({ doc: prepared })
      else if (trusted) load()
      else show(null)
      return () => { request.current++; publish.current?.(null) }
    }, [record, trusted, loc.file, hash])
    useLayoutEffect(() => { publish.current?.(null) }, [loc.line, selectionKey, jump])
    return h(React.Fragment, null,
      bar(h('code', null, `${loc.file} · L${loc.line}`), result?.doc && h('small', { title: hash }, `✓ SHA-256 ${hash.slice(0, 12)}`),
        trusted ? button(t('重新核验'), () => load(), { disabled: result?.busy }) : h('label', null, t('选择本地源码，仅在浏览器内核验'),
          h('input', { type: 'file', accept: '.py', onChange: e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) load(file) } }))),
      result?.busy && h('progress', { 'aria-label': t('正在核验源码') }),
      result?.error && h('p', { role: 'alert' }, result.error, ' ', t('请重新核验原始文件。')),
      result?.doc && (result.doc.line(loc.line) == null ? h('p', { role: 'alert' }, t('源码行号不匹配，请重新核验。')) :
        h(Editor, { key: `${selectionKey}/${loc.line}/${jump}`, doc: result.doc, site: loc, jump, publish, record, trusted, navigate, back, originRole })))
  }

  return function SourceView({ record, ix, m, call, go, select, trusted, onSelection, onLocation }) {
    const {sites,definition,location}=useMemo(()=>studioSourceLocations(m,call),[m,call])
    const [choice, setChoice] = useState(null)
    const [jump, setJump] = useState(0)
    const publish = useRef(onSelection)
    publish.current = onSelection
    const selectionKey=`${m?.id}/${call?.id}`
    const files = record.source?.files
    const active = choice && choice.m===m && choice.call===call && choice.record===record && choice.files===files && choice.trusted===trusted &&
      (!choice.doc || choice.doc.sha256===dlsVersion(record, choice.doc.file) && choice.history.every(item => dlsVersion(record, item.file) === item.sha256)) ? choice : null
    useLayoutEffect(()=>{ if (choice && !active) { setChoice(null); onLocation?.(null) } },[choice,active])
    const loc = active?.site ?? location
    const originRole=dlsSourceRole(loc,definition,sites)
    const atDefinition=originRole==='definition'
    function visit(site, doc, history) {
      setChoice({record,files,trusted,m,call,site,doc,history})
      setJump(prev=>prev+1)
      onLocation?.(site)
    }
    const history = active?.history ?? []
    function navigate(doc, site, origin) {
      visit(site, doc, dlsSymbolHistory(history, origin))
    }
    function choose(site){
      if(!ix.static && !call && site!==definition){
        const matches=m.instances.filter(c=>c.source?.file===site.file && c.source.line===site.line)
        if(matches.length===1)return go(matches[0].first)
      }
      visit(site)
    }
    const same = x => x && x.file === loc.file && x.line === loc.line
    const related = useMemo(() => !loc ? [] : [
      ...(atDefinition ? Array.from(ix.modules.values()).filter(x => same(x.source)).map(x => button(title(x), () => select(x), { key: `m${x.id}` })) : []),
      ...Array.from(ix.calls.values()).filter(c => atDefinition ? !ix.static && same(c.m?.source) : (c.callSites??[c.source]).some(same)).map(c => button(ix.static ? title(c.m) : `#${c.id} ${title(c.m)}`, () => go(ix.static?c.id:c.first), { key: `c${c.id}`, 'aria-pressed': call?.id === c.id }))
    ], [ix, atDefinition, loc, call, go, select])
    const label=site=>{
      if(ix.static && call?.parent==null)return t('前向入口')
      const matches=x=>x?.file===site.file && x.line===site.line
      if(matches(call?.functionalSite))return t('参数引用')
      if(matches(call?.conditionalSite))return t('条件调用')
      return t('调用位置')
    }
    return h('section', { className: 'dls-codeview dls-scroll' },
      bar(h('strong',null,title(m)),sites.length>1 && t('有多处候选位置，请选择'),
        sites.map(site=>button(sites.length===1?label(site):`${label(site)} · ${site.file} · L${site.line}`,
          ()=>choose(site),{key:`${site.file}:${site.line}`,'aria-pressed':originRole==='call'&&same(site)})),
        button(t('定义行'),()=>choose(definition),{disabled:!definition,'aria-pressed':!!definition&&atDefinition})),
      !loc ? !sites.length && h('p', null, t('当前选区没有对应的项目源码位置')) : h(React.Fragment, null,
        h(VerifiedFile, { key: `${record.runId}/${trusted}/${loc.file}`, record, loc, trusted, jump, publish, selectionKey,
          prepared: active?.doc, navigate, back: history.at(-1), originRole }),
        h('div', { className: 'dls-codeview-related' }, h('strong', null, t(ix.static?'同一行的源码节点':'同一行的模块与调用')), related.length ? related : t('没有匹配的调用'))))
  }
}
