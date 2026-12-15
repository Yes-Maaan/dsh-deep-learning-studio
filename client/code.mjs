import { studioSourceLocations } from './source-index.mjs'

const dlsPyWords = new Set('and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '))
const dlsPyBuiltins = new Set('abs all any bool bytes callable dict enumerate filter float getattr hasattr int isinstance issubclass len list map max min next object open print property range repr reversed round set slice sorted str sum super tuple type zip Exception ValueError RuntimeError TypeError'.split(' '))
const dlsPyToken = /#[^\r\n]*|(?:br|rb|fr|rf|[rbfu])?(?:'''|"""|'|")|(?:0x[\da-f_]+|0b[01_]+|0o[0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:e[+-]?[\d_]+)?j?)|[_\p{ID_Start}][_\p{ID_Continue}]*|\s+|./iuy
const dlsCodePage = 240

// Only carry open triple quotes and escaped line continuations across physical lines.
export function dlsPythonLine(line, quote = '', emit = true) {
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
      if (parts.at(-1)?.kind === kind) parts.at(-1).text += text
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

  function Editor({ doc, target, jump, publish }) {
    const [page, setPage] = useState(Math.floor((target - doc.first) / dlsCodePage))
    const [selection, setSelection] = useState(null)
    const root = useRef(null), viewport = useRef(null), anchor = useRef(null)
    const first = doc.first + page * dlsCodePage, last = Math.min(doc.last, first + dlsCodePage - 1)
    const quotes = useMemo(() => [''], [doc])
    const rows = useMemo(() => {
      let start = Math.min(page, quotes.length - 1), quote = quotes[start]
      const result = []
      let budget = 24000
      for (let n = doc.first + start * dlsCodePage; n <= last; n++) {
        const text = doc.line(n), visible = n >= first
        const highlighted = visible && text.length <= 24000 && budget > 0
        const parsed = dlsPythonLine(text, quote, highlighted)
        quote = parsed.quote
        if ((n + 1 - doc.first) % dlsCodePage === 0) quotes[(n + 1 - doc.first) / dlsCodePage] = quote
        if (!visible) continue
        budget -= parsed.parts.length
        const content = highlighted ? parsed.parts.map(({ text, kind }, i) => kind ? h('span', { key: i, 'data-token': kind }, text) : text) : text
        result.push(h('div', { key: n, 'data-line': n, 'data-target': n === target,
          'data-selected': !!selection && n>=selection.startLine && n<=selection.endLine }, text ? content : h('br')))
      }
      return result
    }, [first, last, doc, target, quotes, page, selection?.startLine, selection?.endLine])
    useLayoutEffect(() => { setPage(Math.floor((target - doc.first) / dlsCodePage)) }, [jump, target, doc])
    useLayoutEffect(() => {
      const box = viewport.current, row = root.current.querySelector('[data-target=true]')
      box.scrollTop = row ? row.offsetTop - box.clientHeight * .35 : 0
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
    return h('div', { className: 'dls-codeview-editor', onKeyDown: e => { if (e.key === 'Escape') clear() } },
      bar(h('span', null, `L${first}–${last} / ${doc.last}`), doc.last >= doc.first + dlsCodePage && h(React.Fragment, null,
        button(t('上一页'), () => setPage(page - 1), { disabled: !page }), button(t('下一页'), () => setPage(page + 1), { disabled: last === doc.last })),
        h('span', { role: 'status' }, selection ? `L${selection.startLine}:${selection.startColumn} → L${selection.endLine}:${selection.endColumn}` : t('拖选文字，或点行号后按 Shift 点另一行')),
        button(t('取消选择'), clear, { disabled: !selection && anchor.current == null })),
      h('div', { className: 'dls-codeview-viewport', ref: viewport, tabIndex: 0, 'aria-label': t('已核验源码') },
        h('div', { className: 'dls-codeview-gutter' }, numbers),
        h('div', { className: 'dls-codeview-text', ref: root, onPointerDown: e => { if (e.button === 0 && !e.shiftKey) clear() } }, rows)))
  }

  function VerifiedFile({ record, loc, trusted, jump, publish, selectionKey }) {
    const [result, show] = useState(null)
    const request = useRef(0)
    const hash = record.source?.files?.[loc.file]
    async function load(file) {
      const id = ++request.current
      show({ busy: true })
      publish.current?.(null)
      try {
        const data = file ? await api.localSource(record, loc, file) : await api.source(record, loc.file, loc.line)
        if (id !== request.current) return
        const doc = dlsSourceIndex(data, loc.file, hash)
        if (doc.line(loc.line) == null) throw new Error(t('源码行号不匹配。'))
        show({ doc })
      } catch (e) {
        if (id === request.current) show({ error: String(e.message || e) })
      }
    }
    useLayoutEffect(() => {
      show(null)
      if (trusted) load()
      return () => { request.current++; publish.current?.(null) }
    }, [record, trusted, loc.file, hash])
    useLayoutEffect(() => { publish.current?.(null) }, [loc.line, selectionKey])
    return h(React.Fragment, null,
      bar(h('code', null, `${loc.file} · L${loc.line}`), result?.doc && h('small', { title: hash }, `✓ SHA-256 ${hash.slice(0, 12)}`),
        trusted ? button(t('重新核验'), () => load(), { disabled: result?.busy }) : h('label', null, t('选择本地源码，仅在浏览器内核验'),
          h('input', { type: 'file', accept: '.py', onChange: e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) load(file) } }))),
      result?.busy && h('progress', { 'aria-label': t('正在核验源码') }),
      result?.error && h('p', { role: 'alert' }, result.error, ' ', t('请重新核验原始文件。')),
      result?.doc && (result.doc.line(loc.line) == null ? h('p', { role: 'alert' }, t('源码行号不匹配，请重新核验。')) :
        h(Editor, { key: `${selectionKey}/${loc.line}`, doc: result.doc, target: loc.line, jump, publish })))
  }

  return function SourceView({ record, ix, m, call, go, select, trusted, onSelection, onLocation }) {
    const {sites,definition,location}=useMemo(()=>studioSourceLocations(m,call),[m,call])
    const [choice, setChoice] = useState(null)
    const [jump, setJump] = useState(0)
    const publish = useRef(onSelection)
    publish.current = onSelection
    const selectionKey=`${m?.id}/${call?.id}`
    useLayoutEffect(()=>{setChoice(null)},[record,m,call])
    const loc = choice && choice.m===m && choice.call===call ? choice.site : location
    const atDefinition=loc===definition
    function choose(site){
      if(!ix.static && !call && site!==definition){
        const matches=m.instances.filter(c=>c.source?.file===site.file && c.source.line===site.line)
        if(matches.length===1)return go(matches[0].first)
      }
      setChoice({m,call,site});setJump(prev=>prev+1);onLocation?.(site)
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
          ()=>choose(site),{key:`${site.file}:${site.line}`,'aria-pressed':!atDefinition&&loc===site})),
        button(t('定义行'),()=>choose(definition),{disabled:!definition,'aria-pressed':!!definition&&atDefinition})),
      !loc ? !sites.length && h('p', null, t('当前选区没有对应的项目源码位置')) : h(React.Fragment, null,
        h(VerifiedFile, { key: `${record.runId}/${trusted}/${loc.file}`, record, loc, trusted, jump, publish, selectionKey }),
        h('div', { className: 'dls-codeview-related' }, h('strong', null, t(ix.static?'同一行的源码节点':'同一行的模块与调用')), related.length ? related : t('没有匹配的调用'))))
  }
}
