import { test } from 'node:test'
import assert from 'node:assert/strict'
import { dlsPythonLine, dlsIsSymbol, dlsSourceIndex, dlsSourcePage, dlsSearchSource, dlsSourceRole,
  dlsSymbolPlan, dlsSymbolHistory, dlsSymbolDocument, dlsSourceSnippet } from '../client/code.mjs'

const file = 'pkg/main.py', other = 'pkg/layers.py', a = 'a'.repeat(64), b = 'b'.repeat(64)
const current = () => true
const makeRecord = () => ({ source: { files: { [file]: a, [other]: b, 'notes.txt': a } } })
const index = fullText => dlsSourceIndex({ fullText }, file, a)
const doc = index('from .layers import 模块 as 层\r\n' + '\r\n'.repeat(239) + '"😀"; 层()')
const hit = { file, line: 241, column: 6, name: '层', sha256: a }

test('fresh jump locations recover the module button and disambiguate same-line definitions and calls', () => {
  const definition = { file, line: 3 }, call = { file, line: 12 }
  assert.equal(dlsSourceRole({...definition}, definition, [call]), 'definition')
  assert.equal(dlsSourceRole({...call}, definition, [call]), 'call')
  assert.equal(dlsSourceRole({...call,file:other}, definition, [call]), null)
  for(const originRole of ['call','definition'])
    assert.equal(dlsSourceRole({...call,originRole}, call, [{...call}]), originRole)
  assert.equal(dlsSourceRole(null, null, [call]), null)
})

test('Ctrl jumps to a local binding without reading other verified files',async()=>{
  const source=index('def run(value):\n    return value')
  let reads=0
  const found=await dlsSearchSource({source(){reads++}},makeRecord(),true,source,
    {file,line:2,column:11,name:'value'},current,true)
  assert.equal(reads,0);assert.equal(found.localOnly,true)
  assert.equal(dlsSymbolPlan(found,true).target.line,1)
})

test('only identifiers intercept the context menu, with original UTF16 offsets', () => {
  const line = '@装饰器(变量, self.属性, "😀变量", True) # 变量'
  const { parts } = dlsPythonLine(line, '', true, true)
  assert.equal(parts.map(p => p.text).join(''), line)
  assert.deepEqual(parts.filter(dlsIsSymbol).map(p => p.text), ['装饰器','变量','self','属性'])
  const tokens = dlsPythonLine('"😀"; 变量 = 层.方法(值) # 值', '', true, true).parts.filter(dlsIsSymbol)
  assert.deepEqual(tokens.map(p => p.column), [6, 11, 13, 16])
  assert.deepEqual(dlsPythonLine('变量 # x', `'''`, true, true).parts.filter(dlsIsSymbol), [])
})

test('same-name list, unique alias jump, cross-file recheck and cross-page return preserve source coordinates', async () => {
  const record = makeRecord(), calls = []
  const api = { source: async (...args) => {
    calls.push(args)
    return args[1] === other ? { fullText: 'class 模块: pass' } : { fullText: doc.text }
  } }
  const result = await dlsSearchSource(api, record, true, doc, hit, current)
  assert.equal(result.count, 2)
  assert.equal(result.total, 2)
  assert.deepEqual(calls, [[record, other, 1]])
  const list = dlsSymbolPlan(result, false)
  assert.equal(list.target, undefined)
  assert.equal(list.items.find(m => m.line === 241).columnNumber, 6)
  const { target } = dlsSymbolPlan(result, true)
  assert.deepEqual([target.file, target.name, target.sha256], [other, '模块', b])
  const next = await dlsSymbolDocument(api, record, true, doc, target, current)
  const history = dlsSymbolHistory([], hit)
  const back = await dlsSymbolDocument(api, record, true, next, history.at(-1), current)
  assert.deepEqual(calls, [[record, other, 1], [record, other, 1], [record, file, 1]])
  assert.equal(dlsSourcePage(next, target.line), 0)
  assert.equal(dlsSourcePage(back, hit.line), 1)
  assert.deepEqual(dlsSymbolHistory(history), [])
  const snippet = dlsSourceSnippet(back, { line: hit.line, offset: hit.column }, { line: hit.line, offset: hit.column + 1 })
  assert.deepEqual([snippet.text, snippet.startColumn, snippet.sha256], ['层', 6, a])
})

test('ambiguous and unresolved symbols never auto-jump, offline lookups stay within selected text', async () => {
  let reads = 0
  const api = { source() { reads++ } }, record = makeRecord()
  const source = index('x = 1\nx = 2\nprint(x)\ndef f(x): return x')
  const result = await dlsSearchSource(api, record, false, source, { file, line: 3, name: 'x', column: 6 }, current)
  assert.equal(result.count, 1)
  assert.equal(result.matches.at(-1).role, 'same')
  const plan = dlsSymbolPlan(result, true)
  assert.equal(plan.target, undefined)
  assert.deepEqual(plan.items.map(m => m.line), [1,2])
  const unresolved = dlsSymbolPlan({ ...result, definitions: [] }, true)
  assert.equal(unresolved.target, undefined)
  assert.equal(unresolved.items, result.matches)
  assert.equal(await dlsSymbolDocument(api, record, false, source, { file: other, sha256: b }, current), null)
  assert.equal(reads, 0)
})

test('cancellation and version changes discard deferred reads and stop further requests', async () => {
  for (const change of ['cancel', 'current', 'destination']) {
    const record = makeRecord()
    let active = true, finish, reads = 0
    const api = { source: () => new Promise(resolve => { reads++; finish = resolve }) }
    const pending = change === 'destination'
      ? dlsSymbolDocument(api, record, true, doc, { file: other, sha256: b }, () => active)
      : dlsSearchSource(api, record, true, doc, hit, () => active)
    if (change === 'cancel') active = false
    else record.source.files[change === 'current' ? file : other] = 'c'.repeat(64)
    finish({ fullText: 'class 模块: pass' })
    assert.equal(await pending, null)
    assert.equal(reads, 1)
  }
})

test('manifest ownership, file and text limits bound reads and partial results', async () => {
  const record = makeRecord(), reads = []
  Object.setPrototypeOf(record.source.files, { 'foreign.py': b })
  const api = { source: async (_, path) => { reads.push(path); return { fullText: 'x = 0' } } }
  assert.equal(await dlsSymbolDocument(api, record, true, doc, { file: 'foreign.py', sha256: b }, current), null)
  assert.equal((await dlsSearchSource(api, record, true, index(' '.repeat(524289)), hit, current)).limited, true)
  assert.equal(reads.length, 0)
  for (let i = 0; i < 60; i++) record.source.files[`${i}.py`] = b
  const result = await dlsSearchSource(api, record, true, doc, hit, current)
  assert.deepEqual([result.count, result.total, reads.length], [32, 62, 31])
  assert.ok(reads.every(name => name.endsWith('.py') && Object.hasOwn(record.source.files, name)))
})

test('oversized and unreadable files limit the scope, changed versions invalidate it', async () => {
  const record = makeRecord()
  record.source.files['last.py'] = b
  const calls = []
  const api = { source: async (_, path) => {
    calls.push(path)
    return { fullText: ' '.repeat(524288) }
  } }
  const partial = await dlsSearchSource(api, record, true, doc, hit, current)
  assert.deepEqual(calls, [other])
  assert.deepEqual([partial.count, partial.total], [1, 3])
  api.source = async () => { throw new Error('unavailable') }
  assert.equal((await dlsSearchSource(api, record, true, doc, hit, current)).count, 1)
  api.source = async () => {
    record.source.files[other] = a
    return { fullText: 'class 模块: pass' }
  }
  assert.equal(await dlsSearchSource(api, record, true, doc, hit, current), null)
})
