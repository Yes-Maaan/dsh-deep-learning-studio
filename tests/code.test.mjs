import { test } from 'node:test'
import assert from 'node:assert/strict'
import { dlsPythonLine, dlsSourceIndex, dlsLineSelection, dlsSourceSnippet } from '../client/code.mjs'

const file = 'model/层.py', sha256 = 'a'.repeat(64)
const doc = dlsSourceIndex({ fullText: '  α😀 = x\r\n\t下一行\n\nend\r\n', startLine: 9, text: 'ignored' }, file, sha256)
const point = (line, offset) => ({ line, offset })

test('Python coloring preserves every character, including HTML as inert text', () => {
  const text = `async def 推理(self, x: Tensor = None): return torch.relu(x * 2.3e-4) + r"#<img>" # 注释`
  const { parts } = dlsPythonLine(text)
  assert.equal(parts.map(p => p.text).join(''), text)
  const kinds = new Map(parts.map(p => [p.text, p.kind]))
  for (const [token, kind] of Object.entries({ async: 'keyword', 推理: 'definition', self: 'receiver', Tensor: 'type', None: 'constant', relu: 'call', '2.3e-4': 'number', 'r"#<img>"': 'string', '# 注释': 'comment' })) assert.equal(kinds.get(token), kind)
})

test('Multiline strings, escapes, comments and skipped pages retain lexical context', () => {
  const opening = dlsPythonLine(`x = f'''abc`, '', false)
  assert.equal(opening.quote, `'''`)
  assert.deepEqual(opening.parts, [])
  const body = dlsPythonLine(`# still a string`, opening.quote)
  assert.equal(body.parts[0].kind, 'string')
  const close = dlsPythonLine(`''' + "\\\"" # done`, body.quote)
  assert.equal(close.quote, '')
  assert.equal(close.parts.at(-1).kind, 'comment')
  assert.equal(dlsPythonLine('@torch.no_grad()').parts[0].kind, 'decorator')
  assert.equal(dlsPythonLine(`s = 'abc\\`).quote, "'")
})

test('Reverse and forward selections use identical original text, Unicode columns and CRLF', () => {
  const a = point(1, 5), b = point(2, 3)
  const expected = { file, sha256, line: 1, startLine: 1, endLine: 2, startColumn: 5, endColumn: 4, text: ' = x\r\n\t下一' }
  assert.deepEqual(dlsSourceSnippet(doc, a, b), expected)
  assert.deepEqual(dlsSourceSnippet(doc, b, a), expected)
  assert.equal(dlsSourceSnippet(doc, point(1, 3), a).text, '😀')
})

test('Shift line selection preserves indentation, internal empty lines and exact separators', () => {
  assert.equal(doc.last, 5)
  assert.equal(dlsLineSelection(doc, 2, 2).text, '\t下一行')
  assert.equal(dlsLineSelection(doc, 4, 1).text, '  α😀 = x\r\n\t下一行\n\nend')
  assert.equal(dlsLineSelection(doc, 1, 5).text, doc.text)
  assert.equal(dlsSourceSnippet(doc, point(2, 4), point(3, 0)).text, '\n')
})

test('Missing versions, foreign endpoints, invalid columns and broken surrogate pairs are rejected', () => {
  assert.throws(() => dlsSourceIndex({ fullText: 'abc' }, file, ''))
  for (const bad of [null, point(0, 0), point(1, 4), point(2, -1), point(2, 9), point(2, 1.5), point(6, 0)]) assert.equal(dlsSourceSnippet(doc, point(1, 0), bad), null)
  assert.equal(dlsSourceSnippet(doc, point(1, 2), point(1, 2)), null)
  assert.equal(dlsLineSelection(doc, 3, 3), null)
})

test('Legacy context windows and cross-page selections keep their file coordinates', () => {
  const context = dlsSourceIndex({ text: 'first\nsecond', startLine: 42 }, file, sha256)
  assert.equal(dlsLineSelection(context, 43, 43).line, 43)
  assert.equal(dlsLineSelection(context, 41, 43), null)
  const many = dlsSourceIndex({ fullText: Array.from({ length: 8500 }, (_, i) => `x${i}`).join('\n') }, file, sha256)
  assert.equal(dlsLineSelection(many, 241, 239).text, 'x238\nx239\nx240')
  assert.equal(dlsLineSelection(many, 4096, 4097).text, 'x4095\nx4096')
  assert.equal(many.line(8500), 'x8499')
})
