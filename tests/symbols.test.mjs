import test from 'node:test'
import assert from 'node:assert/strict'
import { dlsSourceIndex } from '../client/code.mjs'
import { dlsLookupSymbols } from '../client/symbols.mjs'

function query(text, files = {}, file = 'pkg/main.py') {
  const docs = Object.entries({ ...files, [file]: text }).map(([path, fullText]) => dlsSourceIndex({ fullText }, path, 'snapshot'))
  return (line, name, column = docs.at(-1).line(line).indexOf(name)) => {
    assert.ok(column >= 0)
    return dlsLookupSymbols(docs, { file, line, column, name })
  }
}
const locations = result => result.definitions.map(t => [t.file, t.line, t.name, t.kind])
const lines = result => result.definitions.map(t => t.line)

test('bare variables, multiline parameters, defaults, closures and unrelated scopes', () => {
  const lookup = query(`x = 1
def outer(
    x: int = x, *, y=2,
):
    a, b = x, y
    def inner(): return x + b
    return inner()
def other():
    x: int = 3
    return f(x=x)
print(x)`)
  assert.deepEqual(lines(lookup(3, 'x', 13)), [1])
  assert.deepEqual(locations(lookup(6, 'x')), [['pkg/main.py', 3, 'x', '形参']])
  assert.deepEqual(lines(lookup(6, 'b')), [5])
  assert.deepEqual(lines(lookup(7, 'inner')), [6])
  assert.deepEqual(lines(lookup(10, 'x')), [])
  assert.deepEqual(lines(lookup(10, 'x', 15)), [9])
  assert.deepEqual(lookup(11, 'x').matches.map(t => t.role), ['definition','same','reference','same','same','same','same','same','reference'])
})

test('self and cls use the declaring class, without guessing arbitrary objects', () => {
  const lookup = query(`class A:
    scale = 1
    def __init__(self): self.layer = 0
    def run(self): return self.layer
    @classmethod
    def build(cls): return cls.scale
    def forward(self): return self.run()
class B:
    def run(self): return self.layer
    def other(self, obj): return obj.run()
    def nested(self): return self.a.run()
A.run()`)
  assert.deepEqual(locations(lookup(4, 'layer')), [['pkg/main.py', 3, 'layer', '属性']])
  assert.deepEqual(lines(lookup(6, 'scale')), [2])
  assert.deepEqual(locations(lookup(7, 'run')), [['pkg/main.py', 4, 'run', '方法']])
  for (const [line, name] of [[9,'layer'],[10,'run'],[11,'run']]) assert.deepEqual(lines(lookup(line, name)), [])
  assert.deepEqual(lines(lookup(12, 'run')), [4])
  assert.deepEqual(lines(lookup(12, 'A')), [1])
})

test('resolve verified imports, re-exports and aliases without executing files', () => {
  const lookup = query(`from .layers import (Block as B,)
import pkg.layers as m
import pkg.layers
from . import layers as l
from pkg import Block
B()
m.Block()
pkg.layers.Block()
l.Block()
Block()
B.make()`, { 'pkg/layers.py': 'class Block:\n    def make(cls): pass', 'pkg/__init__.py': 'from .layers import Block', 'other.py': 'class Block: pass' })
  for (const line of [1, 6, 7, 8, 9, 10]) {
    const result = lookup(line, line === 6 ? 'B' : 'Block')
    assert.deepEqual(locations(result), [['pkg/layers.py', 1, 'Block', '类']])
    assert.ok(result.matches.some(t => t.file === 'pkg/layers.py' && t.role === 'definition'))
  }
  assert.deepEqual(locations(lookup(11, 'make')), [['pkg/layers.py', 2, 'make', '方法']])
})

test('conservative results for ambiguous assignments, imports and complex scopes', () => {
  const lookup = query(`if flag:
    x = 1
else:
    x = 2
print(x)
print([x for x in data])
from missing import Thing as T
T()
from loop import a
a()
print(Thing)`, { 'loop.py': 'from loop import a', 'unrelated.py': 'class Thing: pass' })
  assert.deepEqual(lines(lookup(5, 'x')), [2, 4])
  for (const [line, name] of [[6,'x'],[8,'T'],[10,'a'],[11,'Thing']]) assert.deepEqual(lines(lookup(line, name)), [])
})

test('unknown receivers, shadowed parameters, star imports and module collisions stay unresolved', () => {
  const lookup = query(`class M:
    def run(self): pass
    def f(self, obj):
        def inner(self): return self.run()
        obj.self.run()
        return self.run()
from lib import Item
Item()`, { 'lib.py': 'class Item: pass', 'lib/__init__.py': 'class Item: pass' })
  for (const n of [4,5]) assert.deepEqual(lines(lookup(n, 'run')), [])
  assert.deepEqual(lines(lookup(6, 'run')), [2])
  assert.deepEqual(lines(lookup(8, 'Item')), [])
  assert.deepEqual(lines(query('x=1\nfrom lib import *\nx')(3, 'x')), [])
  assert.deepEqual(lines(query('if flag: x=1\nelse: x=2\nx')(3, 'x')), [1,2])
})

test('UTF16 offsets and quote state survive page boundaries and CRLF', () => {
  const lookup = query(`变量 = 1\r\n'''变量${'\r\n'.repeat(240)}变量'''\r\nprint("😀变量", 变量) # 变量`)
  const result = lookup(243, '变量', 14)
  assert.deepEqual(result.matches.map(t => [t.line, t.column]), [[1,0],[243,14]])
  assert.deepEqual(lines(result), [1])
  assert.deepEqual(lookup(243, '变量').matches, [])
})

test('bounded search prefers current document, keeps hit and discards unfinished scopes', () => {
  const files = Object.fromEntries(Array.from({length: 40}, (_, i) => [`${i}.py`, 'v=0']))
  const result = query('v=0\n' + 'print(v)\n'.repeat(400), files)(401, 'v')
  assert.equal(result.truncated, true)
  assert.equal(result.matches.length, 300)
  assert.equal(result.matches.at(-1).line, 401)
  assert.deepEqual(lines(result), [1])
  for (const long of ['#'.repeat(17000), '\n'.repeat(51000), 'x=1\n'.repeat(35000), 'a+'.repeat(1200)]) {
    const partial = query('v=0\nprint(v)\n' + long)(2, 'v')
    assert.equal(partial.truncated, true)
    assert.deepEqual(partial.definitions, [])
  }
})
