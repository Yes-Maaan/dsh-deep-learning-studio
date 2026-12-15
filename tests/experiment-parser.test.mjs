import test from 'node:test'
import assert from 'node:assert/strict'
import { parseExperiment } from '../plugin/host/experiment-parser.js'
import { Notice } from '../plugin/host/storage.js'

const parse = (ext, text) => parseExperiment(`configs/private_marker.${ext}`, text)
function reject(ext, text, reason = /配置|YAML|TOML/) {
  assert.throws(() => parse(ext, text), error => {
    assert.ok(error instanceof Notice)
    assert.match(error.message, reason)
    assert.match(error.message, /。请.+。$/)
    assert.doesNotMatch(error.message, /private_marker/)
    return true
  })
}

test('JSON preserves nested records, escaped strings and scalar types', () => {
  const data = [{ model: { inputs: [{ shape: [1, 3, 32, 32], name: 'x"#' }] }, flags: [false, null, -0.25] }]
  assert.deepEqual(parse('JSON', '\uFEFF' + JSON.stringify(data, null, 2)), data)
  reject('json', '[{"a":[{"name":1,"n\\u0061me":2}]}]', /重复/)
  for (const text of ['{"private_marker":}', '{a:1}', '[1,]', '{"a":01}', '{}{}', 'null', '[1e999]', '[1e-999]', '[9007199254740993]']) reject('json', text)
})

test('YAML keeps mapping continuations, nested sequences, quoted comments and inline collections', () => {
  const data = parse('yml', `# example
model:
  file: model.py
  inputs:
    - name: 'a''b#c' # ignore
      shape: [1, 3, 32, 32]
    - name: image
      shape:
        - 1
        - 4
  params: {dropout: 1e-2, bias: false, extra: null}
seed: 0`.replaceAll('\n', '\r\n'))
  assert.deepEqual(data, { model: { file: 'model.py', inputs: [
    { name: "a'b#c", shape: [1, 3, 32, 32] }, { name: 'image', shape: [1, 4] }
  ], params: { dropout: 0.01, bias: false, extra: null } }, seed: 0 })
  assert.deepEqual(parse('yaml', 'inputs: [{name: x, shape: [2, 3]}]'), { inputs: [{ name: 'x', shape: [2, 3] }] })
})

test('YAML rejects ambiguous values, anchors, tags, bad indentation and duplicate keys', () => {
  for (const value of ['yes', '01', '.nan', '&base 1', '*base', '!!python/object private_marker', '|', '>', '$(cmd)', '[!tag x]', 'foo()']) reject('yaml', `model: ${value}`)
  for (const text of ['a: 1\na: 2', 'a: {b: 1, b: 2}', 'a:\n\tb: 2', 'a:\n  b: 1\n c: 3', 'a:\n- x', '---\na: 1', 'true: 1', '<<: {}', 'a: 1\n- b']) reject('yml', text)
})

test('TOML resolves nested sections and inline records without reopening sealed fields', () => {
  assert.deepEqual(parse('toml', `seed = 1
[model]
file = 'net#1.py' # comment
[model.params]
inputs = [{ name = "x", shape = [1, 2,] }]
bias = true`), { seed: 1, model: { file: 'net#1.py', params: { inputs: [{ name: 'x', shape: [1, 2] }], bias: true } } })
  for (const text of ['[a]\n[a]', 'a = 1\n[a.b]', 'a = {}\n[a.b]', 'a = 1\na = 2', '[[a]]', 'a = private_marker', 'a = null', 'a = 2026-01-01', 'a.b = 1']) reject('toml', text)
})

test('no prototype keys, interpolation or raw content in notices', () => {
  for (const key of ['__proto__', 'constructor', 'prototype', 'a.b']) {
    reject('json', `[{"${key}":1}]`)
    reject('yaml', `model:\n  ${key}: private_marker`)
    reject('toml', `[model]\n${key} = 1`)
  }
  reject('json', '{"\\u005f_proto__":1}')
  reject('json', '["\\ud800"]')
  reject('yaml', 'model: {name:private_marker}')
  reject('toml', '[模型]')
  reject('json', '{"name":"\\u0024{private_marker}"}', /插值/)
  reject('yaml', 'name: "{{ private_marker }}"', /插值/)
  reject('toml', "name = '$private_marker'", /插值/)
  reject('py', 'private_marker')
})

test('bounds bytes, recursion and node count before resource exhaustion', () => {
  reject('json', JSON.stringify(['中'.repeat(90000)]), /256 KiB/)
  reject('json', '['.repeat(5000) + ']'.repeat(5000), /32 层/)
  reject('yaml', Array.from({ length: 100 }, (_, i) => ' '.repeat(i) + 'a:').join('\n'), /32 层/)
  reject('toml', '[' + 'a.'.repeat(32) + 'b]', /32 层/)
  reject('json', JSON.stringify(Array(10000).fill(0)), /10000/)
})
