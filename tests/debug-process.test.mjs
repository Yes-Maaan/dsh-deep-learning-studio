import test from 'node:test'
import assert from 'node:assert/strict'
import { PassThrough, Writable } from 'node:stream'
import { execFileSync } from 'node:child_process'
import { realpath } from 'node:fs/promises'
import { collectDebug } from '../plugin/host/debug-process.js'
import { launchSynthetic } from '../plugin/host/process.js'
import { Notice } from '../plugin/host/storage.js'

const preview = { schemaVersion: 1, projectId: 'a'.repeat(64), launchDigest: 'b'.repeat(64), status: 'ready' }
const tensor = { path: 'kwargs.输入', device: 'cpu', dtype: 'torch.float32', shape: [1, 3] }
const enter = { seq: 1, kind: 'enter', path: '', depth: 0, callId: 1, occurrence: 1, parentCallId: null,
  tensors: [tensor], paused: false, reason: '' }
const exit = { ...enter, kind: 'exit', seq: 2 }
const record = { ...preview, status: 'completed', modules: [{ id: 1, path: '' }],
  events: [{ kind: 'enter', callId: 1, moduleId: 1 }, { kind: 'exit', callId: 1, moduleId: 1 }] }
const event = e => `DLSTUDIO_DEBUG_V1 ${JSON.stringify(e)}\r\n`
const final = r => `DLSTUDIO_V1 ${JSON.stringify(r)}\n`
const good = event(enter) + event(exit) + final(record)
const handlers = { breakpoints: [], onReady() {}, onEvent() {} }
const outcome = { exitCode: 0, signal: null }
function pipes(text) {
  const stdin = new PassThrough(), stdout = new PassThrough()
  if (text !== undefined) stdout.end(text)
  return { stdin, stdout, done: Promise.resolve(outcome) }
}
const sanitized = e => e instanceof Notice && !e.message.includes('secret')

test('debug exchanges UTF-8 lines across splits, validates paused seq and drains stdout after done', async () => {
  const h = pipes(), writes = [], seen = []
  const breakpoints = [{ path: '层', kind: 'exit', occurrence: 0 }]
  h.stdin.on('data', line => writes.push(JSON.parse(line)))
  let send
  const paused = { ...enter, paused: true, reason: 'breakpoint' }
  const task = collectDebug(h, { breakpoints, onReady(fn) { send = fn }, onEvent(e) {
    seen.push(e)
    if (e.paused) {
      assert.throws(() => send({ seq: 2, action: 'into' }), Notice)
      send({ seq: 1, action: 'over' })
      assert.throws(() => send({ seq: 1, action: 'continue' }), Notice)
    }
  } })
  assert.deepEqual(writes, [{ breakpoints }])
  const bytes = Buffer.from(event(paused) + event(exit) + final(record).trimEnd())
  const cut = bytes.indexOf('输') + 1
  h.stdout.write(bytes.subarray(0, cut))
  await new Promise(resolve => setImmediate(resolve))
  h.stdout.end(bytes.subarray(cut))
  assert.deepEqual(await task, { outcome, value: record })
  assert.deepEqual(seen, [paused, exit])
  assert.deepEqual(writes, [{ breakpoints }, { seq: 1, action: 'over' }])
})

test('caught child errors only appear in the final record, siblings still stream', async () => {
  const child = { ...enter, path: '层', depth: 1, callId: 2, seq: 2, parentCallId: 1 }
  const sibling = { ...child, seq: 3, callId: 3, occurrence: 2 }
  const events = [enter, child, sibling, { ...sibling, seq: 4, kind: 'exit' }, { ...exit, seq: 5 }]
  const r = { ...record, status: 'partial', modules: [...record.modules, { id: 2, path: '层' }],
    events: events.map(({ kind, callId }) => ({ kind, callId, moduleId: callId === 1 ? 1 : 2 })) }
  r.events.splice(2, 0, { kind: 'error', callId: 2, moduleId: 2 })
  const h = pipes(events.map(event).join('') + final(r))
  assert.deepEqual((await collectDebug(h, handlers)).value, r)
})

test('rejects malformed, excessive, raw, out-of-order or incomplete output without disclosing payloads', async () => {
  for (const text of ['secret\n', 'DLSTUDIO_DEBUG_V1 {secret}\n', Buffer.from([0xff, 10]), 'DLSTUDIO_DEBUG_V1 ' + 'a'.repeat(1048580),
    event({ ...enter, value: 'secret' }), event({ ...enter, tensors: [{ ...tensor, slice: 'secret' }] }),
    event({ ...enter, tensors: [{ ...tensor, shape: [-1] }] }), event({ ...enter, paused: true }),
    event({ ...enter, depth: 1 }), event({ ...enter, parentCallId: 0 }), event(exit), event(enter) + event(enter),
    event(enter) + event({ ...exit, occurrence: 2 }), event(enter), final(record), good + final(record), good + 'secret']) {
    await assert.rejects(collectDebug(pipes(text), handlers), sanitized)
  }
  for (const breakpoints of [Array(33).fill({ path: '', kind: 'enter', occurrence: 0 }),
    [{ path: '', kind: 'enter', occurrence: 10001 }], [{ path: '', kind: 'exit', occurrence: 0, value: 'secret' }]]) {
    await assert.rejects(collectDebug(pipes(good), { ...handlers, breakpoints }), sanitized)
  }
})

test('abort, provider and stdin failures interrupt an otherwise stalled read', { timeout: 2000 }, async () => {
  const h = pipes(), controller = new AbortController()
  const pending = collectDebug(h, handlers, controller.signal)
  controller.abort()
  await assert.rejects(pending, sanitized)
  await assert.rejects(collectDebug({ ...pipes(), done: Promise.reject(new Error('secret')) }, handlers), sanitized)
  const stdin = new Writable({ write(chunk, encoding, callback) { callback(new Error('secret')) } })
  await assert.rejects(collectDebug({ ...pipes(), stdin }, handlers), sanitized)
  const stalled = pipes()
  let send, writes = 0
  stalled.stdin = new Writable({ write(chunk, encoding, callback) { callback(++writes === 2 ? new Error('secret') : null) } })
  stalled.stdout.write(event({ ...enter, paused: true, reason: 'entry' }))
  await assert.rejects(collectDebug(stalled, { ...handlers, onReady(fn) { send = fn },
    onEvent({ seq }) { send({ seq, action: 'into' }) } }), sanitized)
  assert.equal(writes, 2)
})

// Resolve only the interpreter identity for the launcher's real fingerprint check.
// The managed process and project are entirely simulated and never execute a model.
test('synthetic preflight keeps ordinary capture, only confirmed debug pipes, always verifies exit', async () => {
  const python = await realpath(execFileSync('python', ['-I', '-B', '-S', '-c', 'import sys; print(sys.executable)'], { encoding: 'utf8' }).trim())
  const binding = { root: process.cwd(), mode: 'workspace-write', projectId: preview.projectId, session: { id: 'test' }, guard() {} }
  const spec = { entry: { name: 'Fixture', file: 'fixture.py', line: 1 }, inputs: [], seed: 2 }
  const signal = new AbortController().signal, spawns = []
  let text = good, exited = true, terminated = 0, waited = 0, exitCode = 0
  const ctx = { sandbox: { async confine(argv, policy) {
    assert.equal(policy.mode, 'read-only')
    return { argv: ['confined', ...argv], enforcement: 'full' }
  } }, subprocess: { resolveExecutable: async () => python, spawn(options) {
    spawns.push(options)
    return { ...(options.stdio.stdin === 'pipe' ? pipes(text) : {}), done: Promise.resolve({ ...outcome, exitCode }),
      collected: { stdout: { readFrom: () => ({ text: final(options.argv.includes('--run') ? record : preview) }) } },
      terminate() { terminated++ }, async waitForExit() { waited++; return exited } }
  } } }
  const run = (prior, debug) => launchSynthetic(ctx, binding, python, spec, signal, prior, false, debug)
  const prior = { ...await run(undefined, handlers), expires: Date.now() + 60000 }
  assert.deepEqual(await run(prior), record)
  assert.deepEqual(await run(prior, handlers), record)
  for (const options of spawns.slice(0, 2)) {
    assert.equal(options.stdio.stdin, 'ignore')
    assert.ok(!options.argv.includes('--debug'))
  }
  const options = spawns[2]
  assert.equal(options.argv[0], 'confined')
  assert.equal(options.argv.at(-1), '--debug')
  assert.equal(options.stdio.stdout, 'pipe')
  assert.equal(options.signal, signal)
  assert.equal(options.graceMs, 1500)
  assert.equal(options.env.OMP_NUM_THREADS, '1')
  await assert.rejects(run({ ...prior, allowed: false }, handlers), Notice)
  assert.equal(spawns.length, 3)
  exitCode = 1
  const failed = { ...record, status: 'failed', events: [record.events[0], { ...record.events[1], kind: 'error' }] }
  text = event(enter) + final(failed)
  assert.equal((await run(prior, handlers)).status, 'failed')
  text = final({ ...failed, error: '断点路径未注册为实际模块，请检查入口与模块路径', events: [] })
  await assert.rejects(run(prior, handlers), /断点路径未注册/)
  text = 'secret\n'
  await assert.rejects(run(prior, handlers), sanitized)
  exited = false
  await assert.rejects(run(prior, handlers), e => sanitized(e) && e.exitUnconfirmed === true)
  assert.equal(terminated, spawns.length)
  assert.equal(waited, spawns.length)
})
