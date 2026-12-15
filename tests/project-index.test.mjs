import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { realpath } from 'node:fs/promises'
import path from 'node:path'
import { createProjectIndex, projectStamp } from '../plugin/host/project-index.js'
import { Notice } from '../plugin/host/storage.js'

const digest = c => c.repeat(64)
const id = c => c.repeat(32)
const workspace = digest('a'), scope = digest('b'), runId = id('c')
const row = {
  workspace, scope, runId, head: 'd'.repeat(40), model: 'e'.repeat(16), modelVersion: digest('f'),
  sha256: digest('1'), config: digest('2'), shapes: [[1, 3], null], createdAt: '2025-01-01T00:00:00.000Z',
  summary: '输入 [1,3]', environment: 'Python 3.10.2 · PyTorch 2.5.0+cu121 · CPU', adopted: false,
}
const req = { workspace, scope, runId, id: id('1'), status: 'active', reused: true }

function fixture() {
  const tables = new Map()
  const service = {
    opens: 0, closes: 0, writes: 0, tables,
    async open(spec) {
      this.opens++
      for (const name of [spec.name, ...Object.keys(spec.tables)]) assert.match(name, /^[a-z][a-z0-9_]*$/)
      if (this.openError) throw this.openError
      this.spec = spec
      for (const [name, { valueSchema }] of Object.entries(spec.tables)) {
        if (!tables.has(name)) tables.set(name, new Map())
        for (const value of tables.get(name).values()) valueSchema.parse(value)
      }
      return {
        close: async () => { this.closes++ },
        table: name => ({
          entries: () => tables.get(name).entries(), get: key => tables.get(name).get(key),
          put: async (key, value) => {
            await this.pause
            if (this.writeError) throw this.writeError
            this.writes++
            tables.get(name).set(key, value)
          },
        }),
      }
    },
  }
  const create = () => createProjectIndex({ get: key => key === 'storageDomain' ? service : undefined })
  return { service, create, index: create() }
}

test('optional service, lazy open, queued writes drain before idempotent close', async () => {
  assert.equal(createProjectIndex({}), null)
  assert.equal(createProjectIndex({ get() {} }), null)
  assert.equal(createProjectIndex({ get() { throw new Error('unavailable') } }), null)
  const direct = createProjectIndex({ storageDomain: fixture().service })
  assert.deepEqual(await direct.list(workspace), [])
  await direct.close()
  const { service, create, index } = fixture()
  await create().close()
  assert.equal(service.opens, 0)
  let resume
  service.pause = new Promise(resolve => { resume = resolve })
  const value = structuredClone(row)
  const write = index.put(value)
  value.shapes[0][0] = 8
  const read = index.get(workspace, runId)
  const closed = index.close()
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(service.opens, 1)
  assert.equal(service.closes, 0)
  resume()
  await write
  assert.deepEqual(await read, row)
  await Promise.all([closed, index.close()])
  assert.equal(service.closes, 1)
  await assert.rejects(index.list(workspace), /已关闭/)
})

test('run IDs are immutable per workspace, results are isolated and newest first', async () => {
  const { index, service } = fixture()
  const newer = { ...row, runId: id('3'), createdAt: '2026-02-02T02:02:02.002Z', head: digest('3') }
  const other = { ...row, workspace: digest('4') }
  await Promise.all([index.put(row), index.put(row), index.put(newer), index.put(other)])
  assert.equal(service.writes, 3)
  await assert.rejects(index.put({ ...row, adopted: true }), /已有不同/)
  const result = await index.list(workspace)
  assert.deepEqual(result, [newer, row])
  result[1].shapes.pop()
  assert.deepEqual(await index.get(workspace, runId), row)
  assert.deepEqual(await index.list(other.workspace), [other])
  assert.equal(await index.get(other.workspace, newer.runId), undefined)
})

test('Python timestamps retain microsecond ordering across equivalent timezone offsets', async () => {
  const { index } = fixture()
  const early = { ...row, createdAt: '2025-01-01T08:00:00.123123+08:00' }
  const late = { ...row, runId: id('4'), createdAt: '2025-01-01T00:00:00.123456+00:00' }
  await index.put(early)
  await index.put(late)
  assert.deepEqual(await index.list(workspace), [late, early])
})

test('strict schemas reject extra data, malformed shapes, paths and invalid timestamps', async () => {
  const { index, service } = fixture()
  await index.list(workspace)
  const schema = service.spec.tables.runs.valueSchema
  assert.equal(schema.safeParse(row).success, true)
  for (const patch of [
    { ticket: 'secret' }, { messages: [] }, { tensor: [1] }, { scope: runId }, { model: runId }, { head: id('2') },
    { shapes: [] }, { shapes: Array(129).fill(null) }, { shapes: [[0]] }, { shapes: [[1.5]] }, { shapes: [Array(17).fill(1)] },
    { shapes: [Array(3)] }, { createdAt: '2024-02-30T00:00:00.000Z' }, { summary: 'x'.repeat(513) },
    { summary: 'abc\n123' }, { summary: '/private' }, { environment: 'C:\\secret' }, { environment: 'y'.repeat(129) },
  ]) {
    assert.equal(schema.safeParse({ ...row, ...patch }).success, false)
    await assert.rejects(index.put({ ...row, ...patch }), Notice)
  }
  await assert.rejects(index.bind({ ...req, permission: true }), Notice)
  await assert.rejects(index.bind({ ...req, status: 'revoked' }), Notice)
  assert.equal(service.writes, 0)
})

test('request replacement and cancellation survive reopen, including global ID reservations', async () => {
  const { index, create } = fixture()
  const next = { ...req, id: id('2') }, other = { ...req, scope: digest('3'), id: id('3') }
  await Promise.all([index.bind(req), index.bind(next), index.bind(other)])
  assert.equal(await index.revoke(scope, req.id), false)
  assert.equal(await index.revoke(other.scope, next.id), false)
  assert.deepEqual(await index.active(scope), next)
  assert.equal(await index.revoke(scope, next.id), true)
  assert.equal(await index.revoke(scope, next.id), false)
  await index.close()
  const restored = create()
  assert.equal(await restored.active(scope), undefined)
  assert.deepEqual(await restored.active(other.scope), other)
  assert.deepEqual(await restored.request(req.id), { ...req, status: 'replaced' })
  assert.equal((await restored.request(next.id)).status, 'revoked')
  for (const request of [req, next, other]) await assert.rejects(restored.bind({ ...request, scope: digest('f') }), /已使用/)
  assert.equal(await restored.revoke(other.scope, other.id, 'replaced'), true)
  assert.equal((await restored.request(other.id)).status, 'replaced')
})

test('failed writes leave previous binding intact, retries and reopens remain serialized', async () => {
  const { index, service } = fixture()
  const next = { ...req, id: id('2') }
  service.openError = Object.assign(new Error('/private'), { code: 'version-mismatch' })
  await assert.rejects(index.bind(req), error => error instanceof Notice && /版本/.test(error.message) && !error.message.includes('/private'))
  service.openError = null
  await index.bind(req)
  service.writeError = Object.assign(new Error('/private'), { code: 'ENOSPC' })
  await assert.rejects(index.bind(next), /空间不足/)
  assert.deepEqual(await index.active(scope), req)
  assert.equal(await index.request(next.id), undefined)
  service.writeError.code = 'unknown-state'
  await assert.rejects(index.revoke(scope, req.id), /写入结果未知/)
  assert.equal(service.closes, 1)
  service.writeError = null
  const results = await Promise.allSettled([index.bind(next), index.bind({ ...next, scope: digest('4') })])
  assert.deepEqual(results.map(item => item.status), ['fulfilled', 'rejected'])
  assert.equal(service.opens, 3)
  assert.deepEqual(await index.active(scope), next)
})

test('mismatched persisted keys fail closed and release the handle', async () => {
  const { index, create, service } = fixture()
  await index.put(row)
  await index.close()
  service.tables.get('runs').set('wrong', row)
  await assert.rejects(create().list(workspace), /键与内容不符/)
  assert.equal(service.closes, 2)
})

test('project stamp identifies the current worktree independently of session and commit', async () => {
  const root = await realpath('.')
  const nested = await realpath('plugin')
  const git = await realpath(execFileSync(process.platform === 'win32' ? 'where.exe' : 'which', ['git'], { encoding: 'utf8' }).split(/\r?\n/)[0])
  let tree = root, head = row.head, exitCode = 0
  const ctx = {
    sandbox: { confine: argv => ({ argv: ['wrapper', ...argv], enforcement: 'full' }) },
    subprocess: {
      resolveExecutable: () => git,
      spawn: () => ({
        done: Promise.resolve({ exitCode, signal: null }), terminate() {}, waitForExit: async () => true,
        collected: {
          stdout: { readFrom: () => ({ text: `worktree ${tree}\0HEAD ${head}\0detached\0\0` }) },
          stderr: { readFrom: () => ({ text: 'not a git repository' }) },
        },
      }),
    },
  }
  const stamp = (dir = root, session = 'one') => projectStamp(ctx, { root: dir, session: { id: session }, guard() {} })
  const first = await stamp()
  assert.match(first.workspace, /^[a-f0-9]{64}$/)
  assert.equal(first.head, head)
  head = digest('4')
  assert.deepEqual(await stamp(root, 'two'), { ...first, head })
  const sub = await stamp(nested)
  assert.notEqual(sub.workspace, first.workspace)
  tree = nested
  assert.notEqual((await stamp(nested)).workspace, sub.workspace)
  head = '0'.repeat(40)
  await assert.rejects(stamp(nested), /尚无提交/)
  exitCode = 128
  await assert.rejects(stamp(), /不是 Git 仓库/)
  ctx.subprocess.resolveExecutable = () => null
  await assert.rejects(stamp(), /未找到可信的本机 Git/)
})
