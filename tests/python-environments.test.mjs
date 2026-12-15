import test from 'node:test'
import assert from 'node:assert/strict'
import * as fs from 'node:fs/promises'
import path from 'node:path'
import { tmpdir } from 'node:os'
import { discoverPython } from '../plugin/host/python-environments.js'
import { studioBridge } from '../client/bridge.mjs'

const windows = process.platform === 'win32'
const signal = new AbortController().signal

async function fixture(t) {
  const temp = await fs.realpath(tmpdir())
  const home = await fs.mkdtemp(path.join(temp, 'dlstudio-env-'))
  t.after(async () => {
    assert.equal(await fs.realpath(home), home)
    assert.equal(path.dirname(home), temp)
    assert.match(path.basename(home), /^dlstudio-env-\w{6}$/)
    await fs.rm(home, { recursive: true })
  })
  const root = path.join(home, '本地项目')
  const index = path.join(home, '.conda', 'environments.txt')
  await fs.mkdir(root)
  await fs.mkdir(path.dirname(index))
  async function stub(prefix, { venv = false, torch = false } = {}) {
    const dir = windows ? (venv ? path.join(prefix, 'Scripts') : prefix) : path.join(prefix, 'bin')
    await fs.mkdir(dir, { recursive: true })
    const file = path.join(dir, windows ? 'python.exe' : 'python3')
    await fs.writeFile(file, 'not a runnable interpreter', { mode: 0o755 })
    if (torch) {
      const pkg = path.join(prefix, windows ? 'Lib' : 'lib/python3.11', 'site-packages', 'torch')
      await fs.mkdir(pkg, { recursive: true })
      await fs.writeFile(path.join(pkg, '__init__.py'), 'raise AssertionError()')
    }
    return file
  }
  return { home, root, index, stub }
}

test('优先列出有 PyTorch 文件的环境，合并登记表、常见目录、已激活环境和 PATH 重复项', async t => {
  const { home, root, index, stub } = await fixture(t)
  const prefix = path.join(home, '自定义 目录', '研究 环境')
  const file = await stub(prefix, { torch: true })
  const common = await stub(path.join(home, 'miniconda3', 'envs', 'cpu'))
  const active = path.join(home, 'active')
  const venv = await stub(active, { venv: true })
  const other = await stub(path.join(home, 'system'))
  await fs.writeFile(index, `\ufeff${prefix}\r\n${prefix}\r\n${path.join(home,'removed')}\n`)
  const env = { VIRTUAL_ENV: active, PATH: [file, common, other, other].map(file => path.dirname(file)).join(path.delimiter) }
  const result = await discoverPython(root, signal, { env, home })
  assert.equal(result.partial, false)
  assert.deepEqual(result.items.map(row => row.path), [file, venv, common, other])
  assert.deepEqual(result.items.map(row => row.source), ['Conda', 'venv', 'Conda', 'PATH'])
  assert.deepEqual(result.items[0], { name: '研究 环境', source: 'Conda', path: file, torch: true })
  assert.ok(result.items.slice(1).every(row => !row.torch))
})

test('跳过项目内、链接、网络、WindowsApps、空文件和未登记的深层环境', async t => {
  const { home, root, index, stub } = await fixture(t)
  const nested = path.join(root, '.venv'), redirect = path.join(home, 'redirect')
  const store = path.join(home, 'WindowsApps'), empty = path.join(home, 'empty')
  await stub(nested)
  await stub(store)
  await fs.truncate(await stub(empty))
  await stub(path.join(home, 'miniconda3', 'envs', 'group', 'deep'))
  await fs.symlink(nested, redirect, 'junction')
  await fs.writeFile(index, [nested, redirect, store, empty, '//server/share', '\\\\server\\share', 'relative'].join('\n'))
  const touched = []
  const watch = { ...fs, lstat: file => { touched.push(file); return fs.lstat(file) } }
  const result = await discoverPython(root, signal, { home, env: { CONDA_PREFIX: nested }, fs: watch })
  assert.deepEqual(result, { partial: false, items: [] })
  assert.ok(!touched.some(file => file.startsWith(root) || file.startsWith(redirect + path.sep) ||
    file.includes('WindowsApps') || file.includes('server') || file.includes('deep' + path.sep)))
})

test('阻塞的目录不阻止返回已命中的环境，迟到结果不能修改快照', { timeout: 2000 }, async t => {
  const { home, root, stub } = await fixture(t)
  const prefix = path.join(home, 'fast'), file = await stub(prefix, { torch: true })
  const slow = path.join(home, 'slow'), delayed = Promise.withResolvers()
  await stub(slow)
  const env = { CONDA_PREFIX: prefix, PATH: path.dirname(path.join(slow, windows ? 'python.exe' : 'bin/python3')) }
  const io = { ...fs, lstat: name => name === slow ? delayed.promise : fs.lstat(name) }
  const result = await discoverPython(root, signal, { home, env, fs: io, budgetMs: 150 })
  assert.equal(result.partial, true)
  assert.deepEqual(result.items.map(row => row.path), [file])
  delayed.resolve(await fs.lstat(slow))
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(result.items.length, 1)
})

test('取消时立即结束，不将残缺清单冒充完整检测结果', async t => {
  const { home, root } = await fixture(t)
  const controller = new AbortController()
  const task = discoverPython(root, controller.signal, { home, env: {} })
  controller.abort()
  await assert.rejects(task, { name: 'AbortError' })
  await assert.rejects(discoverPython(root, controller.signal), { name: 'AbortError' })
})

test('同一工作区合并并发查找，刷新跳过缓存，部分结果、失败和其他会话不沿用', async t => {
  let calls = 0, partial = false, malformed = false
  const remote = { workspaceFiles: { readBytes() {} }, commands: { async execute(session, line) {
    const body = JSON.parse(line.slice('/dlstudio '.length))
    assert.deepEqual(body, { action: 'pythonEnvironments', root: '/project' })
    const items = [{ name: `${session}-${++calls}`, source: 'PATH', torch: false, path: '/bin/python3' }]
    return { ok: true, value: { result: { kind: 'success', text: JSON.stringify({ items: malformed ? [{}] : items, partial }) } } }
  } } }
  let now = 100000
  t.mock.method(Date, 'now', () => now)
  const create = sessionId => studioBridge({ get: () => remote }, { workspace: '/project', sessionId }, signal, String)
  const api = create('A')
  const read = async refresh => (await api.pythonEnvironments(refresh)).items[0].name
  assert.deepEqual(await Promise.all([read(), read()]), ['A-1', 'A-1'])
  now += 29000
  assert.equal(await read(), 'A-1')
  now += 1001
  assert.equal(await read(), 'A-2')
  assert.equal((await create('B').pythonEnvironments()).items[0].name, 'B-3')
  partial = true
  assert.equal(await read(true), 'A-4')
  assert.equal(await read(), 'A-5')
  partial = false
  malformed = true
  await assert.rejects(read(), /列表/)
  malformed = false
  assert.equal(await read(), 'A-7')
})
