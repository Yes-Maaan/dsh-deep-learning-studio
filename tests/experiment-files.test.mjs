import test from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync, execFileSync } from 'node:child_process'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { link, mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { experimentFiles, experimentMeta, readExperimentFile } from '../plugin/host/experiment-files.js'
import { hash, Notice } from '../plugin/host/storage.js'

const env = Object.fromEntries(Object.entries(process.env).filter(([key]) => !/^GIT_/i.test(key)))
Object.assign(env, { GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null' })
const exe = await realpath(execFileSync(process.platform === 'win32' ? 'where.exe' : 'which', ['git'], { encoding: 'utf8' }).split(/\r?\n/)[0])

async function fixture(t) {
  const base = await realpath(tmpdir())
  const repo = await mkdtemp(path.join(base, 'dlstudio-files-'))
  t.after(async () => {
    assert.equal(await realpath(repo), repo)
    assert.equal(path.dirname(repo), base)
    assert.match(path.basename(repo), /^dlstudio-files-\w{6}$/)
    await rm(repo, { recursive: true })
  })
  const root = path.join(repo, '模型 子目录')
  await mkdir(root)
  const git = (...args) => execFileSync(exe, ['-C', root, ...args], { env, encoding: 'utf8' }).trim()
  const put = async (file, text = '{}') => {
    const target = path.join(root, file)
    await mkdir(path.dirname(target), { recursive: true })
    await writeFile(target, text)
  }
  const commit = () => {
    git('add', '-A')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-q', '-m', 'fixture')
    return git('rev-parse', 'HEAD')
  }
  const init = (...args) => {
    execFileSync(exe, ['init', '-q', ...args, repo], { env })
    git('config', 'core.autocrlf', 'false')
  }
  const signal = new AbortController().signal
  const binding = { root, session: { id: 'fixture' }, guard() {} }
  const calls = []
  const ctx = {
    sandbox: { async confine(argv, policy) {
      assert.deepEqual(policy, { mode: 'read-only', workspaceRoot: root, sessionId: 'fixture' })
      return { argv: ['wrapped', ...argv], enforcement: 'full' }
    } },
    subprocess: {
      async resolveExecutable(name) { assert.equal(name, 'git'); return exe },
      spawn(spec) {
        const [wrapper, program, ...args] = spec.argv
        assert.equal(wrapper, 'wrapped')
        assert.equal(program, exe)
        assert.ok(args.includes('core.fsmonitor=false') && args.includes('core.hooksPath=/dev/null'))
        assert.equal(spec.env.GIT_ALLOW_PROTOCOL, '')
        assert.equal(spec.env.GIT_NO_LAZY_FETCH, '1')
        calls.push(args)
        const result = spawnSync(program, args, { cwd: spec.cwd, env: { ...env, ...spec.env }, encoding: 'utf8', maxBuffer: spec.stdio.stdout.maxBytes })
        const stream = text => ({ readFrom: () => ({ text, lossy: !!result.error }) })
        return { collected: { stdout: stream(result.stdout), stderr: stream(result.stderr) },
          done: Promise.resolve({ exitCode: result.status, signal: result.signal }), terminate() {}, waitForExit: async () => true }
      },
    },
  }
  return { root, put, git, init, commit, ctx, calls, list: () => experimentFiles(ctx, binding, signal),
    read: file => readExperimentFile(ctx, binding, file, signal) }
}

test('subdirectory discovery only exposes committed configuration paths and verifies normalized content', async t => {
  const { init, put, git, commit, list, read, calls } = await fixture(t)
  await assert.rejects(list(), /不是 Git 仓库/)
  init()
  await assert.rejects(list(), /尚无提交/)
  const file = '实验资料/第一 组/模型.yml'
  const text = 'name: 中文\nbatch: 2\n'
  await put(file, text)
  const others = ['examples/a/studio.json', 'config/train.yaml', 'configs/a.toml', 'experiments/b.JSON', 'model.json']
  const excluded = ['../configs/outside.json', 'package.json', 'config/.private/a.json', 'configs/../other.yaml',
    'configs/raw/a.json', 'configs/secret-key.toml', 'experiments/outputs/a.yml', 'configs/script.py', '.gitlab/studio.json']
  for (const name of [...others, ...excluded]) await put(name)
  await put('.gitattributes', '*.yml filter=external\n')
  const head = commit()
  git('config', 'filter.external.clean', 'exit 1')
  git('config', 'filter.external.required', 'true')
  await put('configs/untracked.json')
  await put(file, text.replaceAll('\n', '\r\n'))
  const result = await list()
  assert.equal(result.head, head)
  assert.equal(result.partial, false)
  assert.deepEqual(result.files.map(item => item.file).sort(), [...others, file].sort())
  assert.deepEqual(await read(file), { file, head, text, digest: hash(text) })
  assert.ok(!calls.some(args => args.includes('cat-file')))
  for (const name of [...excluded, 'configs/untracked.json', 'C:/configs/a.json', 'configs\\a.toml', 'configs/./a.toml']) {
    await assert.rejects(read(name), Notice)
  }
})

test('rejects unstaged, staged-only and hardlinked files, including when the worktree matches HEAD', async t => {
  const { root, init, put, git, commit, read, calls } = await fixture(t)
  init()
  const file = 'configs/[a].toml'
  await put(file, 'x=1\r\ny=2\n')
  const head = commit()
  await put(file, 'x=1\ny=2\n')
  assert.equal((await read(file)).head, head)
  assert.ok(calls.some(args => args.includes('cat-file')))
  await put(file, 'x=2\n')
  await assert.rejects(read(file), /未提交/)
  git('add', '-A')
  await put(file, 'x=1\r\ny=2\n')
  await assert.rejects(read(file), /未提交/)
  git('reset', '-q', 'HEAD', '--', '.')
  await link(path.join(root, file), path.join(root, 'copy'))
  await assert.rejects(read(file), /链接/)
})

test('refuses binary, invalid UTF-8, tracked symlinks and oversized blobs, bounds candidate count', async t => {
  const { init, put, git, commit, list, read } = await fixture(t)
  init()
  await put('config.json', Buffer.from([0xc0, 0x80]))
  await put('configs/binary.json', 'a\0b')
  await put('configs/large.json', 'a'.repeat(256 * 1024 + 1))
  await put('configs/link.json', 'target')
  commit()
  const oid = git('rev-parse', 'HEAD:./configs/link.json')
  git('update-index', '--cacheinfo', `120000,${oid},模型 子目录/configs/link.json`)
  git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-q', '-m', 'symlink')
  const { files } = await list()
  assert.match(files.find(item => item.file === 'configs/link.json').reason, /链接/)
  assert.match(files.find(item => item.file === 'configs/large.json').reason, /256/)
  await assert.rejects(read('configs/link.json'), /链接/)
  await assert.rejects(read('configs/large.json'), /256/)
  await assert.rejects(read('config.json'), /UTF-8/)
  await assert.rejects(read('configs/binary.json'), /UTF-8/)
  for (let n = 0; n < 130; n++) await put(`configs/${n}.json`)
  commit()
  const result = await list()
  assert.equal(result.files.length, 128)
  assert.equal(result.partial, true)
})

test('正式配置优先，历史证据不占候选名额且不能直接读取', async t => {
  const { init, put, commit, list, read, calls } = await fixture(t)
  init()
  const formal = ['configs/a.json', 'configs/local.json', 'configs/sub/b.yaml', 'configs/服务器资源测速.json', 'configs/本地快速验证.json', 'configs/首版实盘基线.json']
  const compatible = ['examples/a/studio.json', 'configs/examples/studio.json', 'repo/configs/foo.toml', 'studio.json', '实验资料/主题/计划.json', '实验资料/主题/configs/x.yml']
  const excluded = ['实验资料/主题/说明.json', '实验资料/主题/运行记录/1/checks.json', '实验资料/主题/运行记录/1/run.json',
    '实验资料/主题/验证/configs/x.yml', 'configs/验证记录/配置.json', 'configs/验证.json', 'configs/本地验证记录.json',
    '实验资料/主题/硬件回执/studio.json', '历史/项目/configs/a.json', '归档/configs/x.yaml',
    '运行与评价/主题/studio.json', 'deployments/configs/one.json', 'configs/checks.json', 'configs/run.json', 'configs/.local.json',
    'configs/private/local.json', 'configs/local.secret.json', 'configs/.local/x.json', 'configs/credentials.yaml',
    ...Array.from({length: 140}, (_, i) => `实验资料/主题/冻结清单/${String(i).padStart(40, '0')}.json`)]
  for (const file of [...formal, ...compatible, ...excluded]) await put(file)
  const meta = { experimentId: 'demo', armId: 'fast', profile: 'small' }
  await put(formal[1], JSON.stringify({ experiment_id: 'demo', arm_id: 'fast', profile: 'small', secret: 'SENSITIVE' }))
  await put(formal[2], 'experiment_id: demo\narm_id: fast\nprofile: small\n')
  commit()
  const { files, partial } = await list()
  assert.equal(partial, false)
  assert.deepEqual(files.slice(0, 3), [{ file: formal[0] }, { file: formal[1], ...meta }, { file: formal[2], ...meta }])
  assert.deepEqual(files.slice(3, formal.length), formal.slice(3).map(file => ({ file })))
  assert.deepEqual(files.slice(formal.length).map(row => row.file).sort(), compatible.sort())
  const before = calls.length
  for (const file of excluded) await assert.rejects(read(file), Notice)
  assert.equal(calls.length, before)
  assert.equal((await read(formal[1])).file, formal[1])
  for (const file of formal.slice(3)) assert.equal((await read(file)).file, file)
})

test('仅在预算内预览已核验的标识，拒绝泄露改动、无效字段或解析错误的原文', async t => {
  const { init, put, commit, list, calls } = await fixture(t)
  init()
  const text = '{"arm_id":"fast"}\n'
  for (let i = 0; i < 26; i++) await put(`configs/a${i}.json`, text)
  commit()
  await put('configs/a0.json', '{"arm_id":"SENSITIVE"}')
  await put('configs/a1.json', text.replace('\n', '\r\n'))
  const { files } = await list()
  assert.equal(files.filter(row => row.armId === 'fast').length, 23)
  assert.match(files[0].reason, /未提交/)
  assert.deepEqual(files.at(-1), { file: files.at(-1).file })
  assert.equal(calls.filter(args => args.includes('ls-tree')).length, 1)
  assert.ok(!calls.some(args => args.includes('cat-file') || args.includes('ls-files')))
  await put('configs/a0.json', '{"profile":"../SENSITIVE"}')
  await put('configs/a1.json', '{"SENSITIVE":')
  for (let i = 2; i < 8; i++) await put(`configs/a1${i}.json`, text.padEnd(256 * 1024))
  commit()
  const rows = (await list()).files
  assert.ok(rows[0].reason && rows[1].reason)
  assert.doesNotMatch(JSON.stringify([files, rows]), /SENSITIVE/)
  assert.equal(rows.at(-1).armId, undefined)
  assert.ok(rows.filter(row => row.armId).length <= 6)
  assert.deepEqual(experimentMeta({ experiment_id: '实验-03', arm_id: 'v1.2', profile: 'REGIONAL', device: 'cpu' }),
    { experimentId: '实验-03', armId: 'v1.2', profile: 'REGIONAL' })
  for (const arm_id of ['a/b', 'x\ny', 'x'.repeat(97), {}, true]) assert.throws(() => experimentMeta({ arm_id }), Notice)
})

test('SHA-256 repository rejects a HEAD change during verification', async t => {
  const { ctx, init, put, commit, read } = await fixture(t)
  init('--object-format=sha256')
  await put('train.json', '\uFEFF{}\r\n')
  const head = commit()
  assert.equal(head.length, 64)
  assert.deepEqual(await read('train.json'), { file: 'train.json', text: '{}\n', digest: hash('{}\n'), head })
  await put('other.txt')
  const spawn = ctx.subprocess.spawn
  ctx.subprocess.spawn = spec => {
    const handle = spawn(spec)
    if (spec.argv.includes('ls-files')) commit()
    return handle
  }
  await assert.rejects(read('train.json'), /提交已变化/)
})
