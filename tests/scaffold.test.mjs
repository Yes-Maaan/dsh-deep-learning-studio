import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createStudioProject } from '../plugin/host/scaffold.js'

function setup(t) {
  const tmp = realpathSync(os.tmpdir())
  const root = mkdtempSync(path.join(tmp, 'dlstudio-scaffold-'))
  const identity = lstatSync(root, { bigint: true })
  t.after(() => {
    assert.equal(path.dirname(root), tmp)
    assert.match(path.basename(root), /^dlstudio-scaffold-\w{6}$/)
    assert.equal(realpathSync(root), root)
    assert.equal(lstatSync(root, { bigint: true }).ino, identity.ino)
    rmSync(root, { recursive: true })
  })
  return { root, mode: 'workspace-write', guard() {} }
}

const gitName = process.platform === 'win32' ? 'git.exe' : 'git'
function systemGit() {
  for (const dir of process.env.PATH.split(path.delimiter)) {
    if (!path.isAbsolute(dir)) continue
    const exe = path.join(dir, gitName)
    if (!existsSync(exe)) continue
    const actual = realpathSync(exe)
    const rel = path.relative(process.cwd(), actual)
    if (path.isAbsolute(rel) || rel.startsWith('..' + path.sep)) return actual
  }
  throw new Error('本测试需要系统 Git')
}

test('新建独立 main 仓库，生成非空的源码、诊断配置、冒烟测试及中文说明', async t => {
  const binding = setup(t)
  const name = '示例 项目-1.0'
  const target = path.join(binding.root, name)
  const exe = systemGit()
  const calls = []
  const subprocess = {
    resolveExecutable: async command => command === 'git' ? exe : null,
    spawn({ argv, cwd, env }) {
      calls.push({ argv, cwd, env })
      assert.equal(cwd, target)
      assert.equal(argv[0], exe)
      assert.deepEqual(argv.slice(1), ['--git-dir=.git', '--work-tree=.', '-c', 'core.hooksPath=/dev/null', 'init', '--template=', '--initial-branch=main'])
      const result = spawnSync(exe, argv.slice(1), { cwd, env: { ...process.env, ...env }, stdio: 'ignore' })
      return { done: Promise.resolve({ exitCode: result.status, signal: result.signal }), terminate() {}, waitForExit: async () => true }
    },
  }
  const result = await createStudioProject({ subprocess }, binding, name, new AbortController().signal)
  assert.deepEqual(result.warnings, [])
  assert.equal(result.git, true)
  assert.equal(result.name, name)
  assert.equal(result.path, target)
  assert.equal(calls.length, 1)
  assert.equal(calls[0].env.GIT_CONFIG_NOSYSTEM, '1')
  assert.deepEqual(readdirSync(binding.root), [name])
  const read = file => readFileSync(path.join(target, file), 'utf8')
  assert.equal(read('.git/HEAD').trim(), 'ref: refs/heads/main')
  assert.deepEqual(readdirSync(path.join(target, '.git/refs/heads')), [])
  assert.ok(!existsSync(path.join(target, '.git/index')))
  assert.ok(!existsSync(path.join(target, '.git/hooks')))
  assert.ok(!existsSync(path.join(target,'AGENTS.md')))
  assert.match(read('README.md'),/algorithm-development.*另行获得本人批准/)
  const template='报告/实验/模板/实验总结模板.md'
  assert.equal(read(template),readFileSync('plugin/skills/algorithm-development/templates/实验总结模板.md','utf8'))
  assert.ok(read('README.md').includes(template))
  assert.ok(read('报告/实验/说明.md').includes('模板/实验总结模板.md'))
  assert.ok(!read(template).includes('algorithm-development'))
  assert.match(read('实验资料/说明.md'),/Git 仅在本地.*冻结/s)
  assert.match(read('实验资料/说明.md'),/轻量结构化.*完整日志.*远端.*另行批准/)
  assert.match(read('基线/登记.md'),/通过评价.*明确获批晋升.*最小加载配置.*SHA-256.*严格加载.*不覆盖.*不纳入 Git/)
  assert.match(read('.gitignore'),/^基线\/权重\/$/m)
  for (const file of result.files) {
    assert.ok(!path.isAbsolute(file) && !file.includes('..'))
    assert.ok(read(file).trim())
  }
  for (const file of ['README.md', '.gitignore', '基线/登记.md', '评估/协议.md', '测试/test_model.py', 'src/model.py', 'configs/studio.json']) {
    assert.ok(result.files.includes(file))
  }
  const config = JSON.parse(read('configs/studio.json'))
  for (const item of [config.model, config.input]) {
    assert.equal(item.file, 'src/model.py')
    assert.ok(read(item.file).includes(`def ${item.factory}(config):`))
  }
  assert.match(read('src/model.py'), /class StarterClassifier\(nn.Module\)/)
  const index = JSON.parse(read('实验项目.json'))
  assert.match(index.project_id, /^[0-9a-f-]{36}$/)
  const checker = path.resolve('plugin/skills/algorithm-development/scripts/check_project.py')
  const report = JSON.parse(execFileSync(process.platform === 'win32' ? 'python' : 'python3',
    ['-I','-B','-S',checker,target,'--json'], {encoding:'utf8',timeout:15000}))
  assert.equal(report.project_id,index.project_id)
  assert.deepEqual(report.arms,[])
  assert.deepEqual(report.profiles,index.profiles)
  await assert.rejects(createStudioProject({}, { ...binding, root: path.join(target, 'src') }, 'nested'), /仓库/)
  const customized='自定义 v2，仅做评价，按既有协议用明细表。'
  writeFileSync(path.join(target,template),customized)
  await assert.rejects(createStudioProject({}, binding, name), /同名/)
  assert.equal(read(template),customized)
  assert.match(readFileSync('plugin/skills/algorithm-development/templates/实验总结模板.md','utf8'), /训练损失曲线/)
})

test('拒绝无效名称、只读与未知权限、过期或取消的会话', async t => {
  const binding = setup(t)
  for (const name of ['', null, '..', '.git', 'a/b', 'a\\b', 'X:dir', 'foo.', 'x ', 'a\n', 'a'.repeat(81), 'CON', 'nul.txt', 'COM¹', 'Lpt2 .py']) {
    await assert.rejects(createStudioProject({}, binding, name), /项目名/)
  }
  for (const mode of ['read-only', null, 'other']) {
    await assert.rejects(createStudioProject({}, { ...binding, mode }, 'model'), /权限/)
  }
  await assert.rejects(createStudioProject({}, { ...binding, guard() { throw new Error('expired') } }, 'model'), /expired/)
  await assert.rejects(createStudioProject({}, binding, 'model', AbortSignal.abort()), { name: 'AbortError' })
  assert.deepEqual(readdirSync(binding.root), [])
})

test('拒绝已有文件、链接、工作树和裸仓库，不改动已有内容', async t => {
  const binding = setup(t)
  const { root } = binding
  const existing = path.join(root, 'existing')
  writeFileSync(existing, 'original')
  await assert.rejects(createStudioProject({}, binding, 'existing'), /同名/)
  assert.equal(readFileSync(existing, 'utf8'), 'original')
  const real = path.join(root, 'real')
  const link = path.join(root, 'link')
  mkdirSync(real)
  symlinkSync(real, link, 'junction')
  await assert.rejects(createStudioProject({}, binding, 'link'), /同名/)
  await assert.rejects(createStudioProject({}, { ...binding, root: link }, 'model'), /链接/)
  assert.deepEqual(readdirSync(real), [])
  writeFileSync(path.join(real, '.git'), 'gitdir: elsewhere')
  await assert.rejects(createStudioProject({}, { ...binding, root: real }, 'model'), /仓库/)
  writeFileSync(path.join(root, 'HEAD'), 'ref: refs/heads/main')
  for (const dir of ['refs', 'objects']) mkdirSync(path.join(root, dir))
  await assert.rejects(createStudioProject({}, binding, 'model'), /仓库/)
})

test('局部写入失败时保留已写文件和突然出现的同名文件', async t => {
  const binding = setup(t)
  const target = path.join(binding.root, 'demo')
  const ignore = path.join(target, '.gitignore')
  binding.guard = () => {
    if (existsSync(path.join(target, 'README.md')) && !existsSync(ignore)) writeFileSync(ignore, 'keep', { flag: 'wx' })
  }
  await assert.rejects(createStudioProject({}, binding, 'demo'), /完成 1 个模板文件/)
  assert.equal(readFileSync(ignore, 'utf8'), 'keep')
  assert.ok(!existsSync(path.join(target, '.git')))
})

test('等待解析 Git 期间取消请求或新增 .git 时不启动进程', async t => {
  const binding = setup(t)
  const controller = new AbortController()
  let started = false
  const subprocess = {
    resolveExecutable: async () => { controller.abort(); return systemGit() },
    spawn() { started = true },
  }
  await assert.rejects(createStudioProject({ subprocess }, binding, 'cancel', controller.signal), /已在.*模板文件/)
  const marker = path.join(binding.root, 'changed', '.git')
  subprocess.resolveExecutable = async () => {
    writeFileSync(marker, 'preserved', { flag: 'wx' })
    return systemGit()
  }
  const result = await createStudioProject({ subprocess }, binding, 'changed')
  assert.equal(result.git, false)
  assert.match(result.warnings[0], /新增的 .git/)
  assert.equal(readFileSync(marker, 'utf8'), 'preserved')
  assert.equal(started, false)
})

test('不执行父目录内的 Git，Git 缺失或退出异常时报告并保留模板', async t => {
  const binding = { ...setup(t), mode: 'danger-full-access' }
  const fake = path.join(binding.root, gitName)
  writeFileSync(fake, 'untrusted')
  let count = 0
  const subprocess = {
    resolveExecutable: async () => fake,
    spawn() {
      count++
      return { done: Promise.resolve({ exitCode: 1, signal: null }), terminate() {}, waitForExit: async () => true }
    },
  }
  for (const [name, resolveExecutable] of [['unsafe', async () => fake], ['missing', async () => { throw new Error() }], ['failed', systemGit]]) {
    const result = await createStudioProject({ subprocess: { ...subprocess, resolveExecutable } }, binding, name)
    assert.equal(result.git, false)
    assert.match(result.warnings[0], /保留.*Git/)
    assert.ok(existsSync(path.join(result.path, 'src/model.py')))
    assert.equal(count, name === 'failed' ? 1 : 0)
  }
})
