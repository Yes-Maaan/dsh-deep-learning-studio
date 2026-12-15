import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { lstat, realpath } from 'node:fs/promises'
import { check, digest, Notice } from './storage.js'
import { localProfiles, mappedCatalog } from './experiment-mapping.js'

const scanner = fileURLToPath(new URL('../python/studio_static.py', import.meta.url))
const trainingScanner = fileURLToPath(new URL('../python/studio_training.py', import.meta.url))
const pythonName = /^python(?:3(?:\.\d+)?)?(?:\.exe)?$/i
const noPython = '请选择可信的项目外 Python 解释器绝对路径，避开链接和 WindowsApps。'
const invalidScan = '静态分析失败，请检查解释器、源码及扫描范围。'
const invalidGit = '无法读取 Git 工作树，请检查仓库权限与 Git 版本。'
const modelId = /^[0-9a-f]{16}$/
const modelFields = ['id', 'name', 'file', 'line', 'factory']
const only = (value, fields) => value && typeof value === 'object' && Object.keys(value).every(key => fields.includes(key))
const localPath = file => typeof file === 'string' && path.isAbsolute(file) &&
  !/^[\\/]{2}|[\x00-\x1f]|[\\/]WindowsApps[\\/]/i.test(file)

function contains(parent, child) {
  const rel = path.relative(parent, child)
  return !path.isAbsolute(rel) && rel !== '..' && !rel.startsWith(`..${path.sep}`)
}

async function executable(ctx, root, names, pattern, signal) {
  for (const name of names) {
    signal.throwIfAborted()
    try {
      const exe = await ctx.subprocess.resolveExecutable(name, undefined, signal)
      if (!localPath(exe) || !pattern.test(path.basename(exe)) || contains(root, exe)) continue
      if (path.isAbsolute(name) && path.relative(name, exe)) continue
      if ((await lstat(exe)).isFile() && !path.relative(await realpath(exe), exe)) return exe
    } catch { signal.throwIfAborted() }
  }
}

// Metadata collection never executes project code. Inference has a separate
// policy and a per-invocation approval boundary in process.js.
async function collect(ctx, binding, argv, signal, maxBytes, env) {
  const { root, session, guard } = binding
  guard()
  const policy = { mode: 'read-only', workspaceRoot: root, sessionId: session.id }
  const wrapped = await ctx.sandbox.confine(argv, policy, signal)
  check(['full', 'partial'].includes(wrapped?.enforcement) && Array.isArray(wrapped.argv) &&
    wrapped.argv.length && JSON.stringify(wrapped.argv) !== JSON.stringify(argv), '无法启用只读沙箱。')
  signal.throwIfAborted()
  guard()
  const handle = ctx.subprocess.spawn({
    argv: wrapped.argv, cwd: path.dirname(scanner), graceMs: 1500, signal, env,
    stdio: { stdin: 'ignore', stdout: { maxBytes }, stderr: { maxBytes: 16384 } },
  })
  let outcome
  try { outcome = await handle.done } finally {
    handle.terminate()
    const exited = await handle.waitForExit(AbortSignal.timeout(5000)).catch(() => false)
    check(exited, '未能确认受管进程全部退出。')
  }
  signal.throwIfAborted()
  guard()
  check(outcome.signal === null, '只读检查已中断。')
  const output = handle.collected.stdout.readFrom(0)
  check(!output.lossy && Buffer.byteLength(output.text) <= maxBytes, '只读检查输出超限。')
  return { text: output.text, code: outcome.exitCode,
    nonRepo: outcome.exitCode === 128 && /not a git repository/i.test(handle.collected.stderr?.readFrom(0).text ?? '') }
}

function validateScan(value, model) {
  const entry = item => typeof item?.id === 'string' && modelId.test(item.id) && typeof item.name === 'string' &&
    typeof item.file === 'string' && Number.isSafeInteger(item.line) && item.line > 0 &&
    (item.factory === undefined || (only(item.factory, ['name', 'file']) && typeof item.factory.name === 'string' &&
      typeof item.factory.file === 'string'))
  check(Array.isArray(value?.warnings) && value.warnings.every(item => typeof item === 'string'), invalidScan)
  if (!model) {
    check(only(value, ['models', 'warnings', 'scanned']) && Number.isSafeInteger(value.scanned) && value.scanned >= 0 &&
      Array.isArray(value.models) && value.models.length <= 512 &&
      value.models.every(item => entry(item) && only(item, modelFields)), invalidScan)
  } else {
    check(entry(value) && value.id === model && only(value, [...modelFields, 'files', 'nodes', 'edges', 'warnings']) &&
      digest(value.files?.[value.file]) && Object.values(value.files).every(digest) &&
      Array.isArray(value.nodes) && value.nodes.length > 0 && value.nodes.length <= 2048 &&
      Array.isArray(value.edges) && value.edges.length <= 4096, invalidScan)
  }
  return value
}

export async function scanStudioProject(ctx, binding, { python = '', model = '' }, signal) {
  const limited = AbortSignal.any([signal, AbortSignal.timeout(30000)])
  try {
    limited.throwIfAborted()
    binding.guard()
    check(python === '' || (localPath(python) && pythonName.test(path.basename(python)) &&
      !contains(binding.root, python)), noPython)
    check(typeof model === 'string' && (!model || modelId.test(model)), '模型编号无效，请重新扫描。')
    const exe = await executable(ctx, binding.root, python ? [python] : ['python', 'python3'], pythonName, limited)
    check(exe, noPython)
    check(!/\.asar[\\/]/i.test(scanner) && !path.relative(await realpath(scanner), scanner), '请检查随包分析程序。')
    const argv = [exe, '-I', '-B', '-S', scanner, '--project', binding.root]
    let profiles=[],mappingNotice=''
    try{profiles=await localProfiles(binding)}catch(error){
      limited.throwIfAborted();binding.guard()
      mappingNotice=error instanceof Notice?error.message:'无法读取本机前向映射。'
    }
    const mapped=model&&profiles.find(p=>p.id===model)
    if (model) argv.push('--model', model)
    if(mapped)argv.push('--variant',Buffer.from(JSON.stringify(mapped.variant)).toString('base64url'))
    const { code, text } = await collect(ctx, binding, argv, limited, 2 * 1024 * 1024, {})
    const match = /^DLSTUDIO_STATIC_V1 ([^\r\n]+)\r?\n?$/.exec(text)
    check(code === 0 && match, mapped?'无法核实实验入口的预设字段或构造参数。请检查本机映射。':model ? '无法分析所选模型，请重新扫描。' : invalidScan)
    const result=validateScan(JSON.parse(match[1]), model)
    if(mappingNotice)result.warnings.push(mappingNotice)
    if(!model)return profiles.length?mappedCatalog(result,profiles):result
    if(mapped){
      check(result.file===mapped.variant.file&&result.name===mapped.baseName,'实验入口与映射不匹配，请重新扫描。')
      return {...result,mapped:true,name:`${result.name} · 实验 ${model.slice(0,5)}`}
    }
    return result
  } catch (error) {
    signal.throwIfAborted()
    check(!limited.aborted, '静态分析超时，请缩小项目范围。')
    throw error instanceof Notice ? error : new Notice(invalidScan)
  }
}

// Uses the interpreter selected for static analysis. The script receives
// identifiers only, without configuration values or executable expressions.
export async function scanTrainingSources(ctx, binding, targets, signal) {
  const python = binding.state.structurePython
  const exe = await executable(ctx, binding.root, python ? [python] : ['python', 'python3'], pythonName, signal)
  check(exe && !/\.asar[\\/]/i.test(trainingScanner) && !path.relative(await realpath(trainingScanner), trainingScanner), invalidScan)
  const token = Buffer.from(JSON.stringify(targets)).toString('base64url')
  const argv = [exe, '-I', '-B', '-S', trainingScanner, '--project', binding.root, '--targets', token]
  const { code, text } = await collect(ctx, binding, argv, signal, 256 * 1024 + 64, {})
  const match = /^DLSTUDIO_TRAINING_V1 ([^\r\n]+)\r?\n?$/.exec(text)
  check(code === 0 && match, invalidScan)
  const result = JSON.parse(match[1])
  check(Array.isArray(result?.sites) && result.sites.length <= 96 && typeof result.partial === 'boolean', invalidScan)
  return result
}

function worktrees(text, root) {
  check(text.endsWith('\0\0'), invalidGit)
  const rows = []
  let current
  for (const block of text.slice(0, -2).split('\0\0')) {
    const [location, ...fields] = block.split('\0')
    if (fields.includes('bare')) continue
    const file = location.slice('worktree '.length)
    const head = fields.find(field => field.startsWith('HEAD '))?.slice(5)
    check(location.startsWith('worktree ') && localPath(file) && /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(head), invalidGit)
    const row = { path: path.normalize(file), branch: fields.find(field => field.startsWith('branch refs/heads/'))?.slice(18) ?? '',
      head: /^0+$/.test(head) ? '' : head, current: false }
    if (contains(row.path, root) && (!current || row.path.length > current.path.length)) current = row
    rows.push(row)
  }
  check(current, invalidGit)
  current.current = true
  return { git: true, branch: current.branch, hasCommit: !!current.head, worktrees: rows }
}

async function gitRead(ctx, binding, signal, args, maxBytes) {
  const git = await executable(ctx, binding.root, ['git'], /^git(?:\.exe)?$/i, signal)
  signal.throwIfAborted()
  binding.guard()
  check(git, '未找到可信的本机 Git。')
  const argv = [git, '--no-pager', '--no-optional-locks', '--no-replace-objects', '--literal-pathspecs', '-C', binding.root,
    '-c', 'core.fsmonitor=false', '-c', 'core.hooksPath=/dev/null', ...args]
  return collect(ctx, binding, argv, signal, maxBytes, {
    LC_ALL: 'C', GIT_TERMINAL_PROMPT: '0', GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null',
    GIT_CONFIG_COUNT: '0', GIT_ALLOW_PROTOCOL: '', GIT_NO_LAZY_FETCH: '1',
  })
}

// Never pass through caller-supplied Git switches or request conversions via attributes.
export async function gitConfiguration(ctx, binding, signal, { head, file, blob, index }) {
  const oid = /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/
  check(oid.test(head) && (!blob || oid.test(blob)), invalidGit)
  const args = blob ? ['cat-file', 'blob', blob] : index ? ['ls-files', '--stage', '-z', '--', file] :
    ['ls-tree', '-r', '-z', '-l', head, '--', file ?? '.']
  const result = await gitRead(ctx, binding, signal, args, blob ? 256 * 1024 : file ? 8192 : 8 * 1024 * 1024)
  check(result.code === 0, '无法核对当前提交的本地配置，请检查 Git 对象和读取权限。')
  return result.text
}

export async function studioRepository(ctx, binding, signal) {
  const unavailable = reason => ({ git: false, branch: '', hasCommit: false, worktrees: [], reason })
  const limited = AbortSignal.any([signal, AbortSignal.timeout(10000)])
  try {
    limited.throwIfAborted()
    binding.guard()
    const result = await gitRead(ctx, binding, limited, ['worktree', 'list', '--porcelain', '-z'], 512 * 1024)
    if (result.nonRepo) return unavailable('当前目录不是 Git 仓库。')
    check(result.code === 0, invalidGit)
    return worktrees(result.text, binding.root)
  } catch (error) {
    signal.throwIfAborted()
    binding.guard()
    return unavailable(limited.aborted ? '读取 Git 工作树超时。' : error instanceof Notice ? error.message : invalidGit)
  }
}
