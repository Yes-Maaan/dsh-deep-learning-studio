import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { realpath, stat } from 'node:fs/promises'
import { createReadStream } from 'node:fs'
import { createHash } from 'node:crypto'
import { check, digest, hash, LIMIT, Notice, readLocal, relative } from './storage.js'
import { studioInputBytes, studioInputSize } from '../core/input-spec.js'
import { collectDebug } from './debug-process.js'

const runner = fileURLToPath(new URL('../python/studio_runner.py', import.meta.url))
const probe = fileURLToPath(new URL('../python/studio_probe.py', import.meta.url))
const synthetic = fileURLToPath(new URL('../python/studio_quick.py', import.meta.url))
const debuggerFile = fileURLToPath(new URL('../python/studio_debug.py', import.meta.url))
const pythonName = /^python(?:3(?:\.\d+)?)?(?:\.exe)?$/i
const unavailable = '需要可信的项目外 Python 解释器绝对路径。'
const limited = '无法提供完整的只读保护。请仅对可信项目离线运行并导入记录。'
const noSandbox = '无法确认只读沙箱有效，未启动本次操作。请检查宿主沙箱或仅按源码分析。'

// Session writability permits publishing a record. Python still runs under a
// separate read-only policy, including for explicitly trusted partial protection.
export function canRunSynthetic(mode) {
  return mode === 'workspace-write' || mode === 'danger-full-access'
}

async function fingerprint(file, signal) {
  const info = await stat(file)
  check(info.isFile() && info.size <= 128 * 1024 * 1024, '程序资源不符合要求。')
  const h = createHash('sha256')
  for await (const bytes of createReadStream(file, { signal })) h.update(bytes)
  return h.digest('hex')
}

async function programs(ctx, root, python, signal) {
  check(typeof python === 'string' && path.isAbsolute(python) && !/^[\\/]{2}|[\x00-\x1f]/.test(python) && pythonName.test(path.basename(python)), unavailable)
  check(!/\.asar[\\/]/i.test(runner), '采集程序位于归档中，请使用可直接读取的本地组合包。')
  let exe
  try { exe = await ctx.subprocess.resolveExecutable(python, undefined, signal) } catch { throw new Notice(unavailable) }
  const rel = path.relative(root, exe)
  check(path.isAbsolute(exe) && pythonName.test(path.basename(exe)) && !/^[\\/]{2}/.test(exe) &&
    (path.isAbsolute(rel) || rel.startsWith(`..${path.sep}`)) && await realpath(python) === exe, unavailable)
  const [interpreter, entry, observer] = await Promise.all([exe, runner, probe].map(file => fingerprint(file, signal)))
  return { exe, interpreter, bundle: hash(entry + observer) }
}

async function collect(ctx, binding, args, signal, running, trustedSynthetic=false, debug) {
  const { root, session, guard } = binding
  let wrapped
  try {
    wrapped = await ctx.sandbox.confine(args, { mode: 'read-only', workspaceRoot: root, sessionId: session.id }, signal)
  } catch { throw new Notice(noSandbox) }
  check(wrapped?.enforcement === 'full' || wrapped?.enforcement === 'partial', noSandbox)
  check(Array.isArray(wrapped.argv) && wrapped.argv.length && JSON.stringify(wrapped.argv) !== JSON.stringify(args), noSandbox)
  if (running && wrapped.enforcement === 'partial') {
    check(trustedSynthetic === true && canRunSynthetic(binding.mode),
      args.includes('--quick') ? '沙箱已无法提供完整的只读保护。请重新预检并核对本次风险。' : limited)
  }
  if(running&&binding.beforeLaunch)await binding.beforeLaunch()
  guard()
  const options = {
    argv: wrapped.argv, cwd: path.dirname(runner), graceMs: 1500, signal,
    stdio: { stdin: debug ? 'pipe' : 'ignore', stdout: debug ? 'pipe' : { maxBytes: running ? LIMIT + 65536 : 2 * 1024 * 1024 }, stderr: { maxBytes: 16384 } },
    env: { CUDA_VISIBLE_DEVICES: '', OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', OPENBLAS_NUM_THREADS: '1' },
  }
  let handle, outcome, value
  try { handle = ctx.subprocess.spawn(options) } catch (error) {
    if (!args.includes('--quick') || signal?.aborted || error instanceof Notice) throw error
    throw new Notice(running ? '前向进程启动失败，请检查解释器和运行环境。' : '前向预检进程启动失败，请检查解释器和运行环境。')
  }
  try {
    if (debug) ({ outcome, value } = await collectDebug(handle, debug, signal))
    else outcome = await handle.done
  } finally {
    try { handle.terminate() } catch { /* waitForExit is authoritative */ }
    let exited = false
    try { exited = await handle.waitForExit(AbortSignal.timeout(5000)) } catch { /* unconfirmed */ }
    if (!exited) throw Object.assign(new Notice('未能确认受管进程全部退出，未发布记录。'), { exitUnconfirmed: true })
  }
  guard()
  const interrupted = '采集程序输出异常或已中断，请检查解释器和依赖。'
  check(outcome.signal === null, interrupted)
  if (!debug) {
    const output = handle.collected.stdout.readFrom(0)
    check(!output.lossy, '采集输出超限，未发布记录。')
    const match = /^DLSTUDIO_V1 ([^\r\n]+)\r?\n?$/.exec(output.text)
    check(match, interrupted)
    try { value = JSON.parse(match[1]) } catch { throw new Notice(interrupted) }
  }
  if(args.includes('--quick') && !running && outcome.exitCode!==0 && value?.status==='failed'){
    const reason=['缺少必需构造参数','入口或预设与源文件不匹配','预设参数与构造函数不匹配','无法解析入口源文件','配置工厂须接受 config','不支持的入口类型','只允许填写必需构造参数','无法精确计算合成输入字节数',
      '只允许传入已声明且有默认值的非预设参数','无法核验可选构造参数','实验配置字段非法或涉及受限操作','实验配置过深或过大','实验配置字符串须为简短标识符'].find(s=>typeof value.error==='string' && value.error.startsWith(s))
    throw new Notice(reason?`前向预检未通过，${reason}。`:'前向预检失败，请核实项目入口、包依赖、解释器和输入。')
  }
  check(value?.schemaVersion === 1 && (outcome.exitCode === 0 ||
    (running && outcome.exitCode > 0 && value.status === 'failed' && Array.isArray(value.events))),
  running ? '诊断失败，请核对项目版本、输入、权重及依赖后重新预检。' : '预检失败，请核对配置版本、入口、权重和采集预算。')
  return { value, enforcement: wrapped.enforcement }
}

export async function launch(ctx, binding, request, signal, prior) {
  const { root, guard, mode } = binding
  const config = relative(request.config, '.json')
  const program = await programs(ctx, root, request.python, signal)
  let configHash
  try { configHash = hash(await readLocal(root, config, 1024 * 1024)) } catch { throw new Notice('请检查配置文件是否存在、是否含链接或超过 1 MiB。') }
  const version = hash(JSON.stringify({ program, configHash }))
  check(!prior || (version === prior.version && Date.now() <= prior.expires), '程序或配置已变化，或确认票过期，请重新预检。')
  guard()
  const args = [program.exe, '-I', '-B', ...prior ? [] : ['-S'], runner, '--project', root, '--config', config,
    ...prior ? ['--run', '--expect-digest', prior.launchDigest] : ['--preflight']]
  const { value, enforcement } = await collect(ctx, binding, args, signal, !!prior)
  check(digest(value.launchDigest) && value.projectId === binding.projectId, '项目或启动校验值不匹配。')
  if (prior) {
    check(value.launchDigest === prior.launchDigest && value.projectId === prior.projectId, '预检与执行内容不同，未发布记录。')
    return value
  }
  check(value.status === 'ready', '项目未通过预检。')
  const capture = value.capture ?? {}
  const budget = (n, fallback) => Number.isSafeInteger(n) && n >= 0 ? n : fallback
  const reason = enforcement !== 'full' ? limited : mode === 'read-only' ? '当前会话只读，无法发布记录。' : ''
  const summary = [
    `本地 ${path.basename(program.exe)} ${program.interpreter.slice(0, 12)}，随包 studio_runner.py 与采集模块 ${program.bundle.slice(0, 12)}。`,
    `启动摘要 ${value.launchDigest}。模型入口 ${hash(JSON.stringify(value.model)).slice(0, 12)}，${value.input?.file ? '项目输入工厂' : '构造输入'}，${value.weights ? '读取权重' : '无外部权重'}，${capture.trace === false ? '不追踪' : '含 FX 追踪'}。`,
    `CPU 单线程，120 秒，至多 ${budget(capture.maxCalls, 10000)} 次调用，${budget(capture.maxBytes, LIMIT)} 字节，切片 ${budget(capture.sliceBytes, 0)} 字节。`,
    '执行工厂可读取解释器可访问的文件，动态依赖无法穷举，未保证网络隔离。仅确认可信代码。脱敏记录写入项目下 .dlstudio。', reason,
  ].join('')
  return { summary, allowed: !reason, version, launchDigest: value.launchDigest, projectId: value.projectId }
}

// A synthetic request is assembled from the verified, selected entry. It has
// no project config file, custom sample loader, weight path or FX second pass.
export async function launchSynthetic(ctx,binding,python,spec,signal,prior,trustPartial=false,debug){
  const {root,mode,guard,projectId}=binding
  guard()
  const program=await programs(ctx,root,python,signal)
  const payload=Buffer.from(JSON.stringify(spec),'utf8').toString('base64url')
  check(payload.length<=16000,'输入参数过多，请缩小本次前向范围。')
  const version=hash(JSON.stringify([program,await fingerprint(synthetic,signal),await fingerprint(debuggerFile,signal),payload]))
  check(!prior || prior.version===version && Date.now()<=prior.expires,'解释器、输入或采集程序已变更，请重新预检。')
  const allowed=canRunSynthetic(mode)
  const allowPartial=allowed && prior?.partial===true && trustPartial===true
  if(prior)check(allowed && prior.allowed===true && (prior.partial===false||allowPartial),'缺少本次可信入口确认，请重新预检。')
  const args=[program.exe,'-I','-B',...prior?[]:['-S'],runner,'--project',root,'--quick',payload,
    ...prior?['--run','--expect-digest',prior.launchDigest]:['--preflight']]
  if(prior && debug)args.push('--debug')
  const {value,enforcement}=await collect(ctx,binding,args,signal,!!prior,allowPartial,prior && debug)
  guard()
  check(digest(value.launchDigest)&&value.projectId===projectId,'前向确认摘要不匹配，请重新检查项目。')
  if(prior){
    check(prior.launchDigest===value.launchDigest && prior.projectId===projectId,'入口或输入已变化，未发布记录。')
    check(!value.events?.some(e=>[...(e.inputs||[]),...(e.outputs||[])].some(t=>t.slice!=null)),'合成调试禁止读取张量切片。')
    if(value.status==='failed'){
      if(debug){
        const reason=['断点路径未注册为实际模块，请检查入口与模块路径','调试不支持并行、编译或分布式模块','调试命令无效或与当前停点不匹配'].find(s=>value.error===s)
        if(reason)throw new Notice(`${reason}。`)
      }
      const stage=['加载 PyTorch 与采集模块','构建模型','构建输入','前向采集'].find(s=>typeof value.error==='string' && value.error.startsWith(s))
      if(!value.events?.length&&stage&&value.error===`${stage}失败 · 内存不足`)
        throw new Notice(`${stage}失败。内存不足，请释放内存后重新预检。`)
      const message=stage==='加载 PyTorch 与采集模块'?'请检查所选解释器能否加载 PyTorch 及其依赖。':stage==='构建模型'?'请核对构造入口、必需参数及包依赖。':stage==='构建输入'?'请检查真实参数名称、类型与输入形状。':'未采集到调用事件，请核对入口和预检输入。'
      value.failureStage=stage||'前向采集'
      if(!value.events?.length)throw new Notice(`${value.failureStage}失败。${message}`)
    }
    return value
  }
  check(value.status==='ready','未通过前向预检。')
  const partial=enforcement==='partial'
  const blockedReason=allowed?null:'read-only'
  const bytes=studioInputBytes(spec.inputs)
  const detail=spec.inputs.map(x=>x.kind==='tensor'?`${x.name} [${x.shape.join(', ')}] ${x.dtype} · ${x.fill==='small'?'小随机数 0.01～0.1':x.fill}`:`${x.name} = ${x.value??'None'}`)
  const summary=[
    `${spec.entry.file} · ${spec.entry.name}  L${spec.entry.line}${spec.entry.preset?' · '+spec.entry.preset.name:''}`,
    `解释器 ${program.exe} · ${program.interpreter.slice(0,12)}`,
    ...detail,
    Object.keys(spec.params||{}).length?`构造参数 ${JSON.stringify(spec.params)}`:'',
    `合成输入 ${studioInputSize(bytes)}${bytes>=1024?`（${bytes.toLocaleString('zh-CN')} 字节）`:''}，模型参数和中间张量另占内存。`,
    `随机种子 ${spec.seed} · CPU 单线程 · 120 秒`,
    '仅执行一次前向，不主动加载外部权重或业务样本。记录在当前项目 .dlstudio 中，包含张量形状、统计和可确认的尺寸及开关参数，不保存张量原值。',
    partial?'宿主仅提供部分只读保护。执行项目代码可能读写文件或访问网络，请仅对可信入口确认。':'宿主提供只读文件保护，不能保证网络隔离。仅确认可信入口。',
    allowed?'':'当前会话只读，无法保存前向记录。如需运行，请手动切换到工作区可写，返回后点“重新检查”。',
    `本次预检 ${value.launchDigest.slice(0,16)}`
  ].filter(Boolean).join('\n')
  return {summary,version,projectId,launchDigest:value.launchDigest,allowed,partial,blockedReason}
}
