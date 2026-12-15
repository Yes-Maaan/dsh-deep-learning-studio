import { randomBytes } from 'node:crypto'
import { lstatSync, realpathSync } from 'node:fs'
import { lstat, realpath } from 'node:fs/promises'
import path from 'node:path'
import { summary, validateRecord, shareCandidates } from '../core/records.js'
import { canRunSynthetic, launch, launchSynthetic } from './process.js'
import { debugPoints, debugSession } from './debug-session.js'
import { scanStudioProject, studioRepository } from './inspect-project.js'
import { discoverPython } from './python-environments.js'
import { createStudioProject } from './scaffold.js'
import { experimentIndex } from './experiments.js'
import { experimentFiles } from './experiment-files.js'
import { trainingView } from './training-cards.js'
import { localProfiles } from './experiment-mapping.js'
import { checkExperiment, experimentPlan, experimentSpec } from './experiment-forward.js'
import { validateStudioInputs } from '../core/input-spec.js'
import { algorithmSkill } from './bundled-skills.js'
import { registerGraphSkill, studioRevision, exportGraph, measuredCalls } from './graph-skill.js'
import { drawingHint, drawingFor } from './canvas.js'
import { clearMeasurement, linkMeasurement } from './analysis-measurement.js'
import { createProjectReuse, projectIndexUnavailable } from './project-reuse.js'
import { check, hash, LIMIT, load, locateSource, Notice, publish, readLocal, receipts, relative, runId } from './storage.js'

export const name = 'deep-learning-studio'
export const inject = ['commands', 'tools', 'skills', 'sessions', 'workingDirectory', 'sandboxPolicy', 'sandbox', 'subprocess']

const fields = {
  preflight: ['python', 'config'], run: ['ticket'], list: [], open: ['runId'], source: ['runId', 'file'],
  select: ['runId', 'callId'], adopt: ['path'], cancel: [], revoke: [], selection: [], algorithmSkill: [],
  grant: ['runId','callId','kind','index','checksum'],
  inspectProject: ['root','python','model'], inspectFile:['root','model','file','sha256'],
  createProject: ['root','name'], repository:['root'], experiments:['root'], pythonEnvironments:['root'], exportGraph:['root','model','revision'],
  quickPreview:['root','model','revision','python','inputs','params'],quickRun:['root','ticket','trustPartial'],
  quickArm:['root','ticket','requestId','trustPartial'],quickRevoke:['root','ticket'],
  quickRunAfter:['root','ticket','requestId','mode','displayId'],
  debugStart:['root','ticket','trustPartial','model','revision','debugId','breakpoints'],
  debugRead:['root','debugId','after'],debugControl:['root','debugId','step','seq'],
  readDrawing:['root','model','revision','displayId'],restoreMeasured:['root','model','revision','runId'],
  measurementList:['root','model','revision'],measurementUse:['root','model','revision','runId','requestId','inputs','params','legacy'],
  experimentList:['root'],experimentPlan:['root','model','file','head','mode'],
  trainingCards:['root','model','revision','experiment'],trainingSource:['root','model','revision','snapshot','site'],
  experimentMatch:['root','model','revision','inputs','params','experiment'],
  exportMeasured:['root','model','revision','runId'],exportWithShapes:['root','model','revision','shapes'],
  canvasHint:['root'], exportCanvas:['root','model','revision','displayId','initialTopic','shapes'],
}
const invalid = '请提供有效的单行诊断请求。'
const expired = '会话、目录或权限已变化，请重新预检或选择。'
const noSelection = '当前会话没有可用的已授权选区。请在工作台核对记录并分享调用摘要。'

function parse(text) {
  check(typeof text === 'string' && text.length <= 8192 && !/[\r\n]/.test(text), invalid)
  let body
  try { body = JSON.parse(text) } catch { throw new Notice(invalid) }
  check(typeof body?.action === 'string' && Object.hasOwn(fields, body.action), invalid)
  let keys = fields[body.action]
  if(body.action==='experimentPlan'&&Object.hasOwn(body,'selected')){
    check(typeof body.selected==='string'&&/^[a-f0-9]{16}$/.test(body.selected),invalid)
    keys=[...keys,'selected']
  }
  if(['quickPreview','measurementUse'].includes(body.action)&&Object.hasOwn(body,'experiment')){
    check(body.experiment&&typeof body.experiment==='object'&&!Array.isArray(body.experiment),invalid)
    keys=[...keys,'experiment']
  }
  if(['quickRun','quickRevoke'].includes(body.action)&&Object.hasOwn(body,'requestId')){
    check(runId(body.requestId),invalid)
    keys=body.action==='quickRun'?[...keys,'requestId']:['root','requestId']
  }
  if(body.action==='measurementList'&&Object.hasOwn(body,'offset')){
    check(Number.isSafeInteger(body.offset)&&body.offset>=0,invalid)
    keys=[...keys,'offset']
  }
  if(body.action==='debugStart'&&Object.hasOwn(body,'stopOnEntry')){
    check(typeof body.stopOnEntry==='boolean',invalid)
    keys = [...keys,'stopOnEntry']
  }
  check(Object.keys(body).length === keys.length + 1 && keys.every(key => Object.hasOwn(body, key)), invalid)
  if (keys.includes('runId')) check(runId(body.runId), invalid)
  if (keys.includes('callId')) check(Number.isSafeInteger(body.callId) && body.callId > 0, invalid)
  return body
}

function identity(ctx, agent) {
  const session = agent?.session
  check(session?.id && session.id === agent.id && ctx.sessions.get(agent.id) === session, expired)
  check(!ctx.workingDirectory.host(session), '首版只支持本地工作区。')
  const root = ctx.workingDirectory.get(session)
  const policy = ctx.sandboxPolicy.resolve({ session })
  check(path.isAbsolute(root) && !/^[\\/]{2}/.test(root) && root !== path.parse(root).root &&
    root === policy.workspaceRoot && (!policy.sessionId || policy.sessionId === session.id) &&
    ['read-only', 'workspace-write', 'danger-full-access'].includes(policy.mode), expired)
  const info = lstatSync(root, { bigint: true })
  check(info.isDirectory() && realpathSync(root) === root, expired)
  const scope = hash(JSON.stringify([session.id, root, String(info.dev), String(info.ino), String(info.birthtimeNs)]))
  const projectId = hash(process.platform === 'win32' ? root.toLowerCase() : root)
  return { session, root, scope, projectId, mode: policy.mode, key: hash(JSON.stringify([scope, policy])) }
}

// Also notice new siblings (e.g. a package shadowing a module). This only
// covers source ancestors, so publishing still requires full import resolution.
async function sourceDirectories(binding,graph,signal,verify){
  const dirs=new Set([binding.root])
  const record={source:{files:graph.files}}
  for(const file of Object.keys(graph.files)){
    signal.throwIfAborted()
    if(verify)await locateSource(binding,record,file)
    let dir=binding.root
    for(const part of relative(file,'.py').split('/').slice(0,-1)){
      dir=path.join(dir,part)
      dirs.add(dir)
    }
  }
  const rows=[]
  for(const dir of dirs){
    signal.throwIfAborted()
    const info=await lstat(dir,{bigint:true})
    check(info.isDirectory() && await realpath(dir)===dir)
    rows.push(`${info.dev}/${info.ino}/${info.mtimeNs}/${info.ctimeNs}`)
  }
  return hash(rows.join('\n'))
}

export function apply(ctx) {
  const states = new Map()
  const reuse = createProjectReuse(ctx)
  const measuredRequests=new WeakMap()
  let disposed = false
  function invalidate(session) {
    const state = states.get(session)
    states.delete(session)
    clearTimeout(state?.clearTimer)
    if(state)clearMeasurement(state)
    if (state) { state.ticket=undefined; state.structure=null; state.skillGraph=null; state.pending = null; state.values = []; state.debug=null }
    clearTimeout(state?.debugClear)
    state?.projectJob?.abort()
    state?.training?.controller?.abort()
    state?.skillScan?.abort()
    state?.job?.controller.abort()
  }
  ctx.on('session/disposed', invalidate)
  ctx.on('session/event', (session, event) => {
    if (['working-directory/change', 'workspace-root/change', 'sandbox/mode'].includes(event.type)) invalidate(session)
  })
  ctx.effect(() => () => {
    disposed = true
    const jobs = [...states.values()].map(state => state.job?.promise)
    for (const session of states.keys()) invalidate(session)
    return Promise.allSettled(jobs).then(()=>reuse?.close())
  })

  function bind(agent, signal) {
    signal.throwIfAborted()
    check(!disposed, expired)
    const base = identity(ctx, agent)
    const { session, key } = base
    if (states.get(session)?.key !== key) {
      invalidate(session)
      if(!measuredRequests.has(session))measuredRequests.set(session,new Set())
      states.set(session, { key, offset: session.inheritedEventCount, runs: new Map(), started: new Set(), completedRequests:new Set(),measuredRequests:measuredRequests.get(session) })
    }
    const state = states.get(session)
    function guardCurrent() {
      check(!disposed && state === states.get(session) && identity(ctx, agent).key === key, expired)
    }
    function guard() { signal.throwIfAborted(); guardCurrent() }
    return { ...base, state, guard, guardCurrent, reuse,
      verifyExperiment:(ref,active)=>checkExperiment(ctx,{...base,guard},ref,active) }
  }

  async function evidence(binding, id, signal) {
    const { session, scope, state } = binding
    const index = await receipts(session, state, signal)
    return load(binding, index.get(`${scope}/${id}`))
  }

  function verifyQuick(binding,body,prior,trustPartial){
    const {mode,root,state}=binding
    check(root===body.root && prior?.quick && prior.allowed && prior.ticket===body.ticket &&
      prior.graph===state.structure && !state.projectJob && prior.revision===studioRevision(binding,prior.graph) &&
      typeof trustPartial==='boolean' && canRunSynthetic(mode) && Date.now()<prior.expires,'前向确认无效或已过期，请重新预检。')
    check(prior.partial===false || (prior.partial===true && trustPartial),'本次部分保护运行须单独确认可信入口。')
  }

  function verifyAnalysis(state,body,prior){
    const {arm,graph,revision,spec}=prior
    const drawing=state.drawing
    check(arm && arm.requestId===body.requestId,'本轮分析尚未预约。')
    if(body.mode==='program'||body.mode==='ai-first'){
      check(body.displayId==='' && (drawing?.id??state.recovery?.id??'')===arm.displayId &&
        state.paintOrder===arm.order,'分析期间画布已变化，请重新确认。')
      return
    }
    check(body.mode==='ai' && drawing?.id===body.displayId && drawing.id!==arm.displayId &&
      drawing.previousId===arm.displayId && drawing.order!==arm.order && drawing.order===state.paintOrder &&
      drawing.payload.requestId===arm.requestId && drawing.payload.model===graph.id && drawing.payload.revision===revision,
    '缺少本轮对应的会话图解，请重新确认。')
    const {shapes}=drawing.payload
    check(!shapes.length || JSON.stringify(shapes)===JSON.stringify(spec.inputs.map(row=>row.shape??null)),
      '图解形状与预检不符，请核对输入后重新预检。')
  }

  async function diagnose(binding, body, signal, debug) {
    const { state, mode } = binding
    const prior = state.ticket
    const after=body.action==='quickRunAfter'
    const measured=after?body.mode==='ai-first':body.action==='quickRun'&&!!body.requestId
    if(after||body.action==='quickRun'||debug)check(prior?.quick && prior.ticket===body.ticket,'前向确认无效或已过期，请重新预检。')
    state.ticket = undefined
    if(body.action==='quickPreview'||body.action==='quickRun'||after||debug){
      const graph=state.structure, preflight=body.action==='quickPreview'
      const trustPartial=after?prior.arm?.trustPartial:body.trustPartial
      check(binding.root===body.root && graph && !state.projectJob,'需要先在当前项目中选择并分析模型。')
      const revision=studioRevision(binding,graph)
      if(preflight){
        check(body.model===graph.id && revision===body.revision,'模型已变化，请重新分析。')
        check(!graph.mapped||body.experiment,'该入口用于实验配置。请在 AI + Skill 选择对应实验，或改选普通模型入口。')
        if(reuse)await reuse.revoke(binding,null,'replaced').catch(()=>binding.guard())
        clearMeasurement(state)
      }else{
        verifyQuick(binding,body,prior,trustPartial)
        if(after){
          verifyAnalysis(state,body,prior)
        }else check(!prior.arm,'已预约的前向须等待本轮分析完成。')
        if(measured){
          check(!state.completedRequests.has(body.requestId)&&!state.measuredRequests.has(body.requestId)&&
            state.recovery?.args?.requestId!==body.requestId&&state.drawing?.payload.requestId!==body.requestId,'本轮关联编号已使用，请重新确认。')
          const reserved=await reuse?.reserved(binding,body.requestId).catch(()=>{binding.guard();return false})
          check(!reserved,'此实测请求号已使用。请重新准备本轮分析。')
          state.measuredRequests.add(body.requestId)
          state.job.measurementId=body.requestId
        }
        if(after||measured){
          state.completedRequests.add(body.requestId)
          state.job.pendingTicket=prior.ticket
        }
      }
      const signature=graph.nodes[0].signature
      check(signature?.entry && graph.files[signature.entry.file],'没有可验证的模型构造入口，请用配置诊断。')
      const selected=preflight&&body.experiment?await experimentSpec(ctx,binding,graph,body,signal):null
      const experiment=preflight?selected?.experiment:prior.experiment
      let spec
      try{spec=preflight?selected?.spec??validateStudioInputs(signature,body.inputs,body.params):prior.spec}
      catch(e){throw new Notice(e.message||'输入与模型入口不匹配。')}
      const python=preflight?body.python:prior.python
      const stillCurrent=()=>{
        binding.guard()
        check(state.structure===graph && !state.projectJob,'模型选择已变化，前向已停止。')
        if(after && (state.job.pendingTicket||measured))verifyAnalysis(state,body,prior)
        if(measured&&!after)check(prior.order===state.paintOrder,'分析期间画布已变化，请重新确认。')
      }
      const locked={...binding,guard:stillCurrent}
      if(experiment&&!preflight)locked.beforeLaunch=async()=>{
        await checkExperiment(ctx,locked,experiment,signal)
        for(const file of Object.keys(graph.files))await locateSource(locked,{source:{files:graph.files}},file)
      }
      for(const file of Object.keys(graph.files))await locateSource(locked,{source:{files:graph.files}},file)
      if(after && body.mode==='ai')await drawingFor(locked,graph)
      const stamp=reuse&&!preflight&&!debug?await reuse.snapshot(locked,signal):null
      stillCurrent()
      // The sandbox may await confinement. Close the revocation window only
      // at spawn, so a running job can finish after its ticket expires.
      const runner=preflight?ctx:{sandbox:ctx.sandbox,subprocess:{
        resolveExecutable:(...args)=>ctx.subprocess.resolveExecutable(...args),
        spawn(options){
          stillCurrent()
          check(Date.now()<prior.expires,'前向确认已过期，请重新预检。')
          state.job.pendingTicket=undefined
          return ctx.subprocess.spawn(options)
        },
      }}
      const result=await launchSynthetic(runner,locked,python,spec,signal,preflight?undefined:prior,trustPartial,debug)
      stillCurrent()
      if(experiment)await checkExperiment(ctx,locked,experiment,signal)
      if(preflight){
        const ticket=result.allowed?randomBytes(32).toString('hex'):null
        const expires=ticket?Date.now()+300000:null
        if(ticket)state.ticket={...result,ticket,quick:true,revision,graph,spec,python,expires,order:state.paintOrder,experiment}
        const summary=(selected?selected.summary+'\n':'')+result.summary+(ticket?' · 五分钟内有效':' · 未签发确认票')
        return {ticket,expires,summary,mode,blockedReason:result.blockedReason,partial:result.partial,allowed:result.allowed,experiment}
      }
      // A verified run receipt, never a client-supplied event list, is the
      // only source of measured shapes in a static diagram export.
      if(debug)for(const file of Object.keys(graph.files))await locateSource(locked,{source:{files:graph.files}},file)
      const receipt=await publishSelection(locked,result,{synthetic:true})
      const saved=stamp&&result.status!=='failed'?
        await reuse.register(locked,stamp,prior,receipt,measured?body.requestId:null,signal):{}
      const link=measured&&!saved.persistent?await linkMeasurement(locked,prior,receipt,body.requestId):{}
      return {...receipt,entryId:graph.id,revision,synthetic:true,experiment,...link,...saved}
    }
    if (body.action === 'adopt') {
      check(mode !== 'read-only', '当前会话只读，无法保存离线记录。')
      const file = relative(body.path, '.json')
      const bytes = await readLocal(binding.root, file, LIMIT)
      binding.guard()
      const original = validateRecord(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)))
      check(original.projectId === binding.projectId && runId(original.runId), '离线记录与当前项目不匹配或缺少运行编号。')
      return publishSelection(binding, { ...original, parentRunId: original.runId, runId: randomBytes(16).toString('hex') })
    }
    if (body.action === 'preflight') {
      const result = await launch(ctx, binding, body, signal)
      binding.guard()
      const ticket = result.allowed ? randomBytes(32).toString('hex') : null
      if (ticket) state.ticket = { ...result, ticket, body, expires: Date.now() + 300000 }
      return { ticket, summary: result.summary }
    }
    check(prior && !prior.quick && prior.ticket === body.ticket && mode !== 'read-only', '确认票无效或已经使用，请重新预检。')
    const record = await launch(ctx, binding, prior.body, signal, prior)
    return publishSelection(binding,record)
  }

  async function publishSelection(binding, record, options) {
    const receipt = await publish(binding,record,options)
    binding.guard()
    const state=binding.state
    clearTimeout(state.clearTimer)
    state.pending = null
    state.values = shareCandidates(record)
    state.latest = receipt.runId
    // 只在内存中限时保留，既不入工作区记录也不随会话恢复。
    state.clearTimer = setTimeout(()=>{ state.values=[]; state.pending=null },300000)
    state.clearTimer.unref?.()
    return receipt
  }

  async function projectRequest(binding, body, agent, signal) {
    const {root,state,guard,mode,projectId}=binding
    check(typeof body.root==='string' && path.isAbsolute(body.root) && path.relative(root,body.root)==='',
      '该会话的实际目录已改变，请在工作区列表重新选择。')
    const {action}=body
    guard()
    if(action==='pythonEnvironments'){
      const result=await discoverPython(root,signal)
      guard()
      return result
    }
    if(action==='debugStart'){
      const prior=state.ticket,graph=state.structure
      check(!state.job&&!state.writing,'请先完成或停止本会话的其他运行。')
      check(!prior?.arm,'已有预约，请先撤回再单独预检调试。')
      verifyQuick(binding,body,prior,body.trustPartial)
      check(graph.id===body.model&&body.revision===prior.revision&&runId(body.debugId)&&state.debug?.id!==body.debugId,
        '本次调试必须对应当前入口、版本和新编号。')
      const points=debugPoints(graph,body.breakpoints)
      const controller=new AbortController()
      // A command's own signal expires with its response. Continue under the
      // session guard, the debugger's lease and an independently owned signal.
      const checkCurrent=()=>{
        binding.guardCurrent()
        check(state.structure===graph,'模型选择已变更。')
      }
      const debug=debugSession(body.debugId,points,checkCurrent,controller)
      debug.stopOnEntry=body.stopOnEntry===true
      const locked={...binding,guard(){controller.signal.throwIfAborted();checkCurrent()}}
      clearTimeout(state.debugClear)
      state.debug=debug
      const job=state.job={controller,debug}
      job.promise=diagnose(locked,body,controller.signal,debug).then(
        receipt=>debug.settle(receipt),err=>debug.settle(null,err)
      ).finally(()=>{
        if(state.job===job)state.job=undefined
        if(state.debug===debug){
          state.debugClear=setTimeout(()=>{if(state.debug===debug)state.debug=null},300000)
          state.debugClear.unref?.()
        }
      })
      return {started:true,model:graph.id,revision:prior.revision}
    }
    if(action==='debugRead'||action==='debugControl'){
      const debug=state.debug
      check(runId(body.debugId)&&debug?.id===body.debugId,'调试已结束或会话不匹配。')
      if(action==='debugRead')return debug.read(body.after,signal)
      return debug.control(body.step,body.seq,async()=>{
        const {files}=state.structure
        for(const name of Object.keys(files))await locateSource(binding,{source:{files}},name)
        guard()
      })
    }
    if(action==='inspectFile') {
      const known=state.sources?.get(body.model)
      check(known && Object.hasOwn(known,body.file) && known[body.file]===body.sha256,'源码已变化，请重新分析当前项目。')
      return locateSource(binding,{source:{files:known}},body.file)
    }
    if(action==='canvasHint')return {drawing:await drawingHint(binding,state.catalog),measurementIssue:state.measurementIssue,drawingIssue:state.drawingIssue}
    if(action==='experimentList'){
      try{
        const result=await experimentFiles(ctx,binding,signal)
        const profiles=await localProfiles(binding)
        for(const item of result.files)if(profiles.some(p=>p.row.file===item.file))item.mapped=true
        return result
      }
      catch(error){
        guard()
        return {head:'',files:[],partial:false,notice:error instanceof Notice?error.message:'无法读取已提交的实验配置，请刷新列表。'}
      }
    }
    if(['measurementList','measurementUse','experimentPlan','experimentMatch','trainingCards','trainingSource'].includes(action)){
      const graph=state.structure
      check(graph&&graph.id===body.model&&(action==='experimentPlan'||studioRevision(binding,graph)===body.revision),'模型入口或版本已变化。请刷新项目模型。')
      const current={...binding,guard(){guard();check(state.structure===graph&&!state.projectJob,'入口正在切换。请刷新实测列表。')}}
      if(action==='trainingCards'||action==='trainingSource')return trainingView(ctx,current,graph,body,signal)
      if(action==='experimentPlan'){
        const plan=await experimentPlan(ctx,current,graph,body,signal)
        state.training?.controller?.abort()
        state.training=null
        return plan
      }
      if(action==='experimentMatch'){
        if(!reuse)return {row:null,notice:projectIndexUnavailable}
        return reuse.match(current,graph,body,signal)
      }
      if(action==='measurementList'){
        try{
          check(reuse,projectIndexUnavailable)
          return await reuse.list(current,graph,signal,body.offset)
        }catch(error){
          current.guard()
          return {rows:[],active:null,head:'',notice:error instanceof Notice?error.message:projectIndexUnavailable}
        }
      }
      check(reuse,projectIndexUnavailable)
      check(!state.job&&!state.writing&&!state.ticket?.arm,'当前正在运行或已预约，请先完成或取消后再复用。')
      state.writing=true
      try{
        const result=await reuse.use(current,graph,body,signal)
        current.guard()
        state.ticket=undefined
        clearMeasurement(state)
        return result
      }finally{state.writing=false}
    }
    if(action==='quickRevoke'){
      if(body.requestId){
        if(state.ticket?.arm?.requestId===body.requestId){
          state.ticket=undefined
          return {revoked:true}
        }
        const revoked=state.measurement?.id===body.requestId
        if(revoked)clearMeasurement(state,'已取消这次实测关联。请在“项目实测”选择记录。')
        if(state.job?.measurementId===body.requestId){
          state.job.controller.abort()
          return {revoked:true}
        }
        const persisted=await reuse?.revoke(binding,body.requestId)
        return {revoked:revoked||!!persisted}
      }
      if(state.job?.pendingTicket && state.job.pendingTicket===body.ticket){
        state.job.controller.abort()
        return {revoked:true}
      }
      const revoked=state.ticket?.quick===true && state.ticket.ticket===body.ticket
      if(revoked)state.ticket=undefined
      return {revoked}
    }
    if(action==='quickArm'){
      const prior=state.ticket
      check(!state.job && !state.writing && prior?.quick && prior.ticket===body.ticket && !prior.arm,'没有可预约的前向预检。')
      state.ticket=undefined
      verifyQuick(binding,body,prior,body.trustPartial)
      check(runId(body.requestId) && !state.completedRequests.has(body.requestId) && !state.measuredRequests.has(body.requestId) && state.recovery?.args?.requestId!==body.requestId,
        '本轮关联编号无效或分析已完成，请重新确认。')
      prior.arm={requestId:body.requestId,trustPartial:body.trustPartial,displayId:state.drawing?.id??state.recovery?.id??'',order:state.paintOrder}
      state.ticket=prior
      return {armed:true,expires:prior.expires}
    }
    if(['exportGraph','exportWithShapes','exportMeasured','exportCanvas','readDrawing','restoreMeasured'].includes(action)){
      check(state.structure && state.structure.id===body.model,'模型选择已改变，请重新分析。')
      const graph=state.structure
      if(action==='readDrawing'||action==='restoreMeasured'){
        check(body.revision===studioRevision(binding,graph),'模型版本已改变，请重新分析。')
        for(const file of Object.keys(graph.files))await locateSource(binding,{source:{files:graph.files}},file)
        if(action==='readDrawing'){
          const drawing=await drawingFor(binding,graph)
          guard()
          check(state.structure===graph && drawing && drawing.id===body.displayId && state.drawing?.id===drawing.id,'画布已更新，请重新查看。')
          return {drawing}
        }
      }
      let options=action==='exportWithShapes'?{shapes:body.shapes}:{}
      if(action==='exportCanvas'){
        const drawing=state.drawing?.payload.model===graph.id && state.drawing.payload.revision===body.revision?state.drawing:null
        check(body.displayId===(drawing?.id||'') && Array.isArray(body.shapes),'画布正在更新，请核对会话和模型后再导出。')
        check(Number.isInteger(body.initialTopic)&&body.initialTopic>=0&&body.initialTopic<=(drawing?.payload.topics.length||0),'所选专题已变化，请重试。')
        const expected=state.drawing
        const current={...binding,guard(){guard();check(state.structure===graph&&expected===state.drawing,'画布已更新，请重新导出。')}}
        return exportGraph(current,graph,body.revision,{drawing,initialTopic:body.initialTopic,shapes:body.shapes.length?body.shapes:undefined})
      }
      if(action==='exportMeasured'||action==='restoreMeasured'){
        const index=await receipts(binding.session,state,signal)
        const row=index.get(`${binding.scope}/${body.runId}`)
        check(body.revision===studioRevision(binding,graph),'模型版本已变化，请重新分析。')
        if(row||!reuse)check(row?.synthetic===true && row.entryId===graph.id && row.revision===body.revision,'记录和当前模型版本不匹配。')
        if(row?.experiment)await checkExperiment(ctx,binding,row.experiment,signal)
        const {record,path:recordPath,sha256}=row?await load(binding,row):await reuse.restore(binding,graph,body.runId,signal)
        if(action==='restoreMeasured'){
          check(state.structure===graph && record.projectId===projectId,'模型已切换，请重新查看。')
          return {path:recordPath,sha256}
        }
        check(record.status!=='failed' && state.structure===graph,'前向失败或模型已切换，不能合并实测图。')
        options={measured:measuredCalls(record),partial:record.status==='partial'}
        if(state.drawing?.payload.revision===body.revision)options.drawing=state.drawing
      }
      return exportGraph(binding,graph,body.revision,options)
    }
    if(action==='createProject') {
      check(mode!=='read-only' && !state.job && !state.writing,'当前会话为只读或正忙，未创建项目。')
      state.writing=true
      try { return await createStudioProject(ctx,binding,body.name,signal) }
      finally { state.writing=false }
    }
    if(action==='experiments') return experimentIndex(binding,AbortSignal.any([signal,AbortSignal.timeout(15000)]))
    if(action==='repository') return studioRepository(ctx,binding,AbortSignal.any([signal,AbortSignal.timeout(15000)]))
    check(action==='inspectProject' && typeof body.python==='string' && body.python.length<2048 && typeof body.model==='string' && body.model.length<=128,invalid)
    check(!state.job,'有诊断正在处理，请先完成或取消。')
    state.debug=null;clearTimeout(state.debugClear)
    if(state.ticket?.quick)state.ticket=undefined
    clearMeasurement(state,'重新扫描已结束原临时关联。请在“项目实测”重新核验记录。')
    state.training?.controller?.abort()
    state.training=null
    state.structure=null
    state.skillGraph=null
    if(!state.skillScan?.persistent)state.skillScan?.abort()
    state.projectJob?.abort()
    const controller=new AbortController()
    state.projectJob=controller
    const deadline=AbortSignal.timeout(30000)
    const combined=AbortSignal.any([controller.signal,signal,deadline])
    try {
      const report=await scanStudioProject(ctx,binding,{python:body.python,model:body.model},combined)
      guard(); combined.throwIfAborted()
      if(body.model) {
        check(report.id===body.model && report.files && Array.isArray(report.nodes),'模型源码已变化，请重新扫描。')
        const sources=state.sources??=new Map()
        sources.set(body.model,report.files)
        if(sources.size>16)sources.delete(sources.keys().next().value)
        let drawing=null,drawingNotice=''
        try{
          if(!state.drawing && !state.recoveryChecked)await drawingHint(binding,state.catalog)
          drawing=await drawingFor(binding,report)
        }catch(e){
          drawingNotice=e instanceof Notice?e.message:'无法核对旧图和当前模型。请在本会话重新绘制。'
        }
        guard();combined.throwIfAborted()
        state.structure=report
        state.structurePython=body.python
        return {...report,projectId,revision:studioRevision(binding,report),drawing,drawingNotice}
      }
      state.catalog=report
      let drawing=null,drawingNotice=''
      try{drawing=await drawingHint(binding,report)}catch{drawingNotice='会话图解暂时无法恢复，先显示本地简图。'}
      const pendingMeasurementModel=await reuse?.activeModel(binding).catch(()=>undefined)
      guard();combined.throwIfAborted()
      return {...report,projectId,drawing,drawingNotice,pendingMeasurementModel}
    } catch (err) {
      if(combined.aborted)throw new Notice(deadline.aborted?'项目分析超时，请打开更小的模型目录。':'已取消本次源码分析。')
      throw err
    } finally { if(state.projectJob===controller) state.projectJob=null }
  }

  async function command({ agent, rawInput, signal }) {
    const body = parse(rawInput)
    const { action } = body
    const binding = bind(agent, signal)
    const { session, scope, state, guard } = binding
    const synthetic=action==='quickPreview'||action==='quickRun'||action==='quickRunAfter'
    if (Object.hasOwn(body,'root')&&!synthetic)return projectRequest(binding,body,agent,signal)
    if (action === 'algorithmSkill') return { path: algorithmSkill.path, version: 1 }
    if (action === 'selection') return { selection: state.selection ?? null, grant:state.pending?.kind ?? null }
    if (action === 'revoke') {
      state.selection = undefined
      state.selecting = undefined
      state.pending = null
      state.values = []
      clearTimeout(state.clearTimer)
      return { revoked: true }
    }
    if (action === 'cancel') {
      check(!state.job?.debug,'请从当前调试窗口停止本次前向。')
      clearMeasurement(state)
      state.ticket = undefined
      const job = state.job
      job?.controller.abort()
      if(job?.measurementId)await reuse?.revoke(binding,job.measurementId)
      return { cancellationRequested: !!job }
    }
    if (synthetic || action === 'preflight' || action === 'run' || action === 'adopt') {
      check(!state.job && !state.writing, '本会话已有诊断正在处理。')
      const controller = new AbortController()
      const deadline = AbortSignal.timeout(120000)
      const combined = AbortSignal.any([signal, controller.signal, deadline])
      const job = { controller }
      state.job = job
      try {
        const checked = { ...binding, guard() { combined.throwIfAborted(); guard() } }
        job.promise = diagnose(checked, body, combined)
        return await job.promise
      } catch (err) {
        if (deadline.aborted) throw new Notice('诊断超过 120 秒，已请求终止。')
        if (combined.aborted) throw new Notice('诊断已取消，未发布记录。')
        throw err
      } finally { state.job = undefined }
    }
    if (action === 'list') {
      const index = await receipts(session, state, signal)
      guard()
      const rows = [...index.values()].filter(row => row.scope === scope).reverse()
      return { runs: rows.slice(0, 100).map(({ runId, status, createdAt, synthetic }) => ({ runId, status, createdAt, synthetic:synthetic===true })), total: rows.length }
    }
    const token = Symbol()
    if (action === 'select') {
      state.selection = undefined
      state.selecting = token
      state.pending = null
    }
    const selected = state.selection
    const result = await evidence(binding, body.runId, signal)
    if (action === 'grant') {
      check(selected && selected === state.selection && selected.runId === body.runId &&
        selected.callId === body.callId && state.latest === body.runId && !state.pending, noSelection)
      const field = state.values?.find(x=>x.kind===body.kind && x.callId===body.callId && x.index===body.index)
      check(field && hash(JSON.stringify(field))===body.checksum, '原值与预览不匹配、未完整采集或已过期。')
      state.pending=field
      return {granted:true}
    }
    if (action === 'open') return { path: result.path, sha256: result.sha256 }
    if (action === 'source') return locateSource(binding, result.record, body.file)
    check(action === 'select' && state.selecting === token && result.record.events.some(e => e.kind === 'enter' && e.callId === body.callId), noSelection)
    summary(result.record, body.callId)
    state.selection = { runId: body.runId, callId: body.callId }
    return { selected: true }
  }

  ctx.commands.register({
    name: 'dlstudio', description: '深度学习工作台的项目、源码分析、诊断回放与共享控制。',
    input: { hint: '{"action":"list"}' }, recordInput: false,
    async handler(invocation) {
      try { return { kind: 'success', text: JSON.stringify(await command(invocation)) } }
      catch (error) {
        return { kind: 'error', text: error instanceof Notice ? error.message : '无法安全完成操作，请检查本地权限、文件完整性及解释器环境。' }
      }
    },
  })
  // Reading or displaying a graph does not replace the graph that owns the
  // user's input form. The visible client adopts a new revision explicitly.
  const skillScan=async (binding,model,signal,{revision,display,persistent}={})=>{
    const state=binding.state
    check(!state.skillScan,'当前会话正在检查模型，完成后再试。')
    const pending=state.skillScan=new AbortController()
    pending.persistent=persistent
    const combined=AbortSignal.any([signal,pending.signal])
    const previous=state.skillGraph
    state.skillGraph=null
    try{
      if(!display && revision && previous?.graph.id===model && !previous.graph.mapped && previous.revision===revision){
        const dirs=await sourceDirectories(binding,previous.graph,combined,true).catch(()=>null)
        combined.throwIfAborted()
        binding.guard()
        if(dirs===previous.dirs){
          state.skillGraph=previous
          return previous.graph
        }
      }
      const graph=await scanStudioProject(ctx,binding,{model},combined)
      const current=model && !display && !state.projectJob && studioRevision(binding,graph)
      const dirs=current && (revision===undefined || current===revision) &&
        await sourceDirectories(binding,graph,combined,false).catch(()=>null)
      combined.throwIfAborted()
      binding.guard()
      if(dirs)state.skillGraph={graph,revision:current,dirs}
      return graph
    }finally{if(state.skillScan===pending)state.skillScan=null}
  }
  ctx.skills.register(algorithmSkill)
  registerGraphSkill(ctx,bind,skillScan)
  ctx.tools.register({
    name:'dlstudio_project', host:'independent', description:'只读列出本地 Python 模型入口或 Git 工作树。仅读取用户要求检查的当前会话工作区，不导入项目代码。',
    parameters:{type:'object',properties:{view:{type:'string',enum:['models','repository']}},required:['view'],additionalProperties:false},
    output:{schema:{type:'string'},render:(_,text)=>[{type:'text',text}]},
    async execute(args,exec){
      try {
        check(args && Object.keys(args).length===1 && ['models','repository'].includes(args.view),invalid)
        const binding=bind(exec.agent,exec.signal)
        if(args.view==='models')return JSON.stringify({...await skillScan(binding,'',exec.signal),projectId:binding.projectId})
        const body={action:'repository',root:binding.root}
        return JSON.stringify(await projectRequest(binding,body,exec.agent,exec.signal))
      } catch(err){return err instanceof Notice?err.message:'当前项目不可用，请核对会话和工作区。'}
    },
  })
  ctx.tools.register({
    name: 'dlstudio_context', host: 'independent', description: '读取用户已绑定的一次模型调用的脱敏摘要。仅在用户额外明确授权时，一次性附带一个已预览的小型数值字段。',
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
    async execute(args, exec) {
      try {
        check(args && typeof args === 'object' && !Array.isArray(args) && !Object.keys(args).length)
        const binding = bind(exec.agent, exec.signal)
        const selection = binding.state.selection
        check(selection)
        const { record } = await evidence(binding, selection.runId, exec.signal)
        binding.guard()
        check(binding.state.selection === selection)
        const text=summary(record, selection.callId)
        const field=binding.state.pending
        if (field && field.callId===selection.callId && selection.runId===binding.state.latest) {
          binding.state.pending=null
          binding.state.values=binding.state.values.filter(x=>x!==field)
          return `${text}\n本次单独授权的${field.kind==='input'?'原始输入':'完整输出张量'}\n${JSON.stringify(field)}`
        }
        return text
      } catch { return noSelection }
    },
  })
}
