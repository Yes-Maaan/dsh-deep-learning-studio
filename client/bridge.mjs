// 浏览器导入的记录没有宿主身份。只有由当前会话回执核实的对象可以请求源码或绑定 AI 选区。
import { validateRecord, redactRecord, compare, summary, shareCandidates } from '../plugin/core/records.js'
import { sameCodeSelection } from './reference.mjs'
import { dlsExperimentExcerpts } from './experiments.mjs'

export function selectedSession(state) {
  const active = Object.values(state?.byId ?? {}).filter(row => row.retainedBy?.mainView > 0)
  if (active.length !== 1) return null
  const row = active[0]
  return { sessionId: row.id, workspace: row.projectionValues?.workingDirectory?.path ?? row.cwd ?? '' }
}

const recordLimit = 32 * 1024 * 1024
const sha256Of = async data => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),
  n => n.toString(16).padStart(2,'0')).join('')
const sourceLines = (text,line) => {
  const lines=text.split(/\r?\n/)
  if (!Number.isSafeInteger(line) || line<1 || line>lines.length) throw new Error('源码行号不匹配。')
  const startLine=Math.max(1,line-8)
  return {startLine,text:lines.slice(startLine-1,line+12).join('\n'),fullText:text}
}
const parse = text => {
  let data
  try { data = JSON.parse(text) } catch { throw new Error('所选文件不是可解析的诊断记录。') }
  return validateRecord(data)
}

async function checkedRead(remote, session, location, signal, limit) {
  const {path,sha256} = location
  if (!/^[a-f0-9]{64}$/.test(sha256) || !path || /[:\\\x00-\x1f]/.test(path) ||
    path.split('/').some(item => !item || item === '.' || item === '..' || /[. ]$/.test(item))) {
    throw new Error('返回的文件位置或校验值无效。')
  }
  const pieces = []
  let offset = 0, version
  for (;;) {
    signal.throwIfAborted()
    const answer = await remote.workspaceFiles.readBytes(session, path, {range:{offset, length: 65536}}, signal)
    if (!answer?.ok) throw new Error('无法读取文件，可能已移动或没有读取权限。')
    const part = answer.value
    if (offset && part.version !== version) throw new Error('读取期间文件有变动，请重新打开。')
    version = part.version
    const bytes = part.data
    if (!(bytes instanceof Uint8Array) || (!bytes.length && !part.eof) || part.bytes > limit || offset + bytes.length > limit) {
      throw new Error('文件过大或内容不完整，请减少采集范围。')
    }
    pieces.push(bytes)
    offset += bytes.length
    if (part.eof) break
  }
  const data = new Uint8Array(offset)
  let index = 0
  for (const piece of pieces) { data.set(piece,index); index += piece.length }
  if (await sha256Of(data) !== sha256) {
    throw new Error('内容与记录的版本不符，请核对源码或重新采集。')
  }
  signal.throwIfAborted()
  return new TextDecoder('utf-8',{fatal:true}).decode(data)
}

// A live tool receipt signals a new drawing. Never take markup, graph contents,
// or the selected model from conversation text. Re-fetch from the bound host.
export function observeStudioDrawing(ctx,session,signal,notify){
  const binding=ctx.sessions?.binding?.(session), events=binding?.eventSource
  if(!events?.subscribe||signal.aborted)return ()=>{}
  let closed=false,queued=false,last=-1,seenReceipt=-1
  const live=()=>!closed&&!signal.aborted&&ctx.sessions.binding(session)===binding
  function schedule(){
    if(queued)return
    queued=true
    queueMicrotask(async()=>{
      if(!live()){queued=false;return}
      const seq=seenReceipt
      try{await notify(()=>live()&&seq===seenReceipt)}
      finally{
        queued=false
        // One trailing read covers all receipts that arrived during the command.
        if(live()&&seq!==seenReceipt)schedule()
      }
    })
  }
  function changed(){
    if(!live())return
    const snapshot=events.getSnapshot()
    if(last===snapshot.revision)return
    last=snapshot.revision
    const {change}=snapshot
    if(!change||!['append','replace'].includes(change.kind))return
    const receipt=change.entries.slice(-128).reverse().find(({event,type})=>type==='event'&&event?.type==='tool/result'&&
        event.data?.message?.content?.some?.(item=>item?.type==='text'&&typeof item.text==='string'&&
          (item.text.startsWith('{"canvas":"dlstudio/v1"')||/^(?:实测|静态)绘图未通过。/.test(item.text))))
    if(!receipt || (receipt.event.seq??0)<=seenReceipt)return
    seenReceipt=receipt.event.seq??0
    schedule()
  }
  const remove=events.subscribe(changed)
  const close=()=>{if(closed)return;closed=true;remove();signal.removeEventListener('abort',close)}
  signal.addEventListener('abort',close,{once:true})
  return close
}

export function studioBridge(ctx, binding, signal, translate, forwardServices) {
  const session = binding?.sessionId
  const workspace = binding?.workspace
  let remote, connectionError = ''
  if (session) {
    try {
      const service = ctx.get('remote')
      if (service?.commands?.execute && service?.workspaceFiles?.readBytes) remote = service
      else connectionError = '宿主命令或文件服务尚未就绪，可先从本地导入。'
    } catch {
      connectionError = '暂时无法连接宿主命令和文件服务，可先从本地导入。'
    }
  }
  const connected = Boolean(remote)
  const verified = new WeakSet()
  const sourceViews = new WeakSet()
  // 更新图解时会浅拷贝 graph，保留原 nodes。只认可本桥接获得的静态分析结果。
  const structures = new WeakMap()
  const project = (action,options={})=>command(action,{root:binding?.workspace,...options})

  // 目录展示的类与真正调用的工厂可能不同。只忽略行号，保留两处身份和完整预设。
  function forwardIdentity(graph){
    const signature=graph?.nodes?.[0]?.signature,entry=signature?.entry
    if(!entry || !Array.isArray(signature.inputs))return null
    const fields=[graph.file,graph.name,entry.file,entry.name,entry.kind]
    if(entry.kind==='preset')fields.push(entry.preset?.file,entry.preset?.name,entry.preset?.param)
    else if(entry.preset!==undefined)return null
    return fields.every(value=>typeof value==='string' && value)?JSON.stringify(fields):null
  }

  function forwardOrigin(graph){
    const original=structures.get(graph?.nodes)
    if(!original || !original.revision || graph.id!==original.id || graph.projectId!==original.projectId || graph.revision!==original.revision ||
      original.identity!==forwardIdentity(graph))
      throw Error('模型入口、项目或源码版本已变化，请重新分析。')
    const live=original.live, state=live?.session?.getSnapshot()
    if(signal.aborted || !session || !workspace || binding.sessionId!==session || binding.workspace!==workspace ||
      live?.sessionId!==session || ctx.sessions.binding(session)!==live || state?.sessionId!==session || state.removed ||
      state.openState!=='open' || !forwardServices?.current(session,workspace))throw Error('项目会话或工作目录已变化，请重新打开工作台。')
    return original
  }

  // This bridge lives for one bound session and workspace. Never persist local paths.
  let environments, discovering
  async function pythonEnvironments(refresh=false){
    signal.throwIfAborted()
    if(discovering)return discovering
    if(!refresh && environments?.until>Date.now())return environments.result
    environments=null
    discovering=project('pythonEnvironments').then(result=>{
      if(!Array.isArray(result?.items) || result.items.length>64 || typeof result.partial!=='boolean' ||
        !result.items.every(item=>typeof item?.path==='string' && typeof item.name==='string' &&
          typeof item.source==='string' && typeof item.torch==='boolean'))throw Error('无法读取本地环境列表。')
      if(!result.partial)environments={result,until:Date.now()+30000}
      return result
    }).finally(()=>{discovering=null})
    return discovering
  }

  async function command(action, payload={}) {
    if (!connected) throw new Error('请先在 DSH 中打开项目会话，或从本地文件导入。')
    signal.throwIfAborted()
    const line = `/dlstudio ${JSON.stringify({...payload,action})}`
    const response = await remote.commands.execute(session,line,[],signal)
    signal.throwIfAborted()
    if (!response?.ok) throw new Error('宿主拒绝了此操作或连接已断开。请检查当前会话与授权。')
    const result = response.value?.result
    if (!result) throw new Error('宿主命令未注册，仍可在本地导入记录。')
    if (result.kind !== 'success') throw new Error(result.text || '诊断请求失败。')
    try { return JSON.parse(result.text) } catch { throw new Error('宿主回执无法解析，请检查版本。') }
  }

  async function open(runId) {
    if (!/^[a-f0-9]{32}$/.test(runId)) throw new Error('运行编号无效。')
    return readRecord(runId,await command('open',{runId}))
  }

  async function readRecord(runId,location) {
    if (!/^\.dlstudio\/[a-f0-9]{64}\/[a-f0-9]{32}\/record\.json$/.test(location?.path) || location.path.split('/')[2] !== runId) {
      throw new Error('诊断记录不属于本次请求。')
    }
    const record = parse(await checkedRead(remote,session,location,signal,recordLimit))
    if (record.runId !== runId) throw new Error('记录与回执不一致。')
    verified.add(record)
    return record
  }

  async function runSynthetic(action,options){
    if(!options.ticket)throw new Error('请先检查输入和执行范围。')
    const receipt=await project(action,options)
    if(receipt?.synthetic!==true)throw new Error('未收到本次合成前向回执。')
    const record=await open(receipt.runId)
    if(action==='quickRun'?options.requestId!==undefined:options.mode==='ai-first'){
      const {measurementId,measurementExpires,persistent,head,measurementNotice,experiment}=receipt
      return {record,measurementId,measurementExpires,persistent,head,measurementNotice,...(experiment?{experiment}:{})}
    }
    return record
  }

  const assertVerified = record => {
    if (!verified.has(record)) throw new Error('本地导入仅可回放。请在正确的项目会话中接入有来源校验的记录。')
  }
  return {
    t: translate, summary, compare,
    context: () => ({connected, connectionError, sessionId:session, workspace:binding?.workspace || ''}),
    createProject: name=>project('createProject',{name}),
    pythonEnvironments,
    forwardCurrent(graph){
      try{return !!forwardOrigin(graph).identity}catch{return false}
    },
    async recoverForward(graph,python='',valid){
      const original=forwardOrigin(graph)
      const check=()=>{
        if(valid?.()!==true || forwardOrigin(graph)!==original)throw Error('当前视图或请求已变化，请重新检查。')
        if(!original.identity || original.python!==python)throw Error('入口签名不可用或静态分析解释器已变化，请重新分析。')
      }
      check()
      const catalog=await this.scan(python)
      check()
      if(catalog?.projectId!==original.projectId || !Array.isArray(catalog.models))throw Error('项目或入口目录已变化，请重新分析。')
      const matches=catalog.models.filter(item=>item?.file===graph.file && item.name===graph.name)
      if(matches.length!==1 || !matches[0].id)throw Error('原入口已缺失或有多个匹配，请重新选择模型。')
      const view=await this.structure(matches[0].id,python)
      check()
      const next=forwardOrigin(view.graph)
      if(next.live!==original.live || next.projectId!==original.projectId || next.identity!==original.identity || next.id!==matches[0].id)
        throw Error('原项目、入口或预设已变化，请重新选择模型。')
      return {view,catalog}
    },
    async recheckForward(graph,python=''){
      const original=forwardOrigin(graph)
      if(python!==original.python)throw Error('静态分析解释器已变化，请重新分析。')
      const next=await this.structure(original.id,original.python)
      forwardOrigin(graph)
      if(next.graph.projectId!==original.projectId || next.graph.revision!==original.revision)
        throw Error('项目或源码版本已变化，请重新分析。')
      return next
    },
    quickPreview:options=>project('quickPreview',options),
    experimentList:()=>project('experimentList',{}),
    experimentPlan:options=>project('experimentPlan',options),
    experimentMatch:options=>project('experimentMatch',options),
    trainingCards:({model,revision,experiment})=>project('trainingCards',{model,revision,experiment}),
    async trainingSource({model,revision},snapshot,site){
      const location=await project('trainingSource',{model,revision,snapshot,site:site.id})
      if(location?.path!==site.file||location.line!==site.line||!site.file.endsWith('.py'))throw Error('训练组件的源码位置已变化。')
      const text=await checkedRead(remote,session,location,signal,1024*1024)
      return {...sourceLines(text,location.line),sha256:location.sha256}
    },
    quickRun:(ticket,trustPartial,requestId)=>runSynthetic('quickRun',{ticket,trustPartial:trustPartial===true,requestId}),
    quickArm:(ticket,requestId,trustPartial)=>project('quickArm',{ticket,requestId,trustPartial:trustPartial===true}),
    quickRevoke:ticket=>project('quickRevoke',{ticket}),
    revokeMeasurement:requestId=>project('quickRevoke',{requestId}),
    measurementList:(graph,offset)=>project('measurementList',{model:graph.id,revision:graph.revision,...(offset===undefined?{}:{offset})}),
    async measurementUse(graph,{runId,requestId,inputs,params,legacy,experiment}){
      const receipt=await project('measurementUse',{model:graph.id,revision:graph.revision,runId,requestId,inputs,params,legacy,...(experiment?{experiment}:{})})
      if(receipt?.runId!==runId||receipt.measurementId!==requestId||receipt.persistent!==true||receipt.reused!==true)
        throw Error('复用回执与本次请求不符，请重新核验。')
      return {...receipt,record:await readRecord(runId,receipt)}
    },
    quickRunAfter:(ticket,requestId,mode,displayId)=>runSynthetic('quickRunAfter',{ticket,requestId,mode,displayId}),
    async debugStart(graph,debugId,ticket,trustPartial,points,stopOnEntry=false){
      const ids=new Map(graph.nodes.map(n=>[n.path,n.id]))
      const breakpoints=points.map(({path,kind,occurrence})=>{
        if(!ids.has(path))throw Error('断点模块已变化，请重新选择。')
        return {moduleId:ids.get(path),kind,occurrence}
      })
      const result=await project('debugStart',{model:graph.id,revision:graph.revision,debugId,ticket,trustPartial:trustPartial===true,breakpoints,
        ...(stopOnEntry===true?{stopOnEntry:true}:{})})
      if(!result?.started||result.model!==graph.id||result.revision!==graph.revision)throw Error('调试启动回执不匹配。')
    },
    debugRead:(debugId,after)=>project('debugRead',{debugId,after}),
    debugControl:(debugId,step,seq)=>project('debugControl',{debugId,step,seq}),
    async restoreMeasured(graph,runId){
      if(!/^[a-f0-9]{32}$/.test(runId))throw new Error('运行编号无效。')
      return readRecord(runId,await project('restoreMeasured',{model:graph.id,revision:graph.revision,runId}))
    },
    experiments: async()=>dlsExperimentExcerpts(await project('experiments'),row=>checkedRead(remote,session,row,signal,256*1024),signal),
    watchDrawing:fn=>observeStudioDrawing(ctx,session,signal,fn),
    async canvasHint(requestId){
      const {drawing,measurementIssue,drawingIssue}=await project('canvasHint')
      if(requestId&&measurementIssue?.requestId===requestId)return {issue:measurementIssue.message}
      if(requestId&&drawingIssue?.requestId===requestId)return {issue:drawingIssue.message}
      return drawing
    },
    async readDrawing(graph,displayId){
      const {id:model,revision}=graph
      const drawing=(await project('readDrawing',{model,revision,displayId}))?.drawing
      if(!displayId||drawing?.id!==displayId||drawing.model!==model||drawing.revision!==revision||
          !Array.isArray(drawing.notes)||!Array.isArray(drawing.topics)||!Array.isArray(drawing.shapes)){
        throw new Error('会话图解与当前入口或版本不匹配，请重新检查。')
      }
      return drawing
    },
    async exportGraph(graph,{shapes,runId,initialTopic=0}={}){
      const displayId=graph.drawing?.id||''
      const report=await project(runId?'exportMeasured':'exportCanvas',{model:graph.id,revision:graph.revision,
        ...runId?{runId}:{displayId,initialTopic,shapes:shapes||[]}})
      if(report.model!==graph.id || report.revision!==graph.revision || !runId&&(report.displayId!==displayId||report.initialTopic!==initialTopic) || !/^\.dlstudio\/[a-f0-9]{64}\/diagrams\/[a-f0-9]{32}\/model\.html$/.test(report.path))
        throw new Error('模型已变化，无法核对导出回执。')
      return report
    },
    scan: (python='')=>project('inspectProject',{python,model:''}),
    async structure(model,python='') {
      const live=forwardServices && ctx.sessions.binding(session)
      const graph=await project('inspectProject',{python,model})
      if(graph.id!==model || !graph.projectId || !graph.nodes?.length || !graph.files)throw new Error('未找到可用的模型定义，请重新分析。')
      const {ix,record}=this.getSourceIndex(graph)
      record.projectId=graph.projectId
      sourceViews.add(record)
      if(live)structures.set(graph.nodes,{live,python,id:model,projectId:graph.projectId,revision:graph.revision,identity:forwardIdentity(graph)})
      return {ix,record,graph}
    },
    async algorithmSkill(){
      // 只向界面返回核验结论。宿主报错也可能带有本机路径。
      try{
        const bundled=await command('algorithmSkill')
        if(bundled?.version!==1||!bundled.path)return 'unknown'
        const result=await remote.skills.list({sessionId:session},signal)
        signal.throwIfAborted()
        if(!result?.ok||!Array.isArray(result.value?.skills))return 'unknown'
        const pathKey=path=>{
          if(typeof path!=='string'||/[\0\r\n]/.test(path))return ''
          if(/^[a-z]:[\\/]/i.test(path))return path.replaceAll('\\','/').toLowerCase()
          return path.startsWith('/')?path:''
        }
        const expected=pathKey(bundled.path)
        if(!expected)return 'unknown'
        const rows=result.value.skills.filter(item=>item?.name==='algorithm-development')
        if(!rows.length)return 'missing'
        const actual=rows.length===1&&pathKey(rows[0].path)
        if(!actual)return 'unknown'
        return actual===expected?'bundled':'conflict'
      }catch{return 'unknown'}
    },
    async skillsAvailable(name){
      signal.throwIfAborted()
      const result=await remote.skills.list({sessionId:session},signal)
      signal.throwIfAborted()
      return result?.ok && result.value.skills.some(item=>item.name===name)
    },
    async loadFile(file) {
      if (!file || !file.size || file.size > recordLimit) throw new Error('请选择不超过 32 MiB 的诊断记录。')
      const text = await file.text()
      signal.throwIfAborted()
      return parse(text)
    },
    async preflight({python,config}) { return command('preflight',{python,config}) },
    async run(_settings,ticket) {
      if (!ticket) throw new Error('请先预检并确认执行范围。')
      return open((await command('run',{ticket})).runId)
    },
    async adopt(path) { return open((await command('adopt',{path})).runId) },
    async list() { return connected ? (await command('list')).runs : [] },
    open,
    cancel: () => command('cancel'),
    async selection() { return connected ? (await command('selection')).selection : null },
    async verifyReference(record,reference) {
      if(!sourceViews.has(record))assertVerified(record)
      if(!reference || reference.runId!==record.runId || reference.projectId!==record.projectId) throw new Error('当前选区已变化，请重新选择。')
      if(reference.kind==='code') {
        const {file,sha256,startLine}=reference.snippet
        if(record.source?.files?.[file]!==sha256) throw new Error('源码版本已变化，请重新核验。')
        const result=await this.source(record,file,startLine)
        if (!sameCodeSelection(result.fullText,reference.snippet)) throw new Error('选区内容与已核验的文件不同，请重新选择。')
      } else if(sourceViews.has(record)) {
        const {file,line}=reference.location || {}
        if(!file || !line)throw new Error('未找到可靠的模块位置，请引用已核验的代码。')
        await this.source(record,file,line)
      } else {
        const {sha256}=await command('open',{runId:record.runId})
        if(!/^[a-f0-9]{64}$/.test(sha256)) throw new Error('记录版本无法核验。')
      }
      signal.throwIfAborted()
    },
    async previewFields(record,callId,file) {
      assertVerified(record)
      if (!file?.size || file.size > recordLimit) throw new Error('原始诊断记录超限或不可用。')
      const original=parse(await file.text())
      if (original.runId !== (record.parentRunId || record.runId) || original.projectId!==record.projectId) {
        throw new Error('本地原始记录与当前工作台运行不一致。')
      }
      return shareCandidates(original,callId)
    },
    async grant(record,field) {
      assertVerified(record)
      const bytes=new TextEncoder().encode(JSON.stringify(field))
      const checksum=await sha256Of(bytes)
      const result=await command('grant',{runId:record.runId,callId:field.callId,kind:field.kind,index:field.index,checksum})
      if (!result.granted) throw new Error('附加授权未生效。')
      return '仅限当前会话下一次读取。已进入会话的内容无法通过撤销收回。'
    },
    async source(record,file,line) {
      const staticView=sourceViews.has(record)
      if(!staticView)assertVerified(record)
      if (!Object.hasOwn(record.source?.files ?? {}, file) || !file.endsWith('.py') || !Number.isSafeInteger(line) || line<1) {
        throw new Error('此位置不在已核实的项目源码中。')
      }
      const location = staticView ? await project('inspectFile',{model:record.runId,file,sha256:record.source.files[file]}) : await command('source',{runId:record.runId,file})
      if (location.path !== file || location.sha256 !== record.source.files[file]) throw new Error('源码版本不一致。')
      return sourceLines(await checkedRead(remote,session,location,signal,8*1024*1024),line)
    },
    async localSource(record,loc,file) {
      if (!file?.size || file.size>8*1024*1024 || !Object.hasOwn(record.source?.files ?? {}, loc.file)) throw new Error('文件过大或记录缺少源码校验依据。')
      const data=await file.arrayBuffer()
      if (await sha256Of(data)!==record.source.files[loc.file]) throw new Error('文件与原运行不一致，请核对原始版本。')
      return sourceLines(new TextDecoder('utf-8',{fatal:true}).decode(data),loc.line)
    },
    async share(record,callId) {
      assertVerified(record)
      if (!Number.isSafeInteger(callId) || callId<1) throw new Error('请先选择一次实际调用。')
      const receipt = await command('select',{runId:record.runId,callId})
      if (receipt.selected!==true) throw new Error('未能绑定当前选区。')
      return '已绑定当前会话。回到对话后，可请 AI 使用 dlstudio_context 查阅该次调用的脱敏摘要。'
    },
    async revoke() {
      const {revoked} = await command('revoke')
      if (!revoked) throw new Error('撤销尚未确认，请检查会话。')
      return '已撤销选区。'
    },
    chat() {
      if (session && ctx.get('uiWorkspace')?.openSession) ctx.get('uiWorkspace').openSession(session)
      else ctx.get('layout')?.selectPanel(null)
    },
    async exportRecord(record) {
      const data = redactRecord(record)
      const url = URL.createObjectURL(new Blob([JSON.stringify(data)], {type:'application/json'}))
      const a = document.createElement('a')
      a.download = `studio-${data.runId}.json`
      a.href = url
      try { a.click() } finally { setTimeout(() => URL.revokeObjectURL(url), 1000) }
    }
  }
}
