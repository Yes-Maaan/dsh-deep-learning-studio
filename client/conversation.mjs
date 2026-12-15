import {studioWorkspaceKey,studioWorkspaceSession} from './workspaces.mjs'
import { studioExperimentPrompt } from './experiment-client.mjs'

// 只持有本面板申请的引用。相同 ID 重新打开后也必须核对绑定对象。
export function retainStudioChat(ctx, sessionId, onReady, onFailure) {
  const ref = ctx.sessions.retain(sessionId, {source:'dlStudio', facets:{conversation:true}})
  let disposed = false
  function close() {
    if (disposed) return
    disposed = true
    ref.release()
  }
  ref.ready.then(binding => {
    if (disposed) return
    if (ref.sessionId !== sessionId || ref.binding !== binding || binding.sessionId !== sessionId ||
        ctx.sessions.binding(sessionId) !== binding || binding.session.getSnapshot().openState !== 'open' ||
        binding.session.getSnapshot().removed) {
      close()
      onFailure()
      return
    }
    onReady(ref)
  }).catch(() => {
    if (disposed) return
    close()
    onFailure()
  })
  return close
}

export function appendStudioDraft(ctx, api, ref, text) {
  const {sessionId} = api.context()
  const binding = ref?.binding
  if (!sessionId) throw new Error(api.t('请先选择项目会话。'))
  if (!binding) throw new Error(api.t('对话尚未就绪，请稍后重试。'))
  if (ref.sessionId !== sessionId || binding.sessionId !== sessionId || ctx.sessions.binding(sessionId) !== binding) {
    throw new Error(api.t('会话已变化，请重新选择引用内容。'))
  }
  const state = binding.session.getSnapshot()
  if (state.sessionId !== sessionId || state.removed || state.openState !== 'open') {
    throw new Error(api.t('会话已关闭或正在重新连接。'))
  }
  if (typeof text !== 'string' || !text.trim()) throw new Error(api.t('请先选择要引用的内容。'))
  const input = ctx.conversation.input
  const editor = input.for(binding.ctx)
  if (editor.state.getSnapshot().phase !== 'plain' || !editor.canInsertReferences()) {
    throw new Error(api.t('输入框正忙或不可编辑，请稍后重试。'))
  }
  const result = input.requestDraftInitialization(binding, {prompt:text, whenDraftExists:'append'})
  if (result !== 'applied') throw new Error(api.t('未能追加引用，原草稿已保留。'))
  return true
}

const studioDivisionReview='请按当前 algorithm-development 技能的“初始化或改造项目时的写入审批”流程，先只读检查项目指令。核对本地唯一源码和本地 Git、远端冻结副本与过程文件、轻量结构化记录回传，以及仅回传通过评价且明确获批晋升的基线权重和最小配置。已有等效条款请说明并跳过。缺失或冲突时先展示项目、目标文件路径、拟写全文或修改差异及影响，保留无关条款。单独询问“是否批准将以上分工规则写入该项目的项目指令？”并等待明确答复。完全访问或整体改造授权不能代替本次批准。拒绝、跳过或未明确同意均不写。目标或内容有实质变化时重新确认。批准写入不授权上传、训练、晋升或回传。'
export const studioSkillPrompt='/algorithm-development 请按随包的实验项目标准 v1 初始化当前新建算法项目。'+studioDivisionReview+'只读核对根目录的实验项目.json、已有代码、配置、测试、Git 和研发目录，结合我补充的目标梳理需求、组件、预设、正式实验、基线和评价方法。保留已有入口，不把模板或预设当成正式实验。先给出最小补齐方案，获批后再修改。不要自动安装依赖、训练、提交或推送。'
export const studioReviewPrompt='/algorithm-development 请对当前已有算法项目做分工规则改造前的检查。'+studioDivisionReview+'本次只检查分工规则，不重建项目，不更改其他文件，不执行 Git 或远程操作。'
export const studioAuditPrompt=[
  '/algorithm-development 请按随包的实验项目标准 v1 对当前项目做整体只读检查，仅给出改造建议。先辨认项目类型。纯数据仓库只查说明和已授权的元数据，按产品和版本列出契约与缺项，改造建议仅面向消费项目，不要求数据仓库补训练入口。',
  '算法项目请盘点项目指令与分工、目录职责、原有入口和实验项目.json，缺少声明时也要检查。核对组件、预设、正式实验的计划版本与各臂、配置来源和覆盖顺序、数据到批次及模型输入输出、可替换实例与共享调用、损失、优化器、调度、训练评价、冻结与历史记录的追溯关系。',
  '列出依据、已满足项、缺项、冲突、待核验项及受影响的实验。区分补充说明和改变计算行为，给出保留原命令、默认设置、未提交工作和历史结果的最小改造差异、风险、验证与回退办法。',
  '本次不写文件，不运行项目，不读样本或权重，不安装依赖、提交、推送、上传或启动作业。后续改造须另获授权，写入项目指令中的分工规则仍须单独展示差异并取得明确批准。'
].join('\n')

export function studioSkillRetry(kind,text) {
  const labels={create:'重试初始化',audit:'重试规范检查',review:'重试分工检查'}
  return {text,retry:kind,label:labels[kind]}
}

export async function prepareStudioSkill(ctx,api,reference,valid,kind='create') {
  const {sessionId,workspace}=api.context()
  if(!sessionId || reference?.sessionId!==sessionId || !valid()) throw new Error('项目会话尚未就绪。')
  const binding=reference.binding
  const project=studioWorkspaceKey(workspace)
  function current(){
    const live=binding?.session.getSnapshot()
    return project&&valid()&&reference.sessionId===sessionId&&binding?.sessionId===sessionId&&reference.binding===binding&&ctx.sessions.binding(sessionId)===binding&&
      live?.sessionId===sessionId&&!live.removed&&live.openState==='open'&&api.context().sessionId===sessionId&&
      studioWorkspaceKey(api.context().workspace)===project&&studioWorkspaceKey(studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)?.path)===project
  }
  if(!['create','review','audit'].includes(kind))throw new Error('目标会话已改变，未写入草稿。')
  let prompt=kind==='create'?studioSkillPrompt:kind==='audit'?studioAuditPrompt:studioReviewPrompt
  const alternate=kind==='review'?null:prompt.replace(/^\/algorithm-development /,'/dlstudio-algorithm-development ')
  const occupied='已有草稿或附件，已保留。请处理后再准备技能草稿。'
  function snapshot(){
    if(!current())throw new Error('目标会话已改变，未写入草稿。')
    const editor=ctx.conversation.input.for(binding.ctx)
    const {phase,draft,draftRev,attachmentIds}=editor.state.getSnapshot()
    if(phase!=='plain'||!editor.canInsertReferences()||typeof draft!=='string'||!Array.isArray(attachmentIds))
      throw new Error('输入框正忙或不可编辑，请稍后重试。')
    if(attachmentIds.length||draft&&draft!==prompt&&draft!==alternate)throw new Error(occupied)
    return {draft,draftRev}
  }
  const before=snapshot()
  let source
  try{
    source=kind==='review'?(await api.skillsAvailable('algorithm-development')?'available':'missing'):await api.algorithmSkill()
  }catch{source='unknown'}
  const now=snapshot()
  if(source==='missing')throw new Error('当前会话没有可用的 algorithm-development 技能，未写入草稿。')
  if(source==='conflict')throw new Error('当前会话使用了同名的其他技能。请在技能预览中核对随包入口的来源后重试。')
  if(source==='alias'&&alternate)prompt=alternate
  else if(source!==(kind==='review'?'available':'bundled'))throw new Error('无法核验 algorithm-development 的来源或版本。请在技能预览中核对，未写入草稿。')
  const route=source==='alias'?'alias':true
  if(now.draft===prompt)return route
  if(now.draft)throw new Error(occupied)
  if(now.draft!==before.draft||now.draftRev!==before.draftRev)throw new Error('输入框内容已变化，请核对草稿后重试。')
  if(!current())throw new Error('目标会话已改变，未写入草稿。')
  const result=ctx.conversation.input.requestDraftInitialization(binding,{prompt,whenDraftExists:'keep'})
  if(result==='preserved')throw new Error(occupied)
  if(result!=='applied')throw new Error('技能草稿未写入，请稍后重试。')
  return route
}

export function studioGraphPrompt(graph,requestId,measured=false,statsGap,reused=false,experiment) {
  const {id,name}=graph||{}
  if(typeof id!=='string'||!/^[a-f0-9]{16}$/.test(id)||
      typeof requestId!=='string'||!/^[a-f0-9]{32}$/.test(requestId))throw new Error('模型入口或本轮编号无效，请重新分析。')
  const label=!experiment&&typeof name==='string'&&/^(?=.{1,40}$)[\p{L}_][\p{L}\p{N}_]*(?: \[[A-Z][A-Z0-9_]{0,15}\])?$/u.test(name)&&
    !/(?:password|api_?key|secret|credential|access_?token|bearer|[a-f0-9]{32})/i.test(name)?`「${name}」`:''
  if(measured===true)return [
    `/dlstudio-model-graph 请用 dlstudio_graph inspect 检查${label||'当前入口'}（model=${id}，compact=true，measurementId=${requestId}）。`,
    (reused?'本轮复用已核验的合成前向记录，未重新运行。':'本轮已完成一次合成前向。')+(statsGap==='complex'?'复数统计缺失。请标明这一限制，保留实测形状，不补造统计值。':''),
    ...experiment?[studioExperimentPrompt(experiment)]:[],
    '先核对 measurement 的调用、模块路径、形状、依赖与覆盖缺口，再结合源码绘制。区分实测与推导，按原端口索引核对同源分叉，禁止按同形猜边。记录失效时请说明，不要另跑前向。',
    `请用同一 revision 和 measurement.shapes 调用 dlstudio_graph display，顶层回传 requestId=${requestId} 和 measured=true，在本会话画布交付总览和必要专题。`
  ].join('\n')
  return [
    `/dlstudio-model-graph 请直接用 dlstudio_graph inspect 检查当前入口${label}（model=${id}，compact=true），沿用本轮 revision。`,
    '按真实配置推荐小尺寸输入，保留多输入、多输出和汇合。区分张量与控制参数，核对同源分叉。详细数据流用 portShapes 按原序号补缺。静态分析，无需代运行。',
    `入口和版本一致时，先用一次 dlstudio_graph display 在会话画布交付简图和必要的局部专题，顶层原样回传 requestId=${requestId}。默认简短确认，不逐层复述。`
  ].join('\n')
}

export async function prepareStudioGraphDraft(ctx,api,ref,{graph,requestId,append=false,valid,measured=false,statsGap,reused,experiment}) {
  const prompt=studioGraphPrompt(graph,requestId,measured,statsGap,reused,experiment)
  const {sessionId,workspace}=api.context(),binding=ref?.binding
  function snapshot(){
    const current=api.context()
    if(!sessionId||!binding||!valid()||current.sessionId!==sessionId||current.workspace!==workspace||
        ref.sessionId!==sessionId||ref.binding!==binding||binding.sessionId!==sessionId||ctx.sessions.binding(sessionId)!==binding){
      throw new Error('会话或分析目标已改变，请重新选择。')
    }
    const state=binding.session.getSnapshot()
    if(state.sessionId!==sessionId||state.removed||state.openState!=='open')throw new Error('会话已关闭或正在重新连接。')
    try{
      const editor=ctx.conversation.input.for(binding.ctx)
      const {phase,draft,draftRev,attachmentIds}=editor.state.getSnapshot()
      if(phase==='plain'&&editor.canInsertReferences()&&typeof draft==='string'&&Array.isArray(attachmentIds)){
        return {draft,draftRev,ids:[...attachmentIds]}
      }
    }catch{throw new Error('原生输入框尚未就绪，请稍后重试。')}
    throw new Error('输入框正忙或不可编辑，请稍后重试。')
  }
  const before=snapshot()
  let available
  try{available=await api.skillsAvailable('dlstudio-model-graph')}
  catch{throw new Error('暂时无法核对当前会话的技能，请重试。')}
  const now=snapshot()
  if(!available)throw new Error('当前会话没有可用的 dlstudio-model-graph 技能，请重试或切换到程序直出。')
  const references=Array.from(now.draft.matchAll(/\b(requestId|measurementId)=([a-f0-9]{32})\b/g))
  if(now.draft.includes('/dlstudio-model-graph')&&references.some(([,key,id])=>id!==requestId||key==='measurementId'&&!measured)){
    throw new Error('输入框有其他轮次的绘图请求。已保留文字和附件，请移除旧绘图指令后重试准备草稿。')
  }
  if(references.some(([,key,id])=>key==='requestId'&&id===requestId)){
    if(measured&&!now.draft.includes(`measurementId=${requestId}`))throw new Error('草稿中缺少本轮实测关联。请移除旧绘图指令后重试准备草稿。')
    return {status:'existing'}
  }
  if(append!==true&&(now.draft.length||now.ids.length))return {status:'occupied'}
  if(now.draftRev!==before.draftRev||now.draft!==before.draft||now.ids.length!==before.ids.length||
      now.ids.some((id,i)=>id!==before.ids[i]))throw new Error('输入框内容已变化，请核对草稿后重试。')
  let result
  try{result=ctx.conversation.input.requestDraftInitialization(binding,{prompt,whenDraftExists:append===true?'append':'keep'})}
  catch{throw new Error('会话输入框已变化，请核对草稿后重试。')}
  if(result==='applied')return {status:'applied'}
  if(result==='preserved')return {status:'occupied'}
  throw new Error('未能写入分析草稿，请检查输入框后重试。')
}

// The Host may acknowledge through the Inbox before the RPC returns. A timeout
// ends our wait only. Never abandon an echo once prompt has been invoked.
async function queueStudioHelp(session,text,current) {
  const controller=new AbortController()
  let accept,handle,timer
  const accepted=new Promise(resolve=>{accept=()=>resolve('accepted')})
  try{
    handle=session.beginSubmission({mode:'queue',text,attachments:[],onAccept:accept})
    if(typeof handle?.requestId!=='string'||!handle.requestId||!current())throw new Error()
  }catch{
    try{handle?.abandon()}catch{}
    throw new Error('无法准备求助消息，请核对当前会话。')
  }
  try{
    const timeout=new Promise(resolve=>{timer=setTimeout(()=>{
      resolve('unknown')
      controller.abort()
    },30000)})
    const receipt=session.prompt([{type:'text',text}],'queue',controller.signal,handle.requestId).then(result=>{
      if(result?.ok===true&&result.value?.accepted===true)return 'accepted'
      // RemoteResult also wraps transport errors, so ok:false alone is inconclusive.
      if(result?.ok===false&&['session/agent-busy','session/writer-held','session/migration-required',
        'session/model-unavailable','session/conflict'].includes(result.error?.code))return 'rejected'
      return 'unknown'
    })
    const status=await Promise.race([accepted,receipt,timeout])
    return current()?status:'unknown'
  }catch{return 'unknown'}
  finally{clearTimeout(timer)}
}

function studioHelpTransport(ctx,api,target,valid) {
  const {sessionId,workspace}=api.context()
  const clicks=new WeakSet(),submitted=new Set()
  let busy=false,confirmation
  return async function forwardHelp({text,id,action,valid:currentRound,event}) {
    const click=event?.nativeEvent??event
    if(click?.type!=='click'||click.isTrusted!==true||click.detail>1||clicks.has(click)||
       (typeof MouseEvent!=='undefined'&&!(click instanceof MouseEvent))||
       !['send','draft','append'].includes(action)||typeof id!=='string'||!/^[a-f0-9]{32}$/.test(id)||
       typeof text!=='string'||!text.startsWith('请排查')||text.length>3600){
      throw new Error('请核对本次诊断预览后点击对应按钮。')
    }
    clicks.add(click)
    if(busy||submitted.has(id))throw new Error('已处理本次求助，请先核对会话记录。')
    busy=true
    try{
      const ref=target()
      let binding,session
      try{binding=ref.binding;session=binding.session}
      catch{throw new Error('当前会话尚未就绪，请重新核对。')}
      function current(){
        try{
          if(currentRound()!==true||!valid(ref))return false
          const context=api.context(),state=session.getSnapshot()
          return ref.sessionId===sessionId&&ref.binding===binding&&session.sessionId===sessionId&&
            binding.session===session&&binding.sessionId===sessionId&&ctx.sessions.binding(sessionId)===binding&&
            context.sessionId===sessionId&&context.workspace===workspace&&!!workspace&&
            !!studioWorkspaceKey(workspace)&&studioWorkspaceKey(studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)?.path)===studioWorkspaceKey(workspace)&&
            state.sessionId===sessionId&&!state.removed&&state.openState==='open'
        }catch{return false}
      }
      if(!current())throw new Error('会话、项目或本次诊断已变化，请重新核对。')
      if(action==='send'){
        confirmation=null
        const status=await queueStudioHelp(session,text,current)
        if(status==='rejected')throw new Error('当前会话拒绝接收求助，请检查会话状态。')
        submitted.add(id)
        return {status}
      }
      try{
        const input=ctx.conversation.input,editor=input.for(binding.ctx)
        const {draft,phase,attachmentIds,draftRev}=editor.state.getSnapshot()
        if(phase!=='plain'||!editor.canInsertReferences()||typeof draft!=='string'||!Array.isArray(attachmentIds))throw new Error()
        if(draft.includes(text))return {status:'existing'}
        const prior=confirmation
        confirmation=null
        const append=action==='append'&&prior?.ref===ref&&prior.id===id&&prior.text===text&&
          prior.rev===draftRev&&prior.ids.length===attachmentIds.length&&prior.ids.every((item,i)=>item===attachmentIds[i])
        if(!append&&(draft.length||attachmentIds.length)){
          confirmation={ref,id,text,rev:draftRev,ids:[...attachmentIds]}
          return {status:'occupied'}
        }
        if(!current())throw new Error()
        const result=input.requestDraftInitialization(binding,{prompt:text,whenDraftExists:append?'append':'keep'})
        if(result==='applied')return {status:'applied'}
        if(result==='preserved')return {status:'occupied'}
      }catch{}
      throw new Error('无法写入求助草稿，请核对当前会话输入框。')
    }finally{busy=false}
  }
}

// The original conversation owns the editor, attachments and draft throughout.
export function studioChatBinding(ctx,api,tabs) {
  let active = null, retry
  const sessionId=api.context().sessionId
  const valid=ref=>!!ref && ref===active && tabs.mounted()===sessionId
  api.forwardHelp=studioHelpTransport(ctx,api,()=>active,valid)
  api.appendDraft = text => appendStudioDraft(ctx,api,valid(active)?active:null,text)
  api.prepareGraphDraft = options=>{
    const target=active
    return prepareStudioGraphDraft(ctx,api,target,{...options,valid:()=>valid(target)&&options.valid()})
  }
  api.prepareSkill = async kind=>{
    if(!active&&retry&&tabs.mounted()===sessionId)await retry()
    const target=active
    return prepareStudioSkill(ctx,api,target,()=>valid(target),kind)
  }
  return {
    attach(){
      let release,finish,waiting
      function connect(first=false){
        if(finish)return waiting
        release?.()
        waiting=new Promise(resolve=>{finish=()=>{finish=null;resolve()}})
        const failed=()=>{active=null;finish?.();api.onChatFailure?.()}
        try{
          release=retainStudioChat(ctx,sessionId,ref=>{
            finish?.()
            if(tabs.mounted()!==sessionId)return
            active=ref
            if(first)api.onChatReady?.()
          },failed)
        }catch{failed()}
        return waiting
      }
      retry=connect
      connect(true)
      return ()=>{retry=null;active=null;finish?.();release?.()}
    }
  }
}
