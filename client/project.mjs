import { observedEdges } from '../plugin/core/shape-flow.js'
import { studioSourceLocations } from './source-index.mjs'
import { useStudioDebug, studioDebugKey } from './debug.mjs'
import { studioAnalysisPreferences, studioAnalysisRound, studioAnalysisMatch, studioAnalysisView, studioAnalysisResume, studioRunSummary, studioDraftOptions, studioRetryForward, studioMeasuredRound, studioReuseRequest, studioResumeMeasurement } from './analysis.mjs'
import { createStudioFailureCard, studioFailureReport, studioFailurePoint } from './failure.mjs'
import { studioRecoverFields } from './recovery.mjs'
import { createExperimentPicker, studioApplyExperiment, studioExperimentLabel, studioExperimentNavigate, studioExperimentNotice, studioExperimentRoute, studioExperimentScale, studioExperimentSource, studioNeedsExperiment } from './experiment-client.mjs'

// Source views have no event stream. Never feed a static node into the inference
// receipt, selection or raw-data grant operations.
export function studioStaticReference(record,node) {
  if(!record?.static || !node?.m) return null
  const m=node.m, {location}=studioSourceLocations(m,node), sha=record.source.files?.[location?.file]
  if(!location || typeof sha!=='string') return null
  const title=`${m.path || m.type} · ${location.file} · L${location.line}`
  const scope=node.conditional?'条件路径':node.functionalSite?'参数引用':m.external?'外部声明':'源码结构'
  return {kind:'sourceModule',title,location,runId:record.runId,projectId:record.projectId,
    text:`${scope} · ${m.type} · ${title}\n文件 SHA-256 ${sha.slice(0,12)}。这是静态源码节点，尚未实测运行路径或张量形状。`}
}

// Use call membership instead of a common textual prefix. A shared module may
// have aliases and be called both inside and outside the selected invocation.
export function studioTreeScope(ix,scopeId){
  const scope=ix.calls.get(scopeId)
  if(!scope)return null
  const children=new Map(),members=new Set(),calls=new Set(),queue=[scope]
  for(const c of ix.calls.values()){
    if(!children.has(c.parent))children.set(c.parent,[])
    children.get(c.parent).push(c)
  }
  for(const c of queue){
    if(calls.has(c.id))continue
    calls.add(c.id);if(c.m)members.add(c.m)
    for(const child of children.get(c.id)||[])queue.push(child)
  }
  return {members,calls,root:scope.m}
}

export function studioDrawingTarget(list,requested,preferDrawing){
  const pick=id=>list.models.find(m=>m.id===id)?.id
  return (preferDrawing && pick(list.drawing?.model)) || pick(requested) || list.models[0]?.id || ''
}

export function studioAnalysisTarget(list,requested,saved,intent){
  const resume=intent==='resume'&&!requested
  if(resume&&list.pendingMeasurementModel&&list.models.some(m=>m.id===list.pendingMeasurementModel))return list.pendingMeasurementModel
  const prefer=intent==='incoming'||(resume&&(!saved||list.drawing&&list.drawing.id!==saved.displayId))
  return studioDrawingTarget(list,requested||saved?.model,prefer)
}

export function studioMeasurementSelection(rows,id){
  return rows.find(row=>row.runId===id)||rows.find(row=>!row.reason&&!row.legacy)||rows.find(row=>!row.reason)||rows[0]
}

export function studioMoreMeasurements(previous,page){
  if(page.head!==previous.head||page.notice&&!page.rows.length)throw Error(page.notice||'当前提交已改变，请刷新列表。')
  const rows=new Map(previous.rows.map(row=>[row.runId,row]))
  for(const row of page.rows)rows.set(row.runId,row)
  return {...page,rows:[...rows.values()]}
}

export function studioMeasurementLabel(row){
  const at=new Date(row.createdAt)
  return [row.reason?'不可用':row.legacy?'待核验':'候选',Number.isNaN(at.getTime())?'时间未知':at.toLocaleString(),
    row.legacy?'运行时提交未知':(row.adopted?'首次核验 ':'')+row.head.slice(0,10),row.experiment&&studioExperimentLabel(row.experiment),row.config&&`设置 ${row.config.slice(0,10)}`,row.runId.slice(0,8),row.summary].filter(Boolean).join(' · ')
}

// Reuse the overview drawing language for measured calls. The record supplies
// identities, dimensions and dependencies. No static arithmetic runs here.
export function studioReplayOverview(record,ix){
  if(!ix.calls.size||ix.calls.size>10000)return null
  const nodes=[],flow={nodes:{},gaps:[]},children=new Map()
  const ports=rows=>(rows||[]).map(t=>({name:t.path,shape:t.shape,evidence:'measured'}))
  for(const c of ix.calls.values()){
    if(!children.has(c.parent))children.set(c.parent,[])
    children.get(c.parent).push(c)
    const row=flow.nodes[c.id]={inputs:ports(c.inputs),outputs:ports(c.outputs)}
    nodes.push({id:c.id,parent:c.parent??null,path:c.m?.path||'',type:c.m?.type||'模块',
      inputs:row.inputs.map(p=>p.name),outputs:row.outputs.map(p=>p.name),source:c.source||c.m?.source})
  }
  if(nodes.filter(n=>n.parent==null).length!==1)return null
  for(const node of nodes){
    if(!children.has(node.id))continue
    const calls=children.get(node.id)
    node.portEdges=observedEdges(ix.calls.get(node.id),calls,msg=>{if(flow.gaps.length<64)flow.gaps.push(msg)})
    node.inRefs=node.portEdges.filter(e=>e.from===node.id&&e.to!==node.id).map(e=>[e.fromPort,e.to])
    node.outRefs=node.portEdges.filter(e=>e.to===node.id&&e.from!==node.id).map(e=>[e.toPort,e.from])
  }
  return {graph:{id:record.runId,revision:record.runId,name:nodes[0].type,nodes,edges:record.edges},flow}
}

// A form in progress, a previous selection or a historical replay is not
// evidence of which experiment produced the current view.
export function studioTrainingContext(graph,round,record){
  if(!graph?.id||!graph.revision)return null
  const runId=record?.runId||''
  const experiment=runId&&runId===round.runId?round.experiment??null:null
  return {model:graph.id,revision:graph.revision,experiment,runId}
}

export function createProjectViews(React,api,{Tree,Architecture,Source,Resize}) {
  const {createElement:h,useState:state,useEffect:effect,useRef:ref}=React
  const {t}=api
  const div=(name,...items)=>h('div',{className:`dls-${name}`},...items)
  const btn=(label,onClick,options)=>h('button',{type:'button',onClick,...options},t(label))
  const note=message=>h('small',null,t(message))
  const textOf=e=>String(e?.message || e)
  const Forward=createForward(React,api)
  const ExperimentPicker=createExperimentPicker(React,api)
  const FailureCard=createStudioFailureCard(React,api)
  const Overview=createStudioOverview(React,api)

  function DiagramExport({graph,shapes,runId,disabled=false,initialTopic=0}) {
    const [receipt,saved]=state(null), [pending,wait]=state(false), [error,report]=state('')
    async function action(){
      if(pending)return
      wait(true);report('')
      try{
        saved(await api.exportGraph(graph,{shapes,runId,initialTopic}))
      }catch(e){report(textOf(e))}
      finally{wait(false)}
    }
    return div('diagram-export',btn(runId?'导出含实测形状的图解':'导出图解',action,{disabled:pending||disabled,
      title:t('在本会话的 .dlstudio 目录另存当前完整图解，保留已有文件')}),
      pending && h('progress',{'aria-label':t('正在处理结构图')}),
      receipt?btn('查看已导出文件',async()=>{try{await api.showDiagram(receipt.path)}catch(e){report(textOf(e))}},
        {title:receipt.path,disabled:pending||disabled}):runId&&note(`本次合成前向 ${runId.slice(0,8)} · 只含形状，不含张量值。`),
      (receipt||graph.drawing?.topics?.length>0)&&note(`${receipt?'已导出 ':''}全网 + ${receipt?.topics??graph.drawing?.topics.length??0} 个专题`),
      error&&h('span',{role:'alert'},error))
  }

  function SourceGraph({view,visible,setReference,shapes,topic,onTopic,debug,withMeasurement,training}) {
    const {ix,record,graph}=view
    const [active,setActive]=state(graph.nodes[0].id),[source,code]=state(false)
    const [sourceLocation,setSourceLocation]=state(null)
    const [tree,toggle]=state(false),[width,resize]=state(210)
    const [detail,mode]=state(false),[overviewScope,openGroup]=state(null)
    const trail=React.useMemo(()=>({topic:0,steps:new Map()}),[graph])
    const [entryScope,openDetail]=state(null)
    const [locate,focus]=state(0)
    const [scopeId,setScopeId]=state(null)
    effect(()=>{
      if(debug?.active||debug?.detailToken){mode(true);code(false);setReference(null)}
    },[debug?.active,debug?.detailToken,debug?.status==='paused'&&debug.current?.seq])
    const current=ix.calls.get(active),m=current?.m
    React.useLayoutEffect(()=>{debug?.selectModule(active)},[active,debug?.selectModule])
    const select=id=>{
      if(!ix.calls.has(id))return
      if(id!==active)setSourceLocation(null)
      setActive(id); setReference(source ? null : studioStaticReference(record,ix.calls.get(id)))
    }
    const pick=item=>{
      select(item.id);focus(n=>n+1)
      if(detail)return
      onTopic(0)
      const call=ix.calls.get(item.id)
      const scope=graph.nodes.some(n=>n.parent===item.id)?item.id:call?.parent
      openGroup(scope===graph.nodes[0].id?null:scope??null)
    }
    const showDetail=id=>{
      const scope=id===graph.nodes[0].id?null:id
      if(id!=null && ix.calls.has(id))setActive(id)
      openDetail(scope);setScopeId(scope);mode(true);code(false);setReference(null)
    }
    const showSource=id=>{if(ix.calls.has(id))setActive(id);if(!source||active!==id)setSourceLocation(null);code(true);setReference(null)}
    const target=studioSourceLocations(m,current)
    const location=source&&sourceLocation||target.location
    return div('review',div('bar',btn('模块层级',()=>toggle(!tree),{'aria-pressed':tree}),
      div('tabs',btn('简图',()=>{code(false);mode(false);setReference(null)},{'aria-pressed':!source&&!detail,disabled:!!debug?.active}),
        btn('详细数据流',()=>detail?code(false):showDetail(topic?active:overviewScope??graph.nodes[0].id),{'aria-pressed':!source&&detail}),
        btn('源码',()=>showSource(active),{'aria-pressed':source})),
      h('small',{className:'dls-position',title:location?.file},location?`#${active} · ${location.file} · L${location.line}`:
        target.sites.length>1?`#${active} · ${target.sites.length} ${t('处候选位置')}`:t('位置未解析'))),
      h('div',{className:'dls-panes',style:{'--dls-left':width+'px'}},
        tree && h(Tree,{ix,current:m,select:pick,scopeId:detail?scopeId:overviewScope}),tree && h(Resize,{side:'left',set:resize}),
        div('center',h('div',{className:'dls-model-stage',hidden:source},
          detail?h(api.panelBoundary,{key:'detail'},h(Architecture,{record,ix,shapes,topic,debug,training,topicStep:trail.steps.get(graph.drawing?.topics?.[topic-1]),initialScope:entryScope,selected:active,select,active:visible&&!source,locateToken:locate,
            onScope:setScopeId,onSource:()=>showSource()})):
            h(api.panelBoundary,{key:'summary'},h(Overview,{graph,shapes,topic,onTopic,trail,display:graph.drawing,selected:active,
              active:visible&&!source,scopeId:overviewScope,onScope:openGroup,select,onDetail:showDetail,onSource:showSource}))),
          source && h(api.panelBoundary,null,h(Source,{record,ix,m,call:current,select:pick,go:select,trusted:true,onLocation:setSourceLocation,
            onSelection:snippet=>setReference(studioCodeReference(record,snippet))})))),
      div('static-status',h('span',null,t(detail&&debug?.current?'源码结构 · 已标注本次实测':topic&&withMeasurement?'会话图解 · 可对照本次实测':topic?'会话图解 · 非实测':'源码分析 · 非实测')),h('span',null,`${record.modules.length} ${t('个源码节点')} · ${record.edges.length} ${t('条依赖')}`),
        h('span',null,debug?.active?t('只在模块的实际输入和输出处暂停。'):detail&&debug?.current?t('带实测标记的端口来自本次调试。'):current?.conditional?t('条件路径 · 执行情况待实测'):current?.functionalSite?t('通过函数引用参数'):m?.external?`${t('外部声明')} · ${m.external}`:t('需要重绘时，在会话输入 /dlstudio-model-graph 和具体需求。'))))
  }

  function MethodPicker({graph,disabled,program,ai,existing,armed,candidate}){
    const option=(icon,title,copy,action,fn)=>h('button',{type:'button',className:'dls-method',onClick:fn,disabled,'aria-label':armed?`${t(title)} · ${t(action)}`:t(title)},
      h('svg',{width:40,height:40,viewBox:'0 0 40 40',fill:'none',stroke:'currentColor',strokeWidth:1.7,strokeLinejoin:'round',strokeLinecap:'round','aria-hidden':true},
        h('path',{d:icon})),h('strong',null,t(title)),h('span',null,t(copy)),h('em',null,t(action),'　→'))
    return div('method-picker',h('small',null,t('模型结构分析')),h('h2',null,t('选择分析方式')),
      h('p',null,t('当前入口'), '　',h('code',null,graph.name)),
      div('method-options',
        option('M5 5h12v9H5zM5 26h12v9H5zM23 15h12v10H23zM11 14v6h12M11 26v-6',
          '程序直出','本地解析源码与配置，直接查看结构、推荐形状和数据流。无需发送消息。',armed?'按预约运行一次':'查看程序分析',program),
        option('M6 7h22v7M6 7v21h5v6l8-6h6M29 13l2.8 7.2L39 23l-7.2 2.8L29 33l-2.8-7.2L19 23l7.2-2.8zM12 14h8M12 20h3',
          'AI + Skill','按实验配置分析、复用项目实测或自定义输入。绘图草稿由你编辑和发送。',armed?'按预约运行一次':'选择分析输入',ai)),
      div('method-footer',h('span',null,t(armed?'已预约本次前向。选择分析方式后，预检仍有效时运行一次。':'仅在你授权后运行。也可在 AI + Skill 中选择仅按源码分析。')),
        graph.drawing&&btn('查看已有会话图解',existing,{disabled})))
  }

  function RunStatus({record,measured,switchTo}){
    const info=React.useMemo(()=>studioRunSummary(record),[record])
    return h('div',{className:'dls-result-line'},
      div('tabs',btn('本次实测',()=>switchTo(true),{'aria-pressed':measured}),btn('原分析',()=>switchTo(false),{'aria-pressed':!measured})),
      h('strong',{className:info.complete?'dls-good':'dls-alert'},t(info.complete?'前向完成':info.complexGap?'前向已返回 · 复数统计缺失':record.status==='failed'?'前向失败':'采集不完整')),
      h('code',{title:record.runId},record.runId.slice(0,8)),
      h('code',{className:'dls-sample-shapes'},info.input||t('输入未采集'),' → ',info.output||t('输出未采集')),
      h('details',null,h('summary',null,`${info.modules} 个模块 · ${info.calls} 次调用`),
        h('p',null,`本次输入中额外复用 ${info.reused} 次。只按调用和张量身份连线，未经过或未采集的分支请对照原分析。`),
        info.unobserved.length>0&&h('p',null,`本次未覆盖或未采集的已注册模块（${info.unobserved.length}）　${info.unobserved.slice(0,40).join('、')}${info.unobserved.length>40?'…':''}`),
        (record.warnings||[]).slice(0,6).map((msg,i)=>h('p',{key:i},msg))),
      record.error&&h('span',{role:'alert'},record.error))
  }

  function ProjectModels({visible,modelPane,setReference,onRecord,renderMeasured,diagnose,forwardBusy,onPending}) {
    const [catalog,models]=state(null),[view,publish]=state(null),[loading,wait]=state(''),[error,report]=state('')
    const [python,interpreter]=state(''),[choice,choose]=state(api.binding.model || '')
    const [manual,advanced]=state(false)
    const [shapes,fill]=state([]),[observed,latest]=state(null),[measured,showMeasured]=state(false)
    const [round,change]=state(()=>studioAnalysisRound()),[armed,onArmed]=state(false)
    const [draft,setDraft]=state(''),[draftError,failDraft]=state('')
    const [topic,onTopic]=state(0),[incoming,queue]=state(null),[notice,announce]=state('')
    const [dirty,onDirty]=state(false)
    const [history,setHistory]=state({rows:[]}),[selection,selectRun]=state(''),[reviewInputs,review]=state(false)
    const [checking,setChecking]=state(''),operation=ref(null),presence=ref(0)
    const [reuseError,failReuse]=state('')
    const [configs,setConfigs]=state(null)
    const [scaleReview,confirmScale]=state(null)
    const candidate=studioMeasurementSelection(history.rows,selection)
    const [incident,problem]=state(null),[helpBusy,setHelpBusy]=state(false),[restoring,restoreBusy]=state(false)
    const fields=ref(null),recovery=ref(null),handledDebug=ref(null),recovering=ref(null)
    const handled=ref(''),checkRef=ref(null),prefs=ref(null),writing=ref(false),adopting=ref(null)
    const token=ref(0),started=ref(false),foreground=ref(false)
    const choosing=round.phase==='choice',waiting=round.phase==='waiting',graph=view?.graph
    const picking=round.phase==='experiment',reusing=round.phase==='reuse',preparing=round.phase==='forward'||reusing||picking,drafting=round.phase==='draft',handover=drafting||waiting
    const plan=round.plan,entry=graph?.nodes[0]?.signature?.entry
    const needsConfig=studioNeedsExperiment(catalog,graph,plan)
    const showingRun=!!(measured&&observed&&!choosing&&!preparing)
    const training=studioTrainingContext(graph,round,observed)
    const binding=round.runId?round.requestId:null
    const revoke=React.useCallback(id=>{
      const key=token.current
      if(id)api.revokeMeasurement(id).catch(e=>{if(started.current&&key===token.current)announce(`撤销未确认，请重新核验。${textOf(e)}`)})
    },[])
    const invalidate=React.useCallback(()=>{
      latest(null);showMeasured(false)
      // Keep the editor key stable so the change that releases the binding is preserved.
      change(current=>current.runId||current.stopped?{...studioAnalysisRound(current.phase,current.mode),editorId:current.editorId||current.requestId}:current)
    },[])
    const enabled=!!graph&&!needsConfig&&!choosing&&!preparing&&!handover&&!!graph.nodes[0]?.signature?.entry
    const debug=useStudioDebug(React,api,graph,enabled,visible&&modelPane,!!loading||forwardBusy||armed||!!incoming||helpBusy||restoring||!!checking,onPending,
      ()=>{revoke(binding);invalidate();setReference(null);onDirty(true);problem(null)},record=>{latest(record);onDirty(false);showMeasured(false)})
    const busy=!!loading||forwardBusy||debug.active||draft==='writing'||helpBusy||restoring||!!checking
    const clearResult=()=>{revoke(binding);invalidate();debug.dismiss();announce('')}
    React.useLayoutEffect(()=>{
      const leave=()=>{presence.current++;if(writing.current){writing.current=false;setDraft('paused')}}
      const hide=()=>{if(document.hidden)leave()}
      document.addEventListener('visibilitychange',hide)
      if(!visible||!modelPane)leave()
      return ()=>{presence.current++;document.removeEventListener('visibilitychange',hide)}
    },[visible,modelPane])
    React.useLayoutEffect(()=>{
      foreground.current=visible
      return ()=>{foreground.current=false}
    },[visible])
    React.useLayoutEffect(()=>{
      if(recovering.current&&(!visible||!modelPane||incoming)){
        token.current++;recovering.current=null;restoreBusy(false)
        announce('已停止重载，没有执行前向。请回到原入口重新核对。')
      }
    },[visible,modelPane,incoming])
    function reset(next){
      change(next);onArmed(false);setDraft('');failDraft('');announce('');setReference(null)
      failReuse('')
      writing.current=false;adopting.current=null;problem(null);recovery.current=null
    }
    function failure(info){
      const input=fields.current?.snapshot()
      if(!graph||!input)return
      const report=studioFailureReport(graph,{inputs:input.inputs,...info})
      problem({id:studioAnalysisRound().requestId,report,graph,form:input.form})
      onDirty(true)
    }
    effect(()=>{
      if(!enabled||debug.status!=='failed'||!debug.id||debug.id===handledDebug.current)return
      handledDebug.current=debug.id
      failure({phase:'debug',message:debug.error,record:observed?.status==='failed'?observed:null})
    },[enabled,debug.status,debug.id,observed])
    function editFailure(){
      if(busy||incoming)return
      showMeasured(false);debug.dismiss();setReference(null);fields.current?.edit()
    }
    // Only a user action can move the form to a new source snapshot. A chat
    // response never dispatches a refresh, runs a model or consumes a ticket.
    async function recover(action){
      if(busy||incoming||recovering.current||!visible||!modelPane||document.hidden||!graph)return
      const previous=fields.current?.snapshot().form||incident?.form
      if(!previous)return
      const key=++token.current
      recovering.current=key;restoreBusy(true);announce('正在核对原入口与修正后的源码…')
      const valid=()=>key===token.current&&foreground.current&&!document.hidden&&api.modelPaneActive?.()===true
      fields.current?.release()
      try{
        const found=await api.recoverForward(graph,python.trim(),valid)
        if(!valid()||!found)return
        const {view:next,catalog:list}=found,g=next.graph
        const settings=studioRecoverFields(previous,g.nodes[0].signature)
        const debugMode=action==='debug',ai=preparing||!!round.returnToAI
        const nextRound=studioAnalysisRound(debugMode?'ready':ai?'forward':round.mode?'ready':'choice',debugMode?'program':ai?'ai':round.mode)
        nextRound.recovered=true
        if(ai&&plan)nextRound.plan=plan
        if(debugMode&&ai)nextRound.returnToAI=true
        const point=debugMode&&graph.revision===g.revision?studioFailurePoint(g,incident?.report.call):null
        revoke(binding);reset(nextRound);invalidate();debug.dismiss();models(list);choose(g.id);publish(next);fill([]);onTopic(0);onDirty(true)
        setHistory({rows:[]});selectRun('')
        handled.current=g.drawing?.id||list.drawing?.id||''
        recovery.current={key:nextRound.requestId,settings,debugMode,point}
        announce([settings.notice,debugMode?(point?'已准备异常模块的输入断点。':'将从模型入口单步调试。'):'已重新加载同一入口。',
          settings.needsReview?'请先核对输入设置。':'预检后仍需你确认一次。'].filter(Boolean).join(' '))
      }catch(e){if(key===token.current)announce(valid()?textOf(e):'重载已中止。请返回原入口再点“修正后继续”。')}
      finally{
        if(recovering.current===key){recovering.current=null;restoreBusy(false)}
      }
    }
    effect(()=>{
      const restored=recovery.current
      if(!restored||restored.key!==round.requestId||restoring||!visible||!modelPane||!fields.current)return
      recovery.current=null
      if(restored.debugMode){
        debug.setBreakpoints(restored.point?[restored.point]:[])
        debug.preferEntry(!restored.point);debug.enterDetail()
      }
      fields.current.prepare(!restored.settings.needsReview&&(!round.plan||restored.debugMode))
    },[round.requestId,restoring,visible,modelPane])
    const start=async (requested,scan,intent='resume')=>{
      if(forwardBusy||writing.current||helpBusy||recovering.current||operation.current)return
      const ticket=++token.current
      if(requested!==graph?.id||intent==='incoming')revoke(binding)
      setHistory({rows:[]});selectRun('');review(false);setConfigs(null)
      reset(studioAnalysisRound());fill([]);invalidate();queue(null);onDirty(false)
      const alive=()=>ticket===token.current
      setReference(null);publish(null);onRecord(null);report('');wait(t('正在扫描 Python 源码…'))
      try {
        const list=scan?await api.scan(python.trim()):catalog
        if(!alive())return
        models(list)
        let storage
        try{storage=globalThis.localStorage}catch{}
        prefs.current=studioAnalysisPreferences(storage,api.context().sessionId,list.projectId)
        const saved=intent==='resume'?prefs.current.load():null
        handled.current=list.drawing?.id||''
        const id=studioAnalysisTarget(list,requested,saved,intent)
        choose(id||'')
        if(!id)return
        wait(t('正在核对入口和输入约束…'))
        const next=await api.structure(id,python.trim())
        if(!alive())return
        const g=next.graph,drawing=g.drawing
        let message=g.drawingNotice||list.drawingNotice||''
        let restore=studioAnalysisResume(saved,g,intent)
        const mode=restore.round.mode
        if(drawing)handled.current=drawing.id
        if(mode==='ai'&&drawing?.shapes?.length)fill(drawing.shapes)
        if(mode==='ai'&&!drawing&&!message)message='尚无匹配的会话图解，当前显示源码预览。可以重新准备提示词。'
        const result=await api.measurementList(g).catch(e=>({rows:[],notice:textOf(e)}))
        if(!alive())return
        setHistory(result)
        if(result.notice&&mode)message=result.notice
        if(result.active&&intent!=='incoming'){
          try{
            const record=await api.restoreMeasured(g,result.active.runId)
            if(!alive())return
            restore=studioResumeMeasurement(g,result.active,record,saved)
            latest(record);showMeasured(restore.measured);fill(restore.round.shapes);selectRun(record.runId)
            message=result.notice||g.drawingNotice||''
          }catch(e){
            restore=studioAnalysisResume(null,g,'choose')
            message=`${textOf(e)} 请重新核验项目实测。`
          }
        }else if(restore.restoreId){
          try{
            const record=await api.restoreMeasured(g,restore.restoreId)
            if(!alive())return
            latest(record);showMeasured(restore.measured)
          }catch(e){message=`${textOf(e)} 请重新核验项目实测。`}
        }
        if(!alive())return
        change(restore.round);onTopic(restore.topic);announce(message)
        publish(next);advanced(false)
      } catch(e) { if(alive()){report(textOf(e));advanced(true)} }
      finally {if(alive())wait('')}
    }
    effect(()=>{
      if(!view||choosing||preparing||loading)return
      prefs.current?.save({mode:round.mode,model:graph.id,revision:graph.revision,displayId:handover?(graph.drawing?.id||catalog?.drawing?.id):graph.drawing?.id,
        topic,runId:observed?.runId,measured:showingRun})
    },[view,round.mode,choosing,preparing,handover,loading,topic,observed,showingRun])
    effect(()=>{onRecord(showingRun?observed:view?.record||null)},[view,observed,showingRun,onRecord])
    function switchMode(){
      if(busy)return
      token.current++;revoke(binding)
      prefs.current?.reset()
      fields.current?.discardPreview()
      reset({...studioAnalysisRound(),editorId:round.editorId||round.requestId});invalidate();onTopic(0);fill([])
      checkMeasurement(false)
    }
    function useProgram(){
      if(busy||!choosing||incoming)return
      onTopic(0);announce('');setDraft('');failDraft('');showMeasured(false)
      change({...round,mode:'program',phase:'ready'})
    }
    function route(destination){
      if(busy||incoming||armed)return
      confirmScale(null)
      fields.current?.discardPreview();review(!!fields.current?.snapshot().edited)
      announce('');failReuse('');problem(null)
      change(studioExperimentNavigate(round,destination))
    }
    async function useAI(refreshConfigs=false){
      if(busy||incoming||operation.current)return
      onTopic(0);announce('');invalidate()
      if(armed){change({...round,mode:'ai',phase:'forward'});return}
      const key=++token.current,here=presence.current
      operation.current=key;setChecking('正在读取当前提交的实验配置…')
      try{
        const list=await api.experimentList().catch(e=>({files:[],notice:textOf(e)}))
        if(key!==token.current||here!==presence.current)return
        setConfigs(list)
        const phase=studioExperimentRoute(list,candidate,{needsConfig,refresh:refreshConfigs===true})
        if(choosing&&phase==='forward')change({...round,mode:'ai',phase})
        else route(phase)
      }finally{if(operation.current===key){operation.current=null;setChecking('')}}
    }
    function switchScale(confirmed=false){
      if(busy||incoming||operation.current||armed)return
      const {confirm,selection}=studioExperimentScale(plan,fields.current?.snapshot().modified??true)
      if(confirm&&!confirmed){confirmScale(round.requestId);return}
      fields.current?.discardPreview()
      confirmScale(null)
      return applyExperiment(selection,plan.experiment.digest)
    }
    async function applyExperiment(selection,expectedDigest){
      if(busy||incoming||operation.current||armed||!(picking||expectedDigest&&round.phase==='forward'))return
      const key=++token.current,here=presence.current
      const valid=()=>key===token.current&&here===presence.current&&api.modelPaneActive?.()&&!document.hidden
      operation.current=key;setChecking('正在核对配置、入口和输入…');announce('')
      const owned=()=>operation.current===key
      try{
        return await studioApplyExperiment(api,{view,catalog,selection,expectedDigest,python:python.trim(),path:fields.current?.snapshot()?.form?.path,history,valid,owned},(target,plan,updated)=>{
          const g=target.graph
          fields.current?.discardPreview();reset({...studioAnalysisRound('forward','ai'),plan})
          setHistory(updated);selectRun('');publish(target);choose(g.id);fill([]);onTopic(0);onDirty(true)
          if(target!==view)handled.current=g.drawing?.id||catalog.drawing?.id||''
        })
      }catch(e){if(owned())announce(textOf(e))}
      finally{if(owned()){operation.current=null;setChecking('')}}
    }
    async function checkMeasurement(use,offset,exact){
      if(busy||operation.current||incoming||armed||!visible||!modelPane||document.hidden)return
      const key=use?++token.current:token.current,here=presence.current
      operation.current=key;setChecking(use?'正在核验所选实测…':'正在查找项目实测…')
      if(use){failReuse('');announce('')}
      const current=()=>token.current===key&&operation.current===key
      let requested=''
      try{
        if(!use){
          const result=await api.measurementList(graph,offset)
          if(!current())return
          const updated=offset===undefined?result:studioMoreMeasurements(history,result)
          setHistory(updated);selectRun(candidate?.runId||'')
          return
        }
        const request=studioAnalysisRound('forward','ai')
        const snapshot=fields.current?.snapshot()
        const payload=studioReuseRequest(exact||candidate,snapshot,request.requestId,exact?plan.experiment:null)
        if(exact)request.plan=plan
        requested=request.requestId
        const result=await api.measurementUse(graph,payload)
        if(!current())return
        const next=studioMeasuredRound(request,result,result.shapes)
        next.editorId=round.editorId||round.requestId
        if(here!==presence.current||document.hidden||!api.modelPaneActive?.())next.phase='waiting'
        reset(next);latest(result.record);showMeasured(true);fill(next.shapes);onTopic(0)
      }catch(e){
        if(!current())return
        if(requested)revoke(requested)
        if(use&&!exact)failReuse(textOf(e))
        else announce(textOf(e))
      }finally{
        if(operation.current===key){operation.current=null;setChecking('')}
      }
    }
    function sourceOnly(){
      if(busy||incoming)return
      token.current++;revoke(binding);reset(studioAnalysisRound('draft','ai'));invalidate();fill([]);onDirty(false);onTopic(0)
    }
    function useExisting(){
      if(busy||!graph?.drawing)return
      token.current++;reset(studioAnalysisRound('idle','ai'));onDirty(false);showMeasured(false)
      fill(graph.drawing.shapes||[]);onTopic(graph.drawing.topics.length?1:0)
    }
    async function prepareDraft(append=false){
      if(!visible||!modelPane||!graph||busy||writing.current||incoming||!handover)return
      const now=token.current,attempt={}
      const options=studioDraftOptions(round,graph,observed,append,()=>!document.hidden&&foreground.current&&api.modelPaneActive?.()&&now===token.current&&writing.current===attempt)
      const {valid}=options
      writing.current=attempt;setDraft('writing');failDraft('');announce('')
      try{
        if(!valid())return
        const result=await api.prepareGraphDraft(options)
        if(!valid())return
        if(result.status==='occupied'){setDraft('occupied');return}
        if(!['applied','existing'].includes(result.status))throw Error('草稿未就绪，请重试。')
        setDraft(result.status);onTopic(0)
        change({...round,mode:'ai',phase:'waiting'})
        api.revealConversation?.()
      }catch(e){if(valid()){setDraft('error');failDraft(textOf(e))}}
      finally{if(writing.current===attempt){writing.current=false;setDraft(v=>v==='writing'?'paused':v)}}
    }
    effect(()=>{
      if(drafting&&!draft){
        if(!visible||!modelPane||document.hidden)setDraft('paused')
        else if(!busy&&!incoming)prepareDraft()
      }
    },[drafting,draft,visible,modelPane,busy,incoming,round.requestId])
    effect(()=>{
      if(!handover||!binding||round.persistent)return
      const timer=setTimeout(()=>{
        token.current++;writing.current=false;setDraft('expired');failDraft('本次实测关联已过期。可查看实测记录，或仅按源码分析。')
      },Math.max(0,round.measurementExpires-Date.now()))
      return ()=>clearTimeout(timer)
    },[handover,binding])
    async function adopt(hint){
      if(adopting.current||!studioAnalysisMatch(round,graph,hint))return
      const key=++token.current
      adopting.current=key
      try{
        const drawing=await api.readDrawing(graph,hint.id)
        if(!foreground.current||key!==token.current||drawing.id!==hint.id)return
        const result=studioAnalysisView(view,round,drawing)
        handled.current=hint.id;queue(null);setDraft('');failDraft('');announce('');showMeasured(false);setReference(null)
        fill(result.round.shapes)
        publish(result.view);change(result.round);onTopic(drawing.topics.length?1:0)
      }catch(e){if(key===token.current){queue(null);announce(textOf(e))}}
      finally{if(adopting.current===key)adopting.current=null}
    }
    checkRef.current=async(current=()=>true)=>{
      if(!visible||!started.current)return
      const now=token.current
      try{
        const hint=await api.canvasHint(waiting?round.requestId:binding)
        if(!current()||now!==token.current||!hint)return
        if(hint.issue){announce(hint.issue);return}
        if(hint.id===handled.current)return
        queue(hint)
      }catch{if(current()&&now===token.current)announce(t('未能同步会话重绘，请重新分析。'))}
    }
    effect(()=>{
      if(!visible)return
      const unsubscribe=api.watchDrawing(current=>checkRef.current?.(current))
      if(!started.current){started.current=true;start(choice,true)}
      else{
        if(graph&&(choosing||reusing))checkMeasurement(false)
        checkRef.current()
      }
      return unsubscribe
    },[visible])
    effect(()=>{
      if(!incoming||!visible||!modelPane||busy||!graph)return
      if(incoming.id===handled.current){queue(null);return}
      if(studioAnalysisMatch(round,graph,incoming)){adopt(incoming);return}
      let stale=false
      const replace=!incident&&!handover&&!preparing&&!dirty&&!armed&&!choosing&&!binding&&!round.stopped
      if(replace&&incoming.model===graph.id&&incoming.revision===graph.revision){
        const key=++token.current
        api.readDrawing(graph,incoming.id).then(drawing=>{
          if(stale||key!==token.current||!foreground.current)return
          handled.current=drawing.id;queue(null);reset(studioAnalysisRound('idle','ai'))
          const updated={...graph,drawing,drawingNotice:''}
          publish({...view,graph:updated,ix:{...view.ix,graph:updated}})
          invalidate();onTopic(drawing.topics.length?1:0);fill(drawing.shapes)
        }).catch(e=>{if(!stale&&key===token.current){queue(null);announce(textOf(e))}})
      }else if(replace)start(incoming.model,true,'incoming')
      return ()=>{stale=true}
    },[incoming,visible,modelPane,busy,dirty,round,graph,armed,incident])
    effect(()=>()=>{started.current=false;token.current++;operation.current=null;writing.current=false},[])
    const warnings=[...new Set([...(catalog?.warnings||[]),...(view?.graph?.warnings||[])])]
    const matched=studioAnalysisMatch(round,graph,incoming)
    const run=showingRun&&observed.status!=='failed'?observed.runId:null
    const showResult=value=>{setReference(null);showMeasured(value)}
    const handoff=draft==='writing'?note('正在准备原生对话草稿…'):
      draft==='occupied'?div('draft-alert',t('当前对话已有草稿或附件。保留原内容并追加分析提示词？'),
        btn('保留并追加',()=>prepareDraft(true),{disabled:busy||!!incoming}),btn('取消追加',()=>setDraft('paused'))):
      draftError?div('draft-alert',h('span',{role:'alert'},draftError),draft!=='expired'&&btn('重试准备草稿',()=>prepareDraft(),{disabled:busy||!!incoming})):null
    const sourceAction=btn('仅按源码分析',sourceOnly,{disabled:busy||!!incoming,title:t('跳过配置和实测，准备不关联运行记录的新草稿')})
    const disabled=busy||!!incoming||armed
    const routes=preparing&&configs&&div('method-footer',
      btn(plan&&!picking?'更换配置':'实验配置',()=>route('experiment'),{disabled:disabled||picking,'aria-pressed':picking||!!plan&&!reusing}),
      (picking||reusing)&&plan&&btn('返回实验表单',()=>route('forward'),{disabled}),
      btn('项目实测',()=>route('reuse'),{disabled:disabled||reusing,'aria-pressed':reusing}),
      !needsConfig&&!plan?.mapped&&btn('自定义输入',()=>route('custom'),{disabled:disabled||!plan&&!reusing&&!picking,'aria-pressed':!plan&&!reusing&&!picking}),sourceAction)
    const configNotice=preparing&&!picking&&configs&&studioExperimentNotice(configs)
    const refresh=btn('刷新列表',()=>checkMeasurement(false),{disabled})
    const projectRuns=(choosing||reusing)&&h('section',{className:'dls-project-runs','aria-label':t('项目实测')},
      div('method-footer',h('strong',null,t('项目实测')),checking&&h('progress',{'aria-label':t(checking)}),h('span',{role:'status'},checking||history.notice||
        [history.head?.slice(0,10),candidate?`已列出 ${history.rows.length} 条记录`:'暂无匹配记录。旧记录需回原会话核验。'].filter(Boolean).join(' · ')),
        Number.isSafeInteger(history.nextOffset)&&btn('更多记录',()=>checkMeasurement(false,history.nextOffset),{disabled}),refresh),
      candidate&&h('select',{'aria-label':t('选择项目实测记录'),value:candidate.runId,disabled,
        onChange:e=>{selectRun(e.target.value);failReuse('');announce('')}},history.rows.map(row=>h('option',{key:row.runId,value:row.runId},studioMeasurementLabel(row)))),
      candidate&&h('div',{className:'dls-run-evidence'},
        h('span',null,candidate.summary),candidate.environment&&note(`原运行环境 · ${candidate.environment}`),
        (candidate.legacy||candidate.adopted)&&note(candidate.legacy?`运行时提交未知。按原设置核验后，将关联到当前提交 ${history.head?.slice(0,10)}。`:
          `运行时提交未知。首次核验提交 ${candidate.head.slice(0,10)}。`),
        candidate.reason&&h('span',{role:'alert'},candidate.reason)),
      reuseError&&h('div',{role:'alert',className:'dls-field-error'},reuseError),
      reusing&&div('method-footer',candidate&&!candidate.reason&&btn(candidate.legacy?'确认关联并准备草稿':'复用并准备草稿',()=>checkMeasurement(true),{disabled,className:'dls-primary'}),
        candidate&&!candidate.legacy&&!needsConfig&&btn(reviewInputs?'收起表单':'核对当前表单',()=>review(!reviewInputs),{disabled,'aria-expanded':reviewInputs}),
        !routes&&btn('重新运行前向',()=>route('forward'),{disabled}),!routes&&sourceAction))
    return h('section',{className:'dls-project-models',hidden:!visible,
      onKeyDownCapture:e=>{if(visible&&modelPane&&enabled&&!showingRun&&!e.target?.closest?.('.dls-review-dialog,.dls-training'))studioDebugKey(e,debug)}},
      div('project-options',
        h('strong',null,t('源码模型')),view?.graph.nodes[0].framework&&note(view.graph.nodes[0].framework),
        !!catalog?.models?.length && h('select',{'aria-label':t('选择模型入口'),value:choice,disabled:busy,
          onChange:e=>start(e.target.value,false,round.mode==='program'?'program':'choose')},catalog.models.map(x=>h('option',{key:x.id,value:x.id},`${x.name}   ·   ${x.file}  L${x.line}`))),
        catalog && note(`${catalog.models.length} 个候选 · ${catalog.scanned} 个文件`),
        warnings.length>0 && h('details',{className:'dls-scan-warnings'},h('summary',{title:t('分析范围与提示')},`${t('提示')} ${warnings.length}`),
          h('div',null,warnings.slice(0,25).map((msg,i)=>h('p',{key:i},msg)))),
        view&&!choosing&&btn('切换分析方式',switchMode,{disabled:busy,title:t('返回程序直出、项目实测与 AI + Skill 选择页，取消当前绘图等待')}),
        !handover&&btn(choosing?'重新扫描':'重新分析',()=>start(choice,true,round.mode==='program'?'program':'choose'),{disabled:busy}),
        !handover&&btn('解析设置',()=>advanced(!manual),{'aria-expanded':manual,disabled:busy||armed}),
        view&&!choosing&&!preparing&&(!handover||showingRun)&&h(DiagramExport,{key:JSON.stringify([graph.revision,graph.drawing?.id,shapes,topic,run]),graph,shapes,runId:run,initialTopic:topic,disabled:busy||!!incoming||showingRun&&!run})),
      incoming&&!matched && div('drawing-notice',t('收到另一份图解。载入会放弃当前编辑和本次预约。'),
        btn('载入新图解',()=>start(incoming.model,true,'incoming'),{disabled:busy}),btn('保留当前',()=>{handled.current=incoming.id;queue(null)},{disabled:busy})),
      notice && h('div',{className:'dls-drawing-notice',role:'status'},notice,round.stopped&&sourceAction),
      needsConfig&&!handover&&!binding&&!picking&&div('drawing-notice',t('这是实验入口。请从 AI + Skill 选择对应配置后再运行，或切换到原始模型入口。'),
        !choosing&&btn('AI + Skill · 选择配置',useAI,{disabled})),
      incident&&incident.graph===graph&&h(FailureCard,{key:incident.id,incident,graph,python:python.trim(),
        active:visible&&modelPane&&!incoming,locked:busy||!!incoming,onSending:setHelpBusy,
        onEdit:editFailure,onRecover:recover}),
      round.returnToAI&&!debug.active&&div('ai-wait',h('span',null,t('调试记录仅供排查。回到 AI 前向后，重新确认一次即可继续实测绘图。')),
        btn('返回 AI 前向',()=>recover('resume'),{disabled:busy||!!incoming})),
      h('section',{className:'dls-analysis-settings',hidden:!manual||handover,'aria-label':t('本地解析设置')},
        div('project-options',h('label',null,t('静态分析解释器（自动查找失败时填写）'),
          h('input',{type:'text',value:python,placeholder:t('项目外的 Python 解释器'),onChange:e=>interpreter(e.target.value),disabled:busy||armed})),
          note('默认只读分析源码，不执行项目。更换解释器后点“重新分析”。')),
        h('p',null,t('需要补画或复核时，在会话中输入 '),h('code',null,'/dlstudio-model-graph'),t('，再说明希望展开的模块和输入。'))),
      view&&handover&&div('ai-wait',h('strong',null,t(round.reused?'AI + Skill · 复用实测':binding?'AI + Skill · 本次实测':'AI + Skill · 仅源码')),
        h('span',{role:'status'},t(draft==='expired'?'关联已过期':waiting&&!draft?'已恢复实测关联。若已发送，请等待图解。尚未发送时可重新准备草稿。':waiting?'草稿已准备，请在对话栏确认发送。若已发送，无需重复操作，画布会自动更新。':binding?'已核验实测。准备草稿不会再次运行。':'仅按源码准备绘图草稿，不运行项目。')),
        !handoff&&btn('重新准备草稿',()=>prepareDraft(),{disabled:busy||!!incoming}),binding&&sourceAction,
        btn(waiting?'取消等待':'返回选择',switchMode,{disabled:busy})),
      handover&&handoff,
      binding&&round.measurementNotice&&div('drawing-notice',round.measurementNotice),
      binding&&round.experiment&&div('drawing-notice',h('details',null,h('summary',null,round.experiment.file.split('/').pop(),' · ',t(round.experiment.mode==='light'?'轻量验证':'实验原始尺寸')),
        round.experiment.file,' · ',t('设置摘要'),' ',round.experiment.digest.slice(0,10))),
      binding&&round.head&&div('drawing-notice',[round.reused?'复用实测':'本次实测',round.adopted?'运行时提交未知 · 首次核验提交':'提交',round.head.slice(0,10),history.rows.find(row=>row.runId===round.runId)?.environment].filter(Boolean).join(' · ')),
      view&&!choosing&&!preparing&&observed&&h(RunStatus,{record:observed,measured:showingRun,switchTo:showResult}),
      h('div',{className:enabled&&!showingRun&&!armed?'dls-debug-workspace':'dls-model-content'},
      view&&(!handover||binding)&&h('div',{className:preparing?'dls-method-home dls-ai-prepare':choosing?'dls-method-home':'dls-analysis-flow'},
        choosing&&h(MethodPicker,{graph,armed,candidate,disabled:busy||!!incoming,program:useProgram,ai:useAI,existing:useExisting}),
        routes,
        configNotice&&div('method-footer',h('span',{role:'status'},t(configNotice)),btn('刷新配置',()=>useAI(true),{disabled})),
        checking&&preparing&&!reusing&&div('method-footer',h('progress',{'aria-label':t(checking)}),h('span',{role:'status'},t(checking))),
        picking&&h(ExperimentPicker,{list:configs,disabled,apply:applyExperiment,edited:dirty||!!fields.current?.snapshot().edited,previous:plan?.experiment,refresh:()=>useAI(true)}),
        round.phase==='forward'&&plan&&h('section',{className:'dls-project-runs','aria-label':t('已载入的实验配置')},
          div('method-footer',h('strong',null,plan.experiment.file.split('/').pop()),h('span',{role:'status'},graph.name,' · ',t(plan.experiment.mode==='light'?'轻量验证':'实验原始尺寸')),
            btn(plan.experiment.mode==='light'?'恢复原始尺寸':'切换到轻量验证',()=>switchScale(),{disabled:disabled||scaleReview===round.requestId})),
          scaleReview===round.requestId&&div('method-footer',h('span',{role:'alert'},t('切换规模会替换手填的输入和参数。')),
            btn('保留当前设置',()=>confirmScale(null),{disabled}),btn('替换并切换规模',()=>switchScale(true),{disabled})),
          div('run-evidence',studioExperimentSource(h,t,plan,`${plan.experiment.file} · ${plan.experiment.head.slice(0,10)}`),
            plan.summary&&h('span',null,plan.summary),
            plan.effective&&h('details',null,h('summary',null,t(plan.mapped?'查看含本机补充的模型参数':'查看配置指定的模型参数')),h('code',null,plan.effective)),
            ...[...(plan.changes||[]),...(plan.notices||[])].map((text,i)=>h('span',{key:i},text)))),
        reusing&&div('method-picker',h('small',null,t('AI + Skill')),h('h2',null,t('选择项目实测')),
          h('p',null,t(plan?'当前表单已保留。这里只核验所选记录与表单输入、构造参数。要按配置摘要匹配，请返回实验表单。':candidate?.legacy?'请在当前表单填写原输入和构造参数，确认后再关联。无需选择运行环境。':'当前表单不会载入历史设置。未修改时按所选记录核验，修改后按完整表单核验。核验通过后再准备草稿。'))),
        projectRuns,
        preparing&&!reusing&&!picking&&div('method-picker',h('small',null,t('AI + Skill')),h('h2',null,t(plan?'核对实验输入':'准备一次前向')),
          h('p',null,t(incident||round.recovered?'请核对保留的设置。修改后点“预检输入”，确认运行后再按实测准备绘图草稿。':plan?'补全缺项后匹配实测。未命中时需你确认才会运行一次。':'输入齐备后自动预检。你确认后运行一次，再根据实测结果准备绘图草稿。')),
          !entry&&!routes&&sourceAction),
        !needsConfig&&h('div',{className:'dls-prepare-run',hidden:picking||showingRun||handover||reusing&&!candidate?.legacy&&!reviewInputs},h(api.panelBoundary,{key:`inputs-${graph.revision}-${round.editorId||round.requestId}`},
          h(Forward,{graph,debug:enabled?debug:null,visible:visible&&!showingRun&&!handover,modelPane,python:python.trim(),onShapes:fill,onDirty,analysis:round,onArmed,
            fields,restored:recovery.current?.key===round.requestId?recovery.current:null,
            onFailure:failure,onBegin:()=>problem(null),hasFailure:!!incident,repairBusy:helpBusy||restoring||!!checking,
            onSourceOnly:preparing&&!busy&&!incoming?sourceOnly:null,onExperimentUse:row=>checkMeasurement(true,undefined,row),
            suppliedShapes:round.mode==='ai'&&!preparing?(binding?round.shapes:graph.drawing?.shapes):undefined,displayId:graph.drawing?.id,
            onInvalidate:clearResult,onPending,onRetry:id=>change(current=>studioRetryForward(current,id)),onRecord:(record,next,message)=>{
              latest(record);onDirty(record.status==='failed'||record.status==='partial'&&!next);showResult(true)
              if(message&&!next?.measurementNotice)announce(message)
              if(next){if(next.runId)fill(next.shapes);change(next)}
            }})))),
      loading && div('scan-result',h('progress',{'aria-label':loading}),h('strong',null,loading),note('只读分析，不加载模型或权重。')),
      !loading&&!view && div('scan-result',h('strong',null,error || t('未找到可识别的模型定义')),
        note(error?'检查本地 Python 和所选目录后重新分析，也可以打开已有诊断。':'请确认模型定义位于当前项目，动态构造的模型可使用推理记录查看。'),
        div('tools',btn('切换工作区',api.goHome),btn('打开诊断',diagnose))),
      view&&!choosing&&!preparing&&h('div',{hidden:showingRun,className:'dls-result-view'},h(SourceGraph,{key:`graph-${graph.drawing?.id||graph.revision}`,view,visible:visible&&!showingRun,setReference,shapes,topic,onTopic,debug:enabled?debug:null,
        training,withMeasurement:!!binding&&graph.drawing?.requestId===binding&&observed?.runId===round.runId})),
      showingRun&&h(api.panelBoundary,{key:observed.runId},renderMeasured(observed,training))))
  }

  return {ProjectModels,DiagramExport}
}
