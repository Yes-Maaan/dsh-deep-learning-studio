import { observedEdges } from '../plugin/core/shape-flow.js'
import { useStudioDebug, studioDebugActions, studioDebugKey } from './debug.mjs'
import { studioAnalysisPreferences, studioAnalysisRound, studioAnalysisMatch, studioAnalysisView, studioAnalysisResume, studioRunSummary } from './analysis.mjs'

// Source views have no event stream. Never feed a static node into the inference
// receipt, selection or raw-data grant operations.
export function studioStaticReference(record,node) {
  if(!record?.static || !node?.m) return null
  const m=node.m, location=node.source||m.source, sha=record.source.files?.[location?.file]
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

export function createProjectViews(React,api,{Tree,Architecture,Source,Resize}) {
  const {createElement:h,useState:state,useEffect:effect,useRef:ref}=React
  const {t}=api
  const div=(name,...items)=>h('div',{className:`dls-${name}`},...items)
  const btn=(label,onClick,options)=>h('button',{type:'button',onClick,...options},t(label))
  const note=message=>h('small',null,t(message))
  const textOf=e=>String(e?.message || e)
  const Forward=createForward(React,api)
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

  function DebugToolbar({debug,visible}){
    const controls=ref(null),lastAction=ref(null)
    const paused=debug.active&&debug.status==='paused'&&debug.current?.paused
    const end=paused&&debug.current.depth===0&&debug.current.kind==='exit'
    const count=debug.breakpoints.length
    const lastOnly=count&&debug.breakpoints.every(p=>p.path===''&&p.kind==='exit')
    React.useLayoutEffect(()=>{
      if(!paused||!visible)return
      const target=document.activeElement
      if(target===document.body){
        const button=lastAction.current
        const next=button?.isConnected&&!button.disabled?button:controls.current
        next?.focus({preventScroll:true})
      }
    },[paused,visible,debug.current?.seq])
    const start=(label,fromEntry,primary)=>btn(label,()=>debug.open(fromEntry),{disabled:debug.locked,
      className:primary?'dls-primary':'',title:t(fromEntry?'先核对输入并确认，暂停在根模块输入':'先核对输入并确认，执行到第一个命中断点')})
    const idle=count?(lastOnly?'模型输出是最后一步。点「从入口单步」从头调试。':'断点已设置。点「运行到断点」预检并确认启动。'):'点「从入口单步」预检，也可以先设断点。'
    const label=debug.active?(end?'已到模型输出，请完成本次前向。':paused?'已暂停 · 显式断点优先':debug.status==='stopping'?'正在停止…':'等待运行端暂停…'):
      debug.locked?'请先完成当前操作。':debug.status!=='idle'?'本次调试已结束，可重新预检。':idle
    return h('div',{className:'dls-stepbar',role:'group','aria-label':t('前向单步调试'),ref:controls,tabIndex:-1},
      !debug.active&&start('从入口单步',true,debug.stopOnEntry),
      !debug.active&&count>0&&start('运行到断点',false,!debug.stopOnEntry),
      studioDebugActions(debug).map(({action,label,key,enabled,help})=>h('button',{type:'button',key:action,
        'data-action':action,'aria-keyshortcuts':key,disabled:!enabled,title:`${t(help)} (${key})`,
        onClick:e=>{lastAction.current=e.currentTarget;debug.control(action)}},t(label),h('kbd',{'aria-hidden':true},key))),
      h('span',{role:'status'},t(label)))
  }

  function SourceGraph({view,visible,setReference,shapes,topic,onTopic,debug}) {
    const {ix,record,graph}=view
    const [active,setActive]=state(graph.nodes[0].id),[source,code]=state(false)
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
    const select=id=>{
      if(!ix.calls.has(id))return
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
    const showSource=id=>{if(ix.calls.has(id))setActive(id);code(true);setReference(null)}
    const location=current?.source||m?.source
    return div('review',div('bar',btn('模块层级',()=>toggle(!tree),{'aria-pressed':tree}),
      div('tabs',btn('简图',()=>{code(false);mode(false);setReference(null)},{'aria-pressed':!source&&!detail,disabled:!!debug?.active}),
        btn('详细数据流',()=>detail?code(false):showDetail(topic?active:overviewScope??graph.nodes[0].id),{'aria-pressed':!source&&detail}),
        btn('源码',()=>showSource(active),{'aria-pressed':source})),
      h('small',{className:'dls-position',title:location?.file},location?`#${active} · ${location.file} · L${location.line}`:t('位置未解析'))),
      debug&&(detail||debug.active)&&h(DebugToolbar,{debug,visible}),
      h('div',{className:'dls-panes',style:{'--dls-left':width+'px'}},
        tree && h(Tree,{ix,current:m,select:pick,scopeId:detail?scopeId:overviewScope}),tree && h(Resize,{side:'left',set:resize}),
        div('center',h('div',{className:'dls-model-stage',hidden:source},
          detail?h(api.panelBoundary,{key:'detail'},h(Architecture,{record,ix,shapes,topic,debug,topicStep:trail.steps.get(graph.drawing?.topics?.[topic-1]),initialScope:entryScope,selected:active,select,active:visible&&!source,locateToken:locate,
            onScope:setScopeId,onSource:()=>{code(true);setReference(null)}})):
            h(api.panelBoundary,{key:'summary'},h(Overview,{graph,shapes,topic,onTopic,trail,display:graph.drawing,selected:active,
              active:visible&&!source,scopeId:overviewScope,onScope:openGroup,select,onDetail:showDetail,onSource:showSource}))),
          source && h(api.panelBoundary,null,h(Source,{record,ix,m,call:current,select:pick,go:select,trusted:true,
            onSelection:snippet=>setReference(studioCodeReference(record,snippet))})))),
      div('static-status',h('span',null,t(detail&&debug?.current?'源码结构 · 已标注本次实测':topic?'会话图解 · 非实测':'源码分析 · 非实测')),h('span',null,`${record.modules.length} ${t('个源码节点')} · ${record.edges.length} ${t('条依赖')}`),
        h('span',null,debug?.active?t('只在模块的实际输入和输出处暂停。'):detail&&debug?.current?t('带实测标记的端口来自本次调试。'):current?.conditional?t('条件路径 · 执行情况待实测'):current?.functionalSite?t('通过函数引用参数'):m?.external?`${t('外部声明')} · ${m.external}`:t('需要重绘时，在会话输入 /dlstudio-model-graph 和具体需求。'))))
  }

  function MethodPicker({graph,disabled,program,ai,existing,armed}){
    const option=(icon,title,copy,action,fn)=>h('button',{type:'button',className:'dls-method',onClick:fn,disabled,'aria-label':title},
      h('svg',{width:40,height:40,viewBox:'0 0 40 40',fill:'none',stroke:'currentColor',strokeWidth:1.7,strokeLinejoin:'round',strokeLinecap:'round','aria-hidden':true},
        h('path',{d:icon})),h('strong',null,t(title)),h('span',null,t(copy)),h('em',null,t(action),'　→'))
    return div('method-picker',h('small',null,t('模型结构分析')),h('h2',null,t('选择分析方式')),
      h('p',null,t('当前入口'), '　',h('code',null,graph.name)),
      div('method-options',
        option('M5 5h12v9H5zM5 26h12v9H5zM23 15h12v10H23zM11 14v6h12M11 26v-6',
          '程序直出','本地解析源码与配置，直接查看结构、推荐形状和数据流。无需发送消息。','查看程序分析',program),
        option('M6 7h22v7M6 7v21h5v6l8-6h6M29 13l2.8 7.2L39 23l-7.2 2.8L29 33l-2.8-7.2L19 23l7.2-2.8zM12 14h8M12 20h3',
          'AI + Skill','将分析提示词填入当前对话。可修改或直接发送，图解会回到这里。','准备可编辑草稿',ai)),
      div('method-footer',h('span',null,t(armed?'已预约本次前向。分析完成且预检仍有效时运行一次。':'两种方式都能用小尺寸合成输入核实结构。仅在你授权后运行。')),
        graph.drawing&&btn('查看已有会话图解',existing,{disabled})))
  }

  function RunStatus({record,measured,switchTo}){
    const info=React.useMemo(()=>studioRunSummary(record),[record])
    return h('div',{className:'dls-result-line'},
      div('tabs',btn('本次实测',()=>switchTo(true),{'aria-pressed':measured}),btn('原分析',()=>switchTo(false),{'aria-pressed':!measured})),
      h('strong',{className:info.complete?'dls-good':'dls-alert'},t(info.complete?'前向完成':record.status==='failed'?'前向失败':'采集不完整')),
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
    const handled=ref(''),checkRef=ref(null),prefs=ref(null),writing=ref(false),adopting=ref(null)
    const token=ref(0),started=ref(false),foreground=ref(false)
    const choosing=round.phase==='choice',waiting=round.phase==='waiting',graph=view?.graph
    const showingRun=!!(measured&&observed&&!choosing&&!waiting)
    const invalidate=React.useCallback(()=>{latest(null);showMeasured(false)},[])
    const enabled=!!graph&&!choosing&&!waiting&&!!graph.nodes[0]?.signature?.entry
    const debug=useStudioDebug(React,api,graph,enabled,visible&&modelPane,!!loading||forwardBusy||armed||!!incoming,onPending,
      ()=>{invalidate();setReference(null);onDirty(true)},record=>{latest(record);onDirty(false);showMeasured(false)})
    const busy=!!loading||forwardBusy||debug.active||draft==='writing'
    const clearResult=React.useCallback(()=>{invalidate();debug.dismiss()},[invalidate])
    React.useLayoutEffect(()=>{
      foreground.current=visible
      return ()=>{foreground.current=false}
    },[visible])
    function reset(next){
      change(next);onArmed(false);setDraft('');failDraft('');announce('');setReference(null)
      writing.current=false;adopting.current=null
    }
    const start=async (requested,scan,intent='resume')=>{
      if(forwardBusy||writing.current)return
      const ticket=++token.current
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
        const prefer=intent==='incoming'||(intent==='resume'&&!requested&&(!saved||list.drawing&&list.drawing.id!==saved.displayId))
        handled.current=list.drawing?.id||''
        const id=studioDrawingTarget(list,requested||saved?.model,prefer)
        choose(id||'')
        if(!id)return
        wait(t('正在核对入口和输入约束…'))
        const next=await api.structure(id,python.trim())
        if(!alive())return
        const g=next.graph,drawing=g.drawing
        let message=g.drawingNotice||list.drawingNotice||''
        const restore=studioAnalysisResume(saved,g,intent),mode=restore.round.mode
        if(drawing)handled.current=drawing.id
        if(mode==='ai'&&drawing?.shapes?.length)fill(drawing.shapes)
        if(mode==='ai'&&!drawing&&!message)message='尚无匹配的会话图解，当前显示源码预览。可以重新准备提示词。'
        if(restore.restoreId){
          try{
            const record=await api.restoreMeasured(g,restore.restoreId)
            if(!alive())return
            latest(record);showMeasured(restore.measured)
          }catch{message='上次实测记录无法核实，已保留原分析。'}
        }
        if(!alive())return
        change(restore.round);onTopic(restore.topic);announce(message)
        publish(next);advanced(false)
      } catch(e) { if(alive()){report(textOf(e));advanced(true)} }
      finally {if(alive())wait('')}
    }
    effect(()=>{
      if(!view||choosing||loading)return
      prefs.current?.save({mode:round.mode,model:graph.id,revision:graph.revision,displayId:graph.drawing?.id,
        topic,runId:observed?.runId,measured:showingRun})
    },[view,round.mode,choosing,loading,topic,observed,showingRun])
    effect(()=>{onRecord(showingRun?observed:view?.record||null)},[view,observed,showingRun,onRecord])
    function switchMode(){
      if(busy)return
      prefs.current?.reset()
      token.current++;reset(studioAnalysisRound());onDirty(false);onTopic(0);fill([])
    }
    function useProgram(){
      if(busy||!choosing||incoming)return
      onTopic(0);announce('');setDraft('');failDraft('');showMeasured(false)
      change({...round,mode:'program',phase:'ready'})
    }
    function useExisting(){
      if(busy||!graph?.drawing)return
      token.current++;reset(studioAnalysisRound('idle','ai'));onDirty(false);showMeasured(false)
      fill(graph.drawing.shapes||[]);onTopic(graph.drawing.topics.length?1:0)
    }
    async function prepareDraft(append=false){
      if(!visible||!modelPane||!graph||busy||writing.current||incoming||(!choosing&&!waiting))return
      const now=token.current,requestId=round.requestId
      const valid=()=>foreground.current&&api.modelPaneActive?.()&&now===token.current&&writing.current===requestId
      writing.current=requestId;setDraft('writing');failDraft('');announce('')
      try{
        const result=await api.prepareGraphDraft({graph,requestId,append,valid})
        if(!valid())return
        if(result.status==='occupied'){setDraft('occupied');return}
        if(!['applied','existing'].includes(result.status))throw Error('草稿未就绪，请重试。')
        setDraft(result.status);onTopic(0);showMeasured(false)
        change({...round,mode:'ai',phase:'waiting'})
        api.revealConversation?.()
      }catch(e){if(valid()){setDraft('error');failDraft(textOf(e))}}
      finally{if(writing.current===requestId){writing.current=false;setDraft(v=>v==='writing'?'':v)}}
    }
    async function adopt(hint){
      if(adopting.current||!studioAnalysisMatch(round,graph,hint))return
      const key=++token.current
      adopting.current=key
      try{
        const drawing=await api.readDrawing(graph,hint.id)
        if(!foreground.current||key!==token.current||drawing.id!==hint.id)return
        const result=studioAnalysisView(view,round,drawing)
        handled.current=hint.id;queue(null);setDraft('');failDraft('');announce('');invalidate();setReference(null)
        if(!armed&&!dirty&&drawing.shapes?.length)fill(drawing.shapes)
        publish(result.view);change(result.round);onTopic(drawing.topics.length?1:0)
      }catch(e){if(key===token.current){queue(null);announce(textOf(e))}}
      finally{if(adopting.current===key)adopting.current=null}
    }
    checkRef.current=async()=>{
      if(!visible||!started.current)return
      const now=token.current
      try{
        const hint=await api.canvasHint()
        if(now!==token.current||!hint||hint.id===handled.current)return
        queue(hint)
      }catch{if(now===token.current)announce(t('未能同步会话重绘，请重新分析。'))}
    }
    effect(()=>{
      if(!visible)return
      const unsubscribe=api.watchDrawing(()=>checkRef.current?.())
      if(!started.current){started.current=true;start(choice,true)}
      else checkRef.current()
      return unsubscribe
    },[visible])
    effect(()=>{
      if(!incoming||!visible||!modelPane||busy||!graph)return
      if(incoming.id===handled.current){queue(null);return}
      if(studioAnalysisMatch(round,graph,incoming)){adopt(incoming);return}
      let stale=false
      if(!waiting&&!dirty&&!armed&&!choosing&&incoming.model===graph.id&&incoming.revision===graph.revision){
        const key=++token.current
        api.readDrawing(graph,incoming.id).then(drawing=>{
          if(stale||key!==token.current||!foreground.current)return
          handled.current=drawing.id;queue(null);reset(studioAnalysisRound('idle','ai'))
          const updated={...graph,drawing,drawingNotice:''}
          publish({...view,graph:updated,ix:{...view.ix,graph:updated}})
          showMeasured(false);onTopic(drawing.topics.length?1:0);fill(drawing.shapes)
        }).catch(e=>{if(!stale&&key===token.current){queue(null);announce(textOf(e))}})
      }else if(!waiting&&!dirty&&!armed&&!choosing)start(incoming.model,true,'incoming')
      return ()=>{stale=true}
    },[incoming,visible,modelPane,busy,dirty,round,graph,armed])
    effect(()=>()=>{started.current=false;token.current++;writing.current=false},[])
    const warnings=[...new Set([...(catalog?.warnings||[]),...(view?.graph?.warnings||[])])]
    const matched=studioAnalysisMatch(round,graph,incoming)
    const run=showingRun&&observed.status!=='failed'?observed.runId:null
    const showResult=value=>{setReference(null);showMeasured(value)}
    const handoff=draft==='writing'?note('正在准备原生对话草稿…'):
      draft==='occupied'?div('draft-alert',t('当前对话已有草稿或附件。保留原内容并追加分析提示词？'),
        btn('保留并追加',()=>prepareDraft(true),{disabled:busy}),btn('取消',()=>setDraft(''))):
      draftError?div('draft-alert',h('span',{role:'alert'},draftError),btn('重试准备草稿',()=>prepareDraft(),{disabled:busy})):null
    return h('section',{className:'dls-project-models',hidden:!visible,
      onKeyDownCapture:e=>{if(visible&&modelPane&&enabled)studioDebugKey(e,debug)}},
      div('project-options',
        h('strong',null,t('源码模型')),view?.graph.nodes[0].framework&&note(view.graph.nodes[0].framework),
        !!catalog?.models?.length && h('select',{'aria-label':t('选择模型入口'),value:choice,disabled:busy,
          onChange:e=>start(e.target.value,false,round.mode==='program'?'program':'choose')},catalog.models.map(x=>h('option',{key:x.id,value:x.id},`${x.name}   ·   ${x.file}  L${x.line}`))),
        catalog && note(`${catalog.models.length} 个候选 · ${catalog.scanned} 个文件`),
        view&&!choosing&&btn('切换分析方式',switchMode,{disabled:busy}),
        !waiting&&btn(choosing?'重新扫描':'重新分析',()=>start(choice,true,round.mode==='program'?'program':'choose'),{disabled:busy}),
        btn('解析设置',()=>advanced(!manual),{'aria-expanded':manual,disabled:busy||armed}),
        view&&!choosing&&!waiting&&h(DiagramExport,{key:JSON.stringify([graph.revision,graph.drawing?.id,shapes,topic,run]),graph,shapes,runId:run,initialTopic:topic,disabled:busy||!!incoming||showingRun&&!run})),
      incoming&&!matched && div('drawing-notice',t('收到另一份图解。载入会放弃当前编辑和本次预约。'),
        btn('载入新图解',()=>start(incoming.model,true,'incoming'),{disabled:busy}),btn('保留当前',()=>{handled.current=incoming.id;queue(null)},{disabled:busy})),
      notice && h('div',{className:'dls-drawing-notice',role:'status'},notice),
      h('section',{className:'dls-analysis-settings',hidden:!manual,'aria-label':t('本地解析设置')},
        div('project-options',h('label',null,t('静态分析解释器（自动查找失败时填写）'),
          h('input',{type:'text',value:python,placeholder:t('项目外的 Python 解释器'),onChange:e=>interpreter(e.target.value),disabled:busy||armed})),
          note('默认只读分析源码，不执行项目。更换解释器后点“重新分析”。')),
        h('p',null,t('需要补画或复核时，在会话中输入 '),h('code',null,'/dlstudio-model-graph'),t('，再说明希望展开的模块和输入。'))),
      view&&waiting&&div('ai-wait',h('strong',null,t('AI + Skill')),
        h('span',{role:'status'},t('提示词已放入对话栏。请修改或直接发送，收到匹配的图解后自动更新。当前为源码预览。')),
        btn('重新准备草稿',()=>prepareDraft(),{disabled:busy||armed||!!incoming}),btn('取消等待',switchMode,{disabled:busy})),
      view&&!choosing&&!waiting&&observed&&h(RunStatus,{record:observed,measured:showingRun,switchTo:showResult}),
      view&&h('div',{className:choosing?'dls-method-home':'dls-analysis-flow'},
        choosing&&h(MethodPicker,{graph,armed,disabled:busy||!!incoming,program:useProgram,ai:()=>prepareDraft(),existing:useExisting}),
        (choosing||waiting)&&handoff,
        h('div',{className:'dls-prepare-run',hidden:showingRun},h(api.panelBoundary,{key:`inputs-${graph.revision}-${round.requestId}`},
          h(Forward,{graph,debug:enabled?debug:null,visible:visible&&!showingRun,modelPane,python,onShapes:fill,onDirty,analysis:round,onArmed,
            suppliedShapes:round.mode==='ai'&&!waiting?graph.drawing?.shapes:undefined,displayId:graph.drawing?.id,
            onInvalidate:clearResult,onPending,onRecord:record=>{latest(record);onDirty(false);showResult(true)}})))),
      warnings.length>0 && h('details',{className:'dls-scan-warnings'},h('summary',null,`${t('分析范围与提示')} · ${warnings.length}`),
        warnings.slice(0,25).map((msg,i)=>h('p',{key:i},msg))),
      loading && div('scan-result',h('progress',{'aria-label':loading}),h('strong',null,loading),note('只读分析，不加载模型或权重。')),
      !loading&&!view && div('scan-result',h('strong',null,error || t('未找到可识别的模型定义')),
        note(error?'检查本地 Python 和所选目录后重新分析，也可以打开已有诊断。':'请确认模型定义位于当前项目，动态构造的模型可使用推理记录查看。'),
        div('tools',btn('切换工作区',api.goHome),btn('打开诊断',diagnose))),
      view&&!choosing&&h('div',{hidden:showingRun,className:'dls-result-view'},h(SourceGraph,{key:`graph-${graph.drawing?.id||graph.revision}`,view,visible:visible&&!showingRun,setReference,shapes,topic,onTopic,debug:enabled?debug:null})),
      showingRun&&h(api.panelBoundary,{key:observed.runId},renderMeasured(observed)))
  }

  return {ProjectModels,DiagramExport}
}
