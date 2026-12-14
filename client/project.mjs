import { observedEdges } from '../plugin/core/shape-flow.js'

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

  function SourceGraph({view,visible,setReference,shapes,topic,onTopic}) {
    const {ix,record,graph}=view
    const [active,setActive]=state(graph.nodes[0].id),[source,code]=state(false)
    const [tree,toggle]=state(false),[width,resize]=state(210)
    const [detail,mode]=state(false),[overviewScope,openGroup]=state(null)
    const trail=React.useMemo(()=>({topic:0,steps:new Map()}),[graph])
    const [entryScope,openDetail]=state(null)
    const [locate,focus]=state(0)
    const [scopeId,setScopeId]=state(null)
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
      div('tabs',btn('简图',()=>{code(false);mode(false);setReference(null)},{'aria-pressed':!source&&!detail}),
        btn('详细数据流',()=>detail?code(false):showDetail(topic?active:overviewScope??graph.nodes[0].id),{'aria-pressed':!source&&detail}),
        btn('源码',()=>showSource(active),{'aria-pressed':source})),
      h('small',{className:'dls-position',title:location?.file},location?`#${active} · ${location.file} · L${location.line}`:t('位置未解析'))),
      h('div',{className:'dls-panes',style:{'--dls-left':width+'px'}},
        tree && h(Tree,{ix,current:m,select:pick,scopeId:detail?scopeId:overviewScope}),tree && h(Resize,{side:'left',set:resize}),
        div('center',h('div',{className:'dls-model-stage',hidden:source},
          detail?h(api.panelBoundary,{key:'detail'},h(Architecture,{record,ix,shapes,initialScope:entryScope,selected:active,select,active:visible&&!source,locateToken:locate,
            onScope:setScopeId,onSource:()=>{code(true);setReference(null)}})):
            h(api.panelBoundary,{key:'summary'},h(Overview,{graph,shapes,topic,onTopic,trail,display:graph.drawing,selected:active,
              active:visible&&!source,scopeId:overviewScope,onScope:openGroup,select,onDetail:showDetail,onSource:showSource}))),
          source && h(api.panelBoundary,null,h(Source,{record,ix,m,call:current,select:pick,go:select,trusted:true,
            onSelection:snippet=>setReference(studioCodeReference(record,snippet))})))),
      div('static-status',h('span',null,t(graph.drawing?'会话重绘 · 未执行模型':'静态分析 · 未执行模型')),h('span',null,`${record.modules.length} ${t('个源码节点')} · ${record.edges.length} ${t('条依赖')}`),
        h('span',null,current?.conditional?t('条件路径 · 执行情况待实测'):current?.functionalSite?t('通过函数引用参数'):m?.external?`${t('外部声明')} · ${m.external}`:t('需要重绘时，在会话输入 /dlstudio-model-graph 和具体需求。'))))
  }

  function ProjectModels({visible,setReference,onRecord,onForward,diagnose,forwardBusy,onPending}) {
    const [catalog,models]=state(null),[view,publish]=state(null),[loading,wait]=state(''),[error,report]=state('')
    const [python,interpreter]=state(''),[choice,choose]=state(api.binding.model || '')
    const [manual,advanced]=state(false)
    const [shapes,fill]=state([]),[observed,latest]=state(null)
    const [topic,onTopic]=state(0),[incoming,queue]=state(null),[notice,announce]=state('')
    const [dirty,onDirty]=state(false)
    const handled=ref(''),checkRef=ref(null)
    const token=ref(0),started=ref(false)
    const start=async (requested,scan,preferDrawing=false)=>{
      if(forwardBusy)return
      const ticket=++token.current
      fill([]);latest(null);queue(null);onDirty(false);announce('')
      const alive=()=>ticket===token.current
      setReference(null);publish(null);onRecord(null);report('');wait(t('正在扫描 Python 源码…'))
      try {
        const list=scan?await api.scan(python.trim()):catalog
        if(!alive())return
        models(list)
        if(preferDrawing || !handled.current)handled.current=list.drawing?.id||''
        const id=studioDrawingTarget(list,requested,preferDrawing)
        choose(id||'')
        if(!id)return
        wait(t('正在生成模型结构…'))
        const next=await api.structure(id,python.trim())
        if(!alive())return
        const drawing=next.graph.drawing
        if(drawing){
          handled.current=drawing.id
          if(drawing.shapes?.length)fill(drawing.shapes)
        }
        onTopic(drawing?.topics?.length?1:0)
        announce(next.graph.drawingNotice||list.drawingNotice||'')
        publish(next);onRecord(next.record);advanced(false)
      } catch(e) { if(alive()){report(textOf(e));advanced(true)} }
      finally {if(alive())wait('')}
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
      if(!started.current){started.current=true;start(choice,true,!choice)}
      else checkRef.current()
      return unsubscribe
    },[visible])
    effect(()=>{
      if(!incoming||!visible||forwardBusy||loading||dirty)return
      if(incoming.id===handled.current){queue(null);return}
      start(incoming.model,true,true)
    },[incoming,visible,forwardBusy,loading,dirty])
    effect(()=>()=>{started.current=false;token.current++},[])
    const warnings=[...new Set([...(catalog?.warnings||[]),...(view?.graph?.warnings||[])])]
    return h('section',{className:'dls-project-models',hidden:!visible},
      div('project-options',
        h('strong',null,t('源码模型')),view?.graph.nodes[0].framework&&note(view.graph.nodes[0].framework),
        !!catalog?.models?.length && h('select',{'aria-label':t('选择模型入口'),value:choice,disabled:!!loading||forwardBusy,
          onChange:e=>start(e.target.value,false)},catalog.models.map(x=>h('option',{key:x.id,value:x.id},`${x.name}   ·   ${x.file}  L${x.line}`))),
        catalog && note(`${catalog.models.length} 个候选 · ${catalog.scanned} 个文件`),
        btn('重新分析',()=>start(choice,true),{disabled:!!loading||forwardBusy}),
        btn('解析设置',()=>advanced(!manual),{'aria-expanded':manual,disabled:forwardBusy}),
        view&&h(DiagramExport,{key:JSON.stringify([view.graph.revision,view.graph.drawing?.id,shapes,topic]),graph:view.graph,shapes,initialTopic:topic,disabled:forwardBusy||!!incoming})),
      incoming && dirty && div('drawing-notice',t('会话图解已更新。当前输入尚未保存。'),
        btn('载入新图解',()=>start(incoming.model,true,true),{disabled:forwardBusy||!!loading})),
      notice && h('div',{className:'dls-drawing-notice',role:'status'},notice),
      h('section',{className:'dls-analysis-settings',hidden:!manual,'aria-label':t('本地解析设置')},
        div('project-options',h('label',null,t('静态分析解释器（自动查找失败时填写）'),
          h('input',{type:'text',value:python,placeholder:t('项目外的 Python 解释器'),onChange:e=>interpreter(e.target.value),disabled:!!loading||forwardBusy})),
          note('默认只读分析源码，不执行项目。更换解释器后点“重新分析”。')),
        view&&observed&&h(DiagramExport,{key:observed,graph:view.graph,runId:observed,disabled:forwardBusy}),
        h('p',null,t('需要补画或复核时，在会话中输入 '),h('code',null,'/dlstudio-model-graph'),t('，再说明希望展开的模块和输入。'))),
      view && h(api.panelBoundary,{key:`inputs-${view.graph.revision}`},h(Forward,{graph:view.graph,visible,python,onShapes:fill,onDirty,
        suppliedShapes:view.graph.drawing?.shapes,displayId:view.graph.drawing?.id,
        onInvalidate:latest,onPending,onRecord:record=>{if(record.status!=='failed')latest(record.runId);onForward(record,view.graph)}})),
      warnings.length>0 && h('details',{className:'dls-scan-warnings'},h('summary',null,`${t('分析范围与提示')} · ${warnings.length}`),
        warnings.slice(0,25).map((msg,i)=>h('p',{key:i},msg))),
      loading && div('scan-result',h('progress',{'aria-label':loading}),h('strong',null,loading),note('只读分析，不加载模型或权重。')),
      !loading&&!view && div('scan-result',h('strong',null,error || t('未找到可识别的模型定义')),
        note(error?'检查本地 Python 和所选目录后重新分析，也可以打开已有诊断。':'请确认模型定义位于当前项目，动态构造的模型可使用推理记录查看。'),
        div('tools',btn('切换工作区',api.goHome),btn('打开诊断',diagnose))),
      view && h(SourceGraph,{key:`graph-${view.graph.drawing?.id||view.graph.revision}`,view,visible,setReference,shapes,topic,onTopic}))
  }

  return {ProjectModels,DiagramExport}
}
