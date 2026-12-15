import { studioOverview, studioOverviewSvg } from '../plugin/core/overview.js'
import { studioDisplayFlow } from '../plugin/core/shape-flow.js'

// Topic ids are local to each diagram. Only the validated step path links a
// topic to the source tree. A step number can coincide with an unrelated id.
export function studioOverviewView(graph, display, topic, scopeId, measuredFlow) {
  const root=graph.nodes[0], modules=new Map(graph.nodes.map(n=>[n.id,n]))
  const groups=new Set(graph.nodes.map(n=>n.parent))
  const current=!measuredFlow && display && display.model===graph.id && display.revision===graph.revision ? display : null
  const topics=current?.topics || [], index=topic ?? (topics.length ? 1 : 0)
  const diagram=topics[index-1], steps=new Map()
  if(diagram)for(const node of diagram.nodes.slice(1)) {
    const match=/^步骤[1-9]\d*\.模块([1-9]\d*)$/u.exec(node.path)
    const original=match && modules.get(Number(match[1]))
    if(original)steps.set(node.id,original)
  }
  const scope=(!diagram && groups.has(scopeId) && modules.get(scopeId)) || root
  function location(id) {
    const target=modules.get(id)
    if(!target)return null
    const parent=groups.has(id) ? target : modules.get(target.parent)
    return {id,scopeId:parent && parent!==root ? parent.id : null}
  }
  const key=JSON.stringify([graph.id,graph.revision,current?.id,topics.indexOf(diagram),scope.id,!!measuredFlow])
  function shapeFlow(shapes){return diagram ? null : measuredFlow || studioDisplayFlow(graph,shapes)}
  function layout(flow,width,selectedId,boundary){
    return studioOverview(diagram || graph,diagram ? diagram.nodes[0].id : scope.id,flow,
      {topic:!!diagram,measured:!!measuredFlow,width,selectedId,
        selectedPort:boundary?.kind==='input'?boundary.port:undefined,selectedOutput:boundary?.kind==='output'?boundary.port:undefined})
  }
  return {key,current,topics,diagram,steps,root,scope,modules,groups,location,shapeFlow,layout}
}

export function createStudioOverview(React,api) {
  const {createElement:h,useState,useRef,useMemo,useLayoutEffect}=React
  const {t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  const citation=src=>src && h('code',null,`${src.file} · L${src.line}`)
  const name=m=>m.path || m.type

  function OverviewPage({view,shapes,selected,onScope,onTopic,select,onDetail,onSource,active,measuredFlow,trail}) {
    const {current,topics,diagram,steps,scope,root,modules,groups,location}=view
    const [stepId,setStep]=useState(()=>trail.steps.get(diagram)), [zoom,setZoom]=useState('auto')
    const [boundary,mark]=useState(null)
    const [width,setWidth]=useState(720), viewport=useRef(null), keyboard=useRef(null)
    useLayoutEffect(()=>{
      const el=viewport.current
      if(active===false)return
      function resize(){if(el.clientWidth)setWidth(el.clientWidth)}
      resize()
      const observer=new ResizeObserver(resize)
      observer.observe(el)
      return ()=>observer.disconnect()
    },[active])

    const step=diagram?.nodes.find(n=>n.id===stepId && steps.get(n.id)?.id===selected) ||
      (selected!==root.id&&diagram?.nodes.find(n=>steps.get(n.id)?.id===selected))
    const focus=modules.get(selected) || scope
    const sites=focus.derivedPorts?.callSites
    const locationHint=sites?.length>1?`${sites.length} ${t('处候选位置')}`:citation(sites?.[0]||focus.site||focus.conditionalSite||focus.functionalSite||focus.source)
    const flow=useMemo(()=>view.shapeFlow(shapes),[view,shapes])
    const selectedId=boundary?undefined:diagram ? step?.id : focus.id
    const scene=useMemo(()=>view.layout(flow,width,selectedId,boundary),[view,flow,width,selectedId,boundary])
    const marked=boundary&&scene.nodes.find(n=>n.kind===boundary.kind&&n.port===boundary.port)
    // Only the shared SVG writer generates markup. Captions, notes and source
    // references below remain React text even for recovered session diagrams.
    const markup=useMemo(()=>({__html:studioOverviewSvg(scene)}),[scene])
    useLayoutEffect(()=>{
      if(keyboard.current!==null){
        viewport.current.querySelector(`[data-id="${keyboard.current}"]`)?.focus({preventScroll:true})
        keyboard.current=null
      }
    },[markup])
    const notes=current?.notes || []
    const ordered=notes.filter(n=>n.moduleId===focus.id).concat(notes.filter(n=>n.moduleId!==focus.id))
    const group=scene.nodes.find(n=>n.kind==='module' && n.members?.includes(selectedId))
    const siblings=diagram ? [] : (group?.members || []).map(id=>modules.get(id)).filter(Boolean)
    function enter(id){
      const dest=location(id)
      if(!dest)return
      if(diagram){trail.topic=topics.indexOf(diagram)+1;onTopic(0)}
      onScope(dest.scopeId)
      select(dest.id)
    }
    function switchTopic(index){
      if(diagram)trail.topic=topics.indexOf(diagram)+1
      onTopic(index)
      onScope(null)
      const target=topics[index-1],saved=trail.steps.get(target)
      const ref=target?.nodes.find(n=>n.id===saved)?.path?.match(/\.模块(\d+)$/u)
      select(ref?Number(ref[1]):root.id)
    }
    function activate(event){
      const key=event.type==='keydown'
      if(key && !['Enter',' '].includes(event.key))return
      const target=event.target.closest('g[data-id],g[data-port],g[data-output]')
      if(!target)return
      event.preventDefault()
      if(target.hasAttribute('data-port')||target.hasAttribute('data-output')){
        const kind=target.hasAttribute('data-output')?'output':'input'
        const port=Number(kind==='output'?target.dataset.output:target.dataset.port)
        mark(boundary?.kind===kind&&boundary.port===port?null:{kind,port});return
      }
      mark(null)
      const id=Number(target.dataset.id)
      if(!scene.nodes.some(n=>n.kind==='module' && n.id===id))return
      if(diagram){
        if(!steps.has(id))return
        setStep(id)
        trail.steps.set(diagram,id)
        select(steps.get(id).id)
      }else if(groups.has(id))return enter(id)
      else select(id)
      keyboard.current=key && id!==selectedId ? id : null
    }
    const fit=Math.min(1.25,width/scene.width)
    const scale=zoom==='auto'?Math.max(.8,fit):zoom??fit
    const percent=Math.round(100*scale)
    const heading=diagram?.title || name(scope)
    return h('section',{className:'dls-overview','aria-label':t('模型简图')},
      h('div',{className:'dls-overview-tools'},
        topics.length>0 && h('div',{className:'dls-tabs'},
          button('程序概览',()=>switchTopic(0),{'aria-pressed':!diagram}),
          button(!diagram&&trail.topic?'返回专题':'会话图解',()=>switchTopic(diagram?topics.indexOf(diagram)+1:trail.topic||1),{'aria-pressed':!!diagram})),
        diagram ? h('select',{'aria-label':t('会话专题'),title:heading,value:topics.indexOf(diagram)+1,
          onChange:e=>switchTopic(Number(e.target.value))},
          topics.map((topic,i)=>h('option',{key:i,value:i+1},`${i+1} / ${topics.length} · ${topic.title}`))) :
          h(React.Fragment,null,scope!==root && button('上一级',()=>enter(scope.parent)),
            scope!==root && button('全网',()=>enter(root.id)),
            h('strong',{title:heading},!topics.length && scope===root ? t(measuredFlow?'实测调用概览':'程序概览') : heading)),
        h('div',{className:'dls-overview-zoom'},
          button('−',()=>setZoom(Math.max(.1,scale/1.25)),{'aria-label':t('缩小'),disabled:scale<=.1}),
          h('button',{type:'button',title:t('原尺寸'),onClick:()=>setZoom(1)},`${percent}%`),
          button('+',()=>setZoom(Math.min(3,scale*1.25)),{'aria-label':t('放大'),disabled:scale>=3}),
          button('适应宽度',()=>setZoom(null),{'aria-pressed':zoom===null||zoom==='auto'&&fit===scale}))),
      h('div',{className:'dls-overview-scroll',ref:viewport,tabIndex:0,'aria-label':heading},
        h('div',{className:'dls-overview-drawing',style:{width:scene.width*scale},
          onClick:activate,onKeyDown:activate,dangerouslySetInnerHTML:markup})),
      h('div',{className:'dls-overview-info'},
        h('div',{className:'dls-overview-actions'},
          h('span',{'aria-live':'polite',title:name(focus)},marked?`${marked.label} · ${marked.detail}`:`${step?step.type+' → ':''}#${focus.id} ${name(focus)}`),
          siblings.length>1 && h('select',{'aria-label':t('同组模块'),value:focus.id,onChange:e=>select(Number(e.target.value))},
            siblings.map(m=>h('option',{key:m.id,value:m.id},name(m)))),
          !marked&&(step || (focus!==scope && groups.has(focus.id))) && button('进入原模块',()=>enter(focus.id)),
          button(marked?'查看范围内的数据流':'模块数据流',()=>onDetail(marked?scope.id:focus.id)),button('模块源码',()=>onSource(marked?scope.id:focus.id))),
        h('small',null,diagram ? t('会话专题 · 选择步骤查看对应模块') : t(measuredFlow?'实测调用 · 点击分组展开':'静态推导 · 点击分组展开'),
          current?.legacy && t(' · 旧版图解'), step?.source && t(' · 步骤依据'), ' ',step?.source?citation(step.source):locationHint),
        notes.length>0 && h('details',{className:'dls-overview-notes'},
          h('summary',null,`${t('会话说明')} · ${notes.length} · ${ordered[0].title}`),
          ordered.map((note,i)=>h('article',{key:i},h('strong',null,note.title),
            h('p',null,note.text),citation(note.source),
            modules.has(note.moduleId) && button('进入原模块',()=>enter(note.moduleId),{title:name(modules.get(note.moduleId))}))))))
  }
  return function Overview(props){
    const {graph,display,topic,scopeId,measuredFlow}=props
    const fallback=useMemo(()=>({topic:0,steps:new Map()}),[graph,display?.id])
    const view=useMemo(()=>studioOverviewView(graph,display,topic,scopeId,measuredFlow),[graph,display,topic,scopeId,measuredFlow])
    return view.root ? h(OverviewPage,{...props,trail:props.trail||fallback,key:view.key,view}) : h('small',null,t('暂无可显示的模块'))
  }
}
