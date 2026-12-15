import { studioNodeKey, studioLayoutKey, readStudioLayout, saveStudioLayout, studioArrangeScene, shiftStudioNodes, alignStudioNodes, studioPreferManual } from './arrangement.mjs'

export function studioLayoutSelection(scene,keys,key,extend){
  const item=scene.entries.get(key)
  if(!item)return []
  if(!extend||scene.entries.get(keys[0])?.group!==item.group)return [key]
  return keys.includes(key)?keys.filter(k=>k!==key):[...keys,key]
}

function studioSameOffsets(a,b){
  if(a.size!==b.size)return false
  for(const [key,[x,y]] of a){
    const point=b.get(key)
    if(!point||Math.abs(x-point[0])>.001||Math.abs(y-point[1])>.001)return false
  }
  return true
}

// One edit is a whole gesture, not each intermediate pointer position.
export function studioLayoutChange(state,points,action='edit'){
  const {past,future}=state
  if(action==='undo')return past.length?{points:past.at(-1),past:past.slice(0,-1),future:[...future,state.points]}:state
  if(action==='redo')return future.length?{points:future.at(-1),past:[...past,state.points],future:future.slice(0,-1)}:state
  if(studioSameOffsets(state.points,points))return state
  return {points,past:[...past.slice(-19),state.points],future:[]}
}

export function useStudioArrangement(React,{base,record,graph,scopeId,opened,active,view,move,fit,clear,port,t,pauseId}){
  const {useMemo,useState,useRef,useLayoutEffect,createElement:h}=React
  const storage=useMemo(()=>{try{return globalThis.localStorage}catch{}},[])
  const key=useMemo(()=>studioLayoutKey(record,graph,scopeId,opened),[record,graph,scopeId,opened])
  const initial=useMemo(()=>{
    let points=readStudioLayout(storage,key)
    let scene=studioArrangeScene(base,points,port)
    // A formerly visible control may have moved to the parameter list.
    // Keep independent edits to the tensor cards that still exist.
    for(const id of points.keys())if(!scene.entries.has(id))points.delete(id)
    if(scene.collision){
      points=new Map();scene=studioArrangeScene(base,points,port)
    }
    return {base,scene,history:{points,past:[],future:[]},keys:[],message:''}
  },[base,key,storage])
  const [edited,update]=useState(null),[preview,render]=useState(null)
  const [multi,setMulti]=useState(false)
  const state=edited?.base===base?edited:initial
  const {keys,history}=state
  const current=preview?.base===base?preview:null
  const scene=current?.scene||state.scene
  const gesture=useRef(null),suppress=useRef(false)
  function cancel(){
    const g=gesture.current
    if(g?.frame)cancelAnimationFrame(g.frame)
    gesture.current=null
    render(null)
    if(g?.target?.hasPointerCapture(g.id))g.target.releasePointerCapture(g.id)
  }
  useLayoutEffect(()=>{
    cancel()
    setMulti(false)
    if(pauseId!=null||!active)update(previous=>previous&&{...previous,keys:[],message:''})
    const blur=()=>cancel()
    window.addEventListener('blur',blur)
    return ()=>{
      window.removeEventListener('blur',blur)
      if(gesture.current?.frame)cancelAnimationFrame(gesture.current.frame)
    }
  },[base,active,pauseId])
  useLayoutEffect(()=>{
    if(!state.message)return
    const timer=setTimeout(()=>update(previous=>previous===state?{...state,message:''}:previous),3500)
    return ()=>clearTimeout(timer)
  },[state])
  function message(text){update({...state,message:t(text)})}
  function commit(points,action='edit',selection=keys,candidate){
    const next=studioLayoutChange(history,points,action)
    if(next===history&&(action==='undo'||action==='redo'))return
    const layout=next===history?state.scene:candidate||studioArrangeScene(base,next.points,port)
    if(layout.collision){message('位置太近，请给卡片和连线留出间距。');return}
    const saved=next===history&&action!=='tidy'||saveStudioLayout(storage,key,next.points)
    const note=!saved?'本机存储不可用，布局仅在本次视图保留。':action==='tidy'?'已自动整理':
      action==='undo'?'已撤销':action==='redo'?'已重做':''
    update({base,scene:layout,history:next,keys:selection,message:t(note)})
    if(action!=='edit')fit(true,layout)
  }
  function tidy(){
    cancel();setMulti(false)
    const keep=history.points.size?studioPreferManual(state.scene,base):false
    if(keep!==false){
      update({...state,keys:[],message:t(keep?'当前布局的连线冲突更少，已保留。':'连线过多，无法完整比较，已保留手动布局。')})
      fit(true,state.scene)
      return
    }
    commit(new Map(),'tidy',[])
  }
  function align(mode){
    const points=alignStudioNodes(state.scene,history.points,keys,mode)
    if(points)commit(points)
  }
  function handleDown(e){
    if(e.button!==0||e.isPrimary===false||gesture.current)return
    suppress.current=false
    const target=e.target.closest('[role=button]'),id=e.pointerId
    const node=target?.getAttribute('data-arrange')
    if(target&&!node){
      setMulti(false);update({...state,keys:[],message:''});return
    }
    if(!node){
      clear();update({...state,keys:[],message:''})
      e.currentTarget.setPointerCapture(id)
      gesture.current={id,target:e.currentTarget,pan:true,x:e.clientX-view.x,y:e.clientY-view.y}
      return
    }
    const selection=keys.includes(node)?keys:studioLayoutSelection(state.scene,keys,node,multi||e.shiftKey)
    target.setPointerCapture(id)
    gesture.current={id,target,x:e.clientX,y:e.clientY,z:view.z,selection}
  }
  function sample(g){
    const shifted=shiftStudioNodes(state.scene,history.points,g.selection,g.dx/g.z,g.dy/g.z,g.z,!g.alt)
    if(!shifted)return null
    return {base,...shifted,keys:g.selection,scene:studioArrangeScene(base,shifted.points,port)}
  }
  function handleMove(e){
    const g=gesture.current
    if(!g||g.id!==e.pointerId)return
    if(g.pan){move(v=>({...v,x:e.clientX-g.x,y:e.clientY-g.y}));return}
    g.dx=e.clientX-g.x;g.dy=e.clientY-g.y;g.alt=e.altKey
    if(!g.dragging){
      if(Math.hypot(g.dx,g.dy)<4)return
      g.dragging=true;suppress.current=true;clear()
    }
    if(!g.frame)g.frame=requestAnimationFrame(()=>{
      g.frame=null
      if(gesture.current===g)render(sample(g))
    })
  }
  function handleUp(e){
    const g=gesture.current
    if(!g||g.id!==e.pointerId)return
    if(!g.pan&&g.dragging){
      g.dx=e.clientX-g.x;g.dy=e.clientY-g.y;g.alt=e.altKey
      const last=sample(g)
      if(last)commit(last.points,'edit',g.selection,last.scene)
    }
    cancel()
  }
  function choose(e,node,extend){
    const selection=studioLayoutSelection(state.scene,keys,node,extend)
    const crossed=extend&&keys.length&&state.scene.entries.get(keys[0])?.group!==state.scene.entries.get(node)?.group
    update({...state,keys:selection,message:crossed?t('仅可对齐同一容器的节点，已切换选区。'):''})
    if(extend){e.preventDefault();e.stopPropagation();clear()}
  }
  function handleClick(e){
    if(suppress.current&&e.detail!==0){
      suppress.current=false;e.stopPropagation();e.preventDefault();return
    }
    const node=e.target.closest('[data-arrange]')?.getAttribute('data-arrange')
    if(node)choose(e,node,multi||e.shiftKey)
  }
  function handleKey(e){
    if(e.key==='Escape'){
      cancel();setMulti(false);update({...state,keys:[],message:''});clear();return
    }
    if(gesture.current)return
    if((e.ctrlKey||e.metaKey)&&!e.altKey&&['z','y'].includes(e.key.toLowerCase())){
      const redo=e.shiftKey||e.key.toLowerCase()==='y'
      e.preventDefault();e.stopPropagation();commit(null,redo?'redo':'undo');return
    }
    const node=e.target.closest('[data-arrange]')?.getAttribute('data-arrange')
    if(!node)return
    if((multi||e.shiftKey)&&['Enter',' '].includes(e.key)){choose(e,node,true);return}
    if(!e.shiftKey)return
    const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key]
    if(!delta)return
    const selection=keys.includes(node)?keys:[node],step=e.altKey?1:10
    e.preventDefault();e.stopPropagation()
    const shifted=shiftStudioNodes(scene,history.points,selection,delta[0]*step,delta[1]*step,view.z,false)
    if(shifted)commit(shifted.points,'edit',selection)
  }
  const lost=e=>{if(gesture.current?.id===e.pointerId)cancel()}
  const props={onPointerDown:handleDown,onPointerMove:handleMove,onPointerUp:handleUp,onPointerCancel:lost,
    onLostPointerCapture:lost,onClickCapture:handleClick,'data-dragging':!!current}
  const selected=current?.keys||keys
  const overlay=h('g',{className:'arch-arrangement',pointerEvents:'none','aria-hidden':true,'data-conflict':scene.collision},
    selected.map(id=>{
      const entry=scene.entries.get(id)
      if(!entry)return null
      const {node,x,y}=entry,pad=4/view.z
      return h('rect',{key:id,x:x+node.x-pad,y:y+node.y-pad,width:node.width+pad*2,height:node.height+pad*2,rx:node.field?24:13})
    }),current?.guides.map(({axis,value})=>h('line',{key:axis,...axis==='x'?
      {x1:value,x2:value,y1:scene.top||0,y2:(scene.top||0)+scene.height}:
      {x1:scene.left||0,x2:(scene.left||0)+scene.width,y1:value,y2:value}})))
  const hint=t('拖动模块或输入输出框，Shift 多选同组节点，Alt 暂停吸附')
  const tools=h(React.Fragment,null,
    h('button',{type:'button','aria-pressed':multi,className:'arch-multi',title:hint,onClick:()=>{
      setMulti(!multi);clear();update({...state,keys:multi?[]:keys,message:multi?'':t('点选同一容器的节点，再选择对齐方式。')})
    }},t('多选')),
    h('select',{className:'arch-align',value:'',disabled:keys.length<2,title:hint,'aria-label':t('对齐与等距分布'),onChange:e=>align(e.target.value)},
      h('option',{value:'',disabled:true},keys.length>1?`${t('对齐')} (${keys.length})`:t('对齐')),
      ...[['left','左对齐'],['centerX','水平居中'],['right','右对齐'],['top','顶对齐'],['centerY','垂直居中'],['bottom','底对齐'],['spaceX','水平等距'],['spaceY','垂直等距']]
        .map(([id,label])=>h('option',{key:id,value:id,disabled:id.startsWith('space')&&keys.length<3},t(label)))),
    h('button',{type:'button',onClick:tidy,title:t('优先减少连线交叉，保留冲突更少的手动布局，可撤销')},t('自动整理')),
    h('button',{type:'button',onClick:()=>commit(null,'undo'),disabled:!history.past.length,title:t('撤销布局调整 (Ctrl+Z)')},t('撤销')),
    history.future.length>0&&h('button',{type:'button',onClick:()=>commit(null,'redo'),title:t('重做布局调整 (Ctrl+Y)')},t('重做')))
  const feedback=current?(scene.collision?t('位置太近，松开将还原'):t('松开落位 · Alt 暂停吸附 · Esc 取消')):state.message
  return {scene,props,overlay,tools,hint,gesture,feedback,handleKey}
}
