// Keep live observations apart from the static graph and the signed replay.
// A single new invocation invalidates the preceding output, even when shapes match.
export function studioDebugState(){
  return {id:'',status:'idle',active:false,current:null,byPath:new Map(),events:[],hit:[],
    error:'',expires:0,pending:false,seq:0,skipped:0}
}

export function studioDebugStartAtEntry(points,preference){
  // A root output is already the last boundary. Offer a way to step through
  // the whole model while retaining that breakpoint for the final output.
  return !points.length||(preference??points.every(p=>p.path===''&&p.kind==='exit'))
}

export function studioStepAvailability({active,status,current,pending,id}){
  const paused=!!(active && status==='paused' && current?.paused===true)
  const enabled=!!id && active && ['paused','running','starting'].includes(status)
  return {paused,step:enabled && paused && !pending,stop:enabled}
}

export function studioDebugActions(debug){
  const {step,stop}=studioStepAvailability(debug)
  const end=step&&debug.current.depth===0&&debug.current.kind==='exit'
  const actions=[
    ['continue',end?'完成前向':'继续','F5',end?'已到模型输出，完成本次前向并保存记录':'运行到下一个断点或结束',step],
    ['over','步过','F10','从输入运行到当前模块的输出，从输出前进到同级或上级边界',step&&!end],
    ['into','步入','F11','停在下一个模块输入或输出，遇到子模块时进入子模块',step&&!end],
    ['next','单步','F9','单步执行到下一个模块输出，查看该层结果',step&&!end],
    ['stop','停止','Shift+F5','请求终止这次前向',stop]
  ]
  return actions.map(([action,label,key,help,enabled])=>({action,label,key,enabled,
    help:!debug.active?'预检并确认启动调试，暂停后才能单步执行':end&&!enabled?'已到根模块输出，请完成本次前向':help}))
}

export function studioDebugKey(event,debug){
  if(!debug||event.defaultPrevented||event.altKey||event.ctrlKey||event.metaKey||event.isComposing||
     event.target?.isContentEditable||['INPUT','TEXTAREA','SELECT'].includes(event.target?.tagName))return
  if(!debug.active){
    if(event.key==='F5'&&!event.shiftKey&&debug.open){
      event.preventDefault();event.stopPropagation()
      if(!event.repeat&&!debug.locked)debug.open(debug.stopOnEntry)
    }
    return
  }
  const item=studioDebugActions(debug).find(a=>a.key===(event.shiftKey?'Shift+':'')+event.key)
  if(!item)return
  event.preventDefault();event.stopPropagation()
  if(!event.repeat&&item.enabled)debug.control(item.action)
}

export function studioDebugAdvance(state,reply,points){
  const {seq,events,phase,expires,error,skipped}=reply
  if(!Number.isSafeInteger(seq)||seq<state.seq||!Array.isArray(events)||events.length>128||
      !['starting','running','paused','stopping','completed','failed','stopped'].includes(phase))throw Error('调试状态与本次运行不匹配。')
  const active=['starting','running','paused','stopping'].includes(phase)
  const byPath=skipped?new Map():new Map(state.byPath),hit=[...state.hit]
  let current=state.current,last=state.seq
  for(const e of events){
    if(!Number.isSafeInteger(e.seq)||e.seq<=last||e.seq>seq||!['enter','exit'].includes(e.kind)||
       typeof e.path!=='string'||!Array.isArray(e.tensors))throw Error('调试事件顺序或字段异常。')
    current=e;last=e.seq
    const prior=byPath.get(e.path)
    if(e.kind==='enter')byPath.set(e.path,{enter:e})
    else byPath.set(e.path,{enter:prior?.enter?.callId===e.callId?prior.enter:undefined,exit:e})
    if(e.reason==='breakpoint')for(const point of points){
      if(e.path===point.path&&e.kind===point.kind&&(!point.occurrence||point.occurrence===e.occurrence)&&!hit.includes(point))hit.push(point)
    }
  }
  if(last!==seq||phase==='paused'&&(!current?.paused||current.seq!==seq))throw Error('未收到本次暂停的运行端回执。')
  const history=events.length?[...state.events,...events].slice(-80):state.events
  return {...state,status:phase,active,current,expires,error:error||'',seq,hit,byPath,events:history,
    skipped:state.skipped+(skipped||0),pending:false}
}

// Reads wait for a batch, a pause, or a bounded heartbeat on the host.
// Serialise updates so a late read can never undo a successful step command.
export function studioDebugDriver(api,graph,id,points,change,finish){
  let state={...studioDebugState(),active:true,id,status:'starting'},timer,closed=false,epoch=0,started=false,starting=false
  const update=patch=>{if(!closed){state={...state,...patch};change(state)}}
  const message=e=>String(e?.message||e)
  const stop=()=>api.debugControl(id,'stop',state.seq).catch(()=>{})
  function failure(e){
    if(closed)return
    clearTimeout(timer);epoch++
    stop()
    update({status:'failed',pending:false,active:false,expires:0,error:`${message(e)} 已请求停止，未确认退出时请检查本地进程。`})
    closed=true
  }
  async function read(token){
    if(closed||token!==epoch)return
    try{
      const reply=await api.debugRead(id,state.seq)
      if(closed||token!==epoch)return
      const next=studioDebugAdvance(state,reply,points)
      if(!next.active){
        if(reply.runId){
          if(reply.synthetic!==true||reply.entryId!==graph.id||reply.revision!==graph.revision)throw Error('实测记录与调试入口不匹配。')
          const record=await api.restoreMeasured(graph,reply.runId)
          if(closed||token!==epoch)return
          const paths=new Map()
          for(const m of record.modules)for(const name of m.aliases||[m.path])paths.set(name,m.id)
          next.hit=points.filter(point=>record.events.some(e=>e.moduleId===paths.get(point.path)&&e.kind===point.kind&&(!point.occurrence||point.occurrence===e.occurrence)))
          finish(record)
        }
        update(next);closed=true
        return
      }
      // A paused heartbeat carries no new data and should not disturb focus.
      if(next.status!==state.status||next.seq!==state.seq||state.pending)update(next)
      timer=setTimeout(()=>read(token),next.status==='paused'?8000:60)
    }catch(e){if(token===epoch)failure(e)}
  }
  async function control(action){
    if(closed||!state.active||state.status==='stopping'||(action!=='stop'&&(state.pending||state.status!=='paused')))return
    const token=++epoch
    clearTimeout(timer)
    update({pending:true,status:action==='stop'?'stopping':'running',expires:0})
    if(!started)return
    try{
      await api.debugControl(id,action,state.seq)
      if(!closed&&token===epoch){
        update({pending:false,status:action==='stop'?'stopping':'running',expires:0})
        read(token)
      }
    }catch(e){
      if(token!==epoch||closed)return
      if(action==='stop')return failure(e)
      // A source change can be detected while the process is paused. Wait
      // for the host to confirm termination instead of guessing its status.
      update({pending:true,status:'stopping',error:message(e)})
      try{await api.debugControl(id,'stop',state.seq);read(token)}catch{failure(e)}
    }
  }
  return {
    async start(ticket,trustPartial,stopOnEntry=false){
      if(closed||starting)throw Error('本次调试已失效。')
      starting=true
      update({})
      try{
        await api.debugStart(graph,id,ticket,trustPartial,points,stopOnEntry)
        started=true
        if(closed){await stop();return}
        if(state.status==='stopping')await api.debugControl(id,'stop',state.seq)
        read(epoch)
      }catch(e){
        if(!closed){update({active:false,status:'failed',pending:false,error:message(e)});closed=true;stop()}
        throw e
      }
    },
    control,
    dispose(){
      if(closed)return
      closed=true;epoch++;clearTimeout(timer)
      if(state.active)stop()
    }
  }
}

export function useStudioDebug(React,api,graph,enabled,visible,locked,onPending,onStart,onFinish){
  const {useState,useRef,useEffect}=React
  const [points,setPoints]=useState([]),[selected,selectModule]=useState(null),[detailToken,focusDetail]=useState(0)
  const [preference,preferEntry]=useState(null),[preflightToken,requestCheck]=useState(0)
  const [state,show]=useState(studioDebugState),live=useRef(null)
  const scope=JSON.stringify([graph?.id,graph?.revision,graph?.drawing?.id,enabled])
  function dispose(){
    const current=live.current
    if(!current)return
    live.current=null;current.dispose();onPending(false)
  }
  useEffect(()=>{
    setPoints([]);show(studioDebugState());focusDetail(0);preferEntry(null);requestCheck(0)
    const leave=()=>live.current?.control('stop')
    window.addEventListener('pagehide',leave)
    return ()=>{
      window.removeEventListener('pagehide',leave);dispose()
    }
  },[scope])
  useEffect(()=>{if(!visible)live.current?.control('stop')},[visible])
  const dismiss=()=>{if(!live.current)show(studioDebugState())}
  const stopOnEntry=studioDebugStartAtEntry(points,preference)
  return {...state,locked:locked||state.active,breakpoints:points,selected,selectModule,detailToken,preflightToken,stopOnEntry,
    preferEntry(value){if(!live.current&&!locked)preferEntry(value)},
    enterDetail(){focusDetail(n=>n+1)},
    open(fromEntry){
      if(!enabled||live.current||locked)return
      dismiss();preferEntry(fromEntry);focusDetail(n=>n+1);requestCheck(n=>n+1)
    },
    setBreakpoints(next){
      if(live.current||locked||next.length>32)return
      dismiss();setPoints(next)
      if(next.length!==points.length)preferEntry(null)
    },
    async start(ticket,trustPartial){
      if(live.current||!graph||!enabled||!visible||document.hidden||locked||!api.modelPaneActive?.())throw Error('请在当前模型页面确认调试。')
      const id=Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('')
      const driver=studioDebugDriver(api,graph,id,points,next=>{
        if(live.current!==driver)return
        show(next)
        if(!next.active){live.current=null;onPending(false)}
      },record=>{if(live.current===driver)onFinish(record)})
      live.current=driver;onStart();onPending(true)
      await driver.start(ticket,trustPartial,stopOnEntry)
    },control:action=>live.current?.control(action),dismiss}
}
