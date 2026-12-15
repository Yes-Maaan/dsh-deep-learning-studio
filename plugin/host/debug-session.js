import {check, Notice, runId} from './storage.js'

// The client names static nodes. Only the host resolves a path, and the
// running model must independently match it to a registered module.
export function debugPoints(graph,rows){
  check(Array.isArray(rows)&&rows.length<=32,'一次调试最多设置 32 个断点。')
  const byId=new Map(graph.nodes.map(n=>[n.id,n])),keys=new Set()
  return rows.map(row=>{
    check(row&&typeof row==='object'&&!Array.isArray(row)&&Object.keys(row).length===3,
      '断点须指定模块、输入或输出和调用次数。')
    const {moduleId,kind,occurrence}=row,n=byId.get(moduleId)
    check(Number.isSafeInteger(moduleId)&&n&&typeof n.path==='string'&&n.path.length<=1024&&
      !/[\x00-\x1f]/.test(n.path)&&['enter','exit'].includes(kind)&&
      Number.isSafeInteger(occurrence)&&occurrence>=0&&occurrence<=10000,'断点与当前入口不匹配。')
    check(!['ModuleList','ModuleDict','ParameterList','ParameterDict'].includes(n.type?.split('.').pop())&&
      (!n.functionalSite||n.site||n.conditionalSite),
      '该位置没有可暂停的模块调用。请展开并选择实际执行的子模块。')
    const key=JSON.stringify([n.path,kind,occurrence])
    check(!keys.has(key),'断点重复。');keys.add(key)
    return {path:n.path,kind,occurrence}
  })
}

const active=status=>['starting','running','paused','stopping'].includes(status)
const invalid='调试已结束或控制窗口已变化，请重新预检。'

// Holds one live interpreter per session. A detached run outlives the short
// start command but not its workspace, view lease, timeout, or plugin owner.
export function debugSession(id,breakpoints,guard,controller,limits={}){
  check(runId(id),'调试编号无效。')
  const pauseMs=limits.pauseMs??300000, leaseMs=limits.leaseMs??30000
  let remaining=limits.runMs??120000,since=Date.now(),expires=0,seq=0
  let status='starting',error='',send=null,receipt=null,deadline,lease,wake,coalesce
  const recent=[]
  let bytes=0
  function notify(){clearTimeout(coalesce);coalesce=null;wake?.()}
  function stop(message=''){
    if(!active(status)||status==='stopping')return
    error=message;status='stopping';expires=0
    clearTimeout(deadline);clearTimeout(lease);notify()
    controller.abort()
  }
  function renew(){
    clearTimeout(lease)
    if(active(status)&&status!=='stopping'){
      lease=setTimeout(()=>stop('控制页面已断开，调试终止。'),leaseMs)
      lease.unref?.()
    }
  }
  function budget(){
    clearTimeout(deadline)
    const paused=status==='paused'
    since=Date.now()
    expires=since+(paused?pauseMs:remaining)
    deadline=setTimeout(()=>stop(paused?'单次暂停已满五分钟。':'调试累计运行超过 120 秒。'),paused?pauseMs:remaining)
    deadline.unref?.()
  }
  function checkLease(){
    guard()
    if(active(status)&&status!=='stopping'&&Date.now()>=expires)stop(status==='paused'?'暂停已超时。':'调试运行已超时。')
  }
  function onReady(write){
    checkLease();controller.signal.throwIfAborted()
    check(status==='starting'&&typeof write==='function',invalid)
    send=write;status='running';notify()
  }
  function onEvent(event){
    controller.signal.throwIfAborted()
    check(status==='running'&&event.seq>seq,'收到乱序调试事件，已中断。')
    seq=event.seq
    const length=Buffer.byteLength(JSON.stringify(event))
    recent.push({event,length});bytes+=length
    // Bound both the session cache and each status reply. A burst may be
    // coalesced, but never lose a pause. Full evidence is in the final record.
    while(recent.length>1&&(recent.length>128||bytes>192*1024))bytes-=recent.shift().length
    if(event.paused){
      checkLease();controller.signal.throwIfAborted()
      remaining-=Math.max(0,Date.now()-since)
      status='paused';budget();notify()
    }else if(wake&&!coalesce)coalesce=setTimeout(notify,65)
  }
  function settle(result,problem){
    clearTimeout(deadline);clearTimeout(lease);expires=0;send=null
    if(problem?.exitUnconfirmed){status='failed';error='尚未确认调试进程退出，请检查本地进程。'}
    else if(controller.signal.aborted){status=error?'failed':'stopped'}
    else if(problem){status='failed';error=problem instanceof Notice?problem.message:'前向调试异常，请检查模型、解释器及保护范围。'}
    else {
      receipt=result
      status=result.status==='failed'?'failed':'completed'
      if(status==='failed')error='前向执行失败，可在本次实测中查看已采集的调用。'
      if(result.status==='partial')error='记录为部分完成，请在本次实测中查看采集说明。'
    }
    notify()
  }
  async function read(after,signal){
    check(Number.isSafeInteger(after)&&after>=0&&after<=seq,'调试事件位置无效。')
    checkLease();renew()
    if(after===seq&&['starting','running','stopping'].includes(status)&&!wake){
      signal.throwIfAborted()
      await new Promise(resolve=>{
        const timer=setTimeout(done,4000)
        function done(){
          clearTimeout(timer);signal.removeEventListener('abort',done)
          wake=null;resolve()
        }
        wake=done;signal.addEventListener('abort',done,{once:true})
      })
      signal.throwIfAborted();checkLease()
    }
    const events=recent.filter(v=>v.event.seq>after).map(v=>v.event)
    return {phase:status,seq,events,skipped:Math.max(0,(events[0]?.seq??after+1)-after-1),
      expires:status==='paused'?expires:0,error,...receipt}
  }
  async function control(action,expected,verify){
    checkLease()
    if(action==='stop'){
      stop()
      return {phase:status,seq}
    }
    check(['into','over','next','continue'].includes(action)&&status==='paused'&&expected===seq&&send,
      '当前停点已变化，未执行重复或过期的指令。')
    try{await verify()}catch(err){stop('源码或调试环境已变化，已终止本次前向。');throw err}
    checkLease()
    check(status==='paused'&&expected===seq&&send,'当前停点已变化。')
    status='running';budget();renew()
    try{await send({action,seq:expected})}catch{stop('调试指令发送失败。');throw new Notice('调试指令发送失败，正在停止。')}
    return {phase:status,seq}
  }
  controller.signal.addEventListener('abort',()=>stop(),{once:true})
  budget();renew()
  return {id,breakpoints,onReady,onEvent,read,control,settle,stop}
}
