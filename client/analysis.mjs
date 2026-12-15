import { studioMeasurementIssue } from '../plugin/core/records.js'

// The only durable state is a view preference and references to host-verified
// results. A reload must never restore a draft insertion, ticket or pending run.
export function studioAnalysisPreferences(storage,sessionId,projectId){
  const valid=typeof sessionId==='string' && !!sessionId && typeof projectId==='string' && /^[a-f0-9]{64}$/.test(projectId)
  const key=valid?`dlstudio:analysis:1:${sessionId}:${projectId}`:''
  const clean=row=>{
    if(!['program','ai'].includes(row?.mode) || typeof row.model!=='string'||typeof row.revision!=='string'||
        !/^[a-f0-9]{16}$/.test(row.model) || !/^[a-f0-9]{64}$/.test(row.revision))return null
    const runId=typeof row.runId==='string'&&/^[a-f0-9]{32}$/.test(row.runId)?row.runId:''
    return {mode:row.mode,model:row.model,revision:row.revision,runId,measured:!!runId&&row.measured===true,
      displayId:typeof row.displayId==='string'&&/^(?:[a-f0-9]{32}){1,2}$/.test(row.displayId)?row.displayId:'',
      topic:Number.isInteger(row.topic)&&row.topic>=0&&row.topic<=8?row.topic:0}
  }
  return {
    load(){
      if(!valid)return null
      try{return clean(JSON.parse(storage.getItem(key)))}catch{return null}
    },
    reset(){
      if(valid)try{storage.removeItem(key)}catch{}
    },
    save(row){
      const safe=clean(row)
      if(!valid||!safe)return false
      try{storage.setItem(key,JSON.stringify(safe));return true}catch{return false}
    }
  }
}

export function studioAnalysisRound(phase='choice',mode=null){
  const requestId=Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('')
  return {phase,mode,requestId,displayId:'',shapes:[]}
}

// A failed or cancelled run can already have consumed its request ID on the host.
// Keep the editor mounted for correction, but never reuse that correlation.
export function studioRetryForward(round,requestId){
  if(round.mode!=='ai'||round.phase!=='forward'||requestId!==round.requestId)return round
  return {...studioAnalysisRound('forward','ai'),editorId:round.editorId||requestId,...(round.recovered?{recovered:true}:{}),...(round.plan?{plan:round.plan}:{})}
}

export function studioAnalysisResume(saved,graph,intent){
  const drawing=graph.drawing
  const resume=saved?.model===graph.id&&saved.revision===graph.revision
  const newer=!!drawing&&(intent==='incoming'||(intent==='resume'&&!!saved&&saved.displayId!==drawing.id))
  const mode=newer?'ai':intent==='program'?'program':intent==='resume'&&saved?.model===graph.id?saved.mode:null
  const phase=intent==='program'?'ready':mode?'idle':'choice'
  const topic=resume&&drawing?.id===saved.displayId?saved.topic:null
  return {round:studioAnalysisRound(phase,mode),
    topic:mode==='ai'&&drawing?.topics?.length?(topic!=null&&topic<=drawing.topics.length?topic:1):0,
    restoreId:resume&&!newer?saved.runId:'',measured:!!(resume&&saved.measured&&!newer)}
}

export function studioAnalysisMatch(round,graph,hint){
  return !!(graph && hint && round?.mode==='ai' && round.phase==='waiting' &&
    (!round.runId||round.persistent===true||round.measurementExpires>Date.now()) &&
    /^[a-f0-9]{32}$/.test(hint.id) && /^[a-f0-9]{32}$/.test(round.requestId) && hint.requestId===round.requestId && !hint.legacy &&
    hint.id!==graph.drawing?.id && hint.model===graph.id && hint.revision===graph.revision)
}

export function studioAnalysisView(view,round,drawing){
  if(!studioAnalysisMatch(round,view?.graph,drawing))throw new Error('图解和本轮分析不一致，请核对入口与版本。')
  if(round.runId && drawing.shapes?.length && JSON.stringify(drawing.shapes)!==JSON.stringify(round.shapes))
    throw new Error('图解输入与本次实测不一致。已保留实测，请按本次输入重新绘图。')
  const graph={...view.graph,drawing,drawingNotice:''}
  return {view:{...view,graph,ix:{...view.ix,graph}},
    round:{...round,phase:'ready',displayId:drawing.id,shapes:round.runId?round.shapes:drawing.shapes||[]}}
}

export function studioMeasuredRound(round,{record,measurementId,measurementExpires,persistent,reused,head,adopted,measurementNotice,experiment},shapes,now=Date.now()){
  if(round.mode!=='ai'||round.phase!=='forward'||!Array.isArray(shapes))throw Error('本轮前向分析已变化，请重新预检。')
  const issue=studioMeasurementIssue(record,shapes)
  if(issue)throw Error(issue)
  if(measurementId!==round.requestId||!Number.isSafeInteger(measurementExpires)||(persistent!==true&&measurementExpires<=now))
    throw Error('本次实测关联无效或已过期，请重新预检，或仅按源码分析。')
  const {plan,...base}=round
  if(plan&&['file','head','mode','digest'].some(key=>plan.experiment[key]!==experiment?.[key]))throw Error('实测与实验配置不一致，请重新核验。')
  return {...base,phase:'draft',runId:record.runId,measurementExpires,shapes,...(experiment?{experiment}:{}),
    ...(persistent===true?{persistent:true,reused:reused===true,head,adopted:adopted===true}:{}),
    ...(measurementNotice?{measurementNotice}:{}),
    ...(record.status==='partial'?{statsGap:'complex'}:{})}
}

export function studioReuseRequest(row,snapshot,requestId,experiment){
  if(!row||row.reason)throw Error(row?.reason||'请选择一条可用记录。')
  const legacy=row.legacy===true,check=!!experiment||legacy||snapshot?.edited===true
  if(experiment&&(legacy||['head','file','digest','mode'].some(key=>experiment[key]!==row.experiment?.[key])))throw Error('实测与所选配置不符，请重新匹配。')
  if(check&&(!Array.isArray(snapshot?.inputs)||!snapshot.params))throw Error(snapshot?.error||'请先核对原输入和构造参数。')
  return {runId:row.runId,requestId,legacy,inputs:check?snapshot.inputs:null,params:check?snapshot.params:null,...(experiment?{experiment}:{})}
}

export function studioResumeMeasurement(graph,active,record,saved){
  if(active?.persistent!==true||!/^[a-f0-9]{32}$/.test(active.measurementId)||active.runId!==record?.runId)
    throw Error('实测回执不匹配，请重新核验记录。')
  const round=studioMeasuredRound({mode:'ai',phase:'forward',requestId:active.measurementId,displayId:''},{...active,record},active.shapes)
  const drawing=graph.drawing
  const complete=drawing?.requestId===round.requestId&&!drawing.legacy&&drawing.model===graph.id&&drawing.revision===graph.revision
  if(complete&&JSON.stringify(drawing.shapes)!==JSON.stringify(round.shapes))throw Error('图解输入与实测不一致，请重新核验记录。')
  const same=saved?.model===graph.id&&saved.revision===graph.revision&&saved.runId===active.runId&&saved.displayId===drawing?.id
  return {round:{...round,phase:complete?'ready':'waiting',displayId:complete?drawing.id:''},
    measured:!complete||!!(same&&saved.measured),topic:complete&&drawing.topics?.length?(same&&saved.topic<=drawing.topics.length?saved.topic:1):0}
}

export function studioDraftOptions(round,graph,observed,append,active){
  const {requestId,runId,measurementExpires}=round
  const valid=()=>active()&&round.mode==='ai'&&['draft','waiting'].includes(round.phase)&&
    (!runId||(observed?.runId===runId&&(round.persistent===true||measurementExpires>Date.now())))
  return {graph,requestId,append,valid,...(runId?{measured:true}:{}),
    ...(runId&&round.experiment?{experiment:{head:round.experiment.head,digest:round.experiment.digest,mode:round.experiment.mode}}:{}),
    ...(runId&&round.reused?{reused:true}:{}),
    ...(runId&&round.statsGap==='complex'?{statsGap:'complex'}:{})}
}

export function studioComplexGap(record){
  return record.status==='partial'&&record.statsGap==='complex'&&!studioMeasurementIssue(record)
}

// Compute coverage from actual root events and registered instances. Never
// infer a transfer from shapes, call order, or the parameters of a static node.
export function studioRunSummary(record){
  const entries=record.events.filter(e=>e.kind==='enter')
  const roots=entries.filter(e=>e.parentCallId==null)
  const root=roots.length===1?roots[0]:null
  const end=root&&record.events.find(e=>e.kind==='exit'&&e.callId===root.callId)
  const seen=new Set(entries.map(e=>e.moduleId))
  const dims=ports=>(ports||[]).map(t=>`[${t.shape.join(',')}]`).join(' + ')
  return {calls:entries.length,reused:entries.length-seen.size,modules:seen.size,
    unobserved:record.modules.filter(m=>!seen.has(m.id)).map(m=>m.path||m.type),
    input:dims(root?.inputs),output:dims(end?.outputs),
    complexGap:studioComplexGap(record),complete:record.status==='completed'&&!!end}
}
