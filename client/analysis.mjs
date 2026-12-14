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

export function studioAnalysisResume(saved,graph,intent){
  const drawing=graph.drawing
  const resume=saved?.model===graph.id&&saved.revision===graph.revision
  const newer=!!drawing&&(intent==='incoming'||(intent==='resume'&&!!saved&&saved.displayId!==drawing.id))
  const mode=newer?'ai':intent==='program'?'program':intent==='resume'&&saved?.model===graph.id?saved.mode:null
  const phase=intent==='program'?'ready':mode?'idle':'choice'
  const topic=resume&&drawing?.id===saved.displayId?saved.topic:null
  return {round:studioAnalysisRound(phase,mode),
    topic:mode==='ai'&&drawing?.topics?.length?(topic!=null&&topic<=drawing.topics.length?topic:1):0,
    restoreId:resume?saved.runId:'',measured:!!(resume&&saved.measured&&!newer)}
}

export function studioAnalysisMatch(round,graph,hint){
  return !!(graph && hint && round?.mode==='ai' && round.phase==='waiting' &&
    /^[a-f0-9]{32}$/.test(hint.id) && /^[a-f0-9]{32}$/.test(round.requestId) && hint.requestId===round.requestId && !hint.legacy &&
    hint.id!==graph.drawing?.id && hint.model===graph.id && hint.revision===graph.revision)
}

export function studioAnalysisView(view,round,drawing){
  if(!studioAnalysisMatch(round,view?.graph,drawing))throw new Error('图解和本轮分析不一致，请核对入口与版本。')
  const graph={...view.graph,drawing,drawingNotice:''}
  return {view:{...view,graph,ix:{...view.ix,graph}},
    round:{...round,phase:'ready',displayId:drawing.id,shapes:drawing.shapes||[]}}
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
    complete:record.status==='completed'&&!!end}
}
