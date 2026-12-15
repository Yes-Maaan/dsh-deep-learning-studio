import {check,digest,runId,Notice,locateSource} from './storage.js'
import {studioRevision,prepareDrawing} from './graph-skill.js'
import {withDrawingFills} from './drawing-overview.js'
import {findLegacyDiagram,restoreLegacyDiagram} from './legacy.js'

// No extra project file or custom session event is required. DSH stores the
// arguments and result of a successful display tool together in its own log.
// Reconstruct only our own direct calls and only after rechecking their proof.
function displayReceipt(e){
  if(e.type!=='tool/result'||e.data?.error)return
  const m=e.data?.message
  if(m?.isError || m?.role!=='tool')return
  const call=m.toolCallId||m.source?.callId
  if(typeof call!=='string'||!Array.isArray(m.content))return
  for(const item of m.content){
    if(item.type!=='text'||typeof item.text!=='string'||item.text.length>2048||!item.text.startsWith('{"canvas":"dlstudio/v1"'))continue
    let r
    try{r=JSON.parse(item.text)}catch{continue}
    if(r.displayed===true&&runId(r.id)&&digest(r.revision)&&digest(r.checksum))return {call,r}
  }
}

export async function lastDisplayRequest(binding){
  const {session,guard}=binding
  if(!session?.readEvents||!Number.isSafeInteger(session.seq))return null
  const first=Math.max(session.inheritedEventCount||0,session.seq-8192)
  const results=new Map()
  for(let end=session.seq;end>first;){
    guard()
    const start=Math.max(first,end-128)
    const list=await session.readEvents(start,end)
    guard()
    for(let i=list.length-1;i>=0;i--){
      const e=list[i],d=e.data
      if(['working-directory/change','workspace-root/change'].includes(e.type))return null
      const hit=displayReceipt(e)
      if(hit)results.set(hit.call,hit.r)
      if(e.type!=='tool/call'||d?.name!=='dlstudio_graph'||!results.has(d.callId))continue
      const r=results.get(d.callId)
      if(typeof d.arguments!=='string'||d.arguments.length>384*1024)continue
      let args
      try{args=JSON.parse(d.arguments)}catch{continue}
      if(args?.action==='display'&&args.revision===r.revision&&args.model===r.model&&/^[a-f0-9]{16}$/.test(r.model)&&
        args.requestId===r.requestId&&(r.requestId===undefined||runId(r.requestId))){
        // The checksum checked by drawingFor covers the expanded steps. Never
        // resolve a saved call against a new run or a different measurement.
        return {model:r.model,id:r.id,checksum:r.checksum,revision:r.revision,args:withDrawingFills(args,r.fills)}
      }
    }
    end=start
  }
  return null
}

const header=d=>({id:d.id,model:d.payload.model,revision:d.payload.revision,legacy:d.payload.legacy,
  ...(d.payload.requestId?{requestId:d.payload.requestId}:{})})
export async function drawingHint(binding,catalog){
  const {state,guard}=binding
  if(state.drawing)return header(state.drawing)
  if(!state.recoveryChecked){
    let candidate=await lastDisplayRequest(binding)
    if(!candidate && catalog){
      const old=await findLegacyDiagram(binding,catalog)
      if(old)candidate={model:old.model,id:old.key,legacy:old}
    }
    guard()
    if(state.drawing)return header(state.drawing)
    state.recovery=candidate
    state.recoveryChecked=!!catalog||!!candidate
  }
  const row=state.recovery
  return row?{id:row.id,model:row.model,revision:row.revision,legacy:!!row.legacy,
    ...(row.args?.requestId?{requestId:row.args.requestId}:{})}:null
}

export async function drawingFor(binding,graph){
  const {state,guard}=binding
  const revision=studioRevision(binding,graph)
  const candidate=state.recovery
  if(!state.drawing&&candidate?.model===graph.id){
    const args=candidate.legacy?await restoreLegacyDiagram(binding,graph,candidate.legacy):candidate.args
    check(args,'旧图无法核对，请在本会话重新绘制。')
    const drawing=await prepareDrawing(binding,graph,args,!!candidate.legacy,true)
    guard()
    check(candidate.legacy||drawing.checksum===candidate.checksum,'引用或图解已变化，需重新绘制。')
    if(!state.drawing)state.drawing={...drawing,id:candidate.id}
  }
  const drawing=state.drawing
  if(!drawing||drawing.payload.model!==graph.id)return null
  check(drawing.payload.revision===revision,'当前源码与会话重绘的版本不同，请重新绘制。')
  for(const name of Object.keys(drawing.sources))await locateSource(binding,{source:{files:drawing.sources}},name)
  guard()
  if(state.drawing!==drawing)throw new Notice('会话图解刚刚更新，请重新查看。')
  return {id:drawing.id,...drawing.payload}
}
