import {check,load,locateSource,receipts} from './storage.js'
import {label,positive} from './atlas-sections.js'

const unavailable='本次实测未完成、已过期或与当前模型不匹配。请回到本会话核对前向记录。'
const lifetime=30*60*1000
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)

// The preflight digest covers all inputs, including controls. Keep only their
// ordered tensor shapes and the host receipt. Never index runs by a tool argument.
export function completeMeasurement(record,shapes){
  if(record.status!=='completed'||record.error||!record.events.length)return false
  const root=record.events[0]
  if(root.kind!=='enter'||record.modules.find(m=>m.id===root.moduleId)?.path!==''||
    !same(root.inputs?.map(t=>t.shape),shapes.filter(Boolean)))return false
  const stack=[]
  for(const event of record.events){
    if(event.kind==='enter'){
      if((!stack.length&&event!==root)||(event.parentCallId??null)!==(stack.at(-1)??null)||!event.inputs)return false
      stack.push(event.callId)
    }else if(event.kind!=='exit'||stack.pop()!==event.callId||!event.outputs)return false
  }
  return !stack.length
}

export function clearMeasurement(state){
  clearTimeout(state.measurement?.timer)
  state.measurement=undefined
}

// An import used by the live model need not have been followed by the static
// scanner. Both source sets must still match before sharing the observation.
async function verifySources(binding,graph,record){
  const files=record.source.files
  const entry=graph.nodes[0].signature.entry.file
  check(files[entry]===graph.files[entry]&&Object.keys(files).length<=1025,unavailable)
  for(const name of Object.keys(files)){
    if(Object.hasOwn(graph.files,name))check(files[name]===graph.files[name],unavailable)
    else await locateSource(binding,record,name)
  }
  for(const name of Object.keys(graph.files))await locateSource(binding,{source:{files:graph.files}},name)
}

export async function linkMeasurement(binding,prior,receipt,id){
  const {state,guard,projectId}=binding
  const {record}=await load(binding,receipt)
  const shapes=prior.spec.inputs.map(input=>input.shape??null)
  if(record.projectId!==projectId||!completeMeasurement(record,shapes))return {}
  await verifySources(binding,prior.graph,record)
  const expires=Date.now()+lifetime
  const link={id,receipt,graph:prior.graph,revision:prior.revision,shapes,expires}
  guard()
  clearMeasurement(state)
  state.measurement=link
  link.timer=setTimeout(()=>{if(state.measurement===link)clearMeasurement(state)},lifetime)
  link.timer.unref?.()
  return {measurementId:id,measurementExpires:expires}
}

export function checkMeasurement(binding,link){
  const {state}=binding
  binding.guard()
  check(link&&state.measurement===link&&link.graph===state.structure&&!state.projectJob&&Date.now()<link.expires,unavailable)
}

export async function readMeasurement(binding,args,signal){
  const {session,state,scope}=binding
  const link=state.measurement
  checkMeasurement(binding,link)
  check(link.id===(args.measurementId??args.requestId)&&link.graph.id===args.model&&
    (args.revision===undefined||args.revision===link.revision),unavailable)
  check(args.shapes===undefined||same(args.shapes,link.shapes),'形状与本次实测不符，请沿用本次入口形状。')
  const index=await receipts(session,state,signal)
  const row=index.get(`${scope}/${link.receipt.runId}`)
  check(row?.synthetic===true&&row.measurementId===link.id&&row.entryId===args.model&&
    row.revision===link.revision&&row.sha256===link.receipt.sha256,unavailable)
  try{
    const {record}=await load(binding,link.receipt)
    await verifySources(binding,link.graph,record)
    checkMeasurement(binding,link)
    return {link,record}
  }catch(error){
    if(!signal.aborted&&state.measurement===link)clearMeasurement(state)
    throw error
  }
}

// Module names may be supplied dynamically by user code. Exclude arbitrary
// labels, filenames and tensor paths. Bound both individual calls and pages.
const modulePath=path=>path===''?'':path.length<=192&&/^[\p{L}_0-9]+(?:\.[\p{L}_0-9]+)*$/u.test(path)?label(path,null):null
export function measurementPage(record,shapes,offset=0){
  const modules=new Map(record.modules.map(m=>[m.id,modulePath(m.path)]))
  const calls=new Map(),entered=new Set()
  for(const e of record.events){
    if(e.kind==='enter'){
      entered.add(e.moduleId)
      calls.set(e.callId,{enter:e,upstream:new Set()})
    }else calls.get(e.callId).exit=e
  }
  for(const {from,to} of record.edges){
    if(calls.get(from).exit.seq<calls.get(to).enter.seq)calls.get(to).upstream.add(from)
  }
  check(offset<calls.size,'实测分页超出本次调用范围。')
  const missing=record.modules.filter(m=>!entered.has(m.id))
  const gaps={unexecuted:missing.slice(0,24).map(m=>modules.get(m.id)),unexecutedCount:missing.length,
    unexecutedTruncated:missing.length>24,warnings:record.warnings.length,
    note:'仅列本次模块边界。未进入的注册模块不证明分支原因。upstream 仅含直接观测依赖，缺边不代表独立。null 表示未采集或已隐藏。'}
  const page={shapes,total:calls.size,offset,nextOffset:null,gaps,calls:[]}
  let size=0,index=0
  for(const {enter,exit,upstream} of calls.values()){
    if(index++<offset)continue
    const {callId,parentCallId,moduleId}=enter
    const row={callId,parentCallId:parentCallId??null,modulePath:modules.get(moduleId)}
    const ports=rows=>{
      if(rows.length>32)row.truncated=true
      return rows.slice(0,32).map(t=>{
        if(t.shape.length<=16)return t.shape
        row.truncated=true
        return null
      })
    }
    row.inputs=ports(enter.inputs)
    row.outputs=ports(exit.outputs)
    const identities=new Map()
    for(let i=0;i<row.inputs.length;i++){
      const {tensorId}=enter.inputs[i]
      if(!positive(tensorId))continue
      if(!identities.has(tensorId))identities.set(tensorId,[])
      identities.get(tensorId).push(i)
    }
    const shared=[...identities.values()].filter(group=>group.length>1)
    if(shared.length)row.sharedInputs=shared
    row.upstream=[...upstream].slice(0,64)
    if(upstream.size>64)row.truncated=true
    if(parentCallId!=null&&enter.inputs.length&&!upstream.size)row.noObservedProducer=true
    size+=Buffer.byteLength(JSON.stringify(row))
    if(page.calls.length&&(size>12000||page.calls.length>=32))break
    page.calls.push(row)
  }
  const next=offset+page.calls.length
  if(next<calls.size)page.nextOffset=next
  return page
}
