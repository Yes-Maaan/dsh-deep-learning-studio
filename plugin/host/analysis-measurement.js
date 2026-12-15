import {check,load,locateSource,receipts} from './storage.js'
import {label,positive} from './atlas-sections.js'
import {studioMeasurementIssue} from '../core/records.js'

const lifetime=30*60*1000
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)

// The preflight digest covers all inputs, including controls. Keep only their
// ordered tensor shapes and the host receipt. Never index runs by a tool argument.
export function completeMeasurement(record,shapes){
  return Array.isArray(shapes) && !studioMeasurementIssue(record,shapes)
}

export function clearMeasurement(state,message='本次临时实测已被新请求替代。请在“项目实测”选择原记录。'){
  if(state.measurement)state.lastMeasurement={id:state.measurement.id,message}
  clearTimeout(state.measurement?.timer)
  state.measurement=undefined
}

// An import used by the live model need not have been followed by the static
// scanner. Both source sets must still match before sharing the observation.
export async function verifySources(binding,graph,record){
  const files=record.source?.files
  const entry=graph.nodes[0]?.signature?.entry?.file
  check(files&&entry&&Object.hasOwn(files,entry)&&Object.keys(files).length<=1025,'缺少可核验的入口源码清单。请在原会话核对记录。')
  const changed='实测依赖的源码已变化。请还原对应版本再核验。'
  check(files[entry]===graph.files[entry],changed)
  for(const name of Object.keys(files)){
    if(Object.hasOwn(graph.files,name))check(files[name]===graph.files[name],changed)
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
  const link={id,receipt,graph:prior.graph,revision:prior.revision,shapes,expires,experiment:prior.experiment}
  guard()
  clearMeasurement(state)
  state.measurement=link
  link.timer=setTimeout(()=>{if(state.measurement===link)clearMeasurement(state,'临时实测关联已过期。请在“项目实测”重新核验记录。')},lifetime)
  link.timer.unref?.()
  return {measurementId:id,measurementExpires:expires}
}

export function checkMeasurement(binding,link){
  const {state}=binding
  binding.guard()
  check(link&&state.measurement===link,'当前会话没有这次实测关联。请在“项目模型”选择已有实测。')
  check(Date.now()<link.expires,'临时实测关联已过期。请在“项目模型”重新核验记录。')
  check(!state.projectJob,'工作台正在重新扫描入口。请等待扫描结束后重试。')
  check(link.graph===state.structure,'已重新载入模型入口。请在“项目模型”选择已有实测。')
}

export async function readMeasurement(binding,args,signal){
  const {session,state,scope}=binding
  const link=state.measurement
  const id=args.measurementId??args.requestId
  if(state.lastMeasurement?.id===id&&link?.id!==id)check(false,state.lastMeasurement.message)
  checkMeasurement(binding,link)
  check(link.id===id,'当前会话的实测请求号不符。请使用最新的绘图草稿。')
  check(link.graph.id===args.model,'实测与当前模型入口不符。请切回原入口。')
  check(args.revision===undefined||args.revision===link.revision,'实测版本与请求不符。请重新核对入口。')
  check(args.shapes===undefined||same(args.shapes,link.shapes),'形状与本次实测不符，请沿用本次入口形状。')
  const index=await receipts(session,state,signal)
  const row=index.get(`${scope}/${link.receipt.runId}`)
  check(row?.synthetic===true&&row.measurementId===link.id&&row.entryId===args.model&&
    row.revision===link.revision&&row.sha256===link.receipt.sha256,'未能核实原合成前向回执。请在原会话检查记录。')
  try{
    if(link.experiment)await binding.verifyExperiment(link.experiment,signal)
    const {record}=await load(binding,link.receipt)
    await verifySources(binding,link.graph,record)
    checkMeasurement(binding,link)
    return {link,record}
  }catch(error){
    if(!signal.aborted&&state.measurement===link)clearMeasurement(state,'临时实测的记录或源码核验失败。请核对原始文件。')
    throw error
  }
}

// Module names may be supplied dynamically by user code. Exclude arbitrary
// labels, filenames and tensor paths. Bound both individual calls and pages.
const modulePath=path=>path===''?'':path.length<=192&&/^[\p{L}_0-9]+(?:\.[\p{L}_0-9]+)*$/u.test(path)?label(path,null):null
function measurementIndex(record){
  const modules=new Map(record.modules.map(m=>[m.id,modulePath(m.path)]))
  const calls=new Map(),entered=new Set()
  for(const e of record.events){
    if(e.kind==='enter'){
      entered.add(e.moduleId)
      calls.set(e.callId,{enter:e,offset:calls.size,upstream:new Set(),consumers:0})
    }else calls.get(e.callId).exit=e
  }
  for(const {from,to} of record.edges){
    const source=calls.get(from),target=calls.get(to)
    if(source.exit.seq<target.enter.seq&&!target.upstream.has(from)){
      target.upstream.add(from)
      source.consumers++
    }
  }
  const unexecuted=[]
  let unexecutedCount=0
  for(const m of record.modules)if(!entered.has(m.id)){
    unexecutedCount++
    if(unexecuted.length<24)unexecuted.push(modules.get(m.id))
  }
  const gaps={unexecuted,unexecutedCount,
    unexecutedTruncated:unexecutedCount>24,warnings:record.warnings.length,
    ...(record.statsGap==='complex'?{statsGap:'complex'}:{}),
    note:'仅列本次模块边界。未进入的注册模块不证明分支原因。upstream 仅含直接观测依赖，缺边不代表独立。null 表示未采集或已隐藏。'}
  return {calls,modules,gaps}
}

function measurementRow({enter,exit,upstream},modules){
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
  row.upstream=[]
  for(const from of upstream){
    if(row.upstream.length===64){row.truncated=true;break}
    row.upstream.push(from)
  }
  if(parentCallId!=null&&enter.inputs.length&&!upstream.size)row.noObservedProducer=true
  return row
}

export function measurementPage(record,shapes,offset=0){
  const {calls,modules,gaps}=measurementIndex(record)
  check(offset<calls.size,'实测分页超出本次调用范围。')
  const page={shapes,total:calls.size,offset,nextOffset:null,gaps,calls:[]}
  let size=0
  for(const call of calls.values()){
    if(call.offset<offset)continue
    const row=measurementRow(call,modules)
    size+=Buffer.byteLength(JSON.stringify(row))
    if(page.calls.length&&(size>12000||page.calls.length>=32))break
    page.calls.push(row)
  }
  const next=offset+page.calls.length
  if(next<calls.size)page.nextOffset=next
  return page
}

const samePorts=(a,b)=>a.length===b.length&&a.every(({shape},i)=>
  shape.length===b[i].shape.length&&shape.every((n,j)=>n===b[i].shape[j]))
const bytes=value=>Buffer.byteLength(JSON.stringify(value))

// Keep the original enter order for lookup. A numbered family is only a
// sampling hint, never evidence that distinct modules share weights or edges.
export function measurementOverview(record,shapes){
  const {calls,modules,gaps}=measurementIndex(record)
  check(calls.size,'实测分页超出本次调用范围。')
  const paths=new Map(),families=new Map(),root=record.events[0].callId
  let firstStage,lastStage,last
  const branches=[],stages=[]
  for(const call of calls.values()){
    const {moduleId,parentCallId}=call.enter,path=modules.get(moduleId)
    const key=path??moduleId
    if(!paths.has(key))paths.set(key,{first:call,count:0})
    const group=paths.get(key)
    group.count++
    group.last=call
    last=call
    if(!group.changed&&group.first!==call&&(!samePorts(group.first.enter.inputs,call.enter.inputs)||
      !samePorts(group.first.exit.outputs,call.exit.outputs)))group.changed=call
    if(parentCallId===root){firstStage??=call;lastStage=call;stages.push(call)}
    const {enter,exit,upstream,consumers}=call
    if(consumers>1||upstream.size>1||enter.inputs.length>1||exit.outputs.length>1||
      (upstream.size===1&&calls.get(upstream.values().next().value).consumers>1))branches.push(call)
    if(path&&/\d$/.test(path)){
      const family=path.replace(/\d+$/,'')
      if(!families.has(family))families.set(family,{first:call})
      families.get(family).last=call
    }
  }
  const selected=new Set([calls.get(root),firstStage,lastStage,last])
  selected.delete(undefined)
  for(const group of paths.values())if(group.changed){
    selected.add(group.first).add(group.changed).add(group.last)
  }
  for(const group of families.values())if(group.first.enter.parentCallId===root)selected.add(group.first).add(group.last)
  for(const call of branches)selected.add(call)
  for(const group of paths.values())if(group.count>1)selected.add(group.first).add(group.last)
  for(const call of stages)selected.add(call)
  for(const group of families.values())selected.add(group.first).add(group.last)
  if(calls.size<=32)for(const call of calls.values())selected.add(call)

  gaps.note+=' 总览省略的调用已执行，详情按 offset 查阅。'
  const result={shapes,total:calls.size,gaps,overview:true,calls:[],omitted:calls.size,truncated:false}
  // Reserve space for the largest possible count and flag. Long Unicode names
  // can exhaust the budget by themselves. Keep counts and exact input shapes.
  let remaining=12*1024-bytes(result)
  while(remaining<4096&&gaps.unexecuted.length){
    remaining+=bytes(gaps.unexecuted.pop())
    gaps.unexecutedTruncated=true
  }
  check(remaining>=0,'入口形状超出实测总览预算，请按页查看。')
  for(const call of selected){
    if(remaining<96||result.calls.length>=48)break
    const row=measurementRow(call,modules)
    row.offset=call.offset
    const group=paths.get(row.modulePath??call.enter.moduleId)
    if(group.count>1){row.pathCalls=group.count;row.shapeChanged=!!group.changed}
    const size=bytes(row)+1
    if(size>remaining)continue
    remaining-=size
    result.calls.push(row)
    result.omitted--
  }
  result.calls.sort((a,b)=>a.offset-b.offset)
  result.truncated=result.omitted>0||result.calls.some(row=>row.truncated)||gaps.unexecutedTruncated
  return result
}
