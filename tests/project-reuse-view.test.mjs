import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {studioBridge} from '../client/bridge.mjs'
import {studioAnalysisTarget,studioMeasurementLabel,studioMeasurementSelection,studioMoreMeasurements} from '../client/project.mjs'
import {studioAnalysisRound,studioAnalysisMatch,studioResumeMeasurement,studioReuseRequest,studioDraftOptions,studioMeasuredRound} from '../client/analysis.mjs'
import {studioAutoPreflight,studioForwardTransition} from '../client/forward.mjs'
import {studioGraphPrompt} from '../client/conversation.mjs'

const graph={id:'a'.repeat(16),revision:'b'.repeat(64)}
const bytes=readFileSync(new URL('../verification/transformer/demo.json',import.meta.url))
const record=JSON.parse(bytes),{runId}=record
const shapes=[...record.events.find(event=>event.kind==='enter').inputs.map(t=>t.shape),null]
const first=studioAnalysisRound('forward','ai'),{requestId}=first
const row={runId,createdAt:record.createdAt,summary:'float32 · zeros',config:'c'.repeat(64),head:'d'.repeat(40),reason:'',legacy:false}
const active={runId,head:row.head,measurementId:requestId,persistent:true,reused:true,measurementExpires:1,shapes}
const drawing={id:'e'.repeat(32),model:graph.id,revision:graph.revision,requestId,shapes,topics:[{},{}]}

test('恢复时等待中的入口优先于另一入口旧图，手选入口和明确载入图解仍优先',()=>{
  const list={models:[{id:'A'},{id:'B'}],drawing:{model:'A',id:'old'},pendingMeasurementModel:'B'}
  for(const saved of [null,{model:'A',displayId:''}]){
    assert.equal(studioAnalysisTarget(list,'',saved,'resume'),'B')
    assert.equal(studioAnalysisTarget(list,'A',saved,'resume'),'A')
    assert.equal(studioAnalysisTarget(list,'',saved,'incoming'),'A')
    assert.equal(studioAnalysisTarget({...list,pendingMeasurementModel:'missing'},'',saved,'resume'),'A')
  }
})

test('优先可用记录，保留手选与首个拒绝原因，区分原提交和首次核验',()=>{
  const legacy={...row,legacy:true,runId:'2'.repeat(32),config:''}
  const unavailable={...row,reason:'提交已改变',runId:'3'.repeat(32)}
  const rows=[unavailable,legacy,row]
  assert.equal(studioMeasurementSelection(rows,''),row)
  assert.equal(studioMeasurementSelection(rows,legacy.runId),legacy)
  assert.equal(studioMeasurementSelection([],''),undefined)
  assert.throws(()=>studioReuseRequest(unavailable,null,requestId),/提交已改变/)
  assert.match(studioMeasurementLabel(row),/^候选 .*d{10} · 设置 c{10} .*float32/)
  assert.match(studioMeasurementLabel(legacy),/运行时提交未知/)
  assert.match(studioMeasurementLabel({...row,adopted:true}),/首次核验 d{10}/)
})

test('只在编辑后或旧记录接入时绑定完整输入及构造参数，不带解释器或预检票',()=>{
  const inputs=[{kind:'tensor',dtype:'float32',shape:[2,3],fill:'ones'},{kind:'none'},{kind:'bool',value:false}]
  const params={layers:2},snapshot={inputs,params,form:{path:'private',ticket:'private'}}
  assert.deepEqual(studioReuseRequest(row,snapshot,requestId),{runId,legacy:false,requestId,inputs:null,params:null})
  for(const legacy of [true,false]){
    const candidate={...row,legacy},edited=!legacy
    assert.deepEqual(studioReuseRequest(candidate,{...snapshot,edited},requestId),{runId,legacy,requestId,inputs,params})
    assert.throws(()=>studioReuseRequest(candidate,{inputs,edited,error:'缺少层数'},requestId),/缺少层数/)
  }
})

test('后续页追加旧记录，按运行编号去重并保留手选，不能合并不同提交',()=>{
  const previous={rows:[row],head:row.head,nextOffset:1}
  const legacy={...row,legacy:true,runId:'4'.repeat(32)}
  const page={head:row.head,rows:[row,legacy],nextOffset:null}
  const result=studioMoreMeasurements(previous,page)
  assert.deepEqual(result.rows,[row,legacy]);assert.equal(result.nextOffset,null)
  assert.equal(studioMeasurementSelection(result.rows,legacy.runId),legacy)
  assert.throws(()=>studioMoreMeasurements(previous,{...page,head:'other'}),/刷新列表/)
  assert.equal(previous.rows.length,1)
})

test('持久实测恢复仅进入等待或已完成图解，旧时限不影响匹配，跨请求图解不能顶替',()=>{
  const waiting=studioResumeMeasurement(graph,active,record)
  assert.equal(waiting.round.phase,'waiting');assert.equal(waiting.measured,true)
  assert.equal(studioAnalysisMatch(waiting.round,graph,drawing),true)
  assert.equal(studioAnalysisMatch({...waiting.round,persistent:false},graph,drawing),false)
  assert.equal(studioDraftOptions(waiting.round,graph,record,false,()=>true).valid(),true)
  const other={...drawing,requestId:studioAnalysisRound().requestId}
  assert.equal(studioResumeMeasurement({...graph,drawing:other},active,record).round.phase,'waiting')
  assert.equal(studioAnalysisMatch(waiting.round,graph,other),false)
  const done=studioResumeMeasurement({...graph,drawing},active,record,{model:graph.id,revision:graph.revision,runId,displayId:drawing.id,topic:2})
  assert.equal(done.round.phase,'ready');assert.equal(done.topic,2);assert.equal(done.measured,false)
  assert.equal(studioDraftOptions(done.round,graph,record,false,()=>true).valid(),false)
  assert.throws(()=>studioResumeMeasurement({...graph,drawing:{...drawing,shapes:[[3]]}},active,record),/输入/)
  for(const patch of [{persistent:false},{runId:'other'},{measurementId:null}])assert.throws(()=>studioResumeMeasurement(graph,{...active,...patch},record),/回执/)
})

test('显式复用才准备新草稿，复用页与恢复页不预检或消费预约，原 AI 预约仍可执行',()=>{
  const draft=studioMeasuredRound(first,{...active,record},shapes)
  assert.equal(draft.phase,'draft')
  const opts=studioDraftOptions(draft,graph,record,false,()=>true)
  const prompt=studioGraphPrompt(graph,opts.requestId,opts.measured,opts.statsGap,opts.reused)
  assert.match(prompt,/复用.*未重新运行/)
  assert.match(prompt,new RegExp(`inspect.*measurementId=${requestId}`))
  const display=prompt.split('\n').at(-1)
  assert.match(display,new RegExp(`display.*requestId=${requestId}.*measured=true`))
  assert.doesNotMatch(display,/measurementId/)
  const permit={requestId,scope:'form',expires:Date.now()+10000}
  for(const phase of ['reuse','ready','waiting']){
    const state={...first,phase}
    assert.equal(studioAutoPreflight(state,{field:'preview'},{visible:true,modelPane:true,scope:'form'}),false)
    assert.equal(studioForwardTransition(permit,state,true,'form').action,'revoke')
  }
  assert.equal(studioForwardTransition(permit,first,true,'form').action,'consume')
})

test('桥接按项目和会话读取，拒绝错配回执，仅在显式撤销时发送对应请求号',async()=>{
  const calls=[],root='workspace'
  const location={path:`.dlstudio/${'a'.repeat(64)}/${runId}/record.json`,sha256:createHash('sha256').update(bytes).digest('hex')}
  const responses={measurementList:{rows:[row],active},measurementUse:{...active,...location},restoreMeasured:location,quickRevoke:{revoked:true}}
  const remote={commands:{execute:async(session,line)=>{
    assert.equal(session,'current')
    const args=JSON.parse(line.slice('/dlstudio '.length))
    calls.push(args)
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(responses[args.action])}}}
  }},workspaceFiles:{readBytes:async()=>({ok:true,value:{data:bytes,eof:true,bytes:bytes.length}})}}
  const api=studioBridge({get:()=>remote},{sessionId:'current',workspace:root},new AbortController().signal,String)
  const payload=studioReuseRequest(row,null,requestId)
  const list=await api.measurementList(graph)
  assert.deepEqual(calls[0],{root,action:'measurementList',model:graph.id,revision:graph.revision})
  const restored=await api.restoreMeasured(graph,list.active.runId)
  assert.equal(studioResumeMeasurement(graph,list.active,restored).round.phase,'waiting')
  assert.deepEqual(calls.map(x=>x.action),['measurementList','restoreMeasured'])
  await api.measurementList(graph,100)
  assert.deepEqual(calls.at(-1),{...calls[0],offset:100})
  assert.equal((await api.measurementUse(graph,payload)).record.runId,runId)
  assert.deepEqual(calls.at(-1),{root,action:'measurementUse',model:graph.id,revision:graph.revision,...payload})
  const next=studioAnalysisRound().requestId
  await assert.rejects(api.measurementUse(graph,{...payload,requestId:next}),/复用回执/)
  await api.revokeMeasurement(requestId)
  assert.deepEqual(calls.at(-1),{root,action:'quickRevoke',requestId})
})
