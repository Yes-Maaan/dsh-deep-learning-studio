import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioAnalysisMatch,studioAnalysisPreferences,studioAnalysisResume,studioAnalysisRound,studioAnalysisView,studioRunSummary} from '../client/analysis.mjs'
import {studioForwardTransition} from '../client/forward.mjs'
import {studioReplayOverview} from '../client/project.mjs'
import {studioOverviewView} from '../client/overview.mjs'
import {architectureLayout} from '../client/architecture.mjs'
import {validateRecord} from '../plugin/core/records.js'

const model='a'.repeat(16),revision='b'.repeat(64),projectId='c'.repeat(64),displayId='d'.repeat(32),runId='e'.repeat(32)
const graph={id:model,revision,projectId,drawing:{id:displayId,topics:[{},{}]}}
const row={mode:'ai',model,revision,displayId,runId,topic:2,measured:true}

test('同会话重进只恢复视图，首次、其他工作区、失效编号与不可写存储安全降级',()=>{
  const data=new Map(),storage={setItem:(k,v)=>data.set(k,v),getItem:k=>data.get(k),removeItem:k=>data.delete(k)}
  const preferences=studioAnalysisPreferences(storage,'one',projectId)
  assert.equal(studioAnalysisResume(preferences.load(),graph,'resume').round.phase,'choice')
  assert.ok(preferences.save({...row,ticket:'ignored',trustPartial:true,requestId:runId,python:'private',shapes:[[8,9]]}))
  assert.deepEqual(preferences.load(),row)
  assert.doesNotMatch([...data.values()][0],/requestId|ticket|trust|private|shapes/)
  assert.equal(studioAnalysisPreferences(storage,'two',projectId).load(),null)
  assert.equal(studioAnalysisPreferences(storage,'one','a'.repeat(64)).load(),null)
  const restore=studioAnalysisResume(preferences.load(),graph,'resume')
  assert.equal(restore.round.phase,'idle');assert.equal(restore.topic,2);assert.equal(restore.measured,true)
  assert.equal(restore.restoreId,runId);assert.notEqual(restore.round.requestId,runId)
  const newer=studioAnalysisResume(row,{...graph,drawing:{id:'0'.repeat(32),topics:[{}]}},'resume')
  assert.equal(newer.measured,false);assert.equal(newer.topic,1);assert.equal(newer.restoreId,'')
  assert.equal(studioAnalysisResume(row,{...graph,revision:'f'.repeat(64)},'resume').restoreId,'')
  assert.equal(studioAnalysisResume(row,{...graph,id:'0'.repeat(16)},'resume').round.phase,'choice')
  assert.equal(studioAnalysisResume(null,graph,'program').round.phase,'ready')
  assert.equal(studioAnalysisResume(null,graph,'incoming').round.phase,'idle')
  const denied=studioAnalysisPreferences(null,'one',projectId)
  assert.equal(denied.load(),null);assert.equal(denied.save(row),false)
  assert.equal(preferences.save({...row,model:'bad'}),false)
  preferences.reset();assert.equal(preferences.load(),null)
  assert.ok(preferences.save(row))
  data.set([...data.keys()][0],'invalid')
  assert.equal(preferences.load(),null)
})

test('仅本轮匹配的新图解才将 AI 草稿等待切换到完成，重复、缺失及旧图不消费',()=>{
  const round=studioAnalysisRound('waiting','ai'),view={graph,ix:{graph},record:{static:true}}
  const drawing={model,revision,requestId:round.requestId,id:'1'.repeat(32),shapes:[[1,7]],topics:[{}]}
  for(const patch of [{requestId:undefined},{requestId:'0'.repeat(32)},{id:displayId},{revision:'stale'},{model:'other'},{legacy:true},{id:''}]){
    assert.equal(studioAnalysisMatch(round,graph,{...drawing,...patch}),false)
    assert.throws(()=>studioAnalysisView(view,round,{...drawing,...patch}),/不一致/)
  }
  const update=studioAnalysisView(view,round,drawing)
  assert.equal(update.view.record,view.record)
  assert.equal(update.view.ix.graph.drawing,drawing)
  assert.equal(view.graph.drawing.id,displayId)
  assert.equal(update.round.phase,'ready');assert.equal(update.round.displayId,drawing.id)
  assert.equal(studioAnalysisMatch(update.round,graph,drawing),false)
  assert.equal(studioForwardTransition(null,update.round,true,'a').action,'none')
  const prior={expires:Date.now()+10000,scope:'a',requestId:round.requestId,mode:'ai',shapes:'[[1,7]]'}
  assert.equal(studioForwardTransition(prior,update.round,true,'a').action,'revoke')
  assert.equal(studioForwardTransition(prior,{...update.round,shapes:[[1,8]]},true,'a').action,'revoke')
})

function capture(name){
  const r=validateRecord(JSON.parse(readFileSync(new URL(`../verification/${name}.json`,import.meta.url),'utf8')))
  const calls=new Map(),modules=new Map(r.modules.map(m=>[m.id,{...m,instances:[]}]))
  r.events.forEach((e,first)=>{
    if(e.kind==='enter'){
      const m=modules.get(e.moduleId),c={id:e.callId,m,first,parent:e.parentCallId,occurrence:e.occurrence,inputs:e.inputs}
      calls.set(e.callId,c);m.instances.push(c)
    }else calls.get(e.callId).outputs=e.outputs
  })
  return {r,ix:{calls,modules}}
}

test('同一次真实记录提供简图、详细数据流和实测摘要，未执行分支不混入',()=>{
  for(const key of ['stacked/demo','transformer/demo','release/sequence-studio','live/fault']){
    const {r,ix}=capture(key),summary=studioRunSummary(r)
    const {graph:observed,flow}=studioReplayOverview(r,ix)
    assert.equal(observed.id,r.runId);assert.equal(summary.calls,ix.calls.size)
    const view=studioOverviewView(observed,{id:'incorrect'},1,null,flow)
    const simple=view.layout(view.shapeFlow([[999]]),1160),detail=architectureLayout(r,ix)
    assert.equal(simple.measured,true);assert.equal(view.current,null)
    const inputs=simple.nodes.filter(n=>n.kind==='input').map(n=>n.detail)
    const expected=detail.nodes.filter(n=>n.field==='inputs').map(n=>`[${n.shape.replaceAll('×',',')}]`)
    assert.deepEqual(inputs,expected)
    assert.equal(inputs.join(' + '),summary.input)
    if(r.status==='completed'){
      assert.equal(summary.complete,true)
      assert.equal(simple.nodes.filter(n=>n.kind==='output').map(n=>n.detail).join(' + '),summary.output)
    }else assert.equal(summary.complete,false)
    assert.ok(observed.nodes.every(n=>ix.calls.has(n.id)))
  }
  const details=studioRunSummary({status:'partial',modules:[{id:1},{id:2},{id:3,path:'other'}],events:[
    {kind:'enter',moduleId:1,callId:1},{kind:'enter',moduleId:2,callId:2,parentCallId:1},
    {kind:'enter',moduleId:2,callId:3,parentCallId:1}]})
  assert.equal(details.reused,1);assert.deepEqual(details.unobserved,['other']);assert.equal(details.complete,false)
  assert.equal(details.output,'')
})
