import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {studioBridge} from '../client/bridge.mjs'
import {studioAutoPreflight,studioForwardRun,studioLaunchStep,studioForwardGate,studioCancelledForward,studioForwardTransition} from '../client/forward.mjs'
import {studioAnalysisRound,studioMeasuredRound,studioDraftOptions,studioAnalysisView,studioAnalysisMatch,studioAnalysisResume,studioRetryForward} from '../client/analysis.mjs'

const graph={id:'1'.repeat(16),revision:'2'.repeat(64)},view={graph,ix:{graph},record:{static:true}}
const first=studioAnalysisRound('forward','ai'),{requestId}=first
const bytes=readFileSync(new URL('../verification/transformer/demo.json',import.meta.url))
const record=JSON.parse(bytes),{runId}=record
const shapes=[...record.events.find(e=>e.kind==='enter').inputs.map(t=>t.shape),null]
const measurementExpires=Date.now()+60000
const receipt={record,measurementId:requestId,measurementExpires}
const drawing={model:graph.id,revision:graph.revision,id:'3'.repeat(32),shapes,requestId,topics:[]}

test('仅在 AI 输入和环境齐备且本次尚未预检时自动预检，不代替本人确认',()=>{
  const state={visible:true,modelPane:true,scope:'edited'}
  const launch=studioLaunchStep({},true,null)
  const eligible=(change,step=launch)=>studioAutoPreflight(first,step,{...state,...change})
  assert.equal(eligible({}),true)
  for(const change of [{visible:false},{modelPane:false},{permit:{}},{preview:{}},{pending:'busy'},{previous:state.scope}])assert.equal(eligible(change),false)
  assert.equal(eligible({},studioLaunchStep({error:'缺少参数',field:'param:depth'},true,null)),false)
  assert.equal(eligible({},studioLaunchStep({},false,null)),false)
  for(const phase of ['choice','draft','waiting','ready','idle'])assert.equal(studioAutoPreflight({...first,phase},launch,state),false)
  const preview={ticket:'ticket',allowed:true,partial:true,expires:measurementExpires}
  assert.equal(studioForwardGate(preview,false),false)
  assert.equal(studioForwardGate({...preview,allowed:false},true),false)
  assert.equal(studioForwardGate(preview,true),true)
})

test('即时与预约在前向后交付同一关联号，重试草稿、匹配返图和切换导出均不重复执行',async()=>{
  for(const after of [false,true]){
    const requests=[],root='workspace',ticket='once'
    const location={path:`.dlstudio/${'a'.repeat(64)}/${runId}/record.json`,sha256:createHash('sha256').update(bytes).digest('hex')}
    const run={synthetic:true,runId,measurementId:requestId,measurementExpires}
    const exported={model:graph.id,revision:graph.revision,path:`.dlstudio/${'a'.repeat(64)}/diagrams/${runId}/model.html`}
    const responses={quickRun:run,quickRunAfter:run,open:location,exportMeasured:exported,quickRevoke:{revoked:true}}
    const remote={commands:{execute:async(session,line)=>{
      assert.equal(session,'current')
      const request=JSON.parse(line.slice('/dlstudio '.length))
      requests.push(request)
      return {ok:true,value:{result:{kind:'success',text:JSON.stringify(responses[request.action])}}}
    }},workspaceFiles:{readBytes:async()=>({ok:true,value:{data:bytes,eof:true,bytes:bytes.length}})}}
    const api=studioBridge({get:()=>remote},{sessionId:'current',workspace:root},new AbortController().signal,String)
    const result=await studioForwardRun(api,first,after,ticket,true)
    const draft=studioMeasuredRound(first,result,shapes)
    assert.equal(draft.phase,'draft')
    assert.deepEqual(requests,[after?{root,action:'quickRunAfter',requestId,ticket,mode:'ai-first',displayId:''}:
      {root,action:'quickRun',requestId,ticket,trustPartial:true},{action:'open',runId}])
    const waiting={...draft,phase:'waiting'}
    for(const stage of [draft,waiting]){
      let active=true
      const options=studioDraftOptions(stage,graph,result.record,stage===waiting,()=>active)
      assert.deepEqual(Object.keys(options).sort(),['append','graph','measured','requestId','valid'])
      assert.equal(options.measured,true);assert.equal(options.requestId,requestId);assert.equal(options.valid(),true)
      active=false;assert.equal(options.valid(),false)
      await assert.rejects(studioForwardRun(api,stage,after,ticket,true),/不接受/)
    }
    const updated=studioAnalysisView(view,waiting,drawing)
    assert.equal(updated.round.runId,runId);assert.equal(updated.view.record,view.record)
    assert.equal(studioAnalysisMatch(updated.round,graph,drawing),false)
    await api.exportGraph(updated.view.graph,{runId:updated.round.runId})
    await api.revokeMeasurement(requestId)
    assert.deepEqual(requests.slice(2),[{root,action:'exportMeasured',model:graph.id,revision:graph.revision,runId},{root,action:'quickRevoke',requestId}])
  }
})

test('拒绝过期、错误关联、失败和不完整根调用，静态备选另起编号且不附实测信息',()=>{
  for(const patch of [{measurementId:null},{measurementId:'x'},{measurementExpires:0},{measurementExpires:undefined},
    {record:{...record,status:'failed'}},{record:{...record,events:record.events.slice(0,-1)}},{record:{...record,events:[]}}])
    assert.throws(()=>studioMeasuredRound(first,{...receipt,...patch},shapes),/实测|前向/)
  const fallback=studioAnalysisRound('draft','ai')
  const options=studioDraftOptions(fallback,graph,null,false,()=>true)
  assert.notEqual(options.requestId,requestId);assert.equal('measured' in options,false);assert.equal(options.valid(),true)
  assert.equal(studioAnalysisMatch({...fallback,phase:'waiting'},graph,drawing),false)
  const saved={model:graph.id,revision:graph.revision,runId,mode:'ai',measured:true}
  const resume=studioAnalysisResume(saved,graph,'resume')
  assert.equal(resume.restoreId,runId);assert.equal(studioDraftOptions(resume.round,graph,record,false,()=>true).valid(),false)
})

test('区分前向异常、缺失调用、形状错配和历史采集缺口，不回显异常原文',()=>{
  const run=(change,inputs=shapes)=>studioMeasuredRound(first,{...receipt,record:{...record,...change}},inputs)
  const partial={status:'partial'}
  assert.throws(()=>run({...partial,events:[]}),/未采集到模型入口/)
  assert.throws(()=>run({...partial,events:record.events.slice(0,-1)}),/缺少返回记录/)
  assert.throws(()=>run({...partial,warnings:['private']}),/前向已返回.*采集限制/)
  assert.throws(()=>run({},[[99]]),/输入与预检不一致/)
  const events=[...record.events.slice(0,-1),{...record.events.at(-1),kind:'error',error:'private'}]
  assert.throws(()=>run({status:'failed',events,error:'private'}),error=>
    /调用 #\d+ 异常结束/.test(error.message)&&!error.message.includes('private'))
  assert.throws(()=>run({status:'failed',error:'private'}),/前向执行失败/)
  assert.throws(()=>run({...partial,statsGap:'complex'}),/未核实的采集限制/)
})

test('失败或取消后保留表单，修正时换用新关联，迟到的旧回执不覆盖当前轮次',()=>{
  const retry=studioRetryForward(first,requestId),again=studioRetryForward(retry,retry.requestId)
  assert.notEqual(retry.requestId,first.requestId);assert.notEqual(retry.requestId,again.requestId)
  assert.equal(retry.editorId,requestId);assert.equal(again.editorId,requestId)
  assert.equal(studioRetryForward(retry,requestId),retry)
  assert.throws(()=>studioMeasuredRound(retry,receipt,shapes),/关联/)
  const draft=studioMeasuredRound(retry,{...receipt,measurementId:retry.requestId},shapes)
  assert.equal(studioRetryForward(draft,retry.requestId),draft)
})

test('撤销失败、任务已结束和取消确认分开呈现，成功回执保留实测但不准备草稿',()=>{
  for(const state of ['pending','requested','failed','ended']){
    const {next,message}=studioCancelledForward(first,state,record)
    assert.match(message,/前向已完成.*保留.*未写入/);assert.doesNotMatch(message,/已取消/)
    if(state==='failed')assert.match(message,/撤销请求失败/)
    if(state==='ended')assert.match(message,/已无运行中的任务/)
    assert.equal(next.phase,'idle');assert.equal(next.runId,undefined)
    assert.equal(studioDraftOptions(next,graph,record,false,()=>true).valid(),false)
    assert.equal(studioForwardTransition({requestId,scope:'same',expires:measurementExpires},next,true,'same').action,'revoke')
  }
  const stopped=studioCancelledForward(first,'requested',null,'诊断已取消，未发布记录。')
  assert.equal(stopped.message,'诊断已取消，未发布记录。');assert.equal(stopped.next,undefined)
  assert.doesNotMatch(studioCancelledForward(first,'requested',null,'连接已断开').message,/已取消/)
  assert.equal(studioCancelledForward(first,'failed',{status:'failed',error:'运行异常'}).next,null)
})

test('实测返图核对完整输入序列，省略形状仍保留本次形状，过期和跨轮不接收',()=>{
  const waiting={...studioMeasuredRound(first,receipt,shapes),phase:'waiting'}
  assert.deepEqual(studioAnalysisView(view,waiting,{...drawing,shapes:[]}).round.shapes,shapes)
  for(const changed of [shapes.slice(0,-1),[[99],...shapes.slice(1)]])
    assert.throws(()=>studioAnalysisView(view,waiting,{...drawing,shapes:changed}),/输入/)
  for(const patch of [{measurementExpires:0},{requestId:'a'.repeat(32)}])
    assert.equal(studioAnalysisMatch({...waiting,...patch},graph,drawing),false)
  assert.equal(studioDraftOptions(waiting,graph,{runId:'other'},false,()=>true).valid(),false)
})

test('程序直出和普通手动前向保持原接口，不携带 AI 关联号',async()=>{
  const calls=[],api={quickRun:(...args)=>calls.push(args),quickRunAfter:(...args)=>calls.push(args)}
  const program=studioAnalysisRound('ready','program')
  await studioForwardRun(api,program,true,'one',false)
  await studioForwardRun(api,program,false,'two',true)
  await studioForwardRun(api,studioAnalysisRound('idle','ai'),false,'three',false)
  assert.deepEqual(calls,[['one',program.requestId,'program',''],['two',true],['three',false]])
})
