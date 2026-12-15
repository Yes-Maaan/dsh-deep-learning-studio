import test from 'node:test'
import assert from 'node:assert/strict'
import { studioBridge } from '../client/bridge.mjs'

const preset='danger-full-access', python='static-python'
const binding={sessionId:'project-session',workspace:'/example'}
// 仅在本测试进程模拟 React 的原生点击及两个独立服务，不连接 DSH。
class MockClick {
  type='click'
  isTrusted=true
  currentTarget={}
  button={tagName:'BUTTON',dataset:{dlsAction:'forward-permission'}}
  composedPath(){return [this.button,this.currentTarget]}
}
const previous=globalThis.MouseEvent
globalThis.MouseEvent=MockClick
test.after(()=>{if(previous)globalThis.MouseEvent=previous;else delete globalThis.MouseEvent})
function event(){
  const nativeEvent=new MockClick()
  return {nativeEvent,currentTarget:nativeEvent.button}
}
async function setup(){
  const controller=new AbortController(), {signal}=controller
  const calls=[], writes=[]
  const snapshot={sessionId:binding.sessionId,openState:'open'}
  const f={controller,calls,writes,snapshot,valid:true,active:{...binding},
    live:{sessionId:binding.sessionId,session:{getSnapshot:()=>snapshot}},
    model:{id:'model',projectId:'project',revision:'original',nodes:[{}],files:{}},
    catalog:()=>({ok:true,value:{options:[{value:preset}]}}),
    set:()=>({ok:true,value:{currentValue:preset}})}
  const remote={workspaceFiles:{readBytes(){}},commands:{async execute(id,line,args,s){
    const payload=JSON.parse(line.slice('/dlstudio '.length))
    calls.push(payload)
    assert.equal(id,binding.sessionId)
    assert.equal(s,signal)
    assert.deepEqual(payload,{root:binding.workspace,action:'inspectProject',model:'model',python})
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(f.model)}}}
  }}}
  f.service={async catalog(s){calls.push('catalog');assert.equal(s,signal);return f.catalog()},
    async set(request,s){calls.push('set');writes.push(request);assert.equal(s,signal);return f.set()}}
  const ctx={get:name=>name==='remote'?remote:null,sessions:{binding:id=>id===binding.sessionId?f.live:null}}
  const api=studioBridge(ctx,{...binding},signal,String,{presets:()=>f.service,
    current:(id,workspace)=>id===f.active.sessionId && workspace===f.active.workspace})
  api.getSourceIndex=graph=>({ix:{graph},record:{}})
  const {graph}=await api.structure('model',python)
  calls.length=0
  return Object.assign(f,{api,graph,change:(e=event(),g=graph)=>api.changeForwardPermission(e,g,()=>f.valid)})
}

test('可信点击只切换原会话一次，重检仅按原静态解释器读取相同模型，支持图解浅拷贝和重复预检',async()=>{
  const f=await setup(), e=event(), graph={...f.graph,drawing:{}}
  await f.change(e,graph)
  await assert.rejects(f.change(e),/本人点击/)
  assert.deepEqual(f.calls,['catalog','set'])
  assert.deepEqual(f.writes,[{sessionId:binding.sessionId,preset}])
  const next=await f.api.recheckForward(graph,python)
  assert.equal(next.ix.graph,next.graph)
  assert.equal(next.record.projectId,graph.projectId)
  await f.api.recheckForward(f.graph,python)
  await f.api.recheckForward(next.graph,python)
  assert.deepEqual(f.calls.slice(2).map(item=>item.action),Array(3).fill('inspectProject'))
})

test('伪造事件、非点击、其他按钮、事件派发结束、禁用按钮均不读取权限',async()=>{
  const f=await setup()
  for(const change of [e=>e.nativeEvent.isTrusted=false,e=>e.nativeEvent.type='input',e=>e.currentTarget.dataset={},
    e=>e.nativeEvent.currentTarget=null,e=>e.currentTarget.disabled=true,e=>e.currentTarget=event().currentTarget]){
    const e=event();change(e)
    await assert.rejects(f.change(e),/本人点击/)
  }
  await assert.rejects(f.change({type:'click',isTrusted:true,currentTarget:event().currentTarget}),/本人点击/)
  assert.deepEqual(f.calls,[])
})

test('未提供可选权限能力、目录拒绝或预设缺失时不提交，静态分析仍可使用',async()=>{
  for(const service of [undefined,{}, {catalog(){}}]){
    const f=await setup();f.service=service
    await assert.rejects(f.change(),/不支持/)
    assert.deepEqual(f.calls,[])
    await f.api.recheckForward(f.graph,python)
  }
  for(const catalog of [()=>{throw Error()},()=>({ok:false}),()=>({ok:true,value:{options:[{name:preset}]}})]){
    const f=await setup();f.catalog=catalog
    await assert.rejects(f.change(),/未发送/)
    assert.deepEqual(f.calls,['catalog'])
  }
})

test('目录请求前后核对表单、会话、目录、原绑定和版本，取消或跨会话不提交',async()=>{
  for(const invalidate of [f=>f.valid=false,f=>f.controller.abort(),f=>f.active.sessionId='other',f=>f.active.workspace='/other',
    f=>f.live={...f.live},f=>f.snapshot.removed=true,f=>f.snapshot.openState='closed',f=>f.graph.revision='changed']){
    const f=await setup()
    const pending=f.change();invalidate(f)
    await assert.rejects(pending,/变化|取消/)
    await assert.rejects(f.change(),/变化|取消/)
    assert.deepEqual(f.calls,['catalog'])
  }
  const f=await setup(), other=await setup()
  await assert.rejects(f.change(event(),other.graph),/变化/)
  assert.deepEqual(f.calls,[])
  const pending=f.change()
  f.service=other.service
  await assert.rejects(pending,/未发送/)
  assert.deepEqual(f.calls,['catalog'])
  assert.deepEqual(other.calls,[])
})

test('已发请求的失败、错误回执及取消必须告知原会话权限状态，不重试或执行',async()=>{
  for(const set of [()=>{throw Error()},()=>({ok:false}),()=>({ok:true,value:{currentValue:'custom'}})]){
    const f=await setup();f.set=set
    await assert.rejects(f.change(),/已发出.*未确认/)
    assert.deepEqual(f.calls,['catalog','set'])
  }
  const f=await setup()
  f.set=()=>{f.valid=false;return {ok:true,value:{currentValue:preset}}}
  await assert.rejects(f.change(),/原会话已切换.*停止/)
  assert.deepEqual(f.calls,['catalog','set'])
})

test('重检拒绝不同解释器、模型、项目、版本和读取期间的会话切换',async()=>{
  const f=await setup()
  await assert.rejects(f.api.recheckForward(f.graph,'new-python'),/解释器/)
  assert.deepEqual(f.calls,[])
  for(const key of ['id','projectId','revision']){
    const x=await setup();x.model[key]='changed'
    await assert.rejects(x.api.recheckForward(x.graph,python),/重新分析/)
    assert.equal(x.calls.length,1)
  }
  const pending=f.api.recheckForward(f.graph,python)
  f.active.sessionId='other'
  await assert.rejects(pending,/会话/)
})
