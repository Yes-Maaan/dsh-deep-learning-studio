import test from 'node:test'
import assert from 'node:assert/strict'
import {studioForwardStatus,studioForwardApproval,studioReviewPreflight} from '../client/forward-review.mjs'
import {studioForwardRun,studioForwardGate,studioConsumeDebugTicket} from '../client/forward.mjs'

const scope='current-inputs'
const preview={mode:'workspace-write',allowed:false,partial:true,blockedReason:'partial-protection',ticket:null,expires:null,scope}
const fresh={mode:'danger-full-access',allowed:true,partial:true,blockedReason:null,ticket:'new',expires:Date.now()+300000,scope}
const event={type:'click',isTrusted:true,detail:1}
const allowed={event,preview:fresh,scope,live:{ticket:fresh.ticket},status:studioForwardStatus({preview:fresh}),visible:true}

test('工作区可写但仅部分保护时明确显示权限步骤，缺项和只读不显示运行操作',()=>{
  const state=studioForwardStatus({preview})
  assert.equal(state.kind,'permission')
  assert.match(state.hint,/部分保护.*完全访问/)
  assert.equal(state.action,'查看权限并继续')
  assert.equal(state.confirm,undefined)
  assert.equal(studioForwardStatus({missing:'必填参数'}).action,'定位缺项')
  assert.equal(studioForwardStatus({missing:'入口冲突',field:'summary'}).action,'查看约束')
  assert.equal(studioForwardStatus({preview:{...preview,mode:'read-only',blockedReason:'read-only'}}).kind,'readonly')
  for(const other of [{mode:undefined},{blockedReason:'unknown'},{partial:false},{mode:'danger-full-access'}]){
    assert.equal(studioForwardStatus({preview:{...preview,...other}}).kind,'blocked')
  }
  assert.equal(studioForwardStatus({preview:fresh},fresh.expires).kind,'expired')
  assert.equal(studioForwardStatus({preview:fresh,pending:'检查中'}).kind,'busy')
  assert.equal(studioForwardStatus({preview:fresh,permit:{}}).kind,'armed')
  assert.equal(studioForwardStatus({preview:fresh,locked:true}).kind,'locked')
})

test('已有运行许可只需一次本人点击，按实际上下文区分普通、预约和断点调试',()=>{
  assert.equal(allowed.status.confirm,'信任并运行一次')
  assert.equal(studioForwardStatus({preview:fresh,early:true}).confirm,'信任并预约一次')
  assert.equal(studioForwardStatus({preview:fresh,debugging:true}).confirm,'信任并启动调试')
  const choice=studioForwardApproval(allowed)
  assert.deepEqual(choice,{trustPartial:true})
  assert.ok(studioForwardGate(fresh,choice.trustPartial))
  const full={...fresh,mode:'workspace-write',partial:false}
  assert.deepEqual(studioForwardApproval({...allowed,preview:full}),{trustPartial:false})
  const live={current:{ticket:'new'}}
  const state={debug:{status:'idle'},scope,preview:fresh,trust:choice.trustPartial,analysis:{phase:'ready'}}
  assert.deepEqual(studioConsumeDebugTicket(state,live,true),{ticket:'new',trustPartial:true})
  assert.equal(studioConsumeDebugTicket(state,live,true),null)
})

test('隐藏、过期、输入变化、重复点击、锁定及过时回执均不批准',()=>{
  const changes=[{visible:false},{scope:'changed'},{live:null},{live:{ticket:'old'}},{live:{ticket:'new',armed:true}},
    {status:studioForwardStatus({preview})},{status:{kind:'busy'}},{preview},{preview:{...fresh,mode:'workspace-write'}},
    {preview:{...fresh,expires:0}},{preview:{...fresh,ticket:null}},{preview:{...fresh,blockedReason:'read-only'}},
    ...[{type:'change'},{isTrusted:false},{isTrusted:'yes'},{detail:2}].map(x=>({event:{...event,...x}}))]
  for(const change of changes)assert.equal(studioForwardApproval({...allowed,...change}),null)
})

function environment(){
  const calls=[],graph={id:'entry',revision:'rev'},inputs=[{name:'x',kind:'tensor',shape:[2,16]}],params={width:7}
  const f={calls,active:true,api:{
    async changeForwardPermission(click,source,valid){assert.equal(click,event);assert.equal(source,graph);assert.ok(valid());calls.push('set')},
    async recheckForward(source,python){assert.equal(source,graph);assert.equal(python,'scanner');calls.push('scan')},
    async quickPreview(args){assert.deepEqual(args,{model:graph.id,revision:graph.revision,python:'runner',inputs,params});calls.push('preview');return fresh},
    async quickRevoke(ticket){assert.equal(ticket,'new');calls.push('revoke')},
    async quickRun(ticket,trust,id){assert.equal(ticket,'new');assert.equal(trust,true);assert.equal(id,'round');calls.push('run')}
  }}
  f.check=(patch={})=>studioReviewPreflight(f.api,{graph,python:'scanner',path:'runner',inputs,params,event,preview,
    valid:()=>f.active,switched:()=>calls.push('ack'),...patch})
  return f
}

test('确认切换只会重新静态分析和预检，沿用同版输入，再次确认后才开始前向',async()=>{
  const f=environment(),result=await f.check()
  assert.deepEqual(f.calls,['set','ack','scan','preview'])
  assert.equal(studioForwardApproval({...allowed,preview:result,status:studioForwardStatus({preview})}),null)
  const choice=studioForwardApproval({...allowed,preview:result})
  await studioForwardRun(f.api,{mode:'ai',phase:'forward',requestId:'round'},false,result.ticket,choice.trustPartial)
  assert.deepEqual(f.calls,['set','ack','scan','preview','run'])
  const manual=environment()
  await manual.check({event:undefined})
  assert.deepEqual(manual.calls,['scan','preview'])
})

test('拒绝非权限步骤切换，取消或版本变化后无执行，回收迟到预检',async()=>{
  for(const patch of [{event:{...event,isTrusted:false}},{event:{...event,detail:2}},{preview:fresh},
    {preview:{...preview,blockedReason:'read-only',mode:'read-only'}}]){
    const f=environment()
    await assert.rejects(f.check(patch),/核对本次权限/)
    assert.deepEqual(f.calls,[])
  }
  for(const [method,expected] of [['changeForwardPermission',['set']],['recheckForward',['set','ack','scan']],['quickPreview',['set','ack','scan','preview','revoke']]]){
    const f=environment(),original=f.api[method]
    f.api[method]=async(...args)=>{const result=await original(...args);f.active=false;return result}
    assert.equal(await f.check(),null)
    assert.deepEqual(f.calls,expected)
  }
  const f=environment()
  f.api.recheckForward=async()=>{throw Error('源码版本已变化')}
  await assert.rejects(f.check(),/版本/)
  assert.deepEqual(f.calls,['set','ack'])
})
