import test from 'node:test'
import assert from 'node:assert/strict'
import {studioForwardStatus,studioForwardApproval,studioReviewPreflight} from '../client/forward-review.mjs'
import {studioForwardRun,studioForwardGate,studioConsumeDebugTicket} from '../client/forward.mjs'

const scope='current-inputs'
const preview={mode:'read-only',allowed:false,partial:true,blockedReason:'read-only',ticket:null,expires:null,scope}
const fresh={mode:'workspace-write',allowed:true,partial:true,blockedReason:null,ticket:'new',expires:Date.now()+300000,scope}
const event={type:'click',isTrusted:true,detail:1}
const allowed={event,preview:fresh,scope,live:{ticket:fresh.ticket},status:studioForwardStatus({preview:fresh}),visible:true}

test('只读会话只提示工作区可写，缺项和过时的拒绝回执不显示运行操作',()=>{
  const state=studioForwardStatus({preview})
  assert.equal(state.kind,'readonly')
  assert.equal(state.action,'重新检查')
  assert.equal(state.manual,true)
  assert.match(state.hint,/当前项目会话.*手动选择.*重新检查/)
  assert.equal(state.confirm,undefined)
  assert.equal(studioForwardStatus({missing:'必填参数'}).action,'定位缺项')
  assert.equal(studioForwardStatus({missing:'入口冲突',field:'summary'}).action,'查看约束')
  for(const partial of [false,true]){
    const denied=studioForwardStatus({preview:{...preview,mode:'read-only',blockedReason:'read-only',partial}})
    assert.equal(denied.kind,'readonly');assert.equal(denied.manual,true)
    assert.match(denied.hint,/工作区可写/)
    assert.doesNotMatch(denied.hint,/完全访问/)
    assert.equal(denied.action,'重新检查')
  }
  const legacy=studioForwardStatus({preview:{...preview,mode:'workspace-write',blockedReason:'partial-protection'}})
  assert.equal(legacy.kind,'blocked');assert.equal(legacy.confirm,undefined)
  assert.match(legacy.hint,/插件版本.*重新加载/);assert.doesNotMatch(legacy.hint,/完全访问/)
  for(const other of [{mode:undefined},{blockedReason:'unknown'},{partial:undefined},{mode:'other'}]){
    const state=studioForwardStatus({preview:{...fresh,...other}})
    assert.equal(state.kind,'blocked');assert.equal(state.confirm,undefined)
    assert.doesNotMatch(state.hint,/完全访问/)
  }
  assert.equal(studioForwardStatus({preview:fresh},fresh.expires).kind,'expired')
  assert.equal(studioForwardStatus({preview:fresh,pending:'检查中'}).kind,'busy')
  assert.equal(studioForwardStatus({preview:fresh,permit:{}}).kind,'armed')
  assert.equal(studioForwardStatus({preview:fresh,locked:true}).kind,'locked')
})

test('已有运行许可只需一次本人点击，按实际上下文区分普通、预约和断点调试',()=>{
  assert.match(allowed.status.hint,/部分保护.*文件和网络风险/)
  assert.equal(allowed.status.confirm,'信任并运行一次')
  assert.equal(studioForwardStatus({preview:fresh,early:true}).confirm,'信任并预约一次')
  assert.equal(studioForwardStatus({preview:fresh,debugging:true}).confirm,'信任并启动调试')
  const choice=studioForwardApproval(allowed)
  assert.deepEqual(choice,{trustPartial:true})
  assert.ok(studioForwardGate(fresh,choice.trustPartial))
  for(const mode of ['workspace-write','danger-full-access'])for(const partial of [false,true]){
    const current={...fresh,mode,partial}
    const status=studioForwardStatus({preview:current})
    assert.equal(status.kind,'ready')
    assert.equal(/部分保护/.test(status.hint),partial)
    assert.deepEqual(studioForwardApproval({...allowed,preview:current,status}),{trustPartial:partial})
  }
  const live={current:{ticket:'new'}}
  const state={debug:{status:'idle'},scope,preview:fresh,trust:choice.trustPartial,analysis:{phase:'ready'}}
  assert.deepEqual(studioConsumeDebugTicket(state,live,true),{ticket:'new',trustPartial:true})
  assert.equal(studioConsumeDebugTicket(state,live,true),null)
})

test('隐藏、过期、输入变化、重复点击、锁定及过时回执均不批准',()=>{
  const changes=[{visible:false},{scope:'changed'},{live:null},{live:{ticket:'old'}},{live:{ticket:'new',armed:true}},
    {status:studioForwardStatus({preview})},{status:{kind:'busy'}},{preview},{preview:{...fresh,mode:'read-only'}},
    {preview:{...fresh,expires:0}},{preview:{...fresh,ticket:null}},{preview:{...fresh,blockedReason:'read-only'}},
    ...[{type:'change'},{isTrusted:false},{isTrusted:'yes'},{detail:2}].map(x=>({event:{...event,...x}}))]
  for(const change of changes)assert.equal(studioForwardApproval({...allowed,...change}),null)
})

function environment(){
  const calls=[],graph={id:'entry',revision:'rev'},inputs=[{name:'x',kind:'tensor',shape:[2,16]}],params={width:7}
  const f={calls,active:true,api:{
    async recheckForward(source,python){assert.equal(source,graph);assert.equal(python,'scanner');calls.push('scan')},
    async quickPreview(args){assert.deepEqual(args,{model:graph.id,revision:graph.revision,python:'runner',inputs,params});calls.push('preview');return f.result},
    async quickRevoke(ticket){assert.equal(ticket,'new');calls.push('revoke')},
    async quickRun(ticket,trust,id){assert.equal(ticket,'new');assert.equal(trust,true);assert.equal(id,'round');calls.push('run')}
  }}
  f.result=fresh
  f.check=()=>studioReviewPreflight(f.api,{graph,python:'scanner',path:'runner',inputs,params,valid:()=>f.active})
  return f
}

test('手动切换后只重新分析和预检，沿用同版输入，再次确认后才开始前向',async()=>{
  const f=environment(),result=await f.check()
  assert.deepEqual(f.calls,['scan','preview'])
  assert.equal(studioForwardApproval({...allowed,preview:result,status:studioForwardStatus({preview})}),null)
  const choice=studioForwardApproval({...allowed,preview:result})
  await studioForwardRun(f.api,{mode:'ai',phase:'forward',requestId:'round'},false,result.ticket,choice.trustPartial)
  assert.deepEqual(f.calls,['scan','preview','run'])
})

test('权限仍不足时继续显示手动提示，不会启动、预约或修改权限',async()=>{
  const f=environment();f.result=preview
  const result=await f.check(),status=studioForwardStatus({preview:result})
  assert.equal(status.manual,true);assert.equal(status.confirm,undefined)
  assert.equal(studioForwardApproval({...allowed,preview:result,status}),null)
  assert.deepEqual(f.calls,['scan','preview'])
})

test('取消或版本变化后无执行，回收迟到预检',async()=>{
  const cancelled=environment();cancelled.active=false
  assert.equal(await cancelled.check(),null);assert.deepEqual(cancelled.calls,[])
  for(const [method,expected] of [['recheckForward',['scan']],['quickPreview',['scan','preview','revoke']]]){
    const f=environment(),original=f.api[method]
    f.api[method]=async(...args)=>{const result=await original(...args);f.active=false;return result}
    assert.equal(await f.check(),null)
    assert.deepEqual(f.calls,expected)
  }
  const f=environment()
  f.api.recheckForward=async()=>{throw Error('源码版本已变化')}
  await assert.rejects(f.check(),/版本/)
  assert.deepEqual(f.calls,[])
})
