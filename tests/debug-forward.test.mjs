import test from 'node:test'
import assert from 'node:assert/strict'
import {studioConsumeDebugTicket,studioDebugGate,studioDebugControls,studioDebugPoints,studioDebugTensors,studioLaunchStep,studioPauseSummary,studioForwardRows} from '../client/forward.mjs'
import {resolveStudioDraft} from '../plugin/core/input-spec.js'
import {studioDebugKey} from '../client/debug.mjs'

const preview={allowed:true,partial:true,ticket:'once',expires:Date.now()+300000,scope:'same'}
const state={analysis:{phase:'ready'},debug:{status:'idle',pending:false,active:false},scope:'same',preview,trust:true,permit:null}

test('运行到断点定位缺失的构造参数，不根据通道数擅自填值',()=>{
  const signature={entry:{name:'Sample',kind:'class',file:'model.py',line:1,required:['n_env']},
    inputs:[{name:'environment',kind:'tensor',shape:['B',3,70,8,8],dtype:'float32'}]}
  const rows=studioForwardRows(signature.inputs,[[1,3,70,8,8]])
  function resolve(value,bindings=''){
    try{return resolveStudioDraft(signature,rows,bindings,{n_env:value})}
    catch(e){return {field:e.field,error:e.message}}
  }
  assert.deepEqual(studioLaunchStep(resolve(''),true,null),{field:'param:n_env',message:'请填写必需的构造参数 n_env'})
  assert.equal(studioLaunchStep(resolve('3.5'),true,null).field,'param:n_env')
  assert.equal(studioLaunchStep(resolve('7','B=abc'),true,null).field,'bindings')
  assert.equal(studioLaunchStep(resolve('7'),false,null).field,'python')
  assert.equal(studioLaunchStep(resolve('7'),true,null).field,'preview')
  assert.equal(studioLaunchStep(resolve('7'),true,preview).field,'confirmation')
  assert.equal(studioLaunchStep(resolve('7'),true,{...preview,expires:0}).field,'preview')
  rows[0].shape='[1, 3, 70, 0, 8]'
  assert.equal(studioLaunchStep(resolve('7'),true,null).field,'input:0')
})

test('调试区 F5 只请求启动前预检，保留编辑和单次确认',()=>{
  const launches=[]
  const debug={active:false,stopOnEntry:true,breakpoints:[],open:entry=>launches.push(entry)}
  const key=patch=>studioDebugKey({key:'F5',preventDefault(){},stopPropagation(){},...patch},debug)
  key();debug.breakpoints.push({path:'',kind:'exit'});key()
  debug.stopOnEntry=false;key()
  for(const patch of [{repeat:true},{target:{tagName:'INPUT'}},{shiftKey:true},{ctrlKey:true}])key(patch)
  debug.locked=true;key()
  assert.deepEqual(launches,[true,true,false])
})

test('暂停工具栏仅显示当前调用的实测变化，输入前不借用上一次输出',()=>{
  const enter={path:'block',callId:6,occurrence:2,kind:'enter',seq:7,paused:true,tensors:[{shape:[1,8,8]}]}
  const exit={...enter,kind:'exit',seq:10,tensors:[{shape:[1,4,16]}]}
  const pair={enter,exit},debug={current:enter,status:'paused',active:true,byPath:new Map([['block',pair]])}
  assert.match(studioPauseSummary(debug),/block #2 · 输入前.*1×8×8 → 待计算/)
  debug.current=exit
  assert.match(studioPauseSummary(debug),/输出后.*1×8×8 → 1×4×16/)
  pair.enter={...enter,callId:5};assert.match(studioPauseSummary(debug),/未采集 → 1×4×16/)
  debug.status='running';assert.equal(studioPauseSummary(debug),'')
})

test('部分保护须本人信任且点击确认，仅消费一次已核对的票',()=>{
  const live={current:{ticket:'once'}}
  for(const trust of [false,undefined,'true',1])assert.equal(studioConsumeDebugTicket({...state,trust},live,true),null)
  assert.equal(studioConsumeDebugTicket(state,live,false),null)
  assert.deepEqual(live.current,{ticket:'once'})
  assert.deepEqual(studioConsumeDebugTicket(state,live,true),{ticket:'once',trustPartial:true})
  assert.equal(live.current,null)
  assert.equal(studioConsumeDebugTicket(state,live,true),null)
})

test('完整保护的恢复会话可手动启动，不能代为确认信任',()=>{
  const live={current:{ticket:'once'}}
  const restored={...state,analysis:{phase:'idle'},preview:{...preview,partial:false},trust:false}
  assert.deepEqual(studioConsumeDebugTicket(restored,live,true),{ticket:'once',trustPartial:false})
})

test('调试拒绝预约、未完成分析、变更、重复运行、无效票，保留预约票',()=>{
  const live={current:{ticket:'once',armed:true}}
  assert.equal(studioConsumeDebugTicket(state,live,true),null)
  assert.deepEqual(live.current,{ticket:'once',armed:true})
  for(const patch of [
    {permit:{requestId:'reserved'}},{scope:'changed'},{live:null},{live:{ticket:'old'}},
    ...['waiting','choice','unknown'].map(phase=>({analysis:{phase}})),
    ...[{active:true},{pending:true},{status:'starting'},{status:'completed'}].map(change=>({debug:{...state.debug,...change}})),
    ...[{allowed:false},{expires:0},{expires:undefined},{partial:undefined},{ticket:''}].map(change=>({preview:{...preview,...change}}))
  ])assert.equal(studioDebugGate({...state,live:{ticket:'once'},...patch}),false)
})

test('只在收到当前停点回执后开放单步，发送控制时禁止重复操作',()=>{
  const paused={active:true,status:'paused',id:'run',current:{paused:true},pending:false}
  assert.deepEqual(studioDebugControls(paused),{paused:true,step:true,stop:true})
  for(const patch of [{current:null},{current:{paused:false}},{status:'running'}]){
    assert.deepEqual(studioDebugControls({...paused,...patch}),{paused:false,step:false,stop:true})
  }
  assert.deepEqual(studioDebugControls({...paused,status:'starting'}),{paused:false,step:false,stop:true})
  assert.deepEqual(studioDebugControls({...paused,pending:true,status:'running'}),{paused:false,step:false,stop:true})
  for(const patch of [{id:''},{active:false},{status:'stopping'}]){
    const controls=studioDebugControls({...paused,...patch})
    assert.equal(controls.step,false)
    assert.equal(controls.stop,false)
  }
})

test('按路径、输入输出边界、调用次数分别报告断点命中',()=>{
  const second={path:'layer.shared',kind:'enter',occurrence:2}
  const all={...second,occurrence:0}
  const breakpoints=[all,second,{...second,kind:'exit'},{...second,path:'other'}]
  assert.deepEqual(studioDebugPoints({breakpoints,hit:[second]}).map(p=>p.hit),[false,true,false,false])
  assert.deepEqual(studioDebugPoints({breakpoints,hit:[second,all]}).map(p=>p.hit),[true,true,false,false])
})

test('当前边界保留全部字段和标量形状，空边界不沿用上次张量',()=>{
  const tensors=[{path:'args[0]',shape:[1,8,64],dtype:'float32',device:'cpu'},
    {path:'kwargs.mask',shape:[1,8],dtype:'bool',device:'cpu'},{path:'kwargs.scalar',shape:[],dtype:'int64',device:'cpu'}]
  assert.deepEqual(studioDebugTensors({tensors}),['args[0]  [1, 8, 64]  float32  cpu','kwargs.mask  [1, 8]  bool  cpu','kwargs.scalar  []  int64  cpu'])
  assert.deepEqual(studioDebugTensors({tensors:[]}),[])
})
