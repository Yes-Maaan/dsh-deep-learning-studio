import test from 'node:test'
import assert from 'node:assert/strict'
import {setTimeout as delay} from 'node:timers/promises'
import {debugPoints,debugSession} from '../plugin/host/debug-session.js'
import {studioDebugState,studioDebugAdvance,studioDebugDriver,studioDebugActions,studioDebugKey,studioDebugStartAtEntry} from '../client/debug.mjs'

const id='1'.repeat(32),empty=()=>{},signal=new AbortController().signal
const event=(seq,kind='enter',paused=true)=>({seq,path:'shared',kind,callId:Math.ceil(seq/2),
  occurrence:Math.ceil(seq/2),depth:1,tensors:[],paused,reason:paused?'breakpoint':''})

test('准备阶段明确区分根输出和子层断点，不自动放行，完成后禁止多走一步',()=>{
  const output={path:'',kind:'exit'},child={path:'shared',kind:'enter'}
  assert.ok(studioDebugStartAtEntry([]));assert.ok(studioDebugStartAtEntry([output]))
  assert.equal(studioDebugStartAtEntry([output],false),false)
  assert.equal(studioDebugStartAtEntry([child,output]),false)
  assert.ok(studioDebugStartAtEntry([child],true))
  const idle=studioDebugState(),actions=studioDebugActions(idle)
  assert.deepEqual(actions.map(a=>a.label),['继续','步过','步入','单步','停止'])
  assert.ok(actions.every(a=>!a.enabled))
  const done={...idle,status:'paused',id,active:true,current:{...event(10,'exit'),depth:0,path:''}}
  assert.deepEqual(studioDebugActions(done).filter(a=>a.enabled).map(a=>a.action),['continue','stop'])
})

test('快捷键仅在调试生效，忽略长按、文字编辑和额外修饰键',()=>{
  const steps=[],debug={id,status:'paused',active:true,current:event(1),control:s=>steps.push(s)}
  const key=(name,extra={},ctx=debug)=>studioDebugKey({key:name,preventDefault(){},stopPropagation(){},...extra},ctx)
  for(const patch of [{repeat:true},{target:{tagName:'INPUT'}},{target:{isContentEditable:true}},{ctrlKey:true},{altKey:true},{metaKey:true},{isComposing:true},{defaultPrevented:true}])key('F9',patch)
  key('F5',{},studioDebugState());key('F11',{},{...debug,pending:true});key('F9',{},{...debug,status:'running'})
  assert.deepEqual(steps,[])
  for(const name of ['F10','F11','F9','F5'])key(name)
  key('F5',{shiftKey:true})
  assert.deepEqual(steps,['over','into','next','continue','stop'])
})

test('只接受当前入口实际模块的边界，容器、纯参数引用和伪造路径不进入进程',()=>{
  const graph={nodes:[{id:1,path:''},{id:2,path:'layers',type:'ModuleList'},
    {id:3,path:'unused',functionalSite:{}},{id:4,path:'real',functionalSite:{},site:{}}]}
  const one={moduleId:1,kind:'enter',occurrence:0},two={moduleId:4,kind:'exit',occurrence:2}
  assert.deepEqual(debugPoints(graph,[one,two]),[{path:'',kind:'enter',occurrence:0},{path:'real',kind:'exit',occurrence:2}])
  for(const rows of [[one,one],Array(33).fill(one),...[{moduleId:9},{moduleId:3},{moduleId:2},{kind:'invalid'},
    {path:'x'},{occurrence:-1},{occurrence:0.5}].map(diff=>[{...one,...diff}])])assert.throws(()=>debugPoints(graph,rows))
})

test('部分完成的调试回执不擅自推断调用缺失',async()=>{
  const debug=debugSession(id,[],empty,new AbortController())
  debug.settle({status:'partial',runId:id})
  const result=await debug.read(0,signal)
  assert.equal(result.phase,'completed');assert.equal(result.status,'partial')
  assert.match(result.error,/部分完成.*采集说明/)
  assert.doesNotMatch(result.error,/缺失的调用/)
})

test('控制指令绑定当前暂停序号，双击或过期消息不多执行一步',async()=>{
  const writes=[],c=new AbortController(),debug=debugSession(id,[],empty,c)
  debug.onReady(command=>writes.push(command));debug.onEvent(event(1))
  assert.equal((await debug.read(0,signal)).phase,'paused')
  const step=()=>debug.control('over',1,empty)
  assert.deepEqual((await Promise.allSettled([step(),step()])).map(x=>x.status),['fulfilled','rejected'])
  const waiting=debug.read(1,signal)
  debug.onEvent(event(2,'exit'))
  assert.equal((await waiting).events[0].seq,2)
  await assert.rejects(step(),/过期/)
  assert.deepEqual(writes,[{action:'over',seq:1}])
  await assert.rejects(debug.control('continue',2,()=>{throw Error('changed')}),/changed/)
  assert.ok(c.signal.aborted)
  debug.settle(null,Error('stopped'))
  assert.match((await debug.read(2,signal)).error,/变化/)
})

test('暂停、运行和断连三种超时都中断，等待进程退出确认，回收失败不能报已停止',async()=>{
  for(const limit of ['runMs','pauseMs','leaseMs']){
    const c=new AbortController(),debug=debugSession(id,[],empty,c,{[limit]:15})
    debug.onReady(empty)
    if(limit!=='runMs')debug.onEvent(event(1))
    await delay(50)
    assert.equal(c.signal.aborted,true,limit)
    const state=await debug.control('stop',0,empty)
    assert.equal(state.phase,'stopping')
    debug.settle(null,{exitUnconfirmed:true})
    const final=await debug.read(0,signal)
    assert.equal(final.phase,'failed');assert.match(final.error,/尚未确认/)
  }
})

test('暂停不计入运行预算，旧输出不移入下一次调用，实时历史有界',async()=>{
  const c=new AbortController(),debug=debugSession(id,[],empty,c,{runMs:80})
  debug.onReady(empty);debug.onEvent(event(1));await delay(105);assert.ok(!c.signal.aborted)
  const points=[{kind:'enter',occurrence:0,path:'shared'}]
  const state=studioDebugAdvance(studioDebugState(),await debug.read(0,signal),points)
  assert.equal(state.hit.length,1)
  await debug.control('into',1,empty);debug.onEvent(event(2,'exit'))
  const second=studioDebugAdvance(state,await debug.read(1,signal),points)
  assert.equal(second.byPath.get('shared').exit.seq,2)
  await debug.control('continue',2,empty);debug.onEvent(event(3))
  const third=studioDebugAdvance(second,await debug.read(2,signal),points)
  assert.equal(third.byPath.get('shared').exit,undefined)
  assert.throws(()=>studioDebugAdvance(third,{phase:'paused',seq:4,events:[]},points),/暂停/)
  await debug.control('continue',3,empty)
  for(let i=4;i<180;i++)debug.onEvent(event(i,i%2?'enter':'exit',i===179))
  const burst=studioDebugAdvance(third,await debug.read(3,signal),points)
  assert.ok(burst.skipped>0);assert.equal(burst.events.length,80);assert.equal(burst.current.seq,179)
  debug.stop();debug.settle(null,Error('stopped'))
  assert.equal((await debug.read(179,signal)).phase,'stopped')
})

test('启动期间离开视图立即请求停止，迟到的启动成功再次关闭且不更新页面',async()=>{
  const result=Promise.withResolvers(),actions=[],states=[]
  const api={debugStart:()=>result.promise,async debugControl(...args){actions.push(args)},async debugRead(){throw Error('late')}}
  const driver=studioDebugDriver(api,{},id,[],s=>states.push(s),empty)
  const start=driver.start('ticket',false)
  await assert.rejects(driver.start('ticket',false),/失效/)
  driver.dispose();result.resolve();await start
  assert.deepEqual(actions,[[id,'stop',0],[id,'stop',0]])
  assert.deepEqual(states.map(s=>s.status),['starting'])
})

test('步进命令等待时可以停止，迟到的执行回执不会重新启动读取',async()=>{
  const waiting=Promise.withResolvers(),stopped=Promise.withResolvers(),actions=[],states=[]
  const api={async debugStart(){},async debugControl(_,step){actions.push(step);if(step==='over')await waiting.promise},
    async debugRead(_,after){return after===0?{phase:'paused',seq:1,events:[event(1)]}:{phase:'stopped',seq:1,events:[]}}}
  const driver=studioDebugDriver(api,{},id,[],row=>{states.push(row);if(row.status==='stopped')stopped.resolve()},empty)
  await driver.start('ticket',false)
  const step=driver.control('over')
  assert.equal(states.at(-1).pending,true);assert.equal(states.at(-1).status,'running')
  await driver.control('stop');await stopped.promise;waiting.resolve();await step
  assert.deepEqual(actions,['over','stop']);assert.equal(states.at(-1).status,'stopped')
})
