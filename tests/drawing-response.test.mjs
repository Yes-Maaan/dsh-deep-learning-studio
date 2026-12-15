import test from 'node:test'
import assert from 'node:assert/strict'
import {scheduleStudioExperimentMatch,studioExperimentRequest} from '../client/experiment-client.mjs'
import {observeStudioDrawing} from '../client/bridge.mjs'

test('首个有效配置微任务核对一次，连续编辑仍防抖，切换后丢弃迟到结果',async t=>{
  t.mock.timers.enable({apis:['setTimeout']})
  const previous={current:null},calls=[],results=[],scope={}
  const api={experimentMatch(request){
    const call=Promise.withResolvers()
    calls.push({...call,request})
    return call.promise
  }}
  const graph={id:'m',revision:'a'},experiment={file:'config'}
  const request=n=>studioExperimentRequest(graph,{inputs:[{shape:[n]}],params:{}},experiment)
  const start=(n,identity=scope)=>scheduleStudioExperimentMatch(previous,identity,api,request(n),r=>results.push(r))
  start(1)()
  const first=start(1)
  await Promise.resolve()
  assert.deepEqual(calls.map(c=>c.request),[request(1)])
  first()
  const edit=start(2)
  t.mock.timers.tick(249)
  edit()
  const last=start(3)
  t.mock.timers.tick(249)
  assert.equal(calls.length,1)
  t.mock.timers.tick(1)
  assert.deepEqual(calls[1].request,request(3))
  last()
  start(4,{})
  await Promise.resolve()
  calls[2].resolve({row:{runId:'new'}})
  calls[1].reject(Error('expired'))
  calls[0].resolve({row:{runId:'old'}})
  await Promise.resolve()
  assert.deepEqual(results.map(r=>r.row.runId),['new'])
})

test('匹配失败可立即重试，取消后不再覆盖表单',async()=>{
  const previous={current:null},results=[]
  const start=()=>scheduleStudioExperimentMatch(previous,{}, {experimentMatch(){throw Error('expired')}},{},r=>results.push(r))
  start()
  await Promise.resolve()
  assert.equal(results[0].error,'expired')
  start()()
  await Promise.resolve()
  assert.equal(results.length,1)
  start()
  await Promise.resolve()
  assert.equal(results.length,2)
})

function receipts(notify){
  let subscriber,snapshot,revision=0
  const ctrl=new AbortController()
  const binding={eventSource:{getSnapshot:()=>snapshot,subscribe(fn){subscriber=fn;return ()=>{subscriber=null}}}}
  let current=binding
  const close=observeStudioDrawing({sessions:{binding:()=>current}},'s',ctrl.signal,notify)
  function emit(seq,text='{"canvas":"dlstudio/v1"}',kind='append'){
    const event={seq,type:'tool/result',data:{message:{content:[{type:'text',text}]}}}
    snapshot={revision:++revision,change:{kind,entries:[{type:'event',event}]}}
    subscriber?.()
  }
  return {emit,close,abort:()=>ctrl.abort(),switchSession:()=>{current={}}}
}

test('回执同批合并，读取中到达新版时只追读一次，旧版不可发布',async()=>{
  const pending=Promise.withResolvers(),checks=[]
  const {emit,close}=receipts(current=>{checks.push(current);return pending.promise})
  emit(1);emit(2);emit(2);emit(3,'{}')
  await Promise.resolve()
  assert.equal(checks.length,1)
  emit(2);emit(1)
  assert.equal(checks[0](),true)
  emit(4);emit(5,'实测绘图未通过。已取消。','replace')
  await Promise.resolve()
  assert.equal(checks[0](),false)
  assert.equal(checks.length,1)
  pending.resolve()
  await pending.promise
  await Promise.resolve()
  assert.equal(checks.length,2)
  assert.equal(checks[1](),true)
  close()
  assert.equal(checks[1](),false)
})

test('通知前取消或切换会话均失效，普通监听仍能收到失败回执',async()=>{
  let calls=0
  for(const action of ['close','abort','switchSession']){
    const events=receipts(()=>calls++)
    events.emit(1)
    events[action]()
    await Promise.resolve()
    events.close()
  }
  assert.equal(calls,0)
  const events=receipts(()=>calls++)
  events.emit(2,'实测绘图未通过。')
  await Promise.resolve()
  assert.equal(calls,1)
  events.emit(3,'静态绘图未通过。')
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(calls,2)
  events.close()
})
