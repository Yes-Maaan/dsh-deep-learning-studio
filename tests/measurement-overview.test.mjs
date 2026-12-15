import test from 'node:test'
import assert from 'node:assert/strict'
import {completeMeasurement,measurementOverview,measurementPage} from '../plugin/host/analysis-measurement.js'

const shape=[1,96,96,128],ports=[{shape}],bytes=x=>Buffer.byteLength(JSON.stringify(x))
function trace(){
  const record={status:'completed',modules:[],events:[],edges:[],warnings:[]}
  const ids=new Map(),stack=[]
  let id=0
  function enter(path,inputs=ports){
    if(!ids.has(path))ids.set(path,record.modules.push({id:ids.size+1,path}))
    const callId=++id
    record.events.push({kind:'enter',seq:record.events.length,callId,parentCallId:stack.at(-1)?.callId??null,moduleId:ids.get(path),inputs})
    stack.push({callId,moduleId:ids.get(path)})
    return callId
  }
  function exit(outputs=ports){record.events.push({kind:'exit',seq:record.events.length,...stack.pop(),outputs})}
  function edge(from,to){record.edges.push({from,to})}
  return {record,enter,exit,edge}
}

test('302 次深层调用一次覆盖入口、各阶段和末端，按偏移与原分页对照',t=>{
  const {record,enter,exit,edge}=trace()
  enter('')
  for(let i=0;i<12;i++){
    enter(`blocks.${i}`)
    let inner
    for(let j=0;j<24;j++){
      const op=enter(`blocks.${i}.op${j}`)
      if(inner)edge(inner,op)
      inner=op
      exit()
    }
    exit()
  }
  enter('head');exit();exit()
  assert.ok(completeMeasurement(record,[shape]))
  let pages=0,oldBytes=0,offset=0
  const rows=[]
  const start=performance.now()
  do{
    const page=measurementPage(record,[shape],offset)
    pages++;oldBytes+=bytes(page);rows.push(...page.calls);offset=page.nextOffset
  }while(offset!==null)
  const middle=performance.now(),overview=measurementOverview(record,[shape]),newBytes=bytes(overview)
  t.diagnostic(`分页 ${pages} 页 ${oldBytes} 字节 ${(middle-start).toFixed(2)} ms，总览 1 页 ${newBytes} 字节 ${(performance.now()-middle).toFixed(2)} ms`)
  assert.equal(pages,10)
  assert.equal(oldBytes,43064)
  assert.equal(rows.length,302)
  assert.equal(overview.total,302)
  assert.equal(overview.overview,true)
  assert.equal(overview.truncated,true)
  assert.equal(overview.omitted,302-overview.calls.length)
  assert.equal(overview.gaps.unexecutedCount,0)
  assert.ok(newBytes<=12*1024&&newBytes<oldBytes/4)
  for(const {offset,...row} of overview.calls)assert.deepEqual(row,rows[offset])
  assert.deepEqual(overview.calls.filter(c=>c.parentCallId===1).map(c=>c.modulePath),
    [...Array.from({length:12},(_,i)=>`blocks.${i}`),'head'])
  assert.equal(overview.calls[0].modulePath,'')
  assert.equal(overview.calls.at(-1).offset,301)
  for(const name of ['blocks.0.op0','blocks.11.op23'])assert.ok(overview.calls.some(c=>c.modulePath===name))
})

test('跨页复用、形状变化、共享输入和分支保留实测证据，省略不计入未执行',()=>{
  const {record,enter,exit,edge}=trace()
  const tensor={shape:[],tensorId:919191,value:'private',path:'private'}
  enter('',[tensor,tensor]);enter('body')
  for(let i=0;i<80;i++){
    enter('same');exit(i===39?[tensor]:ports)
  }
  const fork=enter('fork');exit()
  const left=enter('left');exit()
  const right=enter('right');exit()
  const join=enter('C:\\private',[tensor,tensor]);exit([tensor,tensor]);exit();exit()
  edge(fork,left);edge(fork,right);edge(left,join);edge(right,join);edge(join,left);edge(left,join)
  record.modules.push({id:99,path:'layer.access_token'})
  record.warnings=['private'];record.statsGap='complex'
  const shapes=[[],null,[]],overview=measurementOverview(record,shapes)
  assert.deepEqual(overview.shapes,shapes)
  assert.equal(overview.gaps.statsGap,'complex')
  assert.equal(overview.gaps.warnings,1)
  assert.equal(overview.gaps.unexecutedCount,1)
  assert.deepEqual(overview.gaps.unexecuted,[null])
  assert.doesNotMatch(JSON.stringify(overview),/private|value|tensorId|919191|access_token/)
  const repeated=overview.calls.filter(c=>c.modulePath==='same')
  assert.deepEqual(repeated.map(c=>c.offset),[2,41,81])
  assert.ok(repeated.every(c=>c.pathCalls===80&&c.shapeChanged))
  assert.deepEqual(repeated[1].outputs,[[]])
  const tail=overview.calls.at(-1)
  assert.deepEqual(tail.sharedInputs,[[0,1]])
  assert.deepEqual(tail.upstream,[left,right])
  assert.equal(tail.modulePath,null)
  assert.ok(overview.calls.some(c=>c.callId===fork))
  for(const id of [left,right])assert.deepEqual(overview.calls.find(c=>c.callId===id).upstream,[fork])
  assert.deepEqual(measurementPage(record,shapes,tail.offset).calls[0].upstream,tail.upstream)
})

test('宽端口、长路径和密集依赖严格按 UTF-8 限额，保留缺口计数',()=>{
  const {record,enter,exit,edge}=trace()
  enter('')
  for(let i=0;i<90;i++){enter('层'.repeat(180)+i);exit()}
  const merge=enter('merge',Array(40).fill({shape:Array(17).fill(1)}));exit();exit()
  for(let i=2;i<merge;i++)edge(i,merge)
  for(let i=0;i<30;i++)record.modules.push({id:200+i,path:'文'.repeat(180)+i})
  const overview=measurementOverview(record,[shape])
  assert.ok(bytes(overview)<=12*1024)
  assert.equal(overview.gaps.unexecutedCount,30)
  assert.ok(overview.gaps.unexecutedTruncated)
  const row=overview.calls.at(-1)
  assert.equal(row.callId,merge)
  assert.equal(row.truncated,true)
  assert.equal(row.inputs.length,32)
  assert.ok(row.inputs.every(x=>x===null))
  assert.equal(row.upstream.length,64)
})

test('单根零端口总览无需分页',()=>{
  const {record,enter,exit}=trace()
  enter('',[]);exit([])
  const result=measurementOverview(record,[null])
  assert.deepEqual(result.calls,[{...measurementPage(record,[null]).calls[0],offset:0}])
  assert.equal(result.omitted,0)
  assert.equal(result.truncated,false)
})

test('同形状复用不合并调用，受限名称之间不推断共享',()=>{
  const {record,enter,exit}=trace()
  enter('')
  for(const path of ['repeat','repeat','a/key','b/key']){enter(path);exit()}
  exit()
  const result=measurementOverview(record,[shape])
  assert.deepEqual(result.calls.map(row=>row.callId),[1,2,3,4,5])
  assert.deepEqual(result.calls.slice(1,3).map(row=>[row.pathCalls,row.shapeChanged]),[[2,false],[2,false]])
  assert.ok(result.calls.slice(3).every(row=>row.modulePath===null&&row.pathCalls===undefined))
})

test('单行超限时不改写入口形状或伪造端口，原分页仍可查',()=>{
  const {record,enter,exit}=trace()
  const wide=Array(32).fill({shape:Array(16).fill(2**30)})
  const shapes=wide.map(t=>t.shape)
  enter('',wide);enter('head');exit();exit(wide)
  const result=measurementOverview(record,shapes)
  assert.ok(bytes(result)<=12*1024)
  assert.deepEqual(result.shapes,shapes)
  assert.equal(result.omitted,1)
  assert.equal(result.calls[0].offset,1)
  assert.equal(result.truncated,true)
  assert.deepEqual(measurementPage(record,shapes,0).calls[0].outputs,shapes)
})
