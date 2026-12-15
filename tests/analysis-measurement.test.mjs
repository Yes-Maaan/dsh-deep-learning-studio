import test from 'node:test'
import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {mkdtemp,readFile,realpath,rm,writeFile} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {apply} from '../plugin/host/index.js'
import {completeMeasurement,measurementPage} from '../plugin/host/analysis-measurement.js'

test('只返回已确认依赖、受限模块路径与有界张量形状，缺项和截断可见',()=>{
  const modules=[{id:1,path:''},{id:2,path:'C:\\private\\data'},...Array.from({length:25},(_,i)=>({id:i+3,path:`layer.${i}`}))]
  const tensor={shape:[2,3],path:'private',value:42},events=[]
  function emit(kind,id,parentCallId,ports){
    events.push({kind,seq:events.length,callId:id,moduleId:parentCallId?2:1,parentCallId,[kind==='enter'?'inputs':'outputs']:ports})
  }
  emit('enter',1,null,[tensor])
  for(let id=2;id<=40;id++){
    emit('enter',id,1,[tensor]);emit('exit',id,1,[tensor])
  }
  emit('exit',1,null,[...Array(33).fill(tensor),tensor])
  modules[2].path='layer.access_token'
  events[1].inputs=[tensor,tensor,{...tensor,tensorId:1},{...tensor,tensorId:2},{...tensor,tensorId:2}]
  const record={status:'completed',modules,events,edges:[{from:2,to:3},{from:4,to:3}],warnings:['private']},shapes=[[2,3],null]
  assert.ok(completeMeasurement(record,shapes))
  const page=measurementPage(record,shapes)
  assert.equal(page.nextOffset,32)
  assert.equal(page.calls[0].truncated,true)
  assert.equal(page.calls[0].outputs.length,32)
  assert.equal(page.calls[1].modulePath,null)
  assert.equal(page.calls[1].noObservedProducer,true)
  assert.deepEqual(page.calls[1].sharedInputs,[[3,4]])
  assert.equal(page.calls[2].sharedInputs,undefined)
  assert.deepEqual(page.calls[2].upstream,[2])
  assert.equal(page.gaps.unexecutedCount,25)
  assert.equal(page.gaps.unexecutedTruncated,true)
  assert.doesNotMatch(JSON.stringify(page),/private|value|access_token|tensorId/)
  const tail=measurementPage(record,shapes,page.nextOffset)
  assert.equal(tail.nextOffset,null)
  assert.deepEqual(tail.calls.map(c=>c.callId),[33,34,35,36,37,38,39,40])
  events[1].parentCallId=null
  assert.equal(completeMeasurement(record,shapes),false)
})

// Only this local toy is run. The process adapter counts actual --run launches,
// not OS confinement, which is covered separately by the host guard tests.
const python=process.env.DLSTUDIO_DEBUG_PYTHON
const sample=`from torch import nn
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(3, 3)
        self.skipped = nn.ReLU()
        self.out = nn.Bilinear(3, 3, 2)
    def forward(self, x, enabled: bool, y):
        first = self.shared(x)
        if enabled:
            first = self.skipped(first)
        for i in range(34):
            first = self.shared(first)
        merged = first + y
        return self.out(merged, merged), first
`

test('CPU 实际前向与工具分页、输入原序、复用、未执行分支、依赖断点和返图一致', {skip:!python,timeout:90000},async t=>{
  const temp=await realpath(tmpdir()),root=await mkdtemp(path.join(temp,'studio-measure-'))
  const events=[],session={id:'test',inheritedEventCount:0,readEvents:async(a,b)=>events.slice(a,b),get seq(){return events.length}}
  const agent={session,id:session.id},signal=AbortSignal.timeout(75000),tools=new Map()
  let command,dispose,runs=0
  t.after(async()=>{
    await dispose?.()
    assert.equal(path.dirname(await realpath(root)),temp)
    assert.match(path.basename(root),/^studio-measure-\w{6}$/)
    await rm(root,{recursive:true})
  })
  await writeFile(path.join(root,'sample.py'),sample)
  const exe=await realpath(python)
  apply({sessions:new Map([[agent.id,session]]),commands:{register:c=>command=c},tools:{register:c=>tools.set(c.name,c)},skills:{register(){}},
    on(){},effect:f=>dispose=f(),workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:()=>({workspaceRoot:root,mode:'workspace-write',sessionId:session.id})},
    sandbox:{async confine(argv){return {argv:['fixture',...argv],enforcement:'full'}}},
    subprocess:{resolveExecutable:async()=>exe,spawn(spec){
      assert.deepEqual(spec.argv.slice(0,2),['fixture',exe]);assert.ok(spec.argv.includes(root))
      if(spec.argv.includes('--run'))runs++
      const child=spawn(exe,spec.argv.slice(2),{cwd:spec.cwd,env:{...process.env,...spec.env},signal:spec.signal,windowsHide:true,stdio:['ignore','pipe','ignore']})
      const chunks=[]
      child.stdout.on('data',data=>chunks.push(data))
      const done=new Promise((resolve,reject)=>{
        child.once('error',reject)
        child.once('close',(exitCode,signal)=>resolve({exitCode,signal}))
      })
      return {done,terminate:()=>child.kill(),waitForExit:async()=>{await done;return true},
        collected:{stdout:{readFrom:()=>({text:Buffer.concat(chunks).toString('utf8'),lossy:false})}}}
    }}})
  async function send(action,fields){
    const commandId=String(events.length)
    events.push({type:'command/run',data:{commandId,name:'dlstudio',source:{kind:'user'}}})
    const result=await command.handler({agent,signal,rawInput:JSON.stringify({action,root,...fields})})
    events.push({type:'command/done',data:{commandId,...result}})
    assert.equal(result.kind,'success',result.text)
    return JSON.parse(result.text)
  }
  const {models}=await send('inspectProject',{model:'',python:exe})
  const model=models.find(m=>m.name==='Toy').id
  const {revision}=await send('inspectProject',{model,python:exe})
  const tensor=name=>({name,kind:'tensor',shape:[2,3],dtype:'float32',fill:'small'})
  const inputs=[tensor('x'),{name:'enabled',kind:'bool',value:false},tensor('y')]
  const {ticket}=await send('quickPreview',{model,revision,python:exe,inputs,params:{}})
  const requestId='d'.repeat(32)
  await send('quickArm',{ticket,requestId,trustPartial:false})
  assert.equal(runs,0)
  const ok=await send('quickRunAfter',{ticket,requestId,mode:'ai-first',displayId:''})
  assert.equal(ok.status,'completed');assert.equal(ok.measurementId,requestId)
  const record=JSON.parse(await readFile(path.join(root,'.dlstudio',ok.scope,ok.runId,'record.json'),'utf8'))
  const tool=async args=>{
    const text=await tools.get('dlstudio_graph').execute({model,revision,...args},{agent,signal})
    assert.match(text,/^\{/)
    return JSON.parse(text)
  }
  const inspect=async measurementOffset=>(await tool({action:'inspect',compact:true,measurementId:requestId,measurementOffset})).measurement
  const first=await inspect(0),second=await inspect(first.nextOffset)
  assert.equal(second.nextOffset,null)
  assert.deepEqual(first.shapes,[[2,3],null,[2,3]])
  assert.deepEqual(first.gaps.unexecuted,['skipped'])
  const calls=[...first.calls,...second.calls]
  assert.equal(calls.length,37)
  assert.equal(calls.filter(c=>c.modulePath==='shared').length,35)
  assert.deepEqual(calls[0].outputs,[[2,2],[2,3]])
  assert.equal(calls[0].sharedInputs,undefined)
  assert.deepEqual(calls.at(-1).sharedInputs,[[0,1]])
  assert.deepEqual(calls.at(-1).upstream,[])
  assert.ok(calls.at(-1).noObservedProducer)
  assert.deepEqual(calls[2].upstream,[calls[1].callId])
  for(const call of calls){
    const [enter,exit]=record.events.filter(e=>e.callId===call.callId)
    assert.equal(call.parentCallId,enter.parentCallId)
    assert.equal(call.modulePath,record.modules.find(m=>m.id===enter.moduleId).path)
    assert.deepEqual(call.inputs,enter.inputs.map(t=>t.shape))
    assert.deepEqual(call.outputs,exit.outputs.map(t=>t.shape))
    assert.deepEqual(call.upstream,record.edges.filter(e=>e.to===call.callId).map(e=>e.from))
  }
  const receipt=await tool({action:'display',requestId,shapes:first.shapes})
  const {drawing}=await send('readDrawing',{model,revision,displayId:receipt.id})
  assert.equal(drawing.requestId,requestId);assert.deepEqual(drawing.shapes,first.shapes)
  assert.equal((await send('restoreMeasured',{model,revision,runId:ok.runId})).sha256,ok.sha256)
  assert.equal(runs,1)
})
