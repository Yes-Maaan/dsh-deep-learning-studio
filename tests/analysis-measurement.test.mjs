import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync,spawn} from 'node:child_process'
import {mkdtemp,readFile,realpath,rm,writeFile} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {apply} from '../plugin/host/index.js'
import {completeMeasurement,measurementPage} from '../plugin/host/analysis-measurement.js'
import {redactRecord,validateRecord} from '../plugin/core/records.js'
import {studioMeasuredRound,studioDraftOptions,studioRunSummary} from '../client/analysis.mjs'
import {studioGraphPrompt} from '../client/conversation.mjs'
import {env,gitExecutable,memoryStorage} from './project-fixture.mjs'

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

for(const complex of [false,true])test(`CPU ${complex?'含复数中间量':'普通'}前向与工具分页、输入原序、复用、依赖断点和返图一致`, {skip:!python,timeout:90000},async t=>{
  const temp=await realpath(tmpdir()),root=await mkdtemp(path.join(temp,'studio-measure-'))
  const sessions=new Map(),signal=AbortSignal.timeout(75000),tools=new Map(),storage=memoryStorage()
  let command,dispose,runs=0
  t.after(async()=>{
    await dispose?.()
    assert.equal(path.dirname(await realpath(root)),temp)
    assert.match(path.basename(root),/^studio-measure-\w{6}$/)
    await rm(root,{recursive:true})
  })
  const source=complex?'import torch\n'+sample.replace('self.shared =','self.frequency = nn.Identity()\n        self.shared =')
    .replace('merged = first + y','merged = self.frequency(torch.complex(first + y, y)).real'):sample
  await writeFile(path.join(root,'sample.py'),source)
  const exe=await realpath(python),gitExe=await gitExecutable(),gitEnv={...env,GIT_CEILING_DIRECTORIES:temp}
  const git=(...args)=>execFileSync(gitExe,['-C',root,'-c','user.name=Test','-c','user.email=test@example.invalid',...args],{env:gitEnv,encoding:'utf8'}).trim()
  git('init','-q','-b','main')
  git('add','sample.py')
  git('commit','-qm','initial')
  const head=git('rev-parse','HEAD')
  const ctx={sessions,get:key=>key==='storageDomain'?storage:undefined,commands:{register:c=>command=c},tools:{register:c=>tools.set(c.name,c)},skills:{register(){}},
    on(){},effect:f=>dispose=f(),workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:({session})=>({workspaceRoot:root,mode:session.mode,sessionId:session.id})},
    sandbox:{async confine(argv){return {argv:['fixture',...argv],enforcement:'full'}}},
    subprocess:{resolveExecutable:async name=>name==='git'?gitExe:exe,spawn(spec){
      const [wrapper,program,...args]=spec.argv
      assert.equal(wrapper,'fixture');assert.ok(args.includes(root))
      if(program===gitExe){
        assert.equal(args[args.indexOf('-C')+1],root)
        assert.deepEqual(args.slice(-4),['worktree','list','--porcelain','-z'])
      }else{
        assert.equal(program,exe)
        if(args.includes('--run'))runs++
      }
      const child=spawn(program,args,{cwd:spec.cwd,env:{...gitEnv,...spec.env},signal:spec.signal,windowsHide:true,stdio:['ignore','pipe','ignore']})
      const chunks=[]
      child.stdout.on('data',data=>chunks.push(data))
      const done=new Promise((resolve,reject)=>{
        child.once('error',reject)
        child.once('close',(exitCode,signal)=>resolve({exitCode,signal}))
      })
      return {done,terminate:()=>child.kill(),waitForExit:async()=>{await done;return true},
        collected:{stdout:{readFrom:()=>({text:Buffer.concat(chunks).toString('utf8'),lossy:false})}}}
    }}}
  apply(ctx)
  function client(id,mode){
    const events=[],session={id,mode,inheritedEventCount:0,readEvents:async(a,b)=>events.slice(a,b),get seq(){return events.length}}
    sessions.set(id,session)
    const agent={id,session}
    return {agent,send:(action,fields)=>sendCommand(agent,events,action,fields)}
  }
  async function sendCommand(agent,events,action,fields){
    const commandId=String(events.length)
    events.push({type:'command/run',data:{commandId,name:'dlstudio',source:{kind:'user'}}})
    const result=await command.handler({agent,signal,rawInput:JSON.stringify({action,root,...fields})})
    events.push({type:'command/done',data:{commandId,...result}})
    assert.equal(result.kind,'success',result.text)
    return JSON.parse(result.text)
  }
  const {agent,send}=client('test','workspace-write')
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
  assert.equal(ok.status,complex?'partial':'completed');assert.equal(ok.measurementId,requestId)
  assert.equal(ok.persistent,true,ok.measurementNotice)
  assert.equal(ok.head,head)
  const record=JSON.parse(await readFile(path.join(root,'.dlstudio',ok.scope,ok.runId,'record.json'),'utf8'))
  const shapes=[[2,3],null,[2,3]]
  const draft=studioMeasuredRound({mode:'ai',phase:'forward',requestId},{...ok,record},shapes)
  const opts=studioDraftOptions(draft,{id:model},record,false,()=>true)
  assert.ok(opts.valid()&&opts.measured)
  const prompt=studioGraphPrompt(opts.graph,requestId,opts.measured,opts.statsGap)
  assert.equal(prompt.includes('复数统计缺失'),complex)
  assert.equal(studioRunSummary(record).complexGap,complex)
  assert.equal(studioRunSummary(record).complete,!complex)
  if(complex){
    const input=record.events.find(e=>e.inputs?.[0]?.dtype==='torch.complex64').inputs[0]
    assert.equal(input.stats.mode,'missing');assert.equal(input.stats.mean,null)
    assert.equal(record.statsGap,'complex');assert.match(record.warnings.join(''),/复数/)
    assert.equal(redactRecord(record).statsGap,undefined)
    for(const mutate of [r=>delete r.statsGap,r=>r.statsGap='unknown',r=>r.outputDigest=null,
      r=>r.events.find(e=>e.inputs?.[0]?.dtype==='torch.complex64').inputs[0].stats.mean=0,
      r=>r.source.files={},r=>r.source.codeDigest=null,r=>r.inputDigest=null,r=>r.capture.trace=true,
      r=>r.events[0].inputs[0].stats={mode:'missing',sampled:0},r=>r.events.pop(),
      r=>r.events[1].parentCallId=null,r=>delete r.events[1].inputs,r=>r.events.at(-1).kind='error']){
      const bad=structuredClone(record);mutate(bad)
      assert.equal(completeMeasurement(bad,shapes),false)
      assert.throws(()=>studioMeasuredRound({mode:'ai',phase:'forward',requestId},{...ok,record:bad},shapes),/前向/)
    }
    const stale=validateRecord({...record,statsGap:undefined})
    assert.equal(redactRecord(stale,{synthetic:true}).statsGap,undefined)
    assert.equal(completeMeasurement(record,[[99,3],null,[2,3]]),false)
  }
  const tool=async (args,caller=agent)=>{
    const text=await tools.get('dlstudio_graph').execute({model,revision,...args},{agent:caller,signal})
    assert.match(text,/^\{/)
    return JSON.parse(text)
  }
  const inspect=async measurementOffset=>(await tool({action:'inspect',compact:true,measurementId:requestId,measurementOffset})).measurement
  const first=await inspect(0)
  assert.equal(first.nextOffset,32)
  assert.equal(first.origin.reused,false)
  const brief=await tool({action:'inspect',overview:true,measurementId:requestId})
  assert.equal(brief.overview,true)
  assert.deepEqual(brief.measurement.shapes,shapes)
  assert.deepEqual(brief.measurement.origin,first.origin)
  assert.deepEqual(brief.measurement.calls.at(-1).sharedInputs,[[0,1]])
  assert.equal(brief.measurement.calls.at(-1).modulePath,'out')
  assert.ok(brief.measurement.calls.some(c=>c.pathCalls===35))
  assert.equal(brief.measurement.gaps.statsGap,complex?'complex':undefined)
  assert.doesNotMatch(JSON.stringify(brief.measurement),/"stats"|"mean"|"slice"|"values"|tensorId/)
  const reader=client('reader','read-only'),otherId='e'.repeat(32)
  const target={model,revision:(await reader.send('inspectProject',{model,python:exe})).revision}
  const {rows,active}=await reader.send('measurementList',target)
  assert.equal(active,null)
  assert.deepEqual(rows.map(row=>row.runId),[ok.runId])
  const used=await reader.send('measurementUse',{...target,runId:ok.runId,requestId:otherId,inputs:null,params:null,legacy:false})
  assert.equal(used.measurementId,otherId)
  assert.equal(used.persistent,true)
  assert.equal(used.sha256,ok.sha256)
  const {measurement}=await tool({...target,action:'inspect',compact:true,measurementId:otherId},reader.agent)
  assert.deepEqual(measurement,{...first,origin:{...first.origin,reused:true}})
  await dispose()
  tools.clear()
  apply(ctx)
  const second=await inspect(first.nextOffset)
  assert.deepEqual(second.origin,first.origin)
  for(const page of [first,second]){
    assert.equal(page.gaps.statsGap,complex?'complex':undefined)
    assert.doesNotMatch(JSON.stringify(page),/"stats"|"mean"|"slice"|"values"/)
  }
  assert.equal(second.nextOffset,null)
  assert.deepEqual(first.shapes,[[2,3],null,[2,3]])
  assert.deepEqual(first.gaps.unexecuted,['skipped'])
  const calls=[...first.calls,...second.calls]
  assert.equal(calls.length,complex?38:37)
  if(complex)assert.deepEqual(calls.find(c=>c.modulePath==='frequency').inputs,[[2,3]])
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
  const idOf=path=>brief.children.find(c=>c.path===path).id
  const topics=[{title:'投影与汇合',steps:[{moduleId:idOf('shared'),title:'多次投影',from:[]},
    {moduleId:idOf('out'),title:'双线性输出',from:[1]}]}]
  const receipt=await tool({action:'display',requestId,measured:true,overview:true,shapes:first.shapes,topics})
  assert.deepEqual(receipt.fills,[[0,1,null,[2,2]]])
  assert.equal((await send('inspectProject',{model,python:exe})).revision,revision)
  const {drawing}=await send('readDrawing',{model,revision,displayId:receipt.id})
  assert.deepEqual(drawing.topics[0].nodes.at(-1).outputs,['[2,2]'])
  assert.equal(drawing.requestId,requestId);assert.deepEqual(drawing.shapes,first.shapes)
  assert.equal((await send('restoreMeasured',{model,revision,runId:ok.runId})).sha256,ok.sha256)
  assert.equal(runs,1)
})
