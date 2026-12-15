import test from 'node:test'
import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {readFile,realpath,writeFile,mkdtemp,rm} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {setTimeout as delay} from 'node:timers/promises'
import {apply} from '../plugin/host/index.js'
import {studioBridge} from '../client/bridge.mjs'
import {studioDebugDriver,studioDebugActions,studioDebugStartAtEntry,studioDebugKey} from '../client/debug.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioPauseSummary} from '../client/forward.mjs'
import {architectureObservation,architectureLivePorts} from '../client/architecture.mjs'
import {studioFailureReport,studioFailurePoint,studioSubmitFailure} from '../client/failure.mjs'
import {studioChatBinding} from '../client/conversation.mjs'
import {studioRecoverFields} from '../client/recovery.mjs'
import {studioAnalysisRound,studioMeasuredRound} from '../client/analysis.mjs'
import {resolveStudioDraft} from '../plugin/core/input-spec.js'

// Opt-in real CPU test for the plugin's whole client/command/process chain.
// This adapter exercises only the toy model below. It does not test OS isolation.
const python=process.env.DLSTUDIO_DEBUG_PYTHON
async function fixture(t,enforcement='full',dynamic=false){
  const temp=await realpath(tmpdir()),root=await mkdtemp(path.join(temp,'studio-live-'))
  const proc=new Set(),events=[],signal=AbortSignal.timeout(75000)
  const sample=`from torch import nn
from pathlib import Path
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage = nn.Sequential(nn.Linear(3,3), nn.ReLU())
        self.end = nn.Linear(3,2)
    def forward(self, x):
        once = self.stage(${dynamic?'x.t() if x.shape[0] == 4 else x':'x'})
        twice = self.stage(once)
        Path(__file__).with_name('tail').write_text('done')
        return self.end(twice), once
`
  const file=path.join(root,'sample.py')
  await writeFile(file,sample)
  const session={id:'test',inheritedEventCount:0,readEvents:async(a,b)=>events.slice(a,b),get seq(){return events.length}}
  const agent={session,id:session.id},active=new Map([[session.id,session]]),host={runs:0}
  function launch(spec){
    assert.deepEqual(spec.argv.slice(0,2),['fixture',python]);assert.ok(spec.argv.includes(root))
    if(spec.argv.includes('--run'))host.runs++
    const child=spawn(python,spec.argv.slice(2),{cwd:spec.cwd,env:{...process.env,...spec.env},windowsHide:true,stdio:['pipe','pipe','ignore']})
    proc.add(child)
    const terminate=()=>{if(proc.has(child))child.kill()}
    spec.signal.addEventListener('abort',terminate,{once:true})
    const chunks=[]
    if(spec.stdio.stdout!=='pipe')child.stdout.on('data',chunk=>chunks.push(chunk))
    const done=new Promise((resolve,reject)=>{
      child.once('error',reject)
      child.once('close',(exitCode,term)=>{
        proc.delete(child);spec.signal.removeEventListener('abort',terminate);resolve({exitCode,signal:term})
      })
    })
    return {done,terminate,stdin:child.stdin,stdout:child.stdout,waitForExit:async()=>{await done;return true},
      collected:{stdout:{readFrom:()=>({text:Buffer.concat(chunks).toString('utf8'),lossy:false})}}}
  }
  apply({sessions:active,commands:{register:c=>host.command=c},tools:{register(){}},skills:{register(){}},
    on(){},effect:f=>host.dispose=f(),workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:()=>({workspaceRoot:root,mode:'workspace-write',sessionId:session.id})},
    sandbox:{async confine(argv,policy){
      assert.deepEqual(policy,{mode:'read-only',workspaceRoot:root,sessionId:session.id})
      return {argv:['fixture',...argv],enforcement}
    }},
    subprocess:{resolveExecutable:async()=>python,spawn:launch}})
  t.after(async()=>{
    await host.dispose();assert.equal(proc.size,0)
    assert.equal(path.dirname(await realpath(root)),temp);assert.match(path.basename(root),/^studio-live-\w{6}$/)
    await rm(root,{recursive:true})
  })
  const remote={commands:{execute:async(s,line)=>{
    assert.equal(s,session.id)
    const commandId=String(events.length)
    events.push({type:'command/run',data:{commandId,name:'dlstudio',source:{kind:'user'}}})
    const result=await host.command.handler({agent,rawInput:line.slice('/dlstudio '.length),signal})
    events.push({type:'command/done',data:{commandId,...result}})
    return {ok:true,value:{result}}
  }},workspaceFiles:{async readBytes(s,name,{range}){
    const bytes=await readFile(path.join(root,name)),end=range.offset+range.length
    return {ok:true,value:{data:bytes.subarray(range.offset,end),bytes:bytes.length,version:1,eof:end>=bytes.length}}
  }}}
  const sent=[]
  const binding={sessionId:session.id,session:{sessionId:session.id,getSnapshot:()=>({sessionId:session.id,openState:'open'}),
    beginSubmission:()=>({requestId:'mock-id'}),prompt:async(parts,mode)=>{sent.push({parts,mode});return {ok:true,value:{accepted:true}}}}}
  const ctx={get:()=>remote,sessions:{binding:()=>binding,retain:()=>({sessionId:session.id,binding,ready:Promise.resolve(binding),release(){}}),
    list:{getSnapshot:()=>({byId:{[session.id]:{id:session.id,cwd:root}}})}}}
  const api=studioBridge(ctx,{sessionId:session.id,workspace:root},signal,String,{current:()=>true})
  const closeChat=studioChatBinding(ctx,api,{mounted:()=>session.id}).attach()
  t.after(closeChat)
  api.getSourceIndex=studioSourceIndex
  const model=(await api.scan()).models.find(m=>m.name==='Toy').id
  const {graph}=await api.structure(model)
  const preview=()=>api.quickPreview({model,revision:graph.revision,python,params:{},inputs:[{name:'x',kind:'tensor',shape:[2,3],dtype:'float32',fill:'small'}]})
  return {host,api,graph,preview,root,file,sample,proc,sent}
}

test('真实 CPU 前向失败后只向模拟会话提交脱敏预览，修正输入并移动入口行后重新确认才进入绘图', {skip:!python,timeout:90000},async t=>{
  const {host,api,graph,root,file,sample,proc,sent}=await fixture(t,'partial',true)
  const input={name:'x',kind:'tensor',shape:[4,3],dtype:'float32',fill:'small'}
  const first=studioAnalysisRound('forward','ai')
  const old=await api.quickPreview({model:graph.id,revision:graph.revision,python,inputs:[input],params:{}})
  const bad=await api.quickRun(old.ticket,true,first.requestId)
  assert.equal(bad.record.status,'failed');assert.equal(bad.measurementId,undefined)
  assert.throws(()=>studioMeasuredRound(first,bad,[input.shape]),/异常/)
  const report=studioFailureReport(graph,{phase:'run',record:bad.record,inputs:[input]})
  assert.match(report.text,/RuntimeError/);assert.match(report.text,/矩阵乘法.*3×4.*3×3/)
  assert.match(report.text,/异常位置.*sample\.py · L9/)
  assert.equal(report.text.includes(root),false);assert.equal(report.text.includes(python),false)
  assert.equal(report.text.includes(old.ticket),false);assert.equal(sent.length,0)
  assert.deepEqual(studioFailurePoint(graph,report.call),{path:'stage.0',kind:'enter',occurrence:1})
  const incident={id:first.requestId,graph,report},click={type:'click',isTrusted:true,detail:1}
  const help=()=>studioSubmitFailure(api,graph,'',incident,'send',{...click},()=>true)
  assert.equal((await help()).status,'accepted')
  assert.deepEqual(sent,[{parts:[{type:'text',text:report.text}],mode:'queue'}])
  assert.equal(host.runs,1);assert.equal(proc.size,0)
  await writeFile(file,'# moved declaration\n'+sample)
  await assert.rejects(help(),/未核实原入口/);assert.equal(sent.length,1)
  const {view:{graph:next}}=await api.recoverForward(graph,'',()=>true)
  assert.notEqual(graph.id,next.id)
  const prior={rows:[{...input,shape:'[2, 3]'}],params:{},bindings:'',path:python,small:true}
  const signature=next.nodes[0].signature,settings=studioRecoverFields(prior,signature)
  assert.equal(settings.needsReview,false,settings.notice)
  const {inputs,params}=resolveStudioDraft(signature,settings.rows,settings.bindings,settings.params)
  const fresh=await api.quickPreview({model:next.id,revision:next.revision,python:settings.path,inputs,params})
  assert.ok(fresh.ticket);assert.notEqual(fresh.ticket,old.ticket)
  await assert.rejects(api.quickRun(old.ticket,true,first.requestId),/重新预检/)
  assert.equal(host.runs,1)
  const round=studioAnalysisRound('forward','ai')
  const ok=await api.quickRun(fresh.ticket,true,round.requestId)
  assert.equal(studioMeasuredRound(round,ok,[[2,3]]).phase,'draft')
  assert.equal(host.runs,2);assert.equal(proc.size,0);assert.equal(sent.length,1)
})

test('失败模块的输入断点在新授权后命中，调试退出仍有异常证据且不会代发', {skip:!python,timeout:90000},async t=>{
  const {host,api,graph,proc,sent}=await fixture(t,'partial',true)
  const inputs=[{name:'x',kind:'tensor',shape:[4,3],dtype:'float32',fill:'small'}]
  const preview=g=>api.quickPreview({model:g.id,revision:g.revision,inputs,params:{},python})
  const prior=await preview(graph),record=await api.quickRun(prior.ticket,true)
  const failure=studioFailureReport(graph,{record,inputs})
  const {view:{graph:next}}=await api.recoverForward(graph,'',()=>true)
  const point=studioFailurePoint(next,failure.call)
  assert.equal(point.path,'stage.0')
  const fresh=await preview(next),id='7'.repeat(32)
  assert.equal(host.runs,1)
  await api.debugStart(next,id,fresh.ticket,true,[point],false)
  let result={phase:'starting',seq:0}
  while(['starting','running'].includes(result.phase))result=await api.debugRead(id,result.seq)
  assert.equal(result.phase,'paused',result.error)
  assert.equal(result.events.at(-1).path,point.path)
  assert.deepEqual(result.events.at(-1).tensors[0].shape,[3,4])
  await api.debugControl(id,'continue',result.seq)
  do{result=await api.debugRead(id,result.seq)}while(result.phase==='running')
  assert.equal(result.phase,'failed')
  const debugRecord=await api.restoreMeasured(next,result.runId)
  assert.notEqual(debugRecord.runId,record.runId)
  assert.match(studioFailureReport(next,{record:debugRecord,inputs}).text,/矩阵乘法.*3×4.*3×3/)
  assert.equal(host.runs,2);assert.equal(proc.size,0);assert.equal(sent.length,0)
})

test('真实 Python 控制链贯通预检、暂停、单步、受控取消及脱敏回放', {skip:!python,timeout:90000},async t=>{
  const {host,api,graph,preview,root,file,sample,proc}=await fixture(t)
  const id='a'.repeat(32),target={path:'stage',kind:'enter',occurrence:2},out={path:'end',kind:'exit',occurrence:1}
  const {ticket}=await preview();assert.ok(ticket)
  const states=[];let record,wake=Promise.withResolvers()
  const driver=studioDebugDriver(api,graph,id,[target,out],s=>{states.push(s);wake.resolve();wake=Promise.withResolvers()},r=>record=r)
  t.after(()=>driver.dispose())
  const expect=async(status,seq=0)=>{
    for(;;){
      const row=states.at(-1)
      assert.notEqual(row?.status,'failed',row?.error)
      if(row?.status===status&&row.seq>seq)return row
      await wake.promise
    }
  }
  await driver.start(ticket,false)
  let state=await expect('paused')
  assert.equal(state.current.path,target.path);assert.equal(state.current.occurrence,2)
  assert.deepEqual(state.current.tensors[0].shape,[2,3]);assert.equal(state.current.tensors[0].dtype,'torch.float32')
  assert.match(studioPauseSummary(state),/stage #2 · 输入前.*2×3 → 待计算/)
  assert.equal(state.byPath.get('stage').exit,undefined)
  await assert.rejects(api.debugControl(id,'into',1),/过期/)
  await assert.rejects(api.debugControl('b'.repeat(32),'stop',0),/会话/)
  await assert.rejects(api.debugStart(graph,id,ticket,false,[target]),/本会话的其他运行/)
  await delay(120);await assert.rejects(readFile(path.join(root,'tail')),{code:'ENOENT'})
  for(const [step,name,kind] of [['into','stage.0','enter'],['over','stage.0','exit'],['continue','end','exit']]){
    await Promise.all([driver.control(step),driver.control(step)])
    state=await expect('paused',state.seq)
    assert.deepEqual([state.current.path,state.current.kind],[name,kind])
  }
  assert.deepEqual(state.current.tensors[0].shape,[2,2])
  assert.match(studioPauseSummary(state),/end #1 · 输出后.*2×3 → 2×2/)
  const end=graph.nodes.find(n=>n.path==='end'),pair=architectureObservation(state,end.path)
  const call={id:end.id,m:end,inputs:end.inputs,outputs:end.outputs}
  assert.equal(architectureLivePorts(call,'inputs',pair)[0].value,'2×3')
  assert.equal(architectureLivePorts(call,'outputs',pair)[0].value,'2×2')
  await driver.control('continue');const done=await expect('completed')
  assert.equal(done.hit.length,2);assert.equal(host.runs,1);assert.equal(proc.size,0)
  assert.equal(record.status,'completed');assert.equal(record.events.at(-1).outputs.length,2)
  assert.ok(!JSON.stringify(record.events).includes('"slice"'))
  assert.equal((await api.list())[0].runId,record.runId)
  assert.equal((await api.restoreMeasured(graph,record.runId)).outputDigest,record.outputDigest)
  await assert.rejects(api.debugStart(graph,'c'.repeat(32),ticket,false,[]),/预检/)
  for(const [i,change] of [false,true].entries()){
    const key=String(i).repeat(32)
    await api.debugStart(graph,key,(await preview()).ticket,false,[])
    let result={phase:'starting',seq:0}
    while(['starting','running'].includes(result.phase))result=await api.debugRead(key,result.seq)
    assert.equal(result.phase,'paused',result.error);assert.equal(result.events[0].path,'')
    if(change){
      await writeFile(file,sample+'\n')
      await assert.rejects(api.debugControl(key,'continue',result.seq),/变化/)
    }else await api.debugControl(key,'stop',result.seq)
    do{result=await api.debugRead(key,result.seq)}while(result.phase==='stopping')
    assert.equal(result.phase,change?'failed':'stopped',result.error)
    assert.equal(proc.size,0);assert.equal((await api.list()).length,1)
  }
  t.diagnostic(`暂停位置 ${states.filter(s=>s.status==='paused'&&!s.pending).map(s=>`${s.current.path}#${s.current.occurrence} ${s.current.kind}`).join(' → ')}。完整记录 ${record.events.length} 个边界，2 次终止均回收进程。`)
})

test('工作区可写且模拟部分保护，普通前向只有本次确认后才启动一次真实 CPU 样例', {skip:!python,timeout:90000},async t=>{
  const {host,api,preview,proc}=await fixture(t,'partial')
  const rejected=await preview()
  assert.equal(rejected.mode,'workspace-write');assert.equal(rejected.partial,true)
  await assert.rejects(api.quickRun(rejected.ticket,false),/部分保护/)
  await assert.rejects(api.quickRun(rejected.ticket,true),/重新预检/)
  assert.equal(host.runs,0)
  const {ticket}=await preview()
  const record=await api.quickRun(ticket,true)
  assert.equal(record.status,'completed')
  assert.deepEqual(record.events.at(-1).outputs.map(t=>t.shape),[[2,2],[2,3]])
  await assert.rejects(api.quickRun(ticket,true),/重新预检/)
  assert.equal(host.runs,1);assert.equal(proc.size,0)
  assert.deepEqual((await api.list()).map(item=>item.runId),[record.runId])
})

test('工作区可写且模拟部分保护，信任后从入口单步到输出断点并以同一次运行结束', {skip:!python,timeout:90000},async t=>{
  const {host,api,graph,preview,proc}=await fixture(t,'partial')
  const points=[{path:'',kind:'exit',occurrence:0}],review=await preview()
  assert.equal(review.mode,'workspace-write');assert.equal(review.partial,true);assert.ok(review.ticket)
  await assert.rejects(api.debugStart(graph,'8'.repeat(32),review.ticket,false,points),/部分保护/)
  assert.equal(host.runs,0)
  const {ticket}=await preview()
  const stops=[]
  let wake=Promise.withResolvers(),evidence
  const driver=studioDebugDriver(api,graph,'9'.repeat(32),points,s=>{
    if(s.status==='paused'&&!s.pending||!s.active){stops.push(s);wake.resolve(s)}
  },r=>evidence=r)
  t.after(()=>driver.dispose())
  await driver.start(ticket,true,studioDebugStartAtEntry(points))
  let state=await wake.promise
  assert.equal(state.status,'paused',state.error)
  assert.equal(state.current.reason,'entry')
  for(const [key,where,boundary] of [['F11','stage','enter'],['F9','stage.0','exit'],['F10','stage.1','enter'],['F5','','exit'],['F5']]){
    const last=state.seq
    wake=Promise.withResolvers()
    studioDebugKey({key,preventDefault(){},stopPropagation(){}},{...state,control:driver.control})
    state=await wake.promise
    if(!boundary)break
    assert.equal(state.status,'paused',state.error);assert.ok(state.seq>last)
    assert.deepEqual([state.current.path,state.current.kind],[where,boundary])
    assert.ok(state.current.tensors.every(t=>Array.isArray(t.shape)&&t.dtype==='torch.float32'))
    if(!where)assert.equal(studioDebugActions(state)[0].label,'完成前向')
  }
  assert.equal(state.status,'completed',state.error);assert.equal(state.hit.length,1)
  assert.equal(host.runs,1);assert.equal(proc.size,0)
  assert.deepEqual(evidence.events.at(-1).outputs.map(t=>t.shape),[[2,2],[2,3]])
  t.diagnostic(stops.map(s=>`${s.status} #${s.seq} ${s.current.path||'root'} ${s.current.kind}`).join(' → '))
})
