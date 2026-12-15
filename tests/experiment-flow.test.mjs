import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync,spawn} from 'node:child_process'
import {mkdir,mkdtemp,readFile,realpath,rm,writeFile} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {apply} from '../plugin/host/index.js'
import {env,gitExecutable,memoryStorage} from './project-fixture.mjs'
import {experimentSettings,experimentTarget} from '../plugin/host/experiment-settings.js'
import {parseExperiment} from '../plugin/host/experiment-parser.js'
import {checkExperimentForm} from '../plugin/host/experiment-forward.js'
import {studioExperimentSettings} from '../client/experiment-client.mjs'
import {resolveStudioDraft} from '../plugin/core/input-spec.js'

const python=process.env.DLSTUDIO_DEBUG_PYTHON
const source=`from torch import nn

class Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.out = nn.Linear(3, width)

    def forward(self, x):
        return self.out(x)

def build_model(config):
    return Projection(config['width'])

def build_input(config):
    raise RuntimeError('input factory must never execute')
`
const x={shape:[1,3],dtype:'float32',fill:'ones'}
const config=width=>JSON.stringify({model:{file:'sample.py',factory:'build_model'},config:{width},inputs:{x},
  input:{file:'sample.py',factory:'build_input'},training:{log:'private-marker'}})
const a='configs/a.json',b='configs/b.json'

test('自带的两种实验配置与真实静态入口和客户端表单一致，不执行项目',async()=>{
  const root=fileURLToPath(new URL('../',import.meta.url))
  const scan=(...tail)=>JSON.parse(execFileSync('python',['-I','-B','-S',path.join(root,'plugin/python/studio_static.py'),
    '--project',root,...tail],{encoding:'utf8',timeout:30000,maxBuffer:2*1024*1024}).slice('DLSTUDIO_STATIC_V1 '.length))
  const {models}=scan()
  for(const [file,original,light] of [
    ['examples/vision/图像分类.studio.yaml',[[4,3,224,224]],[[1,3,32,32]]],
    ['examples/stacked/双路序列.studio.toml',[[4,5,8],[4,3,8]],[[1,5,8],[1,3,8]]]
  ]){
    const doc=parseExperiment(file,await readFile(path.join(root,file),'utf8'))
    const {model}=experimentTarget(doc,models,undefined,true)
    const graph=scan('--model',model),signature=graph.nodes[0].signature
    for(const [mode,shapes] of [['original',original],['light',light]]){
      const plan=experimentSettings(doc,graph,mode)
      const form=studioExperimentSettings(signature,plan,'')
      const spec=resolveStudioDraft(signature,form.rows,form.bindings,form.params)
      checkExperimentForm(plan,spec)
      assert.deepEqual(spec.inputs.map(x=>x.shape),shapes)
      spec.inputs[0].shape[0]++
      assert.throws(()=>checkExperimentForm(plan,spec),/与实验配置不符/)
    }
  }
})

// Only the temporary repository and this toy model are run. The adapter counts
// real Python --run launches, including any accidental launch during reuse.
async function fixture(t){
  const temp=await realpath(tmpdir()),root=await mkdtemp(path.join(temp,'studio-experiment-'))
  let command,dispose,runs=0,beforeRun
  t.after(async()=>{
    await dispose?.()
    assert.equal(await realpath(root),root)
    assert.equal(path.dirname(root),temp)
    assert.match(path.basename(root),/^studio-experiment-\w{6}$/)
    await rm(root,{recursive:true})
  })
  const exe=await realpath(python),gitExe=await gitExecutable(),gitEnv={...env,GIT_CEILING_DIRECTORIES:temp}
  const git=(...args)=>execFileSync(gitExe,['-C',root,'-c','user.name=Test','-c','user.email=test@example.invalid',...args],{env:gitEnv,encoding:'utf8'}).trim()
  const setWidth=width=>writeFile(path.join(root,a),config(width))
  await mkdir(path.join(root,'configs'))
  await writeFile(path.join(root,'sample.py'),source)
  await setWidth(5)
  await writeFile(path.join(root,b),config(7))
  git('init','-q','-b','main')
  git('add','sample.py',a,b)
  git('commit','-qm','initial')
  const head=git('rev-parse','HEAD')
  const sessions=new Map(),tools=new Map(),storage=memoryStorage(),signal=AbortSignal.timeout(110000)
  const ctx={sessions,get:key=>key==='storageDomain'?storage:undefined,commands:{register:c=>command=c},
    tools:{register:c=>tools.set(c.name,c)},skills:{register(){}},on(){},effect:f=>dispose=f(),
    workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:({session})=>({workspaceRoot:root,mode:session.mode,sessionId:session.id})},
    sandbox:{async confine(argv){
      if(argv.includes('--run')&&beforeRun){const edit=beforeRun;beforeRun=null;await edit()}
      return {argv:['fixture',...argv],enforcement:'full'}
    }},
    subprocess:{resolveExecutable:async name=>name==='git'?gitExe:exe,spawn(spec){
      const [wrapper,program,...args]=spec.argv
      assert.equal(wrapper,'fixture')
      if(program===gitExe){
        assert.equal(args[args.indexOf('-C')+1],root)
        assert.ok(args.some(arg=>['worktree','ls-tree','cat-file','ls-files'].includes(arg)))
      }else{
        assert.equal(program,exe)
        assert.ok(args.includes(root))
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
  async function client(id,mode){
    const events=[],session={id,mode,inheritedEventCount:0,readEvents:async(a,b)=>events.slice(a,b),get seq(){return events.length}}
    sessions.set(id,session)
    const agent={id,session}
    async function send(action,fields={},expected='success'){
      const commandId=String(events.length)
      events.push({type:'command/run',data:{commandId,name:'dlstudio',source:{kind:'user'}}})
      const result=await command.handler({agent,signal,rawInput:JSON.stringify({action,root,...fields})})
      events.push({type:'command/done',data:{commandId,...result}})
      assert.equal(result.kind,expected,`${action} ${result.text}`)
      return expected==='success'?JSON.parse(result.text):result.text
    }
    const {models}=await send('inspectProject',{model:'',python:exe})
    assert.equal(models.length,1)
    const model=models[0].id
    const {revision}=await send('inspectProject',{model,python:exe})
    const target={model,revision}
    async function plan(file){
      const mode='original'
      const result=await send('experimentPlan',{file,head,model,mode})
      assert.doesNotMatch(JSON.stringify(result),/private-marker|build_input/)
      const {experiment,inputs,params}=result
      assert.equal(result.model,model)
      assert.match(experiment.digest,/^[a-f0-9]{64}$/)
      assert.deepEqual(experiment,{file,head,mode,digest:experiment.digest})
      assert.deepEqual(inputs,[{name:'x',kind:'tensor',...x}])
      assert.deepEqual(params,{})
      return {...target,inputs,params,experiment}
    }
    const tool=args=>tools.get('dlstudio_graph').execute({...target,...args},{agent,signal})
    async function draw(requestId,width,reused){
      const text=await tool({action:'inspect',compact:true,measurementId:requestId})
      assert.doesNotMatch(text,/"config"\s*:|"width"\s*:|launchDigest|ticket|private-marker|configs\//)
      const {measurement}=JSON.parse(text)
      assert.equal(measurement.experiment.mode,'original')
      assert.equal(measurement.experiment.commit,head.slice(0,12))
      assert.equal(measurement.origin.reused,reused)
      assert.deepEqual(measurement.shapes,[[1,3]])
      assert.deepEqual(measurement.calls[0].outputs,[[1,width]])
      const receipt=JSON.parse(await tool({action:'display',requestId,measured:true,shapes:measurement.shapes}))
      const {drawing}=await send('readDrawing',{...target,displayId:receipt.id})
      assert.equal(drawing.requestId,requestId)
      assert.deepEqual(drawing.shapes,measurement.shapes)
    }
    async function arm(settings,requestId){
      const {ticket}=await send('quickPreview',{...settings,python:exe})
      assert.ok((await send('quickArm',{ticket,requestId,trustPartial:false})).armed)
      return {ticket,requestId,mode:'ai-first',displayId:''}
    }
    return {send,plan,arm,draw,tool}
  }
  return {client,head,setWidth,get runs(){return runs},intercept(fn){beforeRun=fn}}
}

test('实验工厂按配置实测不同宽度，跨会话复用绘图无需再执行，输入和配置漂移失效',{skip:!python,timeout:120000},async t=>{
  const repo=await fixture(t)
  const writer=await repo.client('writer','workspace-write')
  const listing=await writer.send('experimentList')
  assert.equal(listing.head,repo.head)
  assert.deepEqual(listing.files.filter(item=>!item.reason).map(item=>item.file).sort(),[a,b])
  const first=await writer.plan(a),second=await writer.plan(b)
  assert.notEqual(first.experiment.digest,second.experiment.digest)
  const results=[]
  for(const [settings,width,id] of [[first,5,'a'],[second,7,'b']]){
    assert.equal((await writer.send('experimentMatch',settings)).row,null)
    const requestId=id.repeat(32),armed=await writer.arm(settings,requestId)
    assert.equal(repo.runs,results.length)
    const run=await writer.send('quickRunAfter',armed)
    assert.equal(run.status,'completed')
    assert.equal(run.measurementId,requestId)
    assert.equal(run.persistent,true,run.measurementNotice)
    assert.equal(run.head,repo.head)
    await writer.draw(requestId,width,false)
    results.push(run)
    assert.equal(repo.runs,results.length)
  }
  const reader=await repo.client('reader','read-only')
  const settings=await reader.plan(a)
  const {row}=await reader.send('experimentMatch',settings)
  assert.equal(row?.runId,results[0].runId)
  const changed={...settings,inputs:[{...settings.inputs[0],fill:'zeros'}]}
  assert.match(await reader.send('experimentMatch',changed,'error'),/表单.*x.*不符/)
  const light={...settings,experiment:{...settings.experiment,mode:'light'}}
  assert.equal((await reader.send('experimentMatch',light)).row,null)
  assert.match(await reader.send('experimentMatch',{...settings,experiment:{...settings.experiment,config:{width:4}}},'error'),/配置/)
  const requestId='c'.repeat(32),use={...settings,runId:row.runId,legacy:false,requestId}
  await reader.send('measurementUse',{...use,...changed},'error')
  await reader.send('measurementUse',{...use,runId:results[1].runId},'error')
  const used=await reader.send('measurementUse',use)
  assert.equal(used.sha256,results[0].sha256)
  assert.equal(used.measurementId,requestId)
  await reader.draw(requestId,5,true)
  assert.equal(repo.runs,2)

  const pending='f'.repeat(32)
  await reader.send('measurementUse',{...use,requestId:pending})
  const inspect=()=>reader.tool({action:'inspect',compact:true,measurementId:pending})
  assert.deepEqual(JSON.parse(await inspect()).measurement.calls[0].outputs,[[1,5]])
  const armed=await writer.arm(first,'d'.repeat(32))
  repo.intercept(()=>repo.setWidth(9))
  assert.match(await writer.send('quickRunAfter',armed,'error'),/未提交|配置/)
  assert.doesNotMatch(await inspect(),/^\{/)
  assert.doesNotMatch(await reader.tool({action:'display',requestId:pending,measured:true,shapes:[[1,3]]}),/^\{/)
  await reader.send('measurementUse',{...use,requestId:'e'.repeat(32)},'error')
  await repo.setWidth(5)
  assert.equal((await reader.send('experimentMatch',settings)).row.runId,row.runId)
  // The debugger consumes the same one-use preflight as an ordinary run, but
  // asynchronously. Editing the config must block it before the Python spawn.
  const {ticket}=await writer.send('quickPreview',{...first,python:await realpath(python)})
  await repo.setWidth(11)
  const debugId='9'.repeat(32)
  const debug={ticket,debugId,trustPartial:false,model:first.model,revision:first.revision,breakpoints:[],stopOnEntry:true}
  await writer.send('debugStart',debug)
  let result
  do{result=await writer.send('debugRead',{debugId,after:0})}while(result.phase==='starting')
  assert.equal(result.phase,'failed')
  assert.match(result.error,/未提交|配置/)
  await writer.send('debugStart',debug,'error')
  assert.equal(repo.runs,2)
})
