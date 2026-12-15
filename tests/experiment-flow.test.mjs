import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync,spawn} from 'node:child_process'
import {mkdir,mkdtemp,readFile,realpath,rm,writeFile} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {apply} from '../plugin/host/index.js'
import {hash,load} from '../plugin/host/storage.js'
import {env,gitExecutable,memoryStorage} from './project-fixture.mjs'
import {experimentSettings,experimentTarget} from '../plugin/host/experiment-settings.js'
import {parseExperiment} from '../plugin/host/experiment-parser.js'
import {checkExperimentForm} from '../plugin/host/experiment-forward.js'
import {studioExperimentSettings} from '../client/experiment-client.mjs'
import {resolveStudioDraft,studioInputBytes} from '../plugin/core/input-spec.js'
import {studioTrainingContext} from '../client/project.mjs'
import {studioBridge} from '../client/bridge.mjs'
import {trainingCodeRows} from '../client/training.mjs'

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
const presetSource=`from dataclasses import dataclass
from torch import nn

@dataclass(frozen=True)
class Settings:
    static_channels: int = 1

SMALL = Settings(static_channels=1)

class Net(nn.Module):
    def __init__(self, cfg, n_env):
        super().__init__()
        self.out = nn.Linear(cfg.static_channels, n_env)

    def forward(self, x):
        return self.out(x)
`
const fast='configs/fast.json',identity={experiment_id:'demo',arm_id:'fast',profile:'small'}
const training=JSON.stringify({...identity,batch_size:1,device:'cpu',seed:42})
const mappedInput={...x,shape:[1,5]}
const mapping=n_env=>JSON.stringify({version:1,profiles:[{file:fast,digest:hash(training),...identity,
  model:{file:'sample.py',class:'Net',preset:'SMALL'},presetFields:{static_channels:5},params:{n_env},inputs:{x:mappedInput}}]})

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

// Only the temporary repository and its toy model are run. The adapter counts
// real Python --run launches, including any accidental launch during reuse.
async function fixture(t,{mapped=false,modelSource=source,firstConfig=config(5),index}={}){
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
  const local=path.join(root,'.local','诊断')
  const setEnvCount=count=>writeFile(path.join(local,'工作台前向.json'),mapping(count))
  await mkdir(path.join(root,'configs'))
  await writeFile(path.join(root,'sample.py'),mapped?presetSource:modelSource)
  if(mapped){
    await writeFile(path.join(root,fast),training)
    await mkdir(local,{recursive:true})
    await setEnvCount(7)
  }else{
    await writeFile(path.join(root,a),firstConfig)
    await writeFile(path.join(root,b),config(7))
  }
  git('init','-q','-b','main')
  if(index){
    await writeFile(path.join(root,'实验项目.json'),JSON.stringify(index))
    git('add','实验项目.json')
  }
  git('add','sample.py','configs')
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
    const inspect=model=>send('inspectProject',{model,python:exe})
    const {models}=await inspect('')
    assert.equal(models.length,mapped?2:1)
    const original=models.find(item=>!item.mapped).id
    let model=original,graph=await inspect(original)
    const signature=graph.nodes[0].signature
    if(mapped){
      assert.equal(signature.entry.preset.name,'SMALL')
      assert.equal(signature.inputs[0].shape[1],1)
      const redirect=await send('experimentPlan',{file:fast,head,model,mode:'original'})
      model=models.find(item=>item.mapped===true).id
      assert.notEqual(model,original)
      assert.equal(redirect.model,model)
      graph=await inspect(model)
      assert.equal(graph.nodes[0].signature.inputs[0].shape[1],5)
    }
    const {revision}=graph
    const target={model,revision},expectedInput=mapped?mappedInput:x
    async function plan(file){
      const mode='original'
      const result=await send('experimentPlan',{file,head,model,mode})
      assert.doesNotMatch(JSON.stringify(result),/private-marker|build_input/)
      const {experiment,inputs,params}=result
      assert.equal(result.model,model)
      assert.match(experiment.digest,/^[a-f0-9]{64}$/)
      assert.deepEqual(experiment,{file,head,mode,digest:experiment.digest})
      assert.deepEqual(inputs,[{name:'x',kind:'tensor',...expectedInput}])
      assert.deepEqual(params,mapped?{n_env:7}:{})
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
      assert.deepEqual(measurement.shapes,[expectedInput.shape])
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
    return {send,plan,arm,draw,tool,graph,async checkOriginal(){
      assert.deepEqual((await inspect(original)).nodes[0].signature,signature)
    }}
  }
  return {client,head,root,setWidth,setEnvCount,get runs(){return runs},intercept(fn){beforeRun=fn}}
}

test('训练圆卡核对三类选项并定位模型清单外的项目代码，不执行项目，不允许跨会话或过期读取',{skip:!python,timeout:60000},async t=>{
  const index={schema_version:1,project_id:'demo',components:[
    {kind:'model',id:'net',name:'网络',entry:{file:'sample.py',symbol:'build_model'},slots:[{constructor:'Projection.__init__'}]},
    {kind:'loss',id:'score',name:'主损失',entry:{file:'objective.py',symbol:'score'},terms:[{output:'pred',target:'truth',weight:0.4,reduction:'mean'}]},
    {kind:'optimizer',id:'adam',name:'AdamW',entry:{external:'torch.optim.AdamW'},params_from:{lr:'lr'}},
    {kind:'scheduler',id:'decay',name:'StepLR',entry:{external:'torch.optim.lr_scheduler.StepLR'}}
  ],profiles:[{id:'main',config:a,select:{model:'net',loss:'score',optimizer:'adam',scheduler:'decay'}}],experiments:[]}
  const firstConfig=JSON.stringify({...JSON.parse(config(5)),lr:0.003})
  const repo=await fixture(t,{index,firstConfig})
  const objective='def score(pred, truth):\n    mae = (pred-truth).abs().mean()\n    mse = (pred-truth).square().mean()\n    return .4 * mae + .6 * mse\n'
  const train=`from torch.optim import AdamW as Optim
from torch.optim.lr_scheduler import StepLR
from objective import score
raise AssertionError('must never execute')
opt = Optim(net.parameters(), lr=lr, weight_decay=0.01)
schedule = StepLR(opt, 3)
loss = score(pred, truth)
schedule.step()
`
  await writeFile(path.join(repo.root,'objective.py'),objective)
  await writeFile(path.join(repo.root,'train.py'),train)
  const {send,graph}=await repo.client('inspect','read-only')
  const plan=await send('experimentPlan',{head:repo.head,model:graph.id,file:a,mode:'original'})
  const target={model:graph.id,revision:graph.revision},query={...target,experiment:plan.experiment}
  const unbound=studioTrainingContext(graph,{plan},null)
  assert.equal(unbound.experiment,null)
  assert.equal(studioTrainingContext(graph,{...plan,runId:'old'},{runId:'new'}).experiment,null)
  const current=studioTrainingContext(graph,{...plan,runId:'active'},{runId:'active'})
  const remote={commands:{async execute(id,line){
    assert.equal(id,'inspect')
    const {action,root,...body}=JSON.parse(line.slice('/dlstudio '.length))
    assert.equal(root,repo.root)
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(await send(action,body))}}}
  }},workspaceFiles:{async readBytes(id,file){
    assert.ok(['objective.py','train.py'].includes(file))
    const data=await readFile(path.join(repo.root,file))
    return {ok:true,value:{data,bytes:data.length,eof:true,version:'1'}}
  }}}
  const api=studioBridge({get:()=>remote},{sessionId:'inspect',workspace:repo.root},t.signal,s=>s)
  const declarations=await api.trainingCards(unbound)
  assert.ok(declarations.items.some(i=>i.source==='index'&&i.kind==='loss'))
  assert.ok(!declarations.items.some(i=>i.source==='config'))
  const cards=await api.trainingCards(current)
  const selected=cards.items.filter(i=>i.source==='config')
  assert.deepEqual(selected.map(i=>i.kind),['loss','optimizer','scheduler'],JSON.stringify(cards))
  assert.match(JSON.stringify(selected[0].details),/pred.*truth.*0\.4/)
  assert.match(JSON.stringify(selected[1].details),/0\.003/)
  assert.doesNotMatch(JSON.stringify(cards),/private-marker|never execute|net\.parameters\(/)
  assert.deepEqual(selected[0].formula.terms.map(t=>[t.name,t.weight]),[['mae',.4],['mse',.6]])
  for(const [i,role,line,text] of [[0,'definition',1,'def score'],[0,'formula',4,'return .4'],[1,'construct',5,'Optim('],[2,'call',8,'schedule.step']]){
    const site=selected[i].sites.find(s=>s.role===role)
    assert.equal(site?.line,line,JSON.stringify(selected[i]))
    const doc=await api.trainingSource(current,cards.snapshot,site)
    const hit=trainingCodeRows(doc,site).find(r=>r.target)
    assert.ok(hit.parts.map(p=>p.text).join('').includes(text))
  }
  const site=selected[0].sites[0].id,location={...target,site,snapshot:cards.snapshot}
  assert.equal(graph.files['objective.py'],undefined)
  await send('inspectFile',{model:graph.id,file:'objective.py',sha256:hash(objective)},'error')
  await send('trainingSource',{...location,snapshot:declarations.snapshot},'error')
  await send('trainingSource',{...location,site:'../sample.py'},'error')
  const other=await repo.client('other','read-only')
  await other.send('trainingSource',{...location,revision:other.graph.revision},'error')
  await writeFile(path.join(repo.root,'objective.py'),'# moved\n'+objective)
  await send('trainingSource',location,'error')
  await writeFile(path.join(repo.root,'objective.py'),objective)
  await writeFile(path.join(repo.root,'实验项目.json'),'{}')
  await send('trainingSource',location,'error')
  const refreshed=await send('trainingCards',query)
  assert.match(refreshed.warnings.join(' '),/索引/)
  await repo.setWidth(7)
  await send('trainingCards',query,'error')
  assert.equal(repo.runs,0)
})

test('无索引且未选实验配置也有只读源码候选，刷新后拒绝旧位置',{skip:!python},async t=>{
  const repo=await fixture(t)
  await writeFile(path.join(repo.root,'train.py'),'from torch.optim import SGD\nopt = SGD(params, 0.05)\n')
  const {graph,send}=await repo.client('legacy','read-only')
  const target={model:graph.id,revision:graph.revision}
  const result=await send('trainingCards',{...target,experiment:null})
  assert.deepEqual(result.items.map(i=>[i.kind,i.name,i.source]),[['optimizer','torch.optim.SGD','code']])
  assert.equal(result.items[0].sites[0].line,2)
  await send('experimentPlan',{head:repo.head,model:graph.id,file:a,mode:'original'})
  await send('trainingSource',{...target,snapshot:result.snapshot,site:'0'},'error')
  assert.equal(repo.runs,0)
})

test('768×768 四路原尺寸实验只运行一次，261 MiB 输入和转置大输出可核验、绘图及跨会话复用',{skip:!python,timeout:120000},async t=>{
  const modelSource=`from torch import nn, Tensor
class Weather(nn.Module):
    def __init__(self, n_env):
        super().__init__()
        self.n_env = n_env
        self.called = False
    def forward(self, history: Tensor, environment: Tensor, land: Tensor, clock: Tensor, grid=None, auxiliary=None):
        assert not self.called and grid is None and auxiliary is None
        self.called = True
        assert self.n_env == 30 and environment.shape == (1,3,self.n_env,768,768)
        assert history.shape == (1,3,3,768,768) and land.shape == (1,17,768,768) and clock.shape == (1,4)
        return environment.transpose(1,2)
`
  const shapes={history:[1,3,3,768,768],environment:[1,3,30,768,768],land:[1,17,768,768],clock:[1,4]}
  const inputs=Object.fromEntries(Object.entries(shapes).map(([name,shape])=>[name,{shape,dtype:'float32',fill:'small'}]))
  const firstConfig=JSON.stringify({model:{file:'sample.py',class:'Weather',params:{n_env:30}},inputs:{...inputs,grid:null,auxiliary:null}})
  const repo=await fixture(t,{modelSource,firstConfig})
  const axes=[...Object.values(shapes),null,null]
  // Each session has its own graph revision, including when the Git head matches.
  async function settingsFor({send,graph}){
    const signature=graph.nodes[0].signature
    const plan=await send('experimentPlan',{model:graph.id,file:a,head:repo.head,mode:'original'})
    const form=studioExperimentSettings(signature,plan,python)
    const spec=resolveStudioDraft(signature,form.rows,form.bindings,form.params)
    assert.deepEqual(spec.inputs.map(item=>item.shape??null),axes)
    assert.equal(studioInputBytes(spec.inputs),273678352)
    return {model:graph.id,revision:graph.revision,experiment:plan.experiment,inputs:spec.inputs,params:spec.params}
  }
  const writer=await repo.client('writer','workspace-write')
  const {send,tool}=writer,settings=await settingsFor(writer)
  assert.equal((await send('experimentMatch',settings)).row,null)
  const {ticket,summary}=await send('quickPreview',{...settings,python:await realpath(python)})
  assert.match(summary,/261 MiB（273,678,352 字节）/)
  assert.doesNotMatch(summary,/64 MiB/)
  assert.equal(repo.runs,0)
  const requestId='6'.repeat(32)
  const run=await send('quickRun',{ticket,requestId,trustPartial:false})
  assert.equal(run.status,'completed')
  assert.equal(run.persistent,true,run.measurementNotice)
  const {record}=await load({root:repo.root,scope:run.scope,guard(){}},run)
  for(const digest of [record.inputDigest,record.outputDigest])assert.match(digest,/^[a-f0-9]{64}$/)
  assert.deepEqual(record.events.map(e=>e.kind),['enter','exit'])
  const {measurement}=JSON.parse(await tool({action:'inspect',compact:true,measurementId:requestId}))
  assert.deepEqual(measurement.shapes,axes)
  assert.deepEqual(measurement.calls[0].outputs,[[1,30,3,768,768]])
  assert.equal(JSON.parse(await tool({action:'display',requestId,measured:true,shapes:axes})).displayed,true)
  const reader=await repo.client('reader','read-only')
  const current=await settingsFor(reader)
  const {row}=await reader.send('experimentMatch',current)
  assert.equal(row.runId,run.runId)
  const used=await reader.send('measurementUse',{...current,runId:row.runId,legacy:false,requestId:'7'.repeat(32)})
  assert.equal(used.sha256,run.sha256)
  assert.equal(repo.runs,1)
})

test('正式配置定位本机派生预设，静态签名、实际前向与复用一致，映射变化使旧依据失效',{skip:!python,timeout:120000},async t=>{
  const repo=await fixture(t,{mapped:true})
  const writer=await repo.client('writer','workspace-write')
  const listing=await writer.send('experimentList')
  assert.deepEqual(listing.files.filter(item=>!item.reason).map(item=>item.file),[fast])
  const settings=await writer.plan(fast)
  const {experiment,...plain}=settings
  assert.notEqual(experiment.digest,hash(training))
  await writer.send('quickPreview',{...plain,python:await realpath(python)},'error')
  await writer.send('experimentMatch',{...settings,params:{n_env:8}},'error')
  assert.equal((await writer.send('experimentMatch',settings)).row,null)
  const requestId='1'.repeat(32),armed=await writer.arm(settings,requestId)
  assert.equal(repo.runs,0)
  const run=await writer.send('quickRunAfter',armed)
  assert.equal(run.status,'completed')
  assert.equal(run.persistent,true,run.measurementNotice)
  assert.equal(run.measurementId,requestId)
  await writer.draw(requestId,7,false)
  await writer.checkOriginal()
  assert.equal(repo.runs,1)

  const reader=await repo.client('reader','read-only')
  const current=await reader.plan(fast)
  assert.deepEqual(current.experiment,experiment)
  const {row}=await reader.send('experimentMatch',current)
  assert.equal(row?.runId,run.runId)
  const use={...current,runId:row.runId,legacy:false,requestId:'2'.repeat(32)}
  const used=await reader.send('measurementUse',use)
  assert.equal(used.sha256,run.sha256)
  await reader.draw(use.requestId,7,true)

  const pending='3'.repeat(32)
  await reader.send('measurementUse',{...use,requestId:pending})
  const inspect=()=>reader.tool({action:'inspect',compact:true,measurementId:pending})
  assert.deepEqual(JSON.parse(await inspect()).measurement.calls[0].outputs,[[1,7]])
  const next=await repo.client('next','workspace-write')
  const ticket=await next.arm(await next.plan(fast),'4'.repeat(32))
  await repo.setEnvCount(8)
  await next.send('quickRunAfter',ticket,'error')
  assert.doesNotMatch(await inspect(),/^\{/)
  assert.doesNotMatch(await reader.tool({action:'display',requestId:pending,measured:true,shapes:[mappedInput.shape]}),/^\{/)
  await reader.send('experimentMatch',current,'error')
  await reader.send('measurementUse',{...use,requestId:'5'.repeat(32)},'error')
  assert.equal(repo.runs,1)
})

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
