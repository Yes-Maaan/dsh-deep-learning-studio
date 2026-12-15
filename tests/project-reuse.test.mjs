import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { apply } from '../plugin/host/index.js'
import { hash } from '../plugin/host/storage.js'
import { validateStudioInputs } from '../plugin/core/input-spec.js'
import { env, gitExecutable, memoryStorage } from './project-fixture.mjs'

const model='3'.repeat(16), a='1'.repeat(32), b='2'.repeat(32), c='4'.repeat(32)
const inputs=[{name:'x',kind:'tensor',shape:[1,3],dtype:'float32',fill:'zeros'}],params={width:3}
const shapes=[[1,3]], source={file:'model.py',line:1}
const signature={entry:{...source,name:'Model',kind:'class',required:['width']},inputs:[{name:'x',kind:'tensor',shape:['B',3]}]}
const configDigest=hash(JSON.stringify(validateStudioInputs(signature,inputs,params)))

async function fixture(t,{storage=true,repo=true}={}){
  const temp=await realpath(tmpdir()),dir=await mkdtemp(path.join(temp,'dlstudio-reuse-'))
  const disposers=[]
  async function unload(){for(const dispose of disposers.splice(0).reverse())await dispose()}
  t.after(async()=>{
    await unload()
    assert.equal(await realpath(dir),dir)
    assert.equal(path.dirname(dir),temp)
    assert.match(path.basename(dir),/^dlstudio-reuse-\w{6}$/)
    await rm(dir,{recursive:true})
  })
  const root=path.join(dir,'模型 项目'),python=path.join(dir,'python.exe'),exe=await gitExecutable()
  await mkdir(root)
  await writeFile(python,'stub')
  await writeFile(path.join(root,'model.py'),'pass')
  await writeFile(path.join(root,'runtime.py'),'pass')
  const gitEnv={...env,GIT_CEILING_DIRECTORIES:dir}
  const git=(...args)=>execFileSync(exe,['-C',root,'-c','user.name=Test','-c','user.email=test@example.invalid',...args],{env:gitEnv,encoding:'utf8'}).trim()
  if(repo){
    git('init','-q','-b','main')
    git('add','model.py','runtime.py')
    git('commit','-qm','initial')
  }
  const head=repo?git('rev-parse','HEAD'):''
  const files={'model.py':hash('pass')}
  const catalog={models:[{...source,id:model,name:'Model'}],warnings:[],scanned:2}
  const graph={...source,id:model,name:'Model',files,nodes:[{id:1,parent:null,type:'Model',path:'',source,signature}],warnings:[],edges:[]}
  const projectId=hash(process.platform==='win32'?root.toLowerCase():root)
  const preview={schemaVersion:1,status:'ready',projectId,launchDigest:hash('launch')}
  const tensor={shape:[1,3],path:'private-tensor',stats:{mode:'missing'},dtype:'float32',device:'cpu'}
  const record={...preview,status:'completed',runId:'a'.repeat(32),createdAt:new Date().toISOString(),
    source:{configDigest,files:{...files,'runtime.py':hash('pass')}},environment:{python:'3.12',torch:'2.6',device:'cpu'},
    modules:[{id:1,path:'',type:'Model'}],warnings:[],edges:[],graph:{status:'skipped',nodes:[],edges:[]},
    events:[{seq:0,kind:'enter',callId:1,moduleId:1,inputs:[tensor]},{seq:1,kind:'exit',callId:1,moduleId:1,outputs:[tensor]}]}
  const sessions=new Map(),tools=new Map(),domain=memoryStorage(),signal=new AbortController().signal
  const host={runs:0,previews:0,storage,record}
  const ctx={sessions,get:key=>key==='storageDomain'&&host.storage?domain:undefined,
    commands:{register:cmd=>host.command=cmd},tools:{register:tool=>tools.set(tool.name,tool)},skills:{register(){}},
    on(){},effect:fn=>disposers.push(fn()),workingDirectory:{get:s=>s.root,host:()=>undefined},
    sandboxPolicy:{resolve:({session:s})=>({workspaceRoot:s.root,sessionId:s.id,mode:s.mode})},
    sandbox:{async confine(argv,policy){
      assert.equal(policy.mode,'read-only')
      assert.equal(policy.workspaceRoot,sessions.get(policy.sessionId).root)
      return {argv:['managed',...argv],enforcement:'full'}
    }},
    subprocess:{resolveExecutable:async name=>name==='git'?exe:name==='python'?python:name,
      spawn(spec){
        const [wrapper,program,...args]=spec.argv
        assert.equal(wrapper,'managed')
        let stdout,stderr='',exitCode=0
        if(program===exe){
          const cwd=args[args.indexOf('-C')+1]
          assert.ok(args.includes('-C')&&path.dirname(cwd)===dir)
          assert.deepEqual(args.slice(-4),['worktree','list','--porcelain','-z'])
          const result=spawnSync(exe,args,{cwd,env:{...gitEnv,...spec.env},encoding:'utf8'})
          if(result.error)throw result.error
          stdout=result.stdout;stderr=result.stderr;exitCode=result.status
        }else{
          assert.equal(program,python)
          const scan=args.some(x=>x.endsWith('studio_static.py')),run=args.includes('--run')
          if(run)host.runs++
          else if(!scan)host.previews++
          const result=scan?(args.includes('--model')?graph:catalog):run?record:preview
          stdout=(scan?'DLSTUDIO_STATIC_V1 ':'DLSTUDIO_V1 ')+JSON.stringify(result)
        }
        const stream=text=>({readFrom:()=>({text,lossy:false})})
        return {collected:{stdout:stream(stdout),stderr:stream(stderr)},done:Promise.resolve({exitCode,signal:null}),terminate(){},waitForExit:async()=>true}
      }},
  }
  apply(ctx)
  async function reload(){await unload();apply(ctx)}
  async function client(id,cwd=root,mode='read-only'){
    const events=[],session={id,root:cwd,mode,events,inheritedEventCount:0,get seq(){return events.length},readEvents:async(start,end)=>events.slice(start,end)}
    sessions.set(id,session)
    const agent={session,id}
    async function send(action,fields={}){
      const commandId=String(events.length)
      events.push({type:'command/run',data:{name:'dlstudio',commandId,source:{kind:'user'}}})
      const result=await host.command.handler({agent,signal,rawInput:JSON.stringify({action,root:cwd,...fields})})
      events.push({type:'command/done',data:{commandId,...result}})
      return result.kind==='success'?JSON.parse(result.text):{error:result.text}
    }
    const scan=()=>send('inspectProject',{model,python:''})
    const {revision,error}=await scan()
    assert.ok(revision,error)
    const target={model,revision}
    async function tool(fields){
      const args={...target,...fields},callId=String(events.length)
      events.push({type:'tool/call',data:{callId,name:'dlstudio_graph',arguments:JSON.stringify(args)}})
      const text=await tools.get('dlstudio_graph').execute(args,{agent,signal})
      events.push({type:'tool/result',data:{message:{role:'tool',toolCallId:callId,content:[{type:'text',text}]}}})
      return text
    }
    async function run(requestId,after=false){
      const pre=await send('quickPreview',{...target,python,inputs,params})
      assert.ok(pre.ticket,pre.error)
      const ticket=pre.ticket
      if(after){
        const arm=await send('quickArm',{ticket,requestId,trustPartial:false})
        assert.ok(arm.armed,arm.error)
        return send('quickRunAfter',{ticket,requestId,mode:'ai-first',displayId:''})
      }
      return send('quickRun',{ticket,requestId,trustPartial:false})
    }
    return {events,scan,send,run,revision,
      tool,
      list:()=>send('measurementList',target),
      use:(requestId,fields={})=>send('measurementUse',{...target,runId:record.runId,requestId,inputs:null,params:null,legacy:false,...fields}),
      restore:()=>send('restoreMeasured',{...target,runId:record.runId}),
      inspect:measurementId=>tool({action:'inspect',measurementId,compact:true}),
      display:requestId=>tool({action:'display',requestId,measured:true,shapes}),
    }
  }
  const alice=await client('alice',root,'workspace-write'),bob=await client('bob')
  return {alice,bob,client,host,domain,head,root,dir,git,reload}
}

async function draw(who,id){
  const text=await who.inspect(id)
  assert.match(text,/^\{/)
  assert.doesNotMatch(text,/private-tensor|launchDigest|runId|ticket/)
  const {measurement}=JSON.parse(text)
  assert.deepEqual(measurement.shapes,shapes)
  assert.deepEqual(measurement.calls[0].outputs,shapes)
  const canvas=await who.display(id)
  assert.match(canvas,/^\{"canvas"/)
  assert.equal(JSON.parse(canvas).requestId,id)
}

async function rejected(who,id){
  for(const text of [await who.inspect(id),await who.display(id)]){
    assert.ok(text.trim())
    assert.doesNotMatch(text,/^\{/)
  }
}

test('一次前向供两个会话独立绘图，只读复用可在同版重扫、超时和重新挂载后继续',async t=>{
  const now=Date.now
  let delta=0
  t.mock.method(Date,'now',()=>now()+delta)
  const {alice,bob,head,host,root,reload,domain}=await fixture(t)
  const run=await alice.run(a)
  assert.equal(run.measurementId,a,run.error)
  assert.equal(run.persistent,true)
  const before=await readdir(path.join(root,'.dlstudio'),{recursive:true})
  const list=await bob.list()
  assert.equal(list.head,head,list.error)
  assert.equal(list.active,null)
  assert.equal(list.rows.length,1)
  const [row]=list.rows
  assert.equal(row.runId,run.runId)
  assert.equal(row.head,head)
  assert.equal(row.legacy,false)
  assert.equal(row.adopted,false)
  assert.equal(row.reason,'')
  assert.deepEqual(row.shapes,shapes)
  assert.ok(row.summary&&row.environment)
  await rejected(bob,a)
  const used=await bob.use(b)
  assert.equal(used.measurementId,b,used.error)
  assert.equal(used.sha256,run.sha256)
  assert.equal(used.head,head)
  assert.equal(used.persistent,true)
  assert.equal(used.reused,true)
  assert.deepEqual(used.shapes,shapes)
  await rejected(alice,b)
  await draw(alice,a)
  await draw(bob,b)
  delta+=31*60*1000
  await draw(alice,a)
  assert.equal((await bob.scan()).revision,bob.revision)
  await draw(bob,b)
  await reload()
  for(const [who,id] of [[alice,a],[bob,b]]){
    assert.equal((await who.scan()).revision,who.revision)
    const {active}=await who.list()
    assert.equal(active.measurementId,id)
    assert.equal(active.persistent,true)
    assert.equal(active.runId,run.runId)
    await draw(who,id)
  }
  assert.deepEqual(await bob.restore(),{path:used.path,sha256:run.sha256})
  assert.deepEqual(await readdir(path.join(root,'.dlstudio'),{recursive:true}),before)
  assert.equal(host.runs,1)
  assert.equal(host.previews,1)
  const saved=domain.snapshot()
  assert.ok(!saved.includes(JSON.stringify(root).slice(1,-1)))
  assert.doesNotMatch(saved,/private-tensor|launchDigest|ticket/)
})

test('预约实测与复用请求独立，替代或撤销的请求重载后不能继续或退化成静态图',async t=>{
  const {alice,bob,reload,host}=await fixture(t)
  const run=await alice.run(a,true)
  assert.equal(run.persistent,true,run.error)
  assert.equal((await bob.use(b)).measurementId,b)
  assert.equal((await bob.use(c,{inputs,params})).measurementId,c)
  assert.match(await bob.display(b),/替代/)
  await rejected(bob,b)
  await draw(bob,c)
  assert.equal((await bob.send('quickRevoke',{requestId:c})).revoked,true)
  await reload()
  await bob.scan();await alice.scan()
  assert.equal((await bob.list()).active,null)
  assert.match(await bob.display(c),/已主动取消/)
  await rejected(bob,b)
  await rejected(bob,c)
  await draw(alice,a)
  assert.match((await alice.run(c)).error,/请求号已使用/)
  assert.equal(host.runs,1)
})

test('取消无关诊断不撤销实测，拒绝原因可在当前画布直接查看，修正后清除',async t=>{
  const {alice,bob,host}=await fixture(t)
  await alice.run(a)
  assert.equal((await alice.send('cancel',{root:undefined})).cancellationRequested,false)
  const catalog=await alice.send('inspectProject',{model:'',python:''})
  assert.equal(catalog.pendingMeasurementModel,model,catalog.error)
  await alice.scan()
  const error=await alice.tool({action:'display',measured:true,requestId:a,shapes:[[3,1]]})
  assert.match(error,/实测绘图未通过。.*形状.*measurement.shapes/)
  const {measurementIssue}=await alice.send('canvasHint')
  assert.equal(measurementIssue.requestId,a)
  assert.ok(error.endsWith(measurementIssue.message))
  assert.equal((await bob.send('canvasHint')).measurementIssue,undefined)
  await draw(alice,a)
  assert.equal((await alice.send('canvasHint')).measurementIssue,undefined)
  assert.equal(host.runs,1)
})

test('普通合成前向也可登记，形状相同仍须核验填充、类型和构造参数',async t=>{
  const {alice,bob,host}=await fixture(t)
  const run=await alice.run()
  assert.ok(run.runId,run.error)
  assert.equal(run.measurementId,undefined)
  for(const patch of [{fill:'ones'},{dtype:'float64'}]){
    const edited=[{...inputs[0],...patch}]
    validateStudioInputs(signature,edited,params)
    assert.ok((await bob.use(a,{inputs:edited,params})).error)
  }
  assert.match((await bob.use(b,{inputs,params:{width:4}})).error,/输入或构造参数/)
  assert.equal((await bob.list()).active,null)
  assert.equal((await bob.use(c,{inputs,params})).sha256,run.sha256)
  await draw(bob,c)
  assert.equal(host.runs,1)
})

test('同提交的入口与运行依赖变化、相同源码的不同提交均阻断复用，恢复后可再次选择',async t=>{
  const {alice,bob,root,git,head,host}=await fixture(t)
  const run=await alice.run(a)
  assert.equal(run.persistent,true,run.error)
  await writeFile(path.join(root,'notes.txt'),'unrelated')
  assert.equal((await bob.use(b)).sha256,run.sha256)
  for(const [i,file] of ['runtime.py','model.py'].entries()){
    await writeFile(path.join(root,file),'changed')
    assert.ok((await bob.use(String(i+5).repeat(32))).error)
    await rejected(alice,a)
    await writeFile(path.join(root,file),'pass')
    assert.equal((await bob.use(String(i+7).repeat(32))).sha256,run.sha256)
  }
  git('commit','-qm','different commit','--allow-empty')
  assert.notEqual(git('rev-parse','HEAD'),head)
  assert.match((await bob.use(c)).error,/Git 提交已从.*切回/)
  assert.match(await alice.display(a),/Git 提交已从.*切回/)
  await rejected(bob,'8'.repeat(32))
  git('checkout','-q','--detach',head)
  assert.equal((await bob.use('9'.repeat(32))).sha256,run.sha256)
  assert.equal(host.runs,1)
})

test('同一提交的其他工作树与独立仓库均不可见，原记录损坏时拒绝读取和提交',async t=>{
  const {alice,bob,client,git,root,dir,head}=await fixture(t)
  const run=await alice.run(a)
  assert.equal(run.persistent,true,run.error)
  assert.equal((await bob.use(b)).sha256,run.sha256)
  for(const name of ['linked','copy']){
    const other=path.join(dir,name)
    if(name==='linked')git('worktree','add','-q','--detach',other,head)
    else git('clone','-q','--no-hardlinks',root,other)
    const who=await client(name,other)
    const list=await who.list()
    assert.equal(list.head,head,list.error)
    assert.deepEqual(list.rows,[])
    assert.equal(list.active,null)
    assert.ok((await who.use(c)).error)
    await rejected(who,a)
  }
  await writeFile(path.join(root,'.dlstudio',run.scope,run.runId,'record.json'),'{}')
  assert.match(await bob.display(b),/记录损坏/)
  await rejected(bob,b)
  assert.ok((await bob.use(c)).error)
  assert.ok((await bob.restore()).error)
})

test('旧版回执只在原会话可选择接入，验证原配置后标记运行时提交未知且不改原记录',async t=>{
  const {alice,bob,root,host,reload,head}=await fixture(t,{storage:false})
  const run=await alice.run()
  assert.ok(run.runId,run.error)
  // Replay the pre-index command result with only the original receipt fields.
  const {runId,scope,sha256,status,createdAt,entryId,revision,synthetic}=run
  alice.events.at(-1).data.text=JSON.stringify({runId,scope,sha256,status,createdAt,entryId,revision,synthetic})
  const file=path.join(root,'.dlstudio',scope,runId,'record.json')
  assert.equal(hash(await readFile(file)),sha256)
  host.storage=true
  await reload()
  await alice.scan();await bob.scan()
  assert.deepEqual((await bob.list()).rows,[])
  assert.ok((await bob.use(a,{legacy:true,inputs,params})).error)
  const list=await alice.list()
  assert.equal(list.rows.length,1)
  assert.equal(list.rows[0].legacy,true)
  assert.ok((await alice.use(a,{legacy:true,inputs,params:{width:5}})).error)
  assert.deepEqual((await bob.list()).rows,[])
  const used=await alice.use(b,{legacy:true,inputs,params})
  assert.equal(used.adopted,true,used.error)
  assert.equal(used.head,head)
  const [row]=(await bob.list()).rows
  assert.equal(row.legacy,false)
  assert.equal(row.adopted,true)
  assert.equal((await bob.use(c)).sha256,sha256)
  await draw(bob,c)
  assert.equal(hash(await readFile(file)),sha256)
  assert.equal(host.runs,1)
})

test('缺少完整输出的原记录可回放，但不会进入其他会话的项目候选',async t=>{
  const {alice,bob,host}=await fixture(t)
  delete host.record.events[1].outputs
  const run=await alice.run(a)
  assert.ok(run.runId,run.error)
  assert.equal(run.measurementId,undefined)
  assert.equal((await alice.restore()).sha256,run.sha256)
  const list=await bob.list()
  assert.deepEqual(list.rows,[],list.error)
  assert.ok((await bob.use(b)).error)
  assert.equal(host.runs,1)
})

test('没有 Git 仍能在本会话绘图和回放，不登记跨会话复用',async t=>{
  const {alice,bob,host}=await fixture(t,{repo:false})
  const run=await alice.run(a)
  assert.equal(run.measurementId,a,run.error)
  assert.notEqual(run.persistent,true)
  await draw(alice,a)
  assert.equal((await alice.restore()).sha256,run.sha256)
  const list=await bob.list()
  assert.ok(list.notice)
  assert.deepEqual(list.rows,[])
  assert.ok((await bob.use(b)).error)
  assert.equal(host.runs,1)
})

test('没有持久索引的旧实测请求，在重载后也不能按静态画布接收',async t=>{
  const {alice,reload}=await fixture(t,{storage:false})
  assert.equal((await alice.run(a)).measurementId,a)
  await reload()
  const text=await alice.tool({action:'display',requestId:a,shapes})
  assert.match(text,/原会话的实测请求未恢复/)
  assert.equal((await alice.send('canvasHint')).drawing,null)
})
