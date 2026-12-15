import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdtemp,readFile,realpath,rm,writeFile} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {env,gitExecutable,memoryStorage} from './project-fixture.mjs'
import {createProjectReuse} from '../plugin/host/project-reuse.js'
import {experimentSpec} from '../plugin/host/experiment-forward.js'
import {hash,publish} from '../plugin/host/storage.js'

test('配置实测的匹配、复用、检查和提交分别核验工作树，拒绝漂移和撤销',async t=>{
  const temp=await realpath(tmpdir()),root=await mkdtemp(path.join(temp,'studio-speed-'))
  t.after(async()=>{
    assert.equal(await realpath(root),root)
    assert.equal(path.dirname(root),temp)
    assert.match(path.basename(root),/^studio-speed-\w{6}$/)
    await rm(root,{recursive:true})
  })
  const exe=await gitExecutable(),calls=[],storage=memoryStorage()
  const git=(...args)=>execFileSync(exe,args,{cwd:root,env,encoding:'utf8'})
  const file='config.json',text='{"model":"Model"}',source={file:'model.py',line:1}
  await writeFile(path.join(root,file),text)
  await writeFile(path.join(root,source.file),'pass')
  git('init','-q','-b','main')
  git('add',file,source.file)
  const commit=()=>git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','--allow-empty','-qm','test')
  commit()
  let driftAt
  const ctx={get:key=>key==='storageDomain'?storage:undefined,
    sandbox:{confine:async argv=>({argv:['managed',...argv],enforcement:'full'})},
    subprocess:{resolveExecutable:async name=>name==='git'?exe:undefined,spawn({argv}){
      const [wrapper,program,...args]=argv
      assert.deepEqual([wrapper,program],['managed',exe])
      assert.equal(args[args.indexOf('-C')+1],root)
      const command=args.find(x=>['worktree','ls-tree','ls-files','cat-file'].includes(x))
      assert.ok(command)
      calls.push(command)
      if(command==='worktree'&&calls.filter(x=>x==='worktree').length===driftAt)commit()
      const text=git(...args)
      return {collected:{stdout:{readFrom:()=>({text,lossy:false})}},done:Promise.resolve({exitCode:0,signal:null}),
        terminate(){},waitForExit:async()=>true}
    }}}
  const reuse=createProjectReuse(ctx),signal=new AbortController().signal
  t.after(()=>reuse.close())
  const binding={root,scope:hash('session'),session:{id:'session'},guard(){},projectId:hash(root),
    state:{measuredRequests:new Set(),completedRequests:new Set()}}
  const signature={entry:{...source,name:'Model',kind:'class',required:[]},inputs:[{name:'x',kind:'tensor',shape:[1,3]}]}
  const graph={...source,id:'3'.repeat(16),name:'Model',files:{'model.py':hash('pass')},nodes:[{id:1,signature}]}
  const before=await reuse.snapshot(binding,signal),runId='a'.repeat(32),requestId='b'.repeat(32)
  const tensor={shape:[1,3],path:'x',stats:{mode:'missing'},dtype:'float32',device:'cpu'}
  const body={inputs:[{kind:'tensor',name:'x',shape:tensor.shape,dtype:tensor.dtype,fill:'zeros'}],params:{},
    experiment:{file,head:before.head,digest:hash(text),mode:'original'}}
  const prior=await experimentSpec(ctx,binding,graph,body,signal)
  const receipt=await publish(binding,{schemaVersion:1,projectId:binding.projectId,status:'completed',runId,
    createdAt:new Date().toISOString(),source:{files:graph.files,configDigest:hash(JSON.stringify(prior.spec))},
    environment:{device:'cpu'},modules:[{id:1,path:'',type:'Model'}],warnings:[],edges:[],graph:{status:'skipped',nodes:[],edges:[]},
    events:[{seq:0,kind:'enter',callId:1,moduleId:1,inputs:[tensor]},{seq:1,kind:'exit',callId:1,moduleId:1,outputs:[tensor]}]})
  const registered=await reuse.register(binding,before,{graph,...prior},receipt,null,signal)
  assert.ok(registered.projectIndexed,registered.measurementNotice)
  calls.length=0
  // Baseline measured with this fixture before sharing the opening checks.
  const count=(name,previous,trees)=>{
    t.diagnostic(`${name} worktree ${previous} -> ${trees}, Git ${previous+2} -> ${calls.length}`)
    assert.equal(calls[0],'worktree')
    assert.deepEqual(calls.slice(1,3).sort(),['ls-files','ls-tree'])
    assert.deepEqual(calls.slice(3),Array(trees-1).fill('worktree'))
    calls.length=0
  }
  assert.equal((await reuse.match(binding,graph,body,signal)).row.runId,runId)
  count('match',3,2)
  await reuse.use(binding,graph,{...body,legacy:false,requestId:'c'.repeat(32),runId},signal)
  count('use',4,3)
  const saved=await reuse.use(binding,graph,{inputs:null,params:null,legacy:false,requestId,runId},signal)
  count('use without form',4,3)
  const req=await reuse.request(binding,requestId)
  const read=()=>reuse.read(binding,req,graph,{},signal)
  const {link}=await read()
  count('read',3,2)
  const finish=()=>reuse.finish(binding,link,graph,signal)
  await finish()
  count('finish',3,2)
  await assert.rejects(reuse.request({...binding,scope:hash('other')},requestId),/当前会话/)
  await writeFile(path.join(root,file),'{}')
  await assert.rejects(finish(),/未提交改动/)
  await writeFile(path.join(root,file),text)
  await writeFile(path.join(root,source.file),'changed')
  await assert.rejects(read(),/源码版本/)
  await writeFile(path.join(root,source.file),'pass')
  const recordPath=path.join(root,saved.path),record=await readFile(recordPath)
  await writeFile(recordPath,'{}')
  await assert.rejects(read(),/记录损坏/)
  await writeFile(recordPath,record)
  calls.length=0
  driftAt=2
  await assert.rejects(finish(),/项目或提交已变化/)
  driftAt=undefined
  git('checkout','-q','--detach',before.head)
  await reuse.revoke(binding,requestId)
  await assert.rejects(finish(),/主动取消/)
})
