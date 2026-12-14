import test from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { tmpdir } from 'node:os'
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { apply } from '../plugin/host/index.js'
import { hash } from '../plugin/host/storage.js'

const requestId='1'.repeat(32),other='2'.repeat(32),model='3'.repeat(16)
const inputs=[{name:'x',kind:'tensor',shape:[1,3],dtype:'float32',fill:'zeros'}]

// All three subprocess responses are local fixtures. No Python process is started.
async function fixture(t){
  const temp=await realpath(tmpdir()),dir=await mkdtemp(path.join(temp,'dlstudio-guard-'))
  t.after(async()=>{
    assert.equal(path.dirname(await realpath(dir)),temp)
    assert.match(path.basename(dir),/^dlstudio-guard-\w{6}$/)
    await rm(dir,{recursive:true})
  })
  const root=path.join(dir,'project'),python=path.join(dir,'python.exe')
  await mkdir(root)
  await writeFile(python,'stub')
  await writeFile(path.join(root,'model.py'),'pass')
  const source={file:'model.py',line:1},files={'model.py':hash('pass')}
  const signature={entry:{...source,name:'Model',kind:'class'},inputs:[{name:'x',kind:'tensor',shape:['B',3]}]}
  const graph={...source,id:model,name:'Model',files,nodes:[{id:1,parent:null,type:'Model',path:'',source,signature}],warnings:[],edges:[]}
  const projectId=hash(process.platform==='win32'?root.toLowerCase():root)
  const preview={schemaVersion:1,status:'ready',projectId,launchDigest:hash('launch')}
  const record={...preview,status:'completed',runId:'a'.repeat(32),createdAt:new Date().toISOString(),source:{files},
    modules:[{id:1,path:'',type:'Model'}],warnings:[],edges:[],graph:{status:'skipped',nodes:[],edges:[]},
    events:[{seq:0,kind:'enter',callId:1,moduleId:1,inputs:[]},{seq:1,kind:'exit',callId:1,moduleId:1}]}
  const sessions=new Map(),tools=new Map(),signal=new AbortController().signal
  function agent(id){
    const events=[]
    const session={id,events,inheritedEventCount:0,get seq(){return events.length},readEvents:async(a,b)=>events.slice(a,b)}
    sessions.set(id,session)
    return {session,id}
  }
  const alice=agent('alice'),bob=agent('bob')
  const host={mode:'workspace-write',enforcement:'full',runs:0,scans:0,graph,listeners:{}}
  const ctx={sessions,commands:{register:c=>host.command=c},tools:{register:c=>tools.set(c.name,c)},skills:{register(){}},
    on(name,fn){host.listeners[name]=fn},effect:f=>host.dispose=f(),workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:({session})=>({workspaceRoot:root,mode:host.mode,sessionId:session.id})},
    sandbox:{async confine(argv){
      if(argv.includes('--run'))await host.beforeSpawn?.()
      return {argv:['managed',...argv],enforcement:host.enforcement}
    }},
    subprocess:{resolveExecutable:async name=>name==='python'?python:name,spawn({argv}){
      const scan=argv.some(x=>x.endsWith('studio_static.py')),run=argv.includes('--run')
      if(scan){host.scans++;host.onScan?.()}
      if(run)host.runs++
      const text=(scan?'DLSTUDIO_STATIC_V1 ':'DLSTUDIO_V1 ')+JSON.stringify(scan?host.graph:run?record:preview)
      return {done:Promise.resolve({exitCode:0,signal:null}),terminate(){},waitForExit:async()=>true,
        collected:{stdout:{readFrom:()=>({text})}}}
    }}}
  apply(ctx)
  t.after(()=>host.dispose())
  async function send(action,fields={},who=alice){
    const events=who.session.events,commandId=String(events.length)
    events.push({type:'command/run',data:{name:'dlstudio',commandId,source:{kind:'user'}}})
    const result=await host.command.handler({agent:who,signal,rawInput:JSON.stringify({action,root,...fields})})
    events.push({type:'command/done',data:{commandId,...result}})
    return result.kind==='success'?JSON.parse(result.text):{error:result.text}
  }
  const scan=()=>send('inspectProject',{model,python:''})
  const {revision,error}=await scan()
  assert.ok(revision,error)
  const target={model,revision}
  const tool=(args,agent=alice,abort=signal)=>tools.get('dlstudio_graph').execute(args,{agent,signal:abort})
  async function display(fields={}){
    const args={action:'display',...target,...fields},events=alice.session.events,callId=String(events.length)
    events.push({type:'tool/call',data:{callId,name:'dlstudio_graph',arguments:JSON.stringify(args)}})
    const text=await tool(args)
    events.push({type:'tool/result',data:{message:{role:'tool',toolCallId:callId,content:[{type:'text',text}]}}})
    assert.match(text,/^\{"canvas"/)
    return JSON.parse(text)
  }
  return {host,send,display,tool,scan,root,bob,alice,target,python,reload:async()=>{await host.dispose();apply(ctx)},
    preview:()=>send('quickPreview',{...target,python,inputs,params:{}}),
    arm:(ticket,fields={})=>send('quickArm',{ticket,requestId,trustPartial:false,...fields}),
    after:(ticket,fields={})=>send('quickRunAfter',{ticket,requestId,mode:'program',displayId:'',...fields})}
}

test('调试拒绝预约票、错误入口、跨会话控制、缺少信任和未知断点，不启动进程',async t=>{
  const {host,preview,send,arm,scan,target,bob}=await fixture(t)
  const debugId='e'.repeat(32),ticket=(await preview()).ticket
  const args={...target,ticket,debugId,breakpoints:[],trustPartial:false}
  for(const update of [{model:'0'.repeat(16)},{revision:hash('old')},{debugId:'bad'},{stopOnEntry:'yes'},
    {breakpoints:[{moduleId:99,kind:'enter',occurrence:0}]},{trustPartial:'true'}]){
    assert.ok((await send('debugStart',{...args,...update})).error)
  }
  assert.ok((await send('debugStart',args,bob)).error)
  assert.ok((await send('debugControl',{debugId,seq:1,step:'continue'},bob)).error)
  assert.ok((await arm(ticket)).armed)
  assert.match((await send('debugStart',args)).error,/预约/)
  assert.ok((await send('quickRevoke',{ticket})).revoked)
  host.mode='danger-full-access';host.enforcement='partial';await scan()
  const next=(await preview()).ticket
  assert.match((await send('debugStart',{...args,ticket:next})).error,/部分保护/)
  host.mode='read-only';await scan()
  assert.equal((await preview()).allowed,false)
  assert.ok((await send('debugStart',{...args,ticket:next,trustPartial:true})).error)
  assert.equal(host.runs,0)
})

test('相同五次图解请求，首次和展示冷扫，同版三次检查复用，手动重扫独立',async t=>{
  const {host,tool,display,target,scan,preview,arm,send,after}=await fixture(t)
  const start=host.scans
  const first=await tool({action:'inspect',model})
  assert.equal(JSON.parse(first).revision,target.revision)
  const {ticket}=await preview()
  assert.ok((await arm(ticket)).armed)
  for(let i=0;i<3;i++)assert.equal(await tool({action:'inspect',...target}),first)
  const checks=host.scans-start
  await display({requestId})
  assert.deepEqual([checks,host.scans-start],[1,2])
  assert.ok((await send('quickRevoke',{ticket})).revoked)
  assert.ok((await after(ticket)).error)
  assert.equal(host.runs,0)
  await scan()
  assert.equal(host.scans-start,3)
  assert.equal(await tool({action:'inspect',model}),first)
  assert.equal(host.scans-start,4)
})

test('无版本请求、用户重扫、错误版本和另一入口均重新解析',async t=>{
  const {host,tool,target,scan}=await fixture(t)
  const start=host.scans
  const first=await tool({action:'inspect',model})
  const args={action:'inspect',...target}
  assert.equal(await tool({action:'inspect',model}),first)
  assert.equal(host.scans-start,2)
  assert.equal((await scan()).revision,target.revision)
  assert.equal(await tool(args),first)
  assert.equal(host.scans-start,4)
  assert.match(await tool({...args,revision:hash('old')}),/版本已变化/)
  assert.equal(await tool(args),first)
  host.graph={...host.graph,id:'4'.repeat(16)}
  assert.match(await tool({...args,model:host.graph.id}),/版本已变化/)
  assert.equal(host.scans-start,7)
})

test('来源文件等长改写、增加同名模块和解析错误均不得继续使用旧图',async t=>{
  const {host,tool,root}=await fixture(t)
  const file=path.join(root,'helper.py')
  await writeFile(file,'a=1')
  host.graph.files['helper.py']=hash('a=1')
  const inspect=revision=>tool({action:'inspect',model,revision})
  const {revision}=JSON.parse(await inspect())
  const start=host.scans
  assert.equal(JSON.parse(await inspect(revision)).revision,revision)
  assert.equal(host.scans,start)
  await writeFile(file,'a=2')
  host.graph.files['helper.py']=hash('a=2')
  assert.match(await inspect(revision),/版本已变化/)
  const current=JSON.parse(await inspect()).revision
  const graph=host.graph
  await mkdir(path.join(root,'helper'))
  await writeFile(path.join(root,'helper','__init__.py'),'pass')
  host.graph=null
  assert.doesNotMatch(await inspect(current),/^\{/)
  host.graph=graph
  assert.equal(JSON.parse(await inspect(current)).revision,current)
  assert.equal(host.scans-start,4)
})

test('技能扫描隔离会话、权限、目录切换和取消，失败后允许重试',async t=>{
  const {host,tool,target,alice,bob}=await fixture(t)
  const args={action:'inspect',...target}
  const first=await tool(args)
  const start=host.scans
  assert.match(await tool(args,bob),/版本已变化/)
  host.mode='read-only'
  assert.equal(await tool(args),first)
  assert.equal(host.scans-start,2)
  host.listeners['session/event'](alice.session,{type:'working-directory/change'})
  const abort=new AbortController()
  host.onScan=()=>abort.abort()
  assert.doesNotMatch(await tool(args,alice,abort.signal),/^\{/)
  host.onScan=null
  assert.equal(await tool(args),first)
  assert.equal(host.scans-start,4)
  assert.doesNotMatch(await tool(args,alice,AbortSignal.abort()),/^\{/)
  assert.equal(host.scans-start,4)
})

test('关联编号仅供 display，读取图解不重扫，AI 预约只能消费一次，原实测按会话及版本恢复',async t=>{
  const {host,tool,target,display,preview,arm,after,send,bob,scan,reload}=await fixture(t)
  assert.equal(host.command.recordInput,false)
  for(const args of [{action:'inspect',requestId},{action:'display',requestId:'A'.repeat(32)},{action:'quickArm',requestId}]){
    assert.doesNotMatch(await tool({...target,...args}),/^\{/)
  }
  const {ticket,expires}=await preview()
  assert.ok(expires>Date.now() && expires<=Date.now()+300000)
  assert.deepEqual(await arm(ticket),{armed:true,expires})
  assert.ok((await arm(ticket)).error)
  const receipt=await display({requestId,shapes:[[1,3]]})
  assert.equal(receipt.requestId,requestId)
  assert.equal((await send('canvasHint')).drawing.requestId,requestId)
  const scans=host.scans
  assert.ok((await send('readDrawing',{...target,displayId:other})).error)
  assert.equal((await send('readDrawing',{...target,displayId:receipt.id})).drawing.requestId,requestId)
  assert.equal(host.scans,scans)
  assert.equal(host.runs,0)
  const run=()=>after(ticket,{mode:'ai',displayId:receipt.id})
  const [ok,duplicate]=await Promise.all([run(),run()])
  assert.equal(ok.synthetic,true,ok.error)
  assert.ok(duplicate.error && (await run()).error)
  assert.equal(host.runs,1)
  const restore=(fields={},who)=>send('restoreMeasured',{...target,runId:ok.runId,...fields},who)
  assert.ok((await restore({},bob)).error)
  assert.ok((await restore({revision:hash('wrong')})).error)
  await reload()
  assert.equal((await send('canvasHint')).drawing.requestId,requestId)
  assert.equal((await scan()).drawing.requestId,requestId)
  const result=await restore()
  assert.equal(result.sha256,ok.sha256,result.error)
  assert.match(result.path,/record\.json$/)
  assert.ok((await arm((await preview()).ticket)).error)
})

test('拒绝旧图、其他轮次、额外重绘、错误形状与未预约的回执',async t=>{
  const {host,display,preview,arm,after,send}=await fixture(t)
  const old=await display()
  assert.ok(!Object.hasOwn(old,'requestId'))
  const first=(await preview()).ticket
  assert.ok((await after(first,{mode:'ai',displayId:old.id})).error)
  for(const [index,fields] of [null,{}, {requestId:other},{shapes:[[2,3]]},{extra:true},{program:true}].entries()){
    const id=String(index+3).repeat(32),ticket=(await preview()).ticket
    assert.ok((await arm(ticket,{requestId:id})).armed)
    if(fields?.extra)await display()
    const receipt=!fields?old:!Object.keys(fields).length?await display():await display({requestId:fields.requestId??id,shapes:fields.shapes})
    const args=fields?.program?{requestId:id}:{requestId:id,mode:'ai',displayId:receipt.id}
    assert.ok((await after(ticket,args)).error)
    assert.ok((await send('quickRun',{ticket,trustPartial:false})).error)
  }
  assert.equal(host.runs,0)
})

test('部分保护逐次确认，撤回严格按票，普通确认不能使用预约票，程序直出只运行一次',async t=>{
  const {host,preview,arm,after,send,scan}=await fixture(t)
  host.mode='danger-full-access';host.enforcement='partial';await scan()
  const issue=async()=>(await preview()).ticket
  const rejected=await issue()
  assert.ok((await arm(rejected)).error)
  assert.ok((await arm(rejected,{trustPartial:true})).error)
  const first=await issue()
  assert.ok((await arm(first,{trustPartial:true})).armed)
  assert.ok((await send('quickRun',{ticket:first,trustPartial:true})).error)
  const second=await issue()
  assert.ok((await arm(second,{trustPartial:true})).armed)
  assert.equal((await send('quickRevoke',{ticket:second})).revoked,true)
  assert.ok((await after(second)).error)
  const third=await issue()
  assert.ok((await arm(third,{trustPartial:true})).armed)
  assert.equal((await send('quickRevoke',{ticket:second})).revoked,false)
  const result=await after(third)
  assert.equal(result.synthetic,true,result.error)
  assert.ok((await after(third)).error)
  assert.ok((await arm(await issue(),{trustPartial:true})).error)
  assert.equal(host.runs,1)
})

test('切换、变更、超时及启动前并发撤回或重绘均不执行',async t=>{
  const {host,preview,arm,after,send,scan,display,root,python}=await fixture(t)
  const now=Date.now
  let delta=0
  t.mock.method(Date,'now',()=>now()+delta)
  let round=0
  for(const change of [()=>scan(),()=>{host.mode='danger-full-access'},()=>{delta+=300000},
    ()=>writeFile(python,'changed'),()=>writeFile(path.join(root,'model.py'),'changed'),
    ticket=>{host.beforeSpawn=()=>send('quickRevoke',{ticket})},()=>{host.beforeSpawn=()=>display()},
    ()=>{host.beforeSpawn=()=>{delta+=300000}}]){
    await scan()
    const {ticket}=await preview()
    const requestId=String(++round).repeat(32)
    assert.ok((await arm(ticket,{requestId})).armed)
    await change(ticket)
    assert.ok((await after(ticket,{requestId})).error)
    assert.equal(host.runs,0)
    host.beforeSpawn=null
    await writeFile(path.join(root,'model.py'),'pass')
  }
})

test('直接选入口也能恢复旧回执，篡改关联编号无法通过来源校验',async t=>{
  const {display,reload,scan,alice}=await fixture(t)
  const legacy=await display()
  await reload()
  assert.equal((await scan()).drawing.id,legacy.id)
  const newer=await display({requestId})
  assert.notEqual(newer.checksum,legacy.checksum)
  const events=alice.session.events
  const call=events.at(-2).data,result=events.at(-1).data.message.content[0]
  call.arguments=JSON.stringify({...JSON.parse(call.arguments),requestId:other})
  await reload()
  assert.equal((await scan()).drawing.id,legacy.id)
  result.text=JSON.stringify({...newer,requestId:other})
  await reload()
  const report=await scan()
  assert.equal(report.drawing,null)
  assert.match(report.drawingNotice,/图解已变化/)
})
