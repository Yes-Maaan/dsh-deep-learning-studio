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
  const host={mode:'workspace-write',enforcement:'full',runs:0,scans:0,graph,record,listeners:{}}
  const ctx={sessions,commands:{register:c=>host.command=c},tools:{register:c=>tools.set(c.name,c)},skills:{register(){}},
    on(name,fn){host.listeners[name]=fn},effect:f=>host.dispose=f(),workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:({session})=>({workspaceRoot:root,mode:host.mode,sessionId:session.id})},
    sandbox:{async confine(argv,policy){
      assert.equal(policy.mode,'read-only');assert.equal(policy.workspaceRoot,root)
      assert.ok(sessions.has(policy.sessionId))
      if(argv.includes('--run'))await host.beforeSpawn?.()
      if(host.wrap)return host.wrap(argv)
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

test('前向预检按会话权限和实际保护说明阻塞原因，仅签发确认票时显示有效期',async t=>{
  const {host,scan,preview}=await fixture(t)
  for(const [mode,enforcement,blockedReason] of [
    ['read-only','full','read-only'],['read-only','partial','read-only'],
    ['workspace-write','full',null],['workspace-write','partial',null],
    ['danger-full-access','full',null],['danger-full-access','partial',null],
  ]){
    host.mode=mode
    host.enforcement=enforcement
    await scan()
    const result=await preview(),partial=enforcement==='partial'
    assert.equal(result.mode,mode,result.error)
    assert.equal(result.partial,partial)
    assert.equal(result.blockedReason,blockedReason)
    assert.equal(result.allowed,blockedReason===null)
    assert.match(result.summary,partial?/可能读写文件或访问网络/:/不能保证网络隔离/)
    assert.match(result.summary,/不保存张量原值/)
    if(blockedReason){
      assert.equal(result.ticket,null)
      assert.equal(result.expires,null)
      assert.doesNotMatch(result.summary,/五分钟|有效期/)
      assert.match(result.summary,/未签发确认票/)
      assert.match(result.summary,/会话只读.*手动切换到工作区可写.*重新检查/)
      assert.doesNotMatch(result.summary,/完全访问/)
    }else{
      assert.match(result.ticket,/^[a-f0-9]{64}$/)
      assert.ok(result.expires>Date.now())
      assert.match(result.summary,/五分钟内有效/)
      assert.doesNotMatch(result.summary,/未签发|手动切换/)
    }
  }
  assert.equal(host.runs,0)
})

test('签票后保护降级，即使附带信任也不能沿用完整保护下的票',async t=>{
  const {host,scan,preview,send}=await fixture(t)
  for(const mode of ['workspace-write','danger-full-access']){
    host.mode=mode
    host.enforcement='full'
    await scan()
    const {ticket}=await preview()
    assert.ok(ticket)
    host.enforcement='partial'
    assert.match((await send('quickRun',{ticket,trustPartial:true})).error,/完整的只读保护/)
    assert.equal(host.runs,0)
  }
})

test('部分保护下只读拒绝，改为工作区可写后仍需重新分析、预检和单次确认',async t=>{
  const {host,alice,scan,preview,send}=await fixture(t)
  const run=(ticket,trustPartial)=>send('quickRun',{ticket,trustPartial})
  function changeMode(mode){
    host.mode=mode
    host.listeners['session/event'](alice.session,{type:'sandbox/mode',data:{mode}})
  }
  const old=(await preview()).ticket
  changeMode('read-only')
  assert.match((await run(old,true)).error,/重新预检/)
  host.enforcement='partial'
  await scan()
  assert.equal((await preview()).blockedReason,'read-only')
  changeMode('workspace-write')
  assert.match((await preview()).error,/分析模型/)
  await scan()
  const fresh=await preview()
  assert.equal(fresh.mode,'workspace-write')
  assert.equal(fresh.blockedReason,null)
  assert.notEqual(fresh.ticket,old)
  assert.match((await run(fresh.ticket,false)).error,/部分保护/)
  assert.ok((await run(fresh.ticket,true)).error)
  assert.equal(host.runs,0)
  const confirmed=(await preview()).ticket
  assert.ok((await run(confirmed,true)).runId)
  assert.ok((await run(confirmed,true)).error)
  assert.equal(host.runs,1)
})

test('完全访问与工作区可写互换时旧票和预约失效，漏掉通知也按当前模式重检',async t=>{
  for(const notify of [true,false]){
    const {host,alice,scan,preview,send,arm,after}=await fixture(t)
    host.enforcement='partial'
    const setMode=mode=>{
      host.mode=mode
      if(notify)host.listeners['session/event'](alice.session,{type:'sandbox/mode',data:{mode}})
    }
    const run=ticket=>send('quickRun',{ticket,trustPartial:true})
    for(const [from,to] of [['danger-full-access','workspace-write'],['workspace-write','danger-full-access']]){
      for(const reserve of [false,true]){
        setMode(from);await scan()
        const {ticket}=await preview()
        assert.ok(ticket)
        if(reserve)assert.ok((await arm(ticket,{trustPartial:true})).armed)
        setMode(to)
        assert.match((await (reserve?after(ticket):run(ticket))).error,/重新预检/)
        assert.equal(host.runs,0)
      }
    }
    setMode('workspace-write');await scan()
    const fresh=await preview()
    assert.equal(fresh.mode,'workspace-write');assert.equal(fresh.partial,true)
    assert.ok((await run(fresh.ticket)).runId)
    assert.equal(host.runs,1)
  }
})

test('可写会话在沙箱缺失、未知或未包装时不得预检或启动，即使已确认部分保护',async t=>{
  const {host,preview,send}=await fixture(t)
  host.enforcement='partial'
  for(const invalid of [()=>{throw Error('unavailable')},()=>undefined,
    argv=>({argv:['managed',...argv],enforcement:'unknown'}),argv=>({argv,enforcement:'partial'})]){
    host.wrap=invalid
    assert.match((await preview()).error,/只读沙箱/)
    host.wrap=null
    const {ticket}=await preview()
    assert.ok(ticket)
    host.wrap=invalid
    assert.match((await send('quickRun',{ticket,trustPartial:true})).error,/只读沙箱/)
    assert.equal(host.runs,0)
  }
})

test('普通合成前向在等待只读沙箱时过期或权限变化，启动前再次拒绝',async t=>{
  const {host,preview,send}=await fixture(t)
  const now=Date.now
  let delta=0
  t.mock.method(Date,'now',()=>now()+delta)
  host.enforcement='partial'
  for(const change of [()=>{delta+=300000},()=>{host.mode='danger-full-access'}]){
    const {ticket}=await preview()
    assert.ok(ticket)
    host.beforeSpawn=change
    assert.match((await send('quickRun',{ticket,trustPartial:true})).error,/过期|权限已变化/)
    assert.equal(host.runs,0)
  }
})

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
  host.enforcement='partial'
  for(const mode of ['danger-full-access','workspace-write']){
    host.mode=mode;await scan()
    const next=(await preview()).ticket
    assert.ok(next)
    assert.match((await send('debugStart',{...args,ticket:next})).error,/部分保护/)
  }
  const next=(await preview()).ticket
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

test('requestId 仅供 display，读取图解不重扫，AI 预约只能消费一次，原实测按会话及版本恢复',async t=>{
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

for(const mode of ['workspace-write','danger-full-access'])test(`${mode} 部分保护须逐次确认，普通确认不能使用预约票，程序直出只运行一次`,async t=>{
  const {host,preview,arm,after,send,scan}=await fixture(t)
  host.mode=mode;host.enforcement='partial';await scan()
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

async function measuredFixture(t){
  const f=await fixture(t),{host,preview,send,tool,target}=f
  const tensor={shape:[1,3],path:'private-tensor',stats:{mode:'missing'},dtype:'float32',device:'cpu'}
  host.record.events[0].inputs=[tensor]
  host.record.events[0].parameters=[{name:'height',value:987654321,index:1}]
  host.record.events[1].outputs=[tensor]
  host.record.warnings=['private-warning']
  const inspect={action:'inspect',...target,measurementId:requestId,compact:true}
  const run=async(ticket,id=requestId)=>send('quickRun',{ticket:ticket??(await preview()).ticket,trustPartial:false,requestId:id})
  return {...f,inspect,run,read:()=>tool(inspect)}
}

test('直接确认的实测按本轮编号读取，不能按运行编号、其他会话或其他模型读取，不泄露原值',async t=>{
  const {host,run,read,tool,inspect,bob,display,reload,scan,send,target,preview,root}=await measuredFixture(t)
  assert.doesNotMatch(await read(),/^\{/)
  const {ticket}=await preview()
  const ok=await run(ticket)
  assert.equal(ok.measurementId,requestId,ok.error)
  assert.ok(ok.measurementExpires>Date.now())
  assert.ok((await run(ticket)).error)
  const text=await read(),data=JSON.parse(text)
  assert.deepEqual(data.measurement.shapes,[[1,3]])
  assert.deepEqual(data.measurement.calls,[{callId:1,parentCallId:null,modulePath:'',inputs:[[1,3]],outputs:[[1,3]],upstream:[]}])
  assert.equal(data.measurement.nextOffset,null)
  assert.doesNotMatch(text,/private-|987654321|runId|ticket|launchDigest|stats|parameters/)
  for(const hidden of [root,ticket,ok.runId,ok.sha256])assert.ok(!text.includes(hidden))
  assert.equal(JSON.parse(await tool({action:'inspect',...target})).measurement,undefined)
  for(const patch of [{measurementId:ok.runId},{measurementId:other},{measurementOffset:1},{measurementOffset:-1},
    {revision:hash('wrong')},{model:'4'.repeat(16)},{shapes:[[2,3]]},{action:'display'},{runId:ok.runId}]){
    assert.doesNotMatch(await tool({...inspect,...patch}),/^\{/)
  }
  assert.doesNotMatch(await tool({action:'inspect',...target,measurementOffset:0}),/^\{/)
  assert.doesNotMatch(await tool(inspect,bob),/^\{/)
  assert.match(await tool({action:'display',...target,requestId,shapes:[[2,3]]}),/形状/)
  assert.equal((await display({requestId})).requestId,requestId)
  assert.equal(await read(),text)
  await reload()
  assert.equal((await scan()).drawing.requestId,requestId)
  assert.doesNotMatch(await read(),/^\{/)
  assert.ok((await send('restoreMeasured',{...target,runId:ok.runId})).sha256)
  assert.equal(host.runs,1)
})

test('预约 ai-first 只在画布未变且票有效时启动一次，定向撤销阻止旧图与复用',async t=>{
  const {host,read,preview,arm,after,display,send,tool,target,run}=await measuredFixture(t)
  const launch=ticket=>after(ticket,{mode:'ai-first'})
  const issue=async()=>(await preview()).ticket
  assert.ok((await launch(await issue())).error)
  const cancelled=await issue();await arm(cancelled)
  assert.equal((await send('quickRevoke',{requestId})).revoked,true)
  assert.ok((await launch(cancelled)).error)
  const stale=await issue();await arm(stale);await display()
  assert.ok((await launch(stale)).error)
  const wrong=await issue();await arm(wrong)
  assert.ok((await after(wrong,{mode:'ai-first',displayId:other})).error)
  assert.equal(host.runs,0)
  const valid=await issue();await arm(valid)
  const [ok,duplicate]=await Promise.all([launch(valid),launch(valid)])
  assert.equal(ok.measurementId,requestId,ok.error)
  assert.ok(duplicate.error)
  assert.equal((await send('quickRevoke',{requestId:other})).revoked,false)
  assert.ok(JSON.parse(await read()).measurement)
  await display({requestId,shapes:[[1,3]]})
  assert.equal((await send('quickRevoke',{requestId})).revoked,true)
  assert.doesNotMatch(await read(),/^\{/)
  assert.doesNotMatch(await tool({action:'display',...target,requestId}),/^\{/)
  assert.ok((await run()).error)
  assert.equal(host.runs,1)
})

test('不完整、失败、根调用形状错误、无本轮编号的普通执行均不分享实测',async t=>{
  for(const mode of ['partial','failed','missing','wrong','plain']){
    const {host,run,read,send,preview}=await measuredFixture(t)
    const {record}=host
    if(mode==='partial'||mode==='failed')record.status=mode
    if(mode==='missing')delete record.events[1].outputs
    if(mode==='wrong')record.events[0].inputs=[]
    const ok=mode==='plain'?await send('quickRun',{ticket:(await preview()).ticket,trustPartial:false}):await run()
    assert.equal(ok.runId,record.runId,ok.error)
    assert.equal(ok.measurementId,undefined)
    assert.doesNotMatch(await read(),/^\{/)
  }
})

test('实测关联核验票据来源、文件完整性、版本、输入变更、取消、过期和会话权限',async t=>{
  const now=Date.now
  let delta=0
  t.mock.method(Date,'now',()=>now()+delta)
  for(const mode of ['receipt','record','source','import','preview','cancel','expired','policy','scan','redraw']){
    const {host,run,read,send,preview,root,alice,scan,display}=await measuredFixture(t)
    if(mode==='import'){
      await writeFile(path.join(root,'runtime.py'),'pass')
      host.record.source.files={...host.record.source.files,'runtime.py':hash('pass')}
    }
    const ok=await run()
    assert.equal(ok.measurementId,requestId,ok.error)
    if(mode==='receipt')alice.session.events.at(-2).data.source.kind='agent'
    if(mode==='record')await writeFile(path.join(root,'.dlstudio',ok.scope,ok.runId,'record.json'),'{}')
    if(mode==='source')await writeFile(path.join(root,'model.py'),'edit')
    if(mode==='import')await writeFile(path.join(root,'runtime.py'),'edit')
    if(mode==='preview')await preview()
    if(mode==='cancel')assert.equal((await send('cancel',{root:undefined})).cancellationRequested,false)
    if(mode==='expired')delta+=1800000
    if(mode==='policy')host.mode='read-only'
    if(mode==='scan')await scan()
    if(mode==='redraw')await display()
    assert.doesNotMatch(await read(),/^\{/,mode)
    if(mode==='source'){
      await writeFile(path.join(root,'model.py'),'pass')
      assert.doesNotMatch(await read(),/^\{/)
    }
    assert.equal(host.runs,1)
  }
})

test('AI 预检后等待隔离期间取消、过期和重绘均不能启动',async t=>{
  const now=Date.now
  let delta=0
  t.mock.method(Date,'now',()=>now()+delta)
  for(const mode of ['cancel','expired','redraw','ticket']){
    const {host,run,read,send,preview,display}=await measuredFixture(t)
    const {ticket}=await preview()
    host.beforeSpawn=()=>mode==='expired'?(delta+=300000):mode==='redraw'?display():send('quickRevoke',mode==='ticket'?{ticket}:{requestId})
    assert.ok((await run(ticket)).error,mode)
    assert.equal(host.runs,0)
    assert.doesNotMatch(await read(),/^\{/)
  }
})
