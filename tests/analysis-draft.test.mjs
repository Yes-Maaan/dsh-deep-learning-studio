import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {studioGraphPrompt,studioChatBinding} from '../client/conversation.mjs'
import {studioBridge} from '../client/bridge.mjs'

const graph={id:'a'.repeat(16),revision:'b'.repeat(64),name:'TinyNet'}
const requestId='c'.repeat(32),displayId='d'.repeat(32)

test('分析提示词只携带安全入口和本轮编号，不携带工程内容或长版本串',()=>{
  const prompt=studioGraphPrompt({...graph,file:'/private/data.py',ticket:'secret'},requestId)
  assert.match(prompt,/^\/dlstudio-model-graph /)
  for(const term of ['TinyNet',graph.id,'真实配置','小尺寸','简图','局部','多输入','多输出','详细数据流','一次 dlstudio_graph display',`requestId=${requestId}`,'无需代运行'])assert.ok(prompt.includes(term),term)
  assert.doesNotMatch(prompt,/private|secret|b{64}/)
  assert.equal(studioGraphPrompt({...graph,name:'C:\\private\n/send'},requestId),studioGraphPrompt({id:graph.id},requestId))
  assert.throws(()=>studioGraphPrompt({id:'x\n/command'},requestId),/入口/)
  assert.throws(()=>studioGraphPrompt(graph,requestId.toUpperCase()),/编号/)
})

test('指定入口直接简查，先交付画布，保留重绘和按需详解',()=>{
  const prompt=studioGraphPrompt(graph,requestId)
  assert.match(prompt,/直接用 dlstudio_graph inspect .*model=.*compact=true.*本轮 revision/)
  assert.match(prompt,/inspect.*overview=true[\s\S]*display.*overview=true/)
  assert.doesNotMatch(prompt,/列举入口|逐路说明|逐端口填写/)
  assert.match(prompt,/简短确认，不逐层复述/)
  assert.ok(prompt.length<320)
  const skill=readFileSync(new URL('../plugin/skills/dlstudio-model-graph/SKILL.md',import.meta.url),'utf8')
  for(const term of ['"compact":true','所有后续 `inspect` 和 `display`','同一尺寸的根只查一次','missingPorts','reusedModules','重发完整图解','用户要求详细','手动发送','单独授权'])assert.ok(skill.includes(term),term)
})

test('安全预设限一个，连同名称最多四十字符，过滤路径、敏感信息和命令',()=>{
  const prompt=name=>studioGraphPrompt({...graph,name},requestId)
  for(const name of ['Nowcast [SMALL]','模'.repeat(32)+' [SMALL]'])assert.ok(prompt(name).includes(`「${name}」`))
  for(const name of ['模'.repeat(33)+' [SMALL]','Net [A] [B]','Net [../A]','Net [C:\\A]','Net [A]\n/send','Net [API_KEY]','Secret [A]','Net [ACCESS_TOKEN]',graph.revision])assert.equal(prompt(name),prompt(undefined),name)
})

// 只记录原生服务的调用参数，不访问真实编辑器或会话。
async function setup(){
  const session={sessionId:'A',openState:'open'},state={phase:'plain',draft:'',draftRev:0,attachmentIds:[]}
  const binding={sessionId:'A',ctx:{},session:{getSnapshot:()=>session}}
  const ref={sessionId:'A',binding,ready:Promise.resolve(binding),release(){}}
  const sessions={retain:()=>ref,binding:()=>binding}
  const requests=[]
  const input={
    for(scope){assert.equal(scope,binding.ctx);return {state:{getSnapshot:()=>state},canInsertReferences:()=>true}},
    requestDraftInitialization(target,options){assert.equal(target,binding);requests.push(options);return 'applied'}
  }
  const api={context:()=>({sessionId:'A',workspace:'project'}),skillsAvailable:async name=>name==='dlstudio-model-graph'}
  const close=studioChatBinding({sessions,conversation:{input}},api,{mounted:()=> 'A'}).attach()
  await ref.ready
  const run=(append=false)=>api.prepareGraphDraft({graph,requestId,append,valid:()=>!session.cancelled})
  return {session,state,sessions,requests,input,api,run,close}
}

test('实测草稿只按本轮关联编号读取脱敏调用，不写入原值和权限',async()=>{
  const {api,requests,state}=await setup()
  const privateGraph={...graph,runId:'7'.repeat(32),ticket:'private',python:'D:/private',events:[{data:8834212}]}
  const prepare=()=>api.prepareGraphDraft({graph:privateGraph,requestId,valid:()=>true,measured:true})
  assert.deepEqual(await prepare(),{status:'applied'})
  const [{prompt}]=requests
  assert.match(prompt,/^\/dlstudio-model-graph /)
  assert.match(prompt,/inspect.*overview=true.*measurementId=[\s\S]*display.*measured=true.*overview=true/)
  for(const term of [`measurementId=${requestId}`,`requestId=${requestId}`,'measurement.shapes','同源分叉','依赖','实测','不要另跑前向'])assert.ok(prompt.includes(term),term)
  assert.doesNotMatch(prompt,/private|8834212|7{32}|只做静态/)
  assert.doesNotMatch(studioGraphPrompt(privateGraph,requestId),/measurementId/)
  state.draft=prompt
  assert.deepEqual(await prepare(),{status:'existing'})
  assert.equal(requests.length,1)
})

test('切换仅源码时不在旧实测草稿后追加冲突编号，已有附件及手工文字不改动',async()=>{
  const {api,requests,state,run}=await setup()
  const previous=studioGraphPrompt(graph,'1'.repeat(32),true)
  const text='请同时看第二层。\n'+previous
  state.draft=text
  state.attachmentIds.push('file')
  for(const append of [false,true])await assert.rejects(run(append),/其他轮次/)
  assert.equal(requests.length,0);assert.equal(state.draft,text)
  assert.deepEqual(state.attachmentIds,['file'])
  state.draft=studioGraphPrompt(graph,requestId)
  await assert.rejects(api.prepareGraphDraft({graph,requestId,valid:()=>true,measured:true}),/缺少本轮实测关联/)
  state.draft='请同时看第二层。'
  assert.deepEqual(await run(true),{status:'applied'})
})

test('空白使用 keep，文字或仅有附件需显式同意追加，同轮编辑后的提示不重复写入',async()=>{
  const {state,requests,run}=await setup()
  const prompt=studioGraphPrompt(graph,requestId)
  assert.deepEqual(await run(),{status:'applied'})
  state.attachmentIds.push('file')
  assert.deepEqual(await run(),{status:'occupied'})
  state.draft='已有内容'
  assert.deepEqual(await run('yes'),{status:'occupied'})
  assert.deepEqual(await run(true),{status:'applied'})
  state.draft+='\n'+prompt.replace('简图','主图')
  assert.deepEqual(await run(true),{status:'existing'})
  assert.deepEqual(requests,[{prompt,whenDraftExists:'keep'},{prompt,whenDraftExists:'append'}])
  assert.deepEqual(state.attachmentIds,['file'])
})

test('技能检查期间发生草稿变化、附件替换、取消、重建、卸载和忙碌时均不写',async()=>{
  for(const change of [f=>f.state.draftRev++,f=>f.state.draft='新文字',f=>f.state.attachmentIds[0]='another',
    f=>f.session.cancelled=true,f=>f.sessions.binding=()=>({}),f=>f.close(),f=>f.state.phase='sending',
    f=>f.api.context=()=>({sessionId:'A',workspace:'other'})]){
    const f=await setup()
    f.state.attachmentIds.push('old')
    const pending=f.run(true)
    change(f)
    await assert.rejects(pending,/变化|改变|正忙/)
    assert.deepEqual(f.requests,[])
  }
  const f=await setup()
  f.api.skillsAvailable=async()=>false
  await assert.rejects(f.run(),/技能/)
  assert.deepEqual(f.requests,[])
})

test('并发预填和原生拒绝不会误报写入',async()=>{
  const {run,state,input,requests}=await setup()
  input.requestDraftInitialization=(_,options)=>{requests.push(options);state.draft=options.prompt;return 'applied'}
  assert.deepEqual(await Promise.all([run(),run()]),[{status:'applied'},{status:'existing'}])
  assert.equal(requests.length,1)
  state.draft=''
  input.requestDraftInitialization=()=> 'preserved'
  assert.deepEqual(await run(),{status:'occupied'})
  input.requestDraftInitialization=()=> 'blocked'
  await assert.rejects(run(),/未能写入/)
})

test('图解与实测桥接绑定当前会话，核对入口、版本、图解编号和记录摘要',async()=>{
  const requests=[],ticket='ticket',model=graph.id,revision=graph.revision
  const drawing={model,revision,id:displayId,notes:[],topics:[],shapes:[]}
  const bytes=readFileSync(new URL('../verification/release/sequence-studio.json',import.meta.url))
  const {runId}=JSON.parse(bytes),location={path:`.dlstudio/${'a'.repeat(64)}/${runId}/record.json`,sha256:createHash('sha256').update(bytes).digest('hex')}
  const responses={canvasHint:{drawing},readDrawing:{drawing},restoreMeasured:location,open:location,quickRunAfter:{synthetic:true,runId}}
  const remote={commands:{execute:async(session,line)=>{
    assert.equal(session,'A')
    const request=JSON.parse(line.slice('/dlstudio '.length))
    requests.push(request)
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(responses[request.action]||{})}}}
  }},workspaceFiles:{readBytes:async()=>({ok:true,value:{data:bytes,eof:true,bytes:bytes.length}})}}
  const api=studioBridge({get:()=>remote},{sessionId:'A',workspace:'p'},new AbortController().signal,String)
  await api.canvasHint()
  assert.deepEqual(await api.readDrawing(graph,displayId),drawing)
  await api.quickArm(ticket,requestId,true);await api.quickRevoke(ticket)
  assert.equal((await api.quickRunAfter(ticket,requestId,'ai',displayId)).runId,runId)
  assert.equal((await api.restoreMeasured(graph,runId)).runId,runId)
  assert.deepEqual(requests,[{action:'canvasHint',root:'p'},
    {action:'readDrawing',root:'p',model,revision,displayId},{action:'quickArm',root:'p',ticket,requestId,trustPartial:true},
    {action:'quickRevoke',root:'p',ticket},{action:'quickRunAfter',root:'p',ticket,requestId,mode:'ai',displayId},
    {action:'open',runId},{action:'restoreMeasured',root:'p',model,revision,runId}])
  responses.canvasHint.drawingIssue={requestId,message:'静态入口已变化'}
  assert.deepEqual(await api.canvasHint(requestId),{issue:'静态入口已变化'})
  assert.deepEqual(await api.canvasHint('0'.repeat(32)),drawing)
  for(const patch of [{model:'old'},{revision:'old'},{id:'old'},{topics:null}]){
    responses.readDrawing={drawing:{...drawing,...patch}}
    await assert.rejects(api.readDrawing(graph,displayId),/不匹配/)
  }
  location.sha256='0'.repeat(64)
  await assert.rejects(api.restoreMeasured(graph,runId),/版本不符/)
  responses.quickRunAfter.synthetic=false
  await assert.rejects(api.quickRunAfter(ticket,requestId,'ai',displayId),/回执/)
})
