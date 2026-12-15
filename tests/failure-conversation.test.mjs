import test from 'node:test'
import assert from 'node:assert/strict'
import {studioChatBinding} from '../client/conversation.mjs'

const text='请排查本次诊断。\n保留这一行。'
const id='1'.repeat(32)
const accepted={ok:true,value:{accepted:true}}
async function mockChat(){
  const calls=[],drafts=[],echoes=[]
  const row={id:'A',cwd:'/project'}
  const state={sessionId:'A',openState:'open',removed:false}
  const draft={phase:'plain',draft:'已有文字',attachmentIds:['file'],draftRev:7}
  const session={sessionId:'A',getSnapshot:()=>state,
    beginSubmission(options){echoes.push(options);return {requestId:'native',abandon(){state.abandoned=true}}},
    prompt(...args){calls.push(args);return Promise.resolve(accepted)}}
  const binding={sessionId:'A',session,ctx:{}}
  const ref={sessionId:'A',binding,ready:Promise.resolve(binding),release(){}}
  const sessions={retain:()=>ref,binding:()=>binding,list:{getSnapshot:()=>({byId:{A:row}})}}
  const input={for:()=>({state:{getSnapshot:()=>draft},canInsertReferences:()=>true}),
    requestDraftInitialization(target,options){drafts.push({target,options});return 'applied'}}
  const api={context:()=>({sessionId:'A',workspace:'/project'})},tabs={mounted:()=> 'A'}
  const close=studioChatBinding({sessions,conversation:{input}},api,tabs).attach()
  await ref.ready
  const run=(action='send',options={})=>api.forwardHelp({text,id,action,event:{isTrusted:true,type:'click'},valid:()=>true,...options})
  return {calls,drafts,echoes,state,session,run,draft,input,row,close,sessions,tabs,binding}
}

test('单次点击只排队预览文本，使用原生请求编号，不读取或操作输入框',async()=>{
  const {calls,echoes,run,input,draft}=await mockChat()
  input.for=()=>{throw Error('forbidden')}
  assert.deepEqual(calls,[])
  const event={nativeEvent:{isTrusted:true,type:'click'}}
  assert.deepEqual(await run('send',{event}),{status:'accepted'})
  assert.equal(echoes.length,1)
  assert.deepEqual(echoes[0],{text,attachments:[],mode:'queue',onAccept:echoes[0].onAccept})
  assert.equal(calls[0][2] instanceof AbortSignal,true)
  assert.deepEqual(calls[0],[[{type:'text',text}],'queue',calls[0][2],'native'])
  assert.equal(draft.draft,'已有文字')
  assert.deepEqual(draft.attachmentIds,['file'])
  await assert.rejects(run())
  await assert.rejects(run('send',{event,id:'2'.repeat(32)}))
  assert.equal(calls.length,1)
})

test('非本人点击、轮次无效、视图切换、目录变化、同编号重建及关闭均零提交',async()=>{
  const chat=await mockChat()
  for(const options of [{event:null},{event:{isTrusted:false,type:'click'}},{event:{isTrusted:true,type:'focus'}},
    {event:{isTrusted:true,type:'click',detail:2}},{valid:()=>false},{valid:async()=>true},{id:'bad'},{text:'/command'},{text:text.repeat(400)}]){
    await assert.rejects(chat.run('send',options))
  }
  for(const change of [c=>c.tabs.mounted=()=> 'B',c=>c.row.projectionValues={workingDirectory:{path:'/other'}},
    c=>c.sessions.binding=()=>({...c.binding}),c=>c.session.sessionId='B',c=>c.state.removed=true,c=>c.state.openState='loading',c=>c.close()]){
    const c=await mockChat()
    change(c)
    await assert.rejects(c.run())
    await assert.rejects(c.run('draft'))
    assert.equal(c.echoes.length+c.drafts.length,0)
  }
  assert.equal(chat.echoes.length,0)
})

test('登记回显期间切换目录会放弃未发送的回显，拒绝同步重入',async()=>{
  const {session,state,row,run,calls}=await mockChat()
  const begin=session.beginSubmission
  let nested
  session.beginSubmission=options=>{nested=run();row.cwd='/other';return begin(options)}
  await assert.rejects(run())
  await assert.rejects(nested)
  assert.equal(state.abandoned,true)
  assert.equal(calls.length,0)
})

test('双击不重发，先到的收件箱准入回调可独立确认，关闭后不报告成功',async()=>{
  for(const closed of [false,true]){
    const {run,session,close,echoes}=await mockChat()
    const rpc=Promise.withResolvers()
    session.prompt=()=>rpc.promise
    const sending=run()
    await assert.rejects(run())
    if(closed)close()
    echoes[0].onAccept()
    assert.deepEqual(await sending,{status:closed?'unknown':'accepted'})
    rpc.reject(new Error('late'))
    assert.equal(echoes.length,1)
  }
})

test('超时只取消本次等待，迟到准入不会解锁重复提交',async t=>{
  t.mock.timers.enable({apis:['setTimeout']})
  const {session,run,state,echoes}=await mockChat()
  const rpc=Promise.withResolvers()
  let signal
  session.prompt=(_parts,_mode,s)=>{signal=s;return rpc.promise}
  const sending=run()
  t.mock.timers.tick(30001)
  assert.deepEqual(await sending,{status:'unknown'})
  assert.equal(signal.aborted,true)
  assert.equal(state.abandoned,undefined)
  rpc.resolve(accepted)
  echoes[0].onAccept()
  await assert.rejects(run())
  assert.equal(echoes.length,1)
})

test('明确拒绝使用固定提示，传输异常及模糊回执均不误报成功',async()=>{
  const c=await mockChat()
  c.session.prompt=async()=>({ok:false,error:{code:'session/agent-busy',message:'secret'}})
  await assert.rejects(c.run(),{message:'当前会话拒绝接收求助，请检查会话状态。'})
  assert.equal(c.echoes.length,1)
  for(const prompt of [()=>{throw Error('secret')},async()=>{throw Error('secret')},async()=>({ok:true}),async()=>({ok:false,error:{code:'timeout'}})]){
    const {run,session,echoes}=await mockChat()
    session.prompt=prompt
    assert.deepEqual(await run(),{status:'unknown'})
    await assert.rejects(run())
    assert.equal(echoes.length,1)
  }
})

test('已有文字或附件须确认追加，修改后重新确认，预览去重，全程不发送',async()=>{
  for(const field of ['draft','attachmentIds']){
    const {draft,run,drafts,echoes,binding}=await mockChat()
    draft[field]=field==='draft'?'':[]
    assert.deepEqual(await run('draft'),{status:'occupied'})
    draft.draftRev++
    assert.deepEqual(await run('append'),{status:'occupied'})
    assert.equal(drafts.length,0)
    assert.deepEqual(await run('append'),{status:'applied'})
    assert.deepEqual(drafts,[{target:binding,options:{prompt:text,whenDraftExists:'append'}}])
    draft.draft+='\n'+text
    assert.deepEqual(await run('draft'),{status:'existing'})
    assert.equal(drafts.length,1)
    assert.equal(echoes.length,0)
  }
})

test('空草稿只允许保留式初始化，输入框不可编辑时不写入',async()=>{
  const {draft,run,drafts,echoes}=await mockChat()
  Object.assign(draft,{draft:'',attachmentIds:[]})
  assert.deepEqual(await run('draft'),{status:'applied'})
  assert.deepEqual(drafts[0].options,{prompt:text,whenDraftExists:'keep'})
  draft.phase='submitting'
  await assert.rejects(run('draft'))
  assert.equal(drafts.length,1)
  assert.equal(echoes.length,0)
})

test('登记和写入接口抛出的原始错误不进入提示',async()=>{
  const {session,input,run,calls}=await mockChat()
  const fail=()=>{throw Error('private info')}
  session.beginSubmission=fail
  input.for=fail
  await assert.rejects(run(),{message:'无法准备求助消息，请核对当前会话。'})
  await assert.rejects(run('draft'),{message:'无法写入求助草稿，请核对当前会话输入框。'})
  assert.equal(calls.length,0)
})
