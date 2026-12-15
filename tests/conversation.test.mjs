import test from 'node:test'
import assert from 'node:assert/strict'
import {appendStudioDraft, retainStudioChat,prepareStudioSkill,studioSkillPrompt,studioReviewPrompt,studioChatBinding} from '../client/conversation.mjs'

// 仅记录客户端服务边界的调用，不挂载 React 或 DOM。
function fixture() {
  const session = {sessionId:'A', openState:'open', removed:false}
  const binding = {sessionId:'A', ctx:{}, session:{getSnapshot:() => session}}
  const log = []
  const ref = {sessionId:'A', binding, ready:Promise.resolve(binding), release:() => log.push('release')}
  const sessions = {
    list:{getSnapshot:()=>({byId:{A:{id:'A',cwd:'D:/lab'}}})},
    retain(id, options) { log.push([id, options]); return ref },
    binding:() => binding,
  }
  const editor = {state:{getSnapshot:() => ({phase:'plain',draft:'',attachmentIds:[]})}, canInsertReferences:() => true}
  const input = {
    for(scope) { assert.equal(scope, binding.ctx); return editor },
    requestDraftInitialization(target, options) { assert.equal(target, binding); log.push(options); return 'applied' },
  }
  const ctx = {sessions, conversation:{input}}
  const api = {context:() => ({sessionId:'A',workspace:'D:\\Lab'}), t:message => message,algorithmSkill:async()=>'bundled'}
  const open = () => retainStudioChat(ctx, 'A', value => log.push(value), () => log.push('error'))
  const append = text => appendStudioDraft(ctx, api, ref, text)
  return {session, binding, sessions, ref, editor, input, log, api, ctx, open, append}
}

test('保留独立会话引用，等待就绪，恰好释放一次', async () => {
  const {open, log, ref} = fixture()
  const close = open()
  assert.deepEqual(log, [['A', {source:'dlStudio', facets:{conversation:true}}]])
  await ref.ready
  assert.equal(log[1], ref)
  close()
  close()
  assert.deepEqual(log.slice(2), ['release'])
})

test('切换期间已卸载的会话不再发布引用', async () => {
  const {open, log, ref} = fixture()
  open()()
  await ref.ready
  assert.deepEqual(log.slice(1), ['release'])
})

test('打开失败、会话已删除或绑定过期时释放并降级', async () => {
  for (const mode of ['reject','removed','reopen']) {
    const {open, log, ref, session, sessions} = fixture()
    if (mode === 'reject') ref.ready = Promise.reject(new Error('offline'))
    if (mode === 'removed') session.removed = true
    if (mode === 'reopen') sessions.binding = () => ({...ref.binding})
    const close = open()
    await new Promise(resolve => setImmediate(resolve))
    close()
    assert.deepEqual(log.slice(1), ['release','error'])
  }
})

test('仅向精确绑定请求原生追加，保留多行内容', () => {
  const {append, log} = fixture()
  const text = '层 2\n  y = f(x)\n'
  assert.equal(append(text), true)
  assert.deepEqual(log, [{prompt:text, whenDraftExists:'append'}])
})

test('空态、空内容、会话切换、同 ID 重建及失效时不写草稿', () => {
  const {api, ctx, append, log, session, sessions, binding} = fixture()
  assert.throws(() => appendStudioDraft(ctx, api, null, 'x'), /尚未就绪/)
  assert.throws(() => append('  '), /引用/)
  for (const id of ['', 'B']) {
    api.context = () => ({sessionId:id})
    assert.throws(() => append('x'), /会话/)
  }
  api.context = () => ({sessionId:'A'})
  session.openState = 'loading'
  assert.throws(() => append('x'), /连接/)
  session.openState = 'open'
  sessions.binding = () => ({...binding})
  assert.throws(() => append('x'), /会话已变化/)
  assert.deepEqual(log, [])
})

test('命令模式、提交中和禁止编辑状态一律拒绝', () => {
  const {append, editor, log} = fixture()
  for (const phase of ['sending','adjudicating','claimed','submitting','plain']) {
    editor.state.getSnapshot = () => ({phase})
    editor.canInsertReferences = () => phase !== 'plain'
    assert.throws(() => append('x'), /不可编辑/)
  }
  assert.deepEqual(log, [])
})

test('宿主未实际应用时不报告成功', () => {
  const {append, input} = fixture()
  for (const result of ['blocked','preserved',undefined]) {
    input.requestDraftInitialization = () => result
    assert.throws(() => append('x'), /未能追加/)
  }
})

test('仅在目标会话有技能且仍在使用时预备一次技能指令，不提交或覆盖草稿',async()=>{
  const {api,ctx,ref,log,editor}=fixture()
  const ready=()=>true
  api.algorithmSkill=async()=>'missing'
  await assert.rejects(prepareStudioSkill(ctx,api,ref,ready),/没有可用/)
  api.algorithmSkill=async()=>'bundled'
  let valid=true
  const pending=prepareStudioSkill(ctx,api,ref,()=>valid)
  valid=false
  await assert.rejects(pending,/会话已改变/)
  assert.equal(log.length,0)
  assert.ok(await prepareStudioSkill(ctx,api,ref,ready))
  assert.match(studioSkillPrompt,/^\/algorithm-development\s/)
  editor.state.getSnapshot=()=>({phase:'plain',draft:studioSkillPrompt,attachmentIds:[]})
  assert.ok(await prepareStudioSkill(ctx,api,ref,ready))
  assert.deepEqual(log,[{prompt:studioSkillPrompt,whenDraftExists:'keep'}])
})

test('初始化和已有项目分工检查均要求目标技能单独批准，绝不以完全访问或创建授权代替',async()=>{
  for(const [kind,prompt] of [['create',studioSkillPrompt],['review',studioReviewPrompt]]){
    const {api,ctx,ref,log}=fixture()
    api.skillsAvailable=async name=>name==='algorithm-development'
    await prepareStudioSkill(ctx,api,ref,()=>true,kind)
    assert.deepEqual(log,[{prompt,whenDraftExists:'keep'}])
    for(const phrase of ['先只读','等效条款','拟写全文或修改差异','是否批准将以上分工规则写入该项目的项目指令？',
      '完全访问','拒绝、跳过或未明确同意均不写','重新确认','不授权上传、训练、晋升或回传','轻量结构化记录','通过评价且明确获批晋升'])assert.ok(prompt.includes(phrase),phrase)
  }
  assert.match(studioReviewPrompt,/已有算法项目.*不重建项目/)
  assert.doesNotMatch(studioReviewPrompt,/请初始化/)
})

test('连接失败后手动重试只获取一次新引用，离开后迟到的连接不能写入',async()=>{
  for(const detach of [false,true]){
    const {ctx,api,ref,log,binding}=fixture()
    let count=0,auto=0,fail=0
    const wait=Promise.withResolvers()
    ctx.sessions.retain=()=>({...ref,ready:++count===1?Promise.reject(new Error('offline')):wait.promise})
    api.onChatReady=()=>auto++;api.onChatFailure=()=>fail++;api.skillsAvailable=async()=>true
    const close=studioChatBinding(ctx,api,{mounted:()=> 'A'}).attach()
    await new Promise(resolve=>setImmediate(resolve))
    assert.equal(fail,1)
    const retry=api.prepareSkill('review')
    if(detach)close()
    wait.resolve(binding)
    if(detach)await assert.rejects(retry,/尚未就绪/)
    else {assert.equal(await retry,true);close()}
    assert.equal(auto,0);assert.equal(count,2)
    assert.equal(log.filter(x=>x==='release').length,2)
    assert.deepEqual(log.filter(x=>x?.prompt),detach?[]:[{prompt:studioReviewPrompt,whenDraftExists:'keep'}])
  }
})

test('已有文字或附件、技能加载期间改目录、宿主拒绝时没有覆盖、追加或发送',async()=>{
  for(const patch of [{draft:'保留我'},{attachmentIds:['attachment']},{phase:'busy'},{draft:studioSkillPrompt,attachmentIds:['image']}]){
    const {api,ctx,editor,ref,log}=fixture()
    api.skillsAvailable=async()=>true
    editor.state.getSnapshot=()=>({phase:'plain',draft:'',attachmentIds:[],...patch})
    await assert.rejects(prepareStudioSkill(ctx,api,ref,()=>true),/已有草稿或附件|不可编辑/)
    assert.deepEqual(log,[])
  }
  for(const change of [f=>{f.sessions.list.getSnapshot=()=>({byId:{A:{id:'A',cwd:'D:/different'}}})},
    f=>{f.session.removed=true}, f=>{f.sessions.binding=()=>({...f.binding})}]){
    const f=fixture()
    f.api.skillsAvailable=async()=>{change(f);return true}
    await assert.rejects(prepareStudioSkill(f.ctx,f.api,f.ref,()=>true,'review'),/已改变/)
    assert.equal(f.log.length,0)
  }
  const {api,ctx,ref,input}=fixture();api.skillsAvailable=async()=>true
  for(const answer of ['preserved','blocked']){
    input.requestDraftInitialization=()=>answer
    await assert.rejects(prepareStudioSkill(ctx,api,ref,()=>true),/已保留|未写入/)
  }
})
