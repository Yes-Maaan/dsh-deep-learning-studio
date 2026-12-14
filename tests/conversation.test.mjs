import test from 'node:test'
import assert from 'node:assert/strict'
import {appendStudioDraft, retainStudioChat,prepareStudioSkill,studioSkillPrompt} from '../client/conversation.mjs'

// 仅记录客户端服务边界的调用，不挂载 React 或 DOM。
function fixture() {
  const session = {sessionId:'A', openState:'open', removed:false}
  const binding = {sessionId:'A', ctx:{}, session:{getSnapshot:() => session}}
  const log = []
  const ref = {sessionId:'A', binding, ready:Promise.resolve(binding), release:() => log.push('release')}
  const sessions = {
    retain(id, options) { log.push([id, options]); return ref },
    binding:() => binding,
  }
  const editor = {state:{getSnapshot:() => ({phase:'plain'})}, canInsertReferences:() => true}
  const input = {
    for(scope) { assert.equal(scope, binding.ctx); return editor },
    requestDraftInitialization(target, options) { assert.equal(target, binding); log.push(options); return 'applied' },
  }
  const ctx = {sessions, conversation:{input}}
  const api = {context:() => ({sessionId:'A'}), t:message => message}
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
  api.skillsAvailable=async()=>false
  await assert.rejects(prepareStudioSkill(ctx,api,ref,ready),/没有可用/)
  api.skillsAvailable=async()=>true
  let valid=true
  const pending=prepareStudioSkill(ctx,api,ref,()=>valid)
  valid=false
  await assert.rejects(pending,/会话已改变/)
  assert.equal(log.length,0)
  assert.ok(await prepareStudioSkill(ctx,api,ref,ready))
  assert.match(studioSkillPrompt,/^\/algorithm-development\s/)
  editor.state.getSnapshot=()=>({phase:'plain',draft:studioSkillPrompt})
  assert.ok(await prepareStudioSkill(ctx,api,ref,ready))
  assert.deepEqual(log,[{prompt:studioSkillPrompt,whenDraftExists:'append'}])
})
