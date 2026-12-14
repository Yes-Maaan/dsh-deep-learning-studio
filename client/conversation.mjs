// 只持有本面板申请的引用。相同 ID 重新打开后也必须核对绑定对象。
export function retainStudioChat(ctx, sessionId, onReady, onFailure) {
  const ref = ctx.sessions.retain(sessionId, {source:'dlStudio', facets:{conversation:true}})
  let disposed = false
  function close() {
    if (disposed) return
    disposed = true
    ref.release()
  }
  ref.ready.then(binding => {
    if (disposed) return
    if (ref.sessionId !== sessionId || ref.binding !== binding || binding.sessionId !== sessionId ||
        ctx.sessions.binding(sessionId) !== binding || binding.session.getSnapshot().openState !== 'open' ||
        binding.session.getSnapshot().removed) {
      close()
      onFailure()
      return
    }
    onReady(ref)
  }).catch(() => {
    if (disposed) return
    close()
    onFailure()
  })
  return close
}

export function appendStudioDraft(ctx, api, ref, text) {
  const {sessionId} = api.context()
  const binding = ref?.binding
  if (!sessionId) throw new Error(api.t('请先选择项目会话。'))
  if (!binding) throw new Error(api.t('对话尚未就绪，请稍后重试。'))
  if (ref.sessionId !== sessionId || binding.sessionId !== sessionId || ctx.sessions.binding(sessionId) !== binding) {
    throw new Error(api.t('会话已变化，请重新选择引用内容。'))
  }
  const state = binding.session.getSnapshot()
  if (state.sessionId !== sessionId || state.removed || state.openState !== 'open') {
    throw new Error(api.t('会话已关闭或正在重新连接。'))
  }
  if (typeof text !== 'string' || !text.trim()) throw new Error(api.t('请先选择要引用的内容。'))
  const input = ctx.conversation.input
  const editor = input.for(binding.ctx)
  if (editor.state.getSnapshot().phase !== 'plain' || !editor.canInsertReferences()) {
    throw new Error(api.t('输入框正忙或不可编辑，请稍后重试。'))
  }
  const result = input.requestDraftInitialization(binding, {prompt:text, whenDraftExists:'append'})
  if (result !== 'applied') throw new Error(api.t('未能追加引用，原草稿已保留。'))
  return true
}

export const studioSkillPrompt='/algorithm-development 请检查当前新建算法项目的代码、配置、测试、Git 和研发目录。结合我补充的研究目标梳理需求、基线和评价方法，保留现有成果，按规范分阶段确认。不要自动安装依赖、训练、提交或推送。'

export async function prepareStudioSkill(ctx,api,reference,valid) {
  const {sessionId}=api.context()
  if(!sessionId || reference?.sessionId!==sessionId || !valid()) throw new Error('新项目会话尚未就绪。')
  const binding=reference.binding
  if(!await api.skillsAvailable()) throw new Error('新项目会话中没有可用的 algorithm-development 技能，未写入草稿。')
  if(!valid() || ctx.sessions.binding(sessionId)!==binding || api.context().sessionId!==sessionId) throw new Error('目标会话已改变，未写入草稿。')
  const editor=ctx.conversation.input.for(binding.ctx)
  if(editor.state.getSnapshot().draft?.includes(studioSkillPrompt))return true
  return appendStudioDraft(ctx,api,reference,studioSkillPrompt)
}

// Borrow only the input facade. The original main conversation owns the
// transcript, approval controls, editor, attachments and draft throughout.
export function studioChatBinding(ctx,api,tabs) {
  let active = null
  const sessionId=api.context().sessionId
  const valid=ref=>!!ref && ref===active && tabs.mounted()===sessionId
  api.appendDraft = text => appendStudioDraft(ctx,api,valid(active)?active:null,text)
  api.prepareSkill = ()=>{
    const target=active
    return prepareStudioSkill(ctx,api,target,()=>valid(target))
  }
  return {
    attach(){
      const release=retainStudioChat(ctx,sessionId,ref=>{
        if(tabs.mounted()!==sessionId)return
        active=ref
        api.onChatReady?.()
      },()=>{active=null;api.onChatFailure?.()})
      return ()=>{active=null;release()}
    }
  }
}
