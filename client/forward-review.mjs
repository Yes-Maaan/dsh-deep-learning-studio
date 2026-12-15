// Permission is a persistent DSH session setting. Trust is an explicit action
// on one specific host ticket. A settings change can only lead to preflight.
export function studioForwardStatus({preview,missing,field,pending,error,permit,debugging,early,locked},now=Date.now()){
  if(pending)return {kind:'busy',title:pending}
  if(permit)return {kind:'armed',title:'已预约一次前向',hint:'选择分析方式后运行，可在运行前撤回。',action:'撤回预约'}
  if(missing&&field==='summary')return {kind:'constraint',title:'请核对入口和输入约束',hint:missing,action:'查看约束'}
  if(missing)return {kind:'missing',title:'请补全运行设置',hint:missing,action:'定位缺项'}
  if(error)return {kind:'error',title:'暂时无法继续',hint:error,action:'查看并重试'}
  if(!preview)return {kind:'check',title:'核对运行设置',hint:'预检只检查入口、环境和输入，不执行模型。',action:'预检输入'}
  const p=preview
  if(p.mode==='read-only'||p.blockedReason==='read-only')return {kind:'readonly',title:'当前会话只读',
    hint:'只读会话不能运行项目。可在项目会话的权限菜单调整后重新检查。',action:'查看权限'}
  if(!p.allowed&&p.mode==='workspace-write'&&p.partial===true&&p.blockedReason==='partial-protection'){
    return {kind:'permission',title:'需要确认会话权限',hint:'当前仅允许写入工作区，本机只能提供部分保护。运行前需要完全访问。',action:'查看权限并继续'}
  }
  if(p.allowed!==true||p.blockedReason||typeof p.ticket!=='string'||!p.ticket||typeof p.partial!=='boolean'||
     !['workspace-write','danger-full-access'].includes(p.mode)||(p.partial&&p.mode!=='danger-full-access')){
    return {kind:'blocked',title:'当前权限不允许运行',hint:'未获得本次运行许可。请在项目会话中核对权限后重新检查。',action:'查看原因'}
  }
  if(!Number.isSafeInteger(p.expires)||p.expires<=now)return {kind:'expired',title:'预检已过期',hint:'本次未执行，请重新检查输入和权限。',action:'重新预检'}
  if(locked)return {kind:'locked',title:'有其他操作待处理',hint:'请先完成当前操作或处理新图解，再继续。',action:'返回设置'}
  const confirm=debugging?'信任并启动调试':early?'信任并预约一次':'信任并运行一次'
  return {kind:'ready',title:'预检通过，等待你确认',hint:'模型尚未执行。请核对本次运行范围和风险。',action:'查看并确认',confirm}
}

export function studioForwardApproval({event,preview,scope,live,status,visible}){
  if(!visible||event?.isTrusted!==true||event.type!=='click'||event.detail>1||status.kind!=='ready'||!preview?.allowed||preview.scope!==scope||
     live?.armed||!live?.ticket||live.ticket!==preview.ticket||studioForwardStatus({preview}).kind!=='ready')return null
  return {trustPartial:preview.partial}
}

// Do not cache authority across the two steps. Re-read the exact same model
// after a sandbox/mode change invalidated the Host's old structure and ticket.
export async function studioReviewPreflight(api,{graph,python,inputs,params,path,valid,event,preview,switched}){
  if(!valid())return null
  if(event){
    if(event.isTrusted!==true||event.type!=='click'||event.detail>1||studioForwardStatus({preview}).kind!=='permission')throw Error('请重新核对本次权限。')
    await api.changeForwardPermission(event,graph,valid)
    if(!valid())return null
    switched()
  }
  await api.recheckForward(graph,python)
  if(!valid())return null
  const next=await api.quickPreview({model:graph.id,revision:graph.revision,python:path,inputs,params})
  if(!valid()){
    if(next?.ticket)await api.quickRevoke(next.ticket).catch(()=>{})
    return null
  }
  return next
}

export function createForwardReview(React,api){
  const {createElement:h,useRef,useLayoutEffect}=React,{t}=api
  const modes={'read-only':'只读','workspace-write':'工作区可写','danger-full-access':'完全访问'}
  const button=(text,fn,props)=>h('button',{type:'button',onClick:fn,...props},t(text))
  const pair=(label,text)=>h('div',null,h('dt',null,t(label)),h('dd',null,text))
  return function ForwardReview({state,preview,project,graph,entry,path,summary,estimate,early,ai,debugging,debugHint,
                                switched,onDismiss,onRecheck,onApprove,onSourceOnly}){
    const dialog=useRef(null),back=useRef(null),body=useRef(null)
    const {kind,title,hint,confirm}=state
    const busy=kind==='busy',permission=kind==='permission',ready=kind==='ready'
    const identity=api.context().sessionId
    useLayoutEffect(()=>{
      const el=dialog.current,previous=document.activeElement
      el.showModal()
      return ()=>{el.close();if(previous?.isConnected)previous.focus?.({preventScroll:true})}
    },[])
    useLayoutEffect(()=>{
      // Never put focus on the next authority-granting button after a click.
      back.current?.focus({preventScroll:true});if(body.current)body.current.scrollTop=0
    },[kind])
    const where=entry.file?`${entry.file} · L${entry.line}`:''
    const changed=switched&&(!preview||preview.mode==='danger-full-access')
    const stage=permission?'确认会话权限':ready?debugging?'确认前向调试':early?'预约一次前向':'确认本次前向':title
    const footer=ready?button(confirm,onApprove,{key:'run',className:'dls-primary'}):
      permission?button('切换本会话为完全访问',e=>onRecheck(e),{key:'switch',className:'dls-permission-switch','data-dls-action':'forward-permission'}):
      !busy&&kind!=='locked'&&button('重新检查',()=>onRecheck(),{key:'recheck',className:'dls-primary'})
    return h('dialog',{ref:dialog,className:'dls-review-dialog','aria-label':t(stage),
      onCancel:e=>{e.preventDefault();onDismiss()},onKeyDown:e=>{e.stopPropagation();if(e.key==='F5')e.preventDefault()}},
      h('header',null,h('div',null,h('small',null,t(ai?'AI + Skill':debugging?'断点调试':'一次前向')),
        h('h2',{'aria-live':'polite'},t(stage))),button('×',onDismiss,{'aria-label':t('关闭确认窗口')})),
      h('div',{className:'dls-review-scroll',ref:body},
        changed&&h('p',{className:'dls-review-changed',role:'status'},t('已切换为完全访问。即使取消本次运行，会话权限也会保留。')),
        busy?h('progress',{'aria-label':t(title)}):!ready&&h('p',{role:'alert'},t(hint)),
        permission&&h('section',{className:'dls-review-warning'},h('strong',null,t('这会改变整个会话的权限')),
          h('p',null,t('切换后，本会话后续操作可访问工作区外的文件。默认的完全访问预设关闭常规审批提示，直到你再次更改会话权限。')),
          h('p',null,t('本步只切换权限并重新预检。下一步还需你确认运行。'))),
        ready&&h('section',{className:'dls-review-warning','data-partial':preview.partial},h('strong',null,t(preview.partial?'仅部分保护，请核对项目和入口':'只信任本次运行')),
          h('p',null,t(preview.partial?'项目代码可能读写文件或访问网络。请仅在你信任本次项目、入口和解释器时继续。':'宿主提供只读文件保护，无法保证网络隔离。请仅对可信项目继续。')),
          h('p',null,t('记录保存在项目的 .dlstudio 中，不会记住项目信任。'))),
        h('dl',null,pair('项目',project),pair('会话',`${identity?.slice(-8)||'—'} · ${t(modes[preview?.mode]||(changed?'完全访问':'待核对'))}`),
          pair('入口',`${graph.name} · ${entry.name||''} ${where}`),
          ready&&pair('解释器',path),ready&&pair('合成输入',estimate),
          ready&&pair('有效至',new Date(preview.expires).toLocaleTimeString())),
        ready&&h(React.Fragment,null,
          summary.length>3?h('details',null,h('summary',null,`${t('核对全部输入')} · ${summary.length}`),h('div',{className:'dls-review-inputs'},...summary)):
            h('div',{className:'dls-review-inputs'},...summary),
          h('p',null,t(early?'选择分析方式后，预检仍有效时运行一次。':debugging?debugHint:'运行一次，使用 CPU 单线程，最长 120 秒。')),
          ai&&h('p',null,t('成功后准备可编辑草稿。由你发送后，AI 才能依据本轮脱敏调用、形状和依赖绘图。'))),
        ['blocked','readonly'].includes(kind)&&h('p',null,t('可在项目会话输入 /permission 查看可用权限。调整后点“重新检查”，无需重填输入。')),
        preview?.summary&&!busy&&h('details',null,h('summary',null,t('完整预检信息')),h('pre',null,preview.summary))),
      h('footer',null,button(busy?'关闭':'取消',onDismiss,{ref:back}),
        !busy&&!ready&&onSourceOnly&&button('仅按源码分析',onSourceOnly),
        permission&&button('重新检查',()=>onRecheck()),footer))
  }
}
