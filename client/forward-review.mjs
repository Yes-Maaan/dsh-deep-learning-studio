// Keep the DSH permission menu accessible. Only a valid ticket opens the
// single-run confirmation automatically. The plugin never changes permissions.
export function studioForwardStatus({preview,missing,field,pending,error,permit,debugging,early,locked},now=Date.now()){
  if(pending)return {kind:'busy',title:pending}
  if(permit)return {kind:'armed',title:'已预约一次前向',hint:'选择分析方式后运行，可在运行前撤回。',action:'撤回预约'}
  if(missing&&field==='summary')return {kind:'constraint',title:'请核对入口和输入约束',hint:missing,action:'查看约束'}
  if(missing)return {kind:'missing',title:'请补全运行设置',hint:missing,action:'定位缺项'}
  if(error)return {kind:'error',title:'暂时无法继续',hint:error,action:'查看并重试'}
  if(!preview)return {kind:'check',title:'核对运行设置',hint:'预检只检查入口、环境和输入，不执行模型。',action:'预检输入'}
  const p=preview
  const manual={manual:true,action:'重新检查'}
  if(p.mode==='read-only'||p.blockedReason==='read-only')return {...manual,kind:'readonly',title:'当前会话只读',
    hint:p.partial?'本机仅提供部分保护。若信任该项目，请在 DSH 当前项目会话的“权限”菜单中手动选择“完全访问”，再回来点“重新检查”。':
      '请在 DSH 当前项目会话的“权限”菜单中手动选择“工作区可写”，再回来点“重新检查”。'}
  if(!p.allowed&&p.mode==='workspace-write'&&p.partial===true&&p.blockedReason==='partial-protection'){
    return {...manual,kind:'permission',title:'请手动切换会话权限',hint:'本机仅提供部分保护。若信任该项目，请在 DSH 当前项目会话的“权限”菜单中手动选择“完全访问”，再回来点“重新检查”。'}
  }
  if(p.allowed!==true||p.blockedReason||typeof p.ticket!=='string'||!p.ticket||typeof p.partial!=='boolean'||
     !['workspace-write','danger-full-access'].includes(p.mode)||(p.partial&&p.mode!=='danger-full-access')){
    return {...manual,kind:'blocked',title:'当前权限不允许运行',hint:'请在 DSH 当前项目会话中手动核对权限，调整后回来点“重新检查”。'}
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

// A manual mode change invalidates the host structure. Re-read the same model
// before checking the retained inputs, without reusing any previous ticket.
export async function studioReviewPreflight(api,{graph,python,inputs,params,path,valid}){
  if(!valid())return null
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
                                onDismiss,onRecheck,onApprove,onSourceOnly}){
    const dialog=useRef(null),back=useRef(null),body=useRef(null)
    const {kind,title,hint,confirm}=state
    const busy=kind==='busy',ready=kind==='ready'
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
    const stage=ready?debugging?'确认前向调试':early?'预约一次前向':'确认本次前向':title
    const footer=ready?button(confirm,onApprove,{key:'run',className:'dls-primary'}):
      !busy&&kind!=='locked'&&button('重新检查',()=>onRecheck(),{key:'recheck',className:'dls-primary'})
    return h('dialog',{ref:dialog,className:'dls-review-dialog','aria-label':t(stage),
      onCancel:e=>{e.preventDefault();onDismiss()},onKeyDown:e=>{e.stopPropagation();if(e.key==='F5')e.preventDefault()}},
      h('header',null,h('div',null,h('small',null,t(ai?'AI + Skill':debugging?'断点调试':'一次前向')),
        h('h2',{'aria-live':'polite'},t(stage))),button('×',onDismiss,{'aria-label':t('关闭确认窗口')})),
      h('div',{className:'dls-review-scroll',ref:body},
        busy?h('progress',{'aria-label':t(title)}):!ready&&h('p',{role:'alert'},t(hint)),
        ready&&h('section',{className:'dls-review-warning','data-partial':preview.partial},h('strong',null,t(preview.partial?'仅部分保护，请核对项目和入口':'只信任本次运行')),
          h('p',null,t(preview.partial?'项目代码可能读写文件或访问网络。请仅在你信任本次项目、入口和解释器时继续。':'宿主提供只读文件保护，无法保证网络隔离。请仅对可信项目继续。')),
          h('p',null,t('记录保存在项目的 .dlstudio 中，不会记住项目信任。'))),
        h('dl',null,pair('项目',project),pair('会话',`${identity?.slice(-8)||'—'} · ${t(modes[preview?.mode]||'待核对')}`),
          pair('入口',`${graph.name} · ${entry.name||''} ${where}`),
          ready&&pair('解释器',path),ready&&pair('合成输入',estimate),
          ready&&pair('有效至',new Date(preview.expires).toLocaleTimeString())),
        ready&&h(React.Fragment,null,
          summary.length>3?h('details',null,h('summary',null,`${t('核对全部输入')} · ${summary.length}`),h('div',{className:'dls-review-inputs'},...summary)):
            h('div',{className:'dls-review-inputs'},...summary),
          h('p',null,t(early?'选择分析方式后，预检仍有效时运行一次。':debugging?debugHint:'运行一次，使用 CPU 单线程，最长 120 秒。')),
          ai&&h('p',null,t('成功后准备可编辑草稿。由你发送后，AI 才能依据本轮脱敏调用、形状和依赖绘图。'))),
        preview?.summary&&!busy&&h('details',null,h('summary',null,t('完整预检信息')),h('pre',null,preview.summary))),
      h('footer',null,button(busy?'关闭':'取消',onDismiss,{ref:back}),
        !busy&&!ready&&onSourceOnly&&button('仅按源码分析',onSourceOnly),footer))
  }
}
