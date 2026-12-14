// AppFrame allocates both sidebars. Split only its available centre track.
export function studioPaneWidths(total,chatWidth=460) {
  const width=Math.max(0,total), compact=width<800
  if(compact)return {compact,model:width,chat:width}
  const chat=Math.min(900,width-470,Math.max(330,Math.round(width*.44)),Math.max(330,Math.round(chatWidth)))
  return {compact,model:width-chat-6,chat}
}

export function studioNativeStyles(id,chat) {
  // No project paths or titles in CSS. Restrict the selectors to the exact
  // foreground session. Only studio-owned seats supply the screen geometry.
  const safe=String(id).replace(/[^a-zA-Z0-9_-]/gu,ch=>'\\'+ch.codePointAt(0).toString(16)+' ')
  if(!safe)return ''
  const session=`[data-conversation-content][data-conversation-variant="main"][data-conversation-session="${safe}"]`
  const wrapper=`[data-phase]:has(${session})`
  const valid=r=>r && [r.x,r.y,r.width,r.height].every(Number.isFinite) && r.width>=1 && r.height>=1
  const place=r=>{
    return `position:fixed!important;top:${r.y}px!important;left:${r.x}px!important;right:auto!important;bottom:auto!important;
      width:${r.width}px!important;height:${r.height}px!important;max-width:none!important;max-height:none!important;
      min-width:0!important;min-height:0!important;margin:0!important;transition:none!important;box-sizing:border-box!important;z-index:7!important;`
  }
  // Leave the native fullscreen layer and floating tabs alone. A zero-sized
  // seat during the first frame must never suppress the host's controls.
  return valid(chat)?`${wrapper}{${place(chat)}--dsh-conversation-column-width:${chat.width}px!important;--dsh-chat-user-width:${Math.max(160,chat.width-48)}px!important;}
    ${session}{--dsh-chat-content-width:${Math.max(160,chat.width-48)}px!important;--dsh-composer-card-max-width:${Math.max(160,chat.width-16)}px!important;}`:''
}

export function createStudioPlatform(React,ctx,t,css,tabs,BoundStudio,Boundary) {
  const h=React.createElement
  registerExperimentTabs(React,ctx,t,css,tabs)
  let snapshot=null,serial=0
  const subs=new Set()
  const watch=fn=>{subs.add(fn);return ()=>subs.delete(fn)}
  const current=()=>snapshot
  const set=next=>{snapshot=next;for(const fn of subs)fn()}
  const leave=()=>{if(snapshot?.active)set({...snapshot,active:false})}
  const home=()=>{set(null);ctx.layout.selectPanel('deep-learning-studio')}
  function enter(binding,fromPicker=false) {
    const id=binding.sessionId
    if(!id)return
    const same=snapshot?.sessionId===id && snapshot.workspace===binding.workspace && !fromPicker
    const next={...binding,serial:same?snapshot.serial:++serial,active:true}
    set(next)
    if(fromPicker && tabs.mounted()!==id)ctx.uiWorkspace.openSession(id)
  }
  function HeaderToggle({sessionId,useSessions}) {
    const ready=useSessions(values=>!!studioWorkspaceSession(values,null,sessionId))
    const target=React.useSyncExternalStore(watch,current)
    const mounted=React.useSyncExternalStore(tabs.subscribe,tabs.mounted)
    const visible=target?.active && target.sessionId===sessionId
    if(!ready || visible)return null
    const toggle=()=>{
      const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
      if(!row || tabs.mounted()!==sessionId)return
      enter({sessionId,workspace:row.path,title:row.path.split(/[\\/]/).filter(Boolean).at(-1)})
    }
    return h('button',{type:'button',onClick:toggle,'data-dls-mode-toggle':'',disabled:mounted!==sessionId,
      title:t(mounted!==sessionId?'当前会话的原生侧栏尚未就绪':'在当前会话打开深度学习平台'),style:{display:'inline-flex',alignItems:'center',gap:5,color:'inherit',fontSize:12,
        background:'transparent',whiteSpace:'nowrap',border:'1px solid var(--dsw-alias-border-l2,ButtonBorder)',borderRadius:7,padding:'4px 8px',cursor:'pointer'}},
      h('svg',{width:15,height:15,viewBox:'0 0 20 20',stroke:'currentColor',fill:'none',strokeWidth:1.5,'aria-hidden':true},
        h('rect',{x:1.5,y:2.5,width:17,height:15,rx:2}),h('path',{d:'M12 3v14M4 7h5M4 10h4M4 13h5'})),t('平台模式'))
  }
  function StudioSurface({useSessions,useWorkspaces}) {
    const state=React.useSyncExternalStore(watch,current)
    const mounted=React.useSyncExternalStore(tabs.subscribe,tabs.mounted)
    const list=useSessions(s=>s), registry=useWorkspaces(s=>s)
    const id=state?.sessionId
    const row=state && studioWorkspaceSession(list,registry,id)
    const matches=!!(state && mounted===id && row)
    const changed=matches && studioWorkspaceKey(row.path)!==studioWorkspaceKey(state.workspace)
    const sessionKey=React.useRef('')
    React.useLayoutEffect(()=>{
      if(!state){sessionKey.current='';return}
      if(matches){
        sessionKey.current=id
        if(changed)set({sessionId:id,workspace:row.path,title:row.path.split(/[\\/]/).at(-1),active:state.active,serial:++serial})
      } else if(sessionKey.current===id && (mounted || !row)) { sessionKey.current='';set(null) }
    },[id,mounted,matches,changed,row?.path])
    if(!matches || changed)return null
    return h('div',{className:'dls-platform-mount',hidden:!state.active},h('style',null,css),
      h(Boundary,{key:state.serial,exit:leave},h(BoundStudio,{binding:state,home,platform:{active:state.active,tabs,leave}})))
  }
  ctx.effect(()=>()=>{snapshot=null;subs.clear()})
  ctx.slots.inject('conversation.session.header.actions',()=>ctx.slots.register({name:'conversation.session.header.actions',id:'dlstudio-mode',order:-21},HeaderToggle))
  ctx.slots.inject('shell.overlay',()=>ctx.slots.register({name:'shell.overlay',id:'dlstudio-platform',order:12},StudioSurface))
  return {enter:binding=>enter(binding,true),leave,home}
}

export function createStudioColumns(React,api) {
  const {createElement:h,useState:state,useRef:ref,useLayoutEffect:layout}=React
  const {t,binding}=api
  function savedChatWidth(){
    try{const data=JSON.parse(localStorage.getItem('dlstudio:columns:1'));if(Number.isFinite(data?.chat))return data.chat}catch{}
    return 460
  }
  const button=(label,fn,options={})=>h('button',{type:'button',onClick:fn,...options},t(label))
  return function StudioColumns({platform,main,preview,hasPreview,forwardBusy,onModelPane}) {
    const {active,leave}=platform, session=binding.sessionId
    const [mobile,page]=state('model'),[chatWidth,size]=state(savedChatWidth)
    const [width,resize]=state(0)
    const [geometry,apply]=state(()=>studioNativeStyles(session))
    const holder=ref(null),chat=ref(null),handle=ref(null)
    const dim=studioPaneWidths(width,chatWidth),mini=dim.compact
    const showModel=!mini||mobile==='model', showChat=!mini||mobile==='chat'
    layout(()=>{
      onModelPane(active&&showModel)
      api.revealConversation=()=>{if(active&&mini)page('chat')}
      api.modelPaneActive=()=>active&&showModel
      return ()=>{delete api.revealConversation;delete api.modelPaneActive}
    },[active,mini,showModel,onModelPane])
    layout(()=>{
      if(!active)return
      const measure=()=>resize(holder.current.getBoundingClientRect().width)
      measure()
      const ro=new ResizeObserver(measure);ro.observe(holder.current)
      return ()=>ro.disconnect()
    },[active,session])
    layout(()=>{
      if(!active||!showChat)return
      const position=()=>apply(studioNativeStyles(session,chat.current.getBoundingClientRect()))
      const ro=new ResizeObserver(position)
      ro.observe(chat.current);ro.observe(holder.current)
      window.addEventListener('resize',position);position()
      return ()=>{ro.disconnect();window.removeEventListener('resize',position)}
    },[active,session,showChat,dim.model,dim.chat,hasPreview])
    layout(()=>{try{localStorage.setItem('dlstudio:columns:1',JSON.stringify({chat:chatWidth}))}catch{}},[chatWidth])
    const adjust=value=>size(studioPaneWidths(width,value).chat)
    const divider=()=>h('button',{type:'button',className:'dls-platform-divider','aria-label':t('调整会话宽度'),title:t('调整会话宽度'),
      onPointerDown:e=>{e.currentTarget.setPointerCapture(e.pointerId);handle.current={x:e.clientX,value:dim.chat}},
      onPointerMove:e=>{const d=handle.current;if(d)adjust(d.value+d.x-e.clientX)},
      onLostPointerCapture:()=>{handle.current=null},onDoubleClick:()=>size(460),
      onKeyDown:e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();adjust(dim.chat+(e.key==='ArrowLeft'?20:-20))}}})
    return h('section',{className:'dls-desktop dls-platform',ref:holder,'aria-label':t('深度学习平台模式'),'data-compact':mini},
      active && showChat && h('style',null,geometry),
      h('nav',{className:'dls-platform-nav','aria-label':t('平台视图')},
        button('会话模式',leave,{className:'dls-leave','aria-label':t('返回会话模式')}),
        h('div',{className:'dls-platform-title',title:binding.workspace},h('strong',null,binding.title||t('深度学习工作台')),h('small',null,binding.workspace)),
        button('切换工作区',api.goHome,{disabled:forwardBusy}),
        mini && button('模型',()=>page('model'),{'aria-pressed':showModel}),
        mini && button('对话',()=>page('chat'),{'aria-pressed':showChat,disabled:forwardBusy})),
      h('div',{className:'dls-platform-row'},
        h('div',{className:'dls-platform-model',hidden:!showModel},main),
        !mini&&divider(),
        h('aside',{hidden:!showChat,className:'dls-platform-chat','aria-label':t('当前会话'),style:{width:mini?'100%':dim.chat}},
          hasPreview&&h('div',{className:'dls-platform-preview'},preview),h('div',{className:'dls-native-seat',ref:chat}))))
  }
}
