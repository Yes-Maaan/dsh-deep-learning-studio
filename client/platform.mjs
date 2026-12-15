import { studioWorkspaceKey, studioWorkspaceSession } from './workspaces.mjs'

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

// Retain only a local directory key for each opted-in conversation. An actual
// workspace binding, including a new-project receipt, belongs to one mount.
export function studioPlatformModes(){
  const preferred=new Map()
  let snapshot=null,serial=0,pending=null
  const subs=new Set()
  const watch=fn=>{subs.add(fn);return ()=>subs.delete(fn)}
  const current=()=>snapshot
  function set(next){
    if(next===snapshot)return
    snapshot=next
    for(const fn of subs)fn()
  }
  function enter(binding,previous=''){
    const key=studioWorkspaceKey(binding.workspace)
    if(!binding.sessionId||!key)return
    pending={binding,key,previous,detached:false}
    set({sessionId:binding.sessionId,workspace:binding.workspace,pending:true})
  }
  function leave(){
    if(!snapshot)return
    preferred.delete(snapshot.sessionId)
    pending=null
    set(null)
  }
  function suspend(){pending=null;set(null)}
  function sync(mounted,list,registry,panel){
    // A picker can request B before DSH has unmounted A. It must not briefly
    // restore A or deliver B's initialization request to an intervening C.
    if(pending&&!mounted)pending.detached=true
    if(pending&&mounted&&mounted!==pending.binding.sessionId&&(mounted!==pending.previous||pending.detached))pending=null
    if(pending&&panel!=null&&panel!=='deep-learning-studio')pending=null
    const ready=list?.phase==='ready'&&!!registry&&!['pending','loading','error'].includes(registry.phase)
    if(!ready){
      // Do not consume a new-project request or re-create a background view
      // before the archive list is known. Keep an already verified live view.
      if(!pending&&(mounted!==snapshot?.sessionId||panel!=null||!studioWorkspaceSession(list,registry,mounted)))set(null)
      return
    }
    const members=list.ids?new Set(list.ids):null
    const local=id=>(!members||members.has(id))&&studioWorkspaceSession(list,registry,id)
    for(const [id,key] of preferred){
      const row=local(id)
      if(!row||studioWorkspaceKey(row.path)!==key)preferred.delete(id)
    }
    if(pending&&!local(pending.binding.sessionId))pending=null
    if(pending && (panel!=null||!mounted||mounted!==pending.binding.sessionId))return
    const row=mounted&&local(mounted)
    if(panel!=null||!row){if(!pending)set(null);return}
    const key=studioWorkspaceKey(row.path)
    if(pending){
      const request=pending
      pending=null
      if(request.key!==key){preferred.delete(mounted);set(null);return}
      preferred.set(mounted,key)
      set({...request.binding,workspace:row.path,active:true,serial:++serial})
      return
    }
    if(preferred.get(mounted)!==key){set(null);return}
    if(snapshot?.sessionId===mounted&&snapshot.workspace===row.path&&snapshot.active)return
    set({sessionId:mounted,workspace:row.path,title:row.path.split(/[\\/]/).filter(Boolean).at(-1)||row.path,active:true,serial:++serial})
  }
  return {watch,current,enter,leave,suspend,sync,dispose(){pending=null;snapshot=null;preferred.clear();subs.clear()}}
}

export function createStudioPlatform(React,ctx,t,css,tabs,BoundStudio,Boundary) {
  const h=React.createElement
  registerExperimentTabs(React,ctx,t,css,tabs)
  const {watch,current,enter,leave,suspend,sync,dispose}=studioPlatformModes()
  const home=()=>{suspend();ctx.layout.selectPanel('deep-learning-studio')}
  function HeaderToggle({sessionId,useSessions}) {
    const ready=useSessions(values=>!!studioWorkspaceSession(values,null,sessionId))
    const target=React.useSyncExternalStore(watch,current)
    const mounted=React.useSyncExternalStore(tabs.subscribe,tabs.mounted)
    const visible=target?.active && target.sessionId===sessionId
    if(!ready || visible)return null
    const toggle=()=>{
      const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
      if(!row || tabs.mounted()!==sessionId)return
      enter({sessionId,workspace:row.path,title:row.path.split(/[\\/]/).filter(Boolean).at(-1)},sessionId)
    }
    return h('button',{type:'button',onClick:toggle,'data-dls-mode-toggle':'',disabled:mounted!==sessionId,
      title:t(mounted!==sessionId?'当前会话的原生侧栏尚未就绪':'在当前会话打开深度学习平台'),style:{display:'inline-flex',alignItems:'center',gap:5,color:'inherit',fontSize:12,
        background:'transparent',whiteSpace:'nowrap',border:'1px solid var(--dsw-alias-border-l2,ButtonBorder)',borderRadius:7,padding:'4px 8px',cursor:'pointer'}},
      h('svg',{width:15,height:15,viewBox:'0 0 20 20',stroke:'currentColor',fill:'none',strokeWidth:1.5,'aria-hidden':true},
        h('rect',{x:1.5,y:2.5,width:17,height:15,rx:2}),h('path',{d:'M12 3v14M4 7h5M4 10h4M4 13h5'})),t('平台模式'))
  }
  function StudioSurface({useSessions,useWorkspaces,usePanelInfo}) {
    const state=React.useSyncExternalStore(watch,current)
    const mounted=React.useSyncExternalStore(tabs.subscribe,tabs.mounted)
    const list=useSessions(s=>s), registry=useWorkspaces(s=>s)
    const panel=usePanelInfo(s=>s.activePanelId)
    const id=state?.sessionId
    const row=state?.active && studioWorkspaceSession(list,registry,id)
    React.useLayoutEffect(()=>{
      sync(mounted,list,registry,panel)
    },[state,mounted,list,registry,panel])
    if(panel!=null||!row||mounted!==id||row.path!==state.workspace)return null
    return h('div',{className:'dls-platform-mount'},h('style',null,css),
      h(Boundary,{key:state.serial,exit:leave},h(BoundStudio,{binding:state,home,platform:{active:state.active,tabs,leave}})))
  }
  ctx.effect(()=>dispose)
  ctx.slots.inject('conversation.session.header.actions',()=>ctx.slots.register({name:'conversation.session.header.actions',id:'dlstudio-mode',order:-21},HeaderToggle))
  ctx.slots.inject('shell.overlay',()=>ctx.slots.register({name:'shell.overlay',id:'dlstudio-platform',order:12},StudioSurface))
  return {enter(binding){
    const mounted=tabs.mounted()
    enter(binding,mounted)
    if(mounted!==binding.sessionId)ctx.uiWorkspace.openSession(binding.sessionId)
    else ctx.layout.selectPanel(null)
  },leave,home}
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
