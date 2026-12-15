// 安装包客户端工厂。构建时在同一词法作用域内加入纯函数、连接器、组件和样式。
function studioClient(React, css, copies) {
  const h = React.createElement
  const id = 'deep-learning-studio'
  return {
    // Cordis 校验每个远程命名空间。只拿到 remote 本身并不授予访问其子服务的权限。
    inject:['slots','locale','layout','uiWorkspace','workspaces','remote','remote.commands','remote.workspaceFiles','remote.skills','sessions','conversation'],
    apply(ctx) {
      const extensions = createExtensionRegistry()
      const dictionary = Object.fromEntries(copies.map((text,index) => ['c'+index, text]))
      const keys = new Map(copies.map((text,index) => [text,'c'+index]))
      for (const language of ['zh','en']) ctx.effect(() => ctx.locale.register(id,language,dictionary))
      const translate = ctx.locale.bind(id)
      const t = text => keys.has(text) ? translate(keys.get(text)) : text
      const WorkspaceHome=createWorkspaceHome(React,ctx,t)
      const projectTabs=createProjectTabs(React,ctx,t)
      // 单独订阅可选命名空间，缺少权限插件时工作台其余功能仍可使用。
      let permissionPresets
      ctx.inject(['remote','remote.permissionPresets'],child=>{
        child.effect(()=>{
          const service=child.remote.permissionPresets
          permissionPresets=service
          return ()=>{if(permissionPresets===service)permissionPresets=undefined}
        })
      })
      const forwardServices={
        presets:()=>permissionPresets,
        current(sessionId,workspace){
          const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
          return !!row && projectTabs.mounted()===sessionId && studioWorkspaceKey(row.path)===studioWorkspaceKey(workspace)
        }
      }
      async function createProject(sessionId,name,workspace) {
        const signal=AbortSignal.timeout(45000)
        return ctx.sessions.using(sessionId,{source:'dlStudio',signal},async ref=>{
          const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
          if(!row || studioWorkspaceKey(row.path)!==studioWorkspaceKey(workspace) || ctx.sessions.binding(sessionId)!==ref.binding)
            throw new Error(t('父目录或会话发生变化，未创建项目。'))
          return studioBridge(ctx,{sessionId,workspace},signal,t).createProject(name)
        })
      }
      function Icon({size=18}) {
        return h('svg',{width:size,height:size,viewBox:'0 0 24 24',fill:'none',stroke:'currentColor',strokeWidth:1.7,strokeLinecap:'round','aria-hidden':true},
          h('path',{d:'M4 7v10M20 7v10M6 6l4 4m4 4 4 4M6 18l4-4m4-4 4-4'}),
          ...[[4,4],[4,20],[12,12],[20,4],[20,20]].map(([cx,cy])=>h('circle',{key:`${cx}-${cy}`,cx,cy,r:cx===12?3:2.2})))
      }
      function BoundStudio({binding,home,platform}) {
        const [generation,setGeneration] = React.useState(0)
        const runtime = React.useMemo(() => {
          const controller = new AbortController()
          const api = studioBridge(ctx,binding,controller.signal,t,forwardServices)
          api.extensions = extensions
          api.formulaFor = formulaFor
          api.panelBoundary = PanelBoundary
          api.binding=binding
          api.getSourceIndex=studioSourceIndex
          api.goHome=home
          api.showDiagram=(path)=>projectTabs.openFile(binding.sessionId,binding.workspace,path)
          const chat=studioChatBinding(ctx,api,projectTabs)
          return {controller,chat,Component:createWorkbench(React,api)}
        },[generation])
        React.useEffect(() => {
          if (runtime.controller.signal.aborted) setGeneration(v => v+1)
          return () => runtime.controller.abort()
        },[runtime])
        React.useEffect(()=>{
          if(platform?.active)return runtime.chat.attach()
        },[runtime,platform?.active])
        return h(runtime.Component,{platform})
      }
      function ProjectPanel({useSessions,useWorkspaces}) {
        const list = useSessions(state => state)
        const registry=useWorkspaces(state=>state)
        const automatic = selectedSession(list)?.sessionId ?? ''
        const [offline,setOffline]=React.useState(false)
        return h('section',{className:'dls-frame'},h('style',null,css),
          !offline && h(WorkspaceHome,{registry,list,automatic,enter:platformMode.enter,createProject,offline:()=>setOffline(true)}),
          offline && h('div',{className:'dls-current-project'},h(BoundStudio,{binding:{sessionId:'',workspace:'',mode:'diagnostic'},home:()=>setOffline(false)})))
      }
      // 首屏故障在工作台内处理，避免宿主隐藏整个插槽。
      class PanelBoundary extends React.Component {
        constructor(props) { super(props); this.state={failure:null} }
        static getDerivedStateFromError(error) {
          const detail=String(error?.message||'无法创建视图').replace(/[\r\n]/g,' ').slice(0,180)
          return {failure:detail}
        }
        render() {
          if (!this.state.failure) return this.props.children
          return h('section',{role:'alert',className:'dls-platform-failure',style:{padding:28}},
            h('h2',null,t('工作台暂时无法显示')),
            h('p',null,`Studio · ${this.state.failure}`),
            h('button',{type:'button',onClick:()=>this.setState({failure:null})},t('重试打开')),
            h('button',{type:'button',onClick:this.props.exit || (()=>{platformMode.leave();ctx.get('layout')?.selectPanel(null)})},t('返回会话')))
        }
      }
      const platformMode=createStudioPlatform(React,ctx,t,css,projectTabs,BoundStudio,PanelBoundary)
      function Panel({useSessions,useWorkspaces}) {
        return h(PanelBoundary,null,h(ProjectPanel,{useSessions,useWorkspaces}))
      }
      ctx.slots.inject('main',() => ctx.slots.register({name:'main',key:id},Panel))
      ctx.slots.inject('sidebar.panellist',() => ctx.slots.register({name:'sidebar.panellist',id,order:26,label:()=>t('深度学习工作台')},Icon))
    }
  }
}
