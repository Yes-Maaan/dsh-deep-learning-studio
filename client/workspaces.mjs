// 工作区成员可能已经切换到其他工作树。以会话实际目录作匹配，不能只看 sessionIds。
export function studioWorkspaceKey(path) {
  if (typeof path !== 'string' || !path || /[\0\r\n]/.test(path)) return ''
  const windows = /^[a-z]:[\\/]/i.test(path)
  if (!windows && (!path.startsWith('/') || path.startsWith('//'))) return ''
  const normalized = windows ? path.replaceAll('\\','/').toLowerCase() : path
  if (normalized.split('/').some(part => part === '..' || part === '.')) return ''
  return normalized.replace(/\/+$/, '') || '/'
}

export function studioWorkspaceTarget(parent,name) {
  if (!studioWorkspaceKey(parent) || typeof name !== 'string' || !/^[\p{L}\p{N}][\p{L}\p{N} ._-]{0,79}$/u.test(name) ||
      /[. ]$/.test(name) || /^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]) *(?:\.|$)/i.test(name)) return ''
  const sep = parent.includes('\\') && !parent.startsWith('/') ? '\\' : '/'
  return parent + (parent.endsWith(sep) ? '' : sep) + name
}

function studioWsLocal(item) {
  return item && !item.remote && !item.remoteWorkspace && !item.remoteMachineId && !item.isRemote && !item.machineId
}

export function studioWorkspaceSession(list,registry,id) {
  const row = list?.byId?.[id]
  const archived = registry?.archivedSessionIds
  const projection = list?.projectionsBySession?.[id]?.values
  if (!studioWsLocal(row) || row.id !== id || !id || row.parentId || row.parentSessionId || row.subagent || row.archived ||
      archived?.includes?.(id) || archived?.has?.(id) || row.projectionValues?.remoteWorkspace || projection?.remoteWorkspace) return null
  const directory = row.projectionValues?.workingDirectory ?? projection?.workingDirectory
  const path = directory?.path ?? row.cwd
  if (directory?.host || projection?.workingDirectory?.host || (directory && !studioWsLocal(directory)) || !studioWorkspaceKey(path)) return null
  return {id,path,title:row.displayTitle || row.title || id.slice(-8)}
}

export function studioWorkspaceChoices(registry,list,automatic) {
  const sessions = new Map()
  for (const id of list?.ids ?? []) {
    const session = studioWorkspaceSession(list,registry,id)
    if (!session) continue
    const key = studioWorkspaceKey(session.path)
    if (!sessions.has(key)) sessions.set(key,[])
    sessions.get(key).push(session)
  }
  const choices = []
  for (const ws of registry?.items ?? []) {
    const key = studioWorkspaceKey(ws.path)
    if (!key || !ws.workspaceId || !studioWsLocal(ws)) continue
    const members = new Set(ws.sessionIds)
    const rank = s => s.id === automatic ? 0 : members.has(s.id) ? 1 : 2
    const matches = [...(sessions.get(key) ?? [])].sort((a,b) => rank(a)-rank(b))
    choices.push({...ws,title:ws.title || ws.path,sessions:matches})
  }
  const active = studioWorkspaceSession(list,registry,automatic)
  let current = active && choices.find(ws => studioWorkspaceKey(ws.path) === studioWorkspaceKey(active.path))
  if (active && !current) {
    current = {path:active.path,title:active.path.split(/[\\/]/).filter(Boolean).pop() || active.path,sessions:[active]}
  }
  return {choices,current}
}

export function createWorkspaceHome(React,ctx,t) {
  const h = React.createElement
  const icons = {
    folder:'M3 7V5a1 1 0 0 1 1-1h5l3 3h8a1 1 0 0 1 1 1v2M3 7v12h16l3-9H6l-3 9',
    plus:'M5 12h14M12 5v14', next:'M4 12h16m-6-6 6 6-6 6',
    search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
    stack:'m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5'
  }
  const icon = (name,size=17) => h('svg',{width:size,height:size,viewBox:'0 0 24 24',fill:'none',stroke:'currentColor',
    strokeWidth:1.7,strokeLinejoin:'round',strokeLinecap:'round','aria-hidden':true},h('path',{d:icons[name]}))
  return function WorkspaceHome({registry,list,automatic,enter,offline,createProject,cancel}) {
    const {choices,current} = React.useMemo(()=>studioWorkspaceChoices(registry,list,automatic),[registry,list,automatic])
    const [query,search] = React.useState('')
    const [selected,select] = React.useState({})
    const [creating,showForm] = React.useState(false)
    const [parent,setParent] = React.useState('')
    const [name,setName] = React.useState('')
    const [busy,wait] = React.useState('')
    const [error,report] = React.useState('')
    const [created,setCreated] = React.useState(null)
    const request = React.useRef(null)
    const latest = React.useRef(registry)
    React.useLayoutEffect(()=>{ latest.current=registry },[registry])
    React.useLayoutEffect(()=>()=>{ request.current=null },[])
    const loading = list?.phase === 'pending' || registry?.phase === 'pending' || registry?.phase === 'loading'
    const disabled = Boolean(busy) || loading
    const target = studioWorkspaceTarget(parent,name)
    const needle = query.trim().toLowerCase()
    const visible = choices.filter(ws => [ws.title,ws.path,...ws.sessions.map(s=>s.title)].some(v=>v.toLowerCase().includes(needle)))
    const chosen = ws => ws.sessions.find(s=>s.id === selected[ws.workspaceId]) ?? ws.sessions[0]

    async function run(label,operation) {
      if (request.current) return
      const token = {}
      request.current=token
      const check = () => { if (request.current !== token) throw new Error(t('操作已取消')) }
      report(''); wait(t(label))
      try { await operation(check) }
      catch (reason) {
        if (request.current === token && reason?.name !== 'AbortError') report(String(reason?.message || reason))
      } finally {
        if (request.current === token) { request.current=null; wait('') }
      }
    }
    async function bind(path,check,ws,preferred,fresh=false) {
      check()
      const registered = ws?.workspaceId ? ws : await ctx.workspaces.create({path})
      check()
      const key = studioWorkspaceKey(path)
      if (!key || !studioWsLocal(registered) || !registered.workspaceId || studioWorkspaceKey(registered.path) !== key)
        throw new Error(t('登记目录与所选本地路径不一致，请重新选择。'))
      const snapshot = () => ctx.sessions.list.getSnapshot()
      const matches = studioWorkspaceChoices({items:[registered],archivedSessionIds:latest.current?.archivedSessionIds},snapshot(),automatic).choices[0]
      const sessionId = preferred || (!fresh && matches.sessions[0]?.id) || await ctx.uiWorkspace.connectWorkspace(registered.workspaceId)
      check()
      const session = studioWorkspaceSession(snapshot(),latest.current,sessionId)
      if (!session || studioWorkspaceKey(session.path) !== key) throw new Error(t('会话目录已变更或尚未同步，请重新选择工作区。'))
      return {sessionId,workspace:session.path,workspaceId:registered.workspaceId,title:registered.title || path}
    }
    const open = (ws,id,mode) => run('正在连接项目…',async check=>{
      const binding = await bind(ws.path,check,ws,id)
      check(); enter(mode ? {...binding,mode} : binding)
    })
    const pick = forParent => run('正在选择目录…',async check=>{
      const path = await ctx.uiWorkspace.pickDirectory()
      check()
      if (!path) return
      if (!studioWorkspaceKey(path)) throw new Error(t('请选择本地绝对路径。'))
      if (forParent) return setParent(path)
      const binding = await bind(path,check)
      check(); enter(binding)
    })
    function confirm() {
      if (!target || disabled) return
      run(created ? '正在连接新项目…' : '正在创建项目…',async check=>{
        let result = created
        if (!result) {
          const binding = await bind(parent,check)
          check()
          result = await createProject(binding.sessionId,name,parent)
          check()
          if (studioWorkspaceKey(result.path) !== studioWorkspaceKey(target)) throw new Error(t('创建结果与预览路径不一致，请检查目标目录。'))
          setCreated(result)
        }
        const binding = await bind(result.path,check,null,null,true)
        check(); enter({...binding,created:result})
      })
    }
    function action(label,onClick,symbol,kind='',locked=disabled) {
      return h('button',{type:'button',className:`dls-ws-btn ${kind}`,onClick,disabled:locked},symbol && icon(symbol),t(label))
    }
    const feedback = h(React.Fragment,null,
      (busy || loading) && h('div',{className:'dls-ws-status',role:'status'},h('progress',{'aria-label':busy || t('载入工作区')}),busy || t('正在载入工作区…')),
      error && h('div',{className:'dls-ws-error',role:'alert'},created && t('项目已创建，可以重试连接。'),error))
    const newProject = () => h('section',{className:'dls-ws-card dls-ws-form'},
      h('h2',null,t('新建算法项目')),
      h('div',{className:'dls-ws-line'},h('strong',null,t('父目录')),action(parent?'更换目录':'选择目录',()=>pick(true),'folder','',disabled || !!created)),
      parent && h('code',null,parent),
      h('label',null,t('项目名称'),h('input',{autoFocus:true,value:name,placeholder:t('例如 vision-lab'),disabled:disabled || !!created,onChange:e=>setName(e.target.value)})),
      name && !studioWorkspaceTarget('/',name) && h('small',{role:'alert'},t('用字母、汉字或数字开头，最多 80 个字符。可含空格、点、下划线和短横线。请避开设备名和末尾的点或空格。')),
      h('div',{className:'dls-ws-preview'},h('strong',null,t('目标目录')),h('code',null,target || t('选择父目录并填写项目名称后可预览完整路径。')),
        h('p',null,t('请选择 Git 仓库以外的父目录。新目录将初始化本地 Git 仓库，生成 PyTorch 示例模型、配置、测试、说明和研发目录。已有目录不会被覆盖。')),
        h('code',null,'实验项目.json · src/model.py · configs/studio.json · 测试/test_model.py'),
        h('p',null,t('新项目附带可修改的实验总结模板。初始化草稿由你手动发送，普通会话也能直接用 /algorithm-development。创建不会写入项目指令、提交、安装依赖或训练。')),
        h('p',null,t('本地开发和远程实验分工由技能先核对，再展示拟写内容或差异。即使开启完全访问，也须另行批准写入。'))),
      feedback,h('div',{className:'dls-ws-actions'},action(created?'重试连接':'确认创建',confirm,created?'next':'plus','dls-ws-primary',!target || disabled),
        action(created?'返回工作区':'取消',()=>{showForm(false);report('');setCreated(null);setParent('');setName('')},null,'',!!busy)))
    const row = ws => {
      const session = chosen(ws)
      return h('div',{className:'dls-ws-row',key:ws.workspaceId},
        h('button',{type:'button',className:'dls-ws-link',disabled,onClick:()=>open(ws,session?.id),title:ws.path},icon('folder',20),
          h('span',null,h('strong',null,ws.title),h('code',null,ws.path)),icon('next')),
        h('div',{className:'dls-ws-options'},ws.sessions.length ? h('select',{'aria-label':`${ws.title} · ${t('项目会话')}`,disabled,value:session.id,
          onChange:e=>select({...selected,[ws.workspaceId]:e.target.value})},ws.sessions.map(s=>h('option',{key:s.id,value:s.id},`${s.title} · ${s.id.slice(-8)}`))) : h('small',null,t('连接空白会话')),
          session && action('诊断历史',()=>open(ws,session.id,'history'),null,'dls-ws-quiet')))
    }
    return h('main',{className:'dls-ws-home'},h('div',{className:'dls-ws-content'},
      h('header',{className:'dls-ws-line'},h('div',{className:'dls-ws-heading'},icon('stack',24),t('深度学习工作台')),
        cancel && !creating && action('返回当前项目',cancel,null,'dls-ws-quiet',!!busy)),
      creating ? newProject() : h(React.Fragment,null,
        h('section',{className:'dls-ws-card dls-ws-hero'},
          h('h1',null,t('选择项目工作区')),
          h('p',null,t('打开本地模型项目，自动从源码提取结构。分析只读取文件，不执行项目代码。')),
          h('div',{className:'dls-ws-actions'},action('打开本地目录',()=>pick(false),'folder','dls-ws-primary'),action('新建项目',()=>{report('');showForm(true)},'plus')),
          current && h('button',{className:'dls-ws-link dls-ws-current',type:'button',disabled,onClick:()=>open(current,automatic),title:current.path},
            h('small',null,t('当前项目')),h('span',null,h('strong',null,current.title),h('code',null,current.path)),icon('next',20))),
        feedback,
        h('div',{className:'dls-ws-line'},h('h2',null,t('已有工作区'),' · ',visible.length),
          h('label',{className:'dls-ws-search'},icon('search'),h('input',{type:'search','aria-label':t('搜索工作区'),placeholder:t('搜索项目、路径或会话'),value:query,onChange:e=>search(e.target.value)}))),
        h('section',{className:'dls-ws-card'},visible.map(row),!visible.length && !loading && h('p',{className:'dls-ws-empty'},
          registry?.phase === 'error' || registry?.state === 'error' ? t('工作区列表加载失败，请重试或直接打开本地目录。') : needle ? t('未找到匹配的工作区。请尝试其他名称或路径。') : t('暂无本地工作区。打开目录或新建项目后，可从这里再次进入。'))),
        h('footer',{className:'dls-ws-line'},h('small',null,t('已有诊断记录？可直接离线查看。')),action('离线导入诊断记录',offline,null,'dls-ws-quiet',!!busy)))))
  }
}
