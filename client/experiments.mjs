// Only the bridge reads bytes. Each document must match the host's SHA-256.
export async function dlsExperimentExcerpts(index, checkedRead, signal) {
  const roots = {plan:'实验资料/', experiment:'报告/实验/', engineering:'报告/工程/', spec:'specs/'}
  if (!Array.isArray(index?.items) || index.items.length > 64) throw new Error('实验资料索引无效。')
  const items = []
  for (const row of index.items) {
    signal.throwIfAborted()
    if (!Object.hasOwn(roots, row.kind) || !row.path.startsWith(roots[row.kind]) || !/\.md$/i.test(row.path) ||
        row.path.split('/').some(part => !part || /^[.~]|[:\\\x00-\x1f]|模板|template|\.env|凭据|密码|密钥|原始数据|credential|secret|password|token/i.test(part))) throw new Error('实验资料路径无效。')
    if (!row.line) { items.push(row); continue }
    try {
      const text = await checkedRead(row)
      const source = text.split(/\r?\n/)[row.line - 1]
      if (!source || !Number.isInteger(row.end) || row.end < 1 || row.end > source.length) throw new Error()
      const quote = source.slice(0,row.end).trim()
      const clipped=row.end<source.trimEnd().length || Array.from(quote).length>160
      items.push({...row, excerpt:Array.from(quote).slice(0,160).join(''),clipped})
    } catch {
      signal.throwIfAborted()
      items.push({...row, stale:true})
    }
  }
  signal.throwIfAborted()
  return {items,partial:index.partial}
}

export function registerExperimentTabs(React, ctx, t, css, tabs, workspaceSession = studioWorkspaceSession, bridge = studioBridge) {
  const h = React.createElement
  const name = 'sidebar.right.pane.tab'
  // The client ships a single stylesheet. Only mount this component's rules
  // inside the native page, including when the studio itself is closed.
  const styles = css.match(/\/\* dls-experiment-start \*\/([\s\S]*?)\/\* dls-experiment-end \*\//)?.[1] || ''
  const Experiments = createExperiments(React, t)
  const pages = [['plans', '实验计划'], ['reports', '报告与结论']]
  for (const [index, [page, label]] of pages.entries()) {
    const kind = `dlstudio-${page}`, id = `deep-learning-studio/${page}`
    const title = () => t(label)
    function Body({sessionId, useSessions, useWorkspaces, useTabInfo}) {
      const {tab} = useTabInfo()
      const registry = useWorkspaces(state => state)
      const workspace = useSessions(list => workspaceSession(list, registry, sessionId)?.path)
      const mounted = React.useSyncExternalStore(tabs.subscribe, tabs.mounted)
      if (!tab.visible || tab.signal.aborted || mounted !== sessionId) return null
      if (!workspace) return h('p', {role:'status'}, t('请在本地项目会话中查看实验资料。'))
      const binding = {sessionId, workspace}
      return h('div', {className:'dls-exp-page'}, h('style', null, styles), h(Experiments, {
        key:JSON.stringify([sessionId, workspace, tab.id, tab.navigation.revision]),
        page, tab,
        load:signal => bridge(ctx, binding, signal, t).experiments(),
        openFile:(path,line) => tabs.openFile(sessionId, workspace, path, line, tab),
      }))
    }
    ctx.inject(['sidebarRightTabs','slots'], scope => {
      const registry = scope.get('sidebarRightTabs')
      if (registry.get(kind)) return
      scope.effect(() => registry.register({id, kind, title, guide:[{id:page, order:80+index, title}]}))
      scope.slots.inject(name, () => scope.slots.register({name, key:id}, Body))
    })
  }
}

export function createExperiments(React,t) {
  const h = React.createElement
  const types = {plan:'实验计划',spec:'规范计划',experiment:'实验报告',engineering:'工程报告'}
  const sections = {conclusion:'结论原文',summary:'原文摘要',progress:'进度'}
  return function Experiments({page,tab,load,openFile}) {
    const [result,setResult] = React.useState(null)
    const [revision,refresh] = React.useState(0)
    const [query,setQuery] = React.useState('')
    const [problem,setProblem] = React.useState('')
    React.useEffect(() => {
      const request = new AbortController()
      const signal = AbortSignal.any([request.signal, tab.signal])
      setResult(null)
      setProblem('')
      Promise.resolve().then(() => { signal.throwIfAborted(); return load(signal) }).then(data => {
        if (!signal.aborted) setResult(data)
      }, () => { if (!signal.aborted) setResult({failed:true}) })
      return () => request.abort()
    }, [revision,tab.signal])
    React.useEffect(() => tab.actions.bindCommands({refresh:() => refresh(v=>v+1)}), [tab.actions])
    async function open(row,line) {
      setProblem('')
      try {
        if (await openFile(row.path,line) === false) throw new Error()
      } catch { setProblem(t('无法打开原文，请检查会话和文件位置后刷新。')) }
    }
    const plans = page === 'plans', kinds = plans ? ['plan','spec'] : ['experiment','engineering']
    const rows = result?.items || []
    const key = query.trim().toLowerCase()
    const groups = kinds.map(kind => rows.filter(r => r.kind === kind &&
      (!key || [r.topic,r.title,r.path,r.excerpt].some(value => value?.toLowerCase().includes(key)))))
    const count = groups.flat().length
    const card = row => {
      const related = rows.filter(other => other.topic === row.topic && other.path !== row.path &&
        ['plan','experiment'].includes(row.kind) && ['plan','experiment'].includes(other.kind))
      const locate = (target,line,label,cls) => h('button',{type:'button',className:cls,key:target.path+cls,
        title:target.path+(line ? ` · L${line}` : ''),onClick:()=>open(target,line)},label)
      return h('article',{key:row.path},
        row.topic !== row.title && h('div',{className:'dls-exp-topic'},row.topic),
        locate(row,row.stale ? undefined : row.titleLine,row.title,'dls-exp-title'),
        row.stale ? h('p',{role:'status'},t('文件已变化或不可读，请刷新后核对原文。')) : row.excerpt &&
          h('div',{className:'dls-exp-quote','data-kind':row.section},
            locate(row,row.line,`${t(sections[row.section])}  ·  L${row.line}`,'dls-exp-line'),
            h('div',null,row.excerpt,row.clipped ? t('…（摘录未完，点此行号核对原文）') : null)),
        !plans && !row.stale && row.section!=='conclusion' && h('p',null,t('未找到单列结论，可打开原文核对。')),
        locate(row,undefined,row.path,'dls-exp-path'),
        related.length > 0 && h('div',{className:'dls-exp-related'},...related.map(other =>
          locate(other,other.stale ? undefined : other.titleLine,`${t(types[other.kind])}  ·  ${other.path.split('/').at(-1)}`,'dls-exp-link'))))
    }
    return h('section',{className:'dls-experiments','aria-label':t(plans ? '实验计划' : '报告与结论')},
      h('div',{className:'dls-exp-tools'},
        h('input',{type:'search',value:query,placeholder:t('搜索主题、标题或摘录'),'aria-label':t('搜索主题、标题或摘录'),onChange:e=>setQuery(e.target.value)}),
        h('button',{type:'button',onClick:()=>refresh(v=>v+1),disabled:!result},t('刷新'))),
      problem && h('p',{role:'alert'},problem),
      result?.partial && h('p',{role:'status'},t('部分目录或文档超出读取范围或不可访问。')),
      !result ? h('p',{role:'status'},t('正在核对实验资料…')) : result.failed ?
        h('p',{role:'alert'},t('无法读取实验资料，请确认当前工作区后刷新。')) :
        !count ? h('div',{role:'status'},
          h('p',null,t(result.partial?'已扫描范围内暂无匹配资料。':key?'未找到匹配资料。':plans?'未找到实验计划或规范计划。':'未找到实验或工程报告。')),
          !key&&h('p',null,t(plans?'检查“实验资料”及其一级主题目录中的计划文档，也会列出 specs 下的规范计划。':'检查“报告/实验”及其一级主题目录，还有“报告/工程”目录下的 Markdown 文档。'))):
          groups.map((group,i) => group.length > 0 && h('div',{key:kinds[i]},
            h('h3',null,t(types[kinds[i]]),h('span',null,group.length)),...group.map(card))))
  }
}
