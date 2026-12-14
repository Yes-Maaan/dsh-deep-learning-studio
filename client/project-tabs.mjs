// Observe only the foreground session. Expansion and tab selection belong to DSH.
export function createProjectTabs(React, ctx, t, workspaceSession = studioWorkspaceSession) {
  const listeners = new Set()
  let right
  const mounted = () => right?.mounted.getSnapshot() || ''
  const notify = () => { for (const fn of listeners) fn() }
  function subscribe(fn) {
    listeners.add(fn)
    return () => listeners.delete(fn)
  }
  ctx.inject(['sidebarRight'], injected => {
    const service = injected.get('sidebarRight')
    right = service
    const unsubscribe = service.mounted.subscribe(notify)
    notify()
    return () => {
      unsubscribe()
      if (right === service) { right = undefined; notify() }
    }
  })
  // Only explicit compact-page gestures can change expansion.
  function setExpanded(id, value, fullscreen = false) {
    if (!id || mounted() !== id || right.isExpanded() === value) return
    if (value && fullscreen) right.enterFullscreen()
    else right.toggleExpanded()
  }
  async function openFile(sessionId, workspace, relativePath, line, tab) {
    tab?.signal.throwIfAborted()
    if (!sessionId || mounted() !== sessionId || (tab && !tab.visible)) throw new Error(t('该会话尚未在前台挂载。'))
    const row = workspaceSession(ctx.sessions.list.getSnapshot(), null, sessionId)
    if (!row || row.path !== workspace) throw new Error(t('当前会话目录已变化，请重新加载项目资料。'))
    const path = typeof relativePath === 'string' && relativePath.replaceAll('\\', '/').replace(/^(?:\.\/)+/, '')
    if (!path || /[:\x00-\x1f]/.test(path) || path.split('/').some(part => !part || part === '.' || part === '..')) {
      throw new Error(t('请选择项目内的相对文件路径。'))
    }
    if (line != null && (!Number.isSafeInteger(line) || line < 1)) throw new Error(t('原文行号必须为正整数。'))
    const address = 'dsh-resource://file/session/' + [sessionId, ...path.split('/')].map(encodeURIComponent).join('/')
    try {
      const owner = tab ? tab.actions : right
      owner.openResource(address, { destination: 'sidebar', ...(line == null ? {} : { params: { line } }) })
    } catch (cause) { throw new Error(t('原生侧栏打开失败，请检查相应的查看器是否可用。'), { cause }) }
    if (mounted() !== sessionId || right.active()?.contentId !== address) throw new Error(t('原文预览未能打开。'))
    return true
  }
  return { mounted, subscribe, setExpanded, openFile }
}
