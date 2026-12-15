function createWorkbench(React, api) {
  const { createElement: h, useState: state, useMemo: memo, useEffect: effect, useRef: ref } = React
  const t = text => api.t?.(text) || text
  const div = (name, ...children) => h('div', { className: 'dls-' + name }, ...children)
  const hint = text => h('p', { className: 'dls-hint' }, text)
  const btn = (text, onClick, props = {}) => h('button', { type: 'button', onClick, ...props }, t(text))
  const tabs = (labels, value, select) => div('tabs', labels.map(label => btn(label, () => select(label), { key: label, 'aria-pressed': label === value })))
  const fmt = n => n == null ? '—' : typeof n !== 'number' ? String(n) : Number.isInteger(n) ? n.toLocaleString() : String(+n.toPrecision(6))
  const kv = rows => h('dl', null, rows.map(([key, value]) => h('div', { key }, h('dt', null, t(key)), h('dd', null, value ?? '—'))))
  const pretty = value => typeof value === 'string' ? value : JSON.stringify(value, null, 2)
  const label = key => t(({ completed: '已完成', partial: '部分记录', failed: '失败', skipped: '已跳过', enter: '进入', exit: '退出', error: '异常', exact: '精确', sampled: '抽样', missing: '未采集' })[key] || key || '未知')
  const title = m => m?.path || m?.type || t('未登记模块')
  const bad = s => s && (s.nan > 0 || s.posInf > 0 || s.negInf > 0)
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value))
  const shorten = (text, n) => text.length > n ? '…' + text.slice(1 - n) : text
  const Source = createCodeViewer(React,api)
  const Formula = createFormula(React,api)
  const Architecture = createArchitecture(React,api,Formula)
  const ReplayOverview=createStudioOverview(React,api)
  const {ProjectModels,DiagramExport}=createProjectViews(React,api,{Tree,Architecture,Source,Resize})
  const StudioColumns=createStudioColumns(React,api)
  function indexRecord(r) {
    const modules = new Map(), paths = new Map(), calls = new Map(), markers = []
    for (const item of r.modules) {
      const m = { ...item, instances: [] }
      modules.set(m.id, m)
      for (const path of new Set([m.path, ...(m.aliases || [])])) paths.set(path, m)
    }
    const branches = new Set()
    for (const path of paths.keys()) if (path) branches.add(path.split('.').slice(0, -1).join('.'))
    r.events.forEach((event, i) => {
      const id = event.callId
      if (!calls.has(id)) {
        const m = modules.get(event.moduleId)
        const c = { id, m, first: i, parent: event.parentCallId, occurrence: event.occurrence, up: [], down: [] }
        calls.set(id, c)
        m?.instances.push(c)
      }
      const c = calls.get(id)
      if (event.kind !== 'enter') c.end = i
      if (event.inputs) c.inputs = event.inputs
      if (event.kind === 'enter' && Array.isArray(event.parameters)) c.parameters = studioParameterRows(event.parameters)
      if (event.outputs) c.outputs = event.outputs
      if (event.source) c.source = event.source
      if (event.error) c.error = event.error
      if (event.kind === 'error' || [event.inputs, event.outputs].some(list => list?.some(x => bad(x.stats)))) {
        c.alert = true
        markers.push(i)
      }
    })
    for (const { from, to } of r.edges) {
      if (!calls.has(from) || !calls.has(to)) continue
      calls.get(from).down.push(to)
      calls.get(to).up.push(from)
    }
    const actual = Array.from(calls.values(), c => ({ id: c.id, name: title(c.m), detail: `#${c.id} · ${c.m?.type || '?'}`, alert: c.alert }))
    const symbolic = (r.graph?.nodes || []).map(n => ({ id: n.id, name: String(n.target || n.id), detail: n.op, node: n }))
    return { modules, paths, branches, calls, markers, actual, symbolic }
  }

  // Only supplied edges enter the layout. Ordering disconnected nodes never creates a dependency.
  function layout(page, edges) {
    const nodes = page.map(n => ({ ...n, rank: 0, pending: 0, next: [] }))
    const byId = new Map(nodes.map(n => [n.id, n])), lines = []
    for (const edge of edges) {
      const a = byId.get(edge.from), b = byId.get(edge.to)
      if (!a || !b) continue
      a.next.push(b)
      b.pending++
      lines.push([a, b])
    }
    const queue = nodes.filter(n => !n.pending)
    for (const a of queue) for (const b of a.next) {
      b.rank = Math.max(b.rank, a.rank + 1)
      if (!--b.pending) queue.push(b)
    }
    const rows = []
    for (const n of nodes) (rows[n.rank] ||= []).push(n)
    const width = Math.max(1, ...rows.map(row => row?.length || 0)) * 198 + 32
    rows.forEach((row, y) => row.forEach((n, x) => {
      n.x = width / 2 + (x - (row.length - 1) / 2) * 198
      n.y = 24 + y * 106
    }))
    return { nodes, lines, width, height: rows.length * 106 + 8 }
  }

  function Graph({ nodes, edges, selected, choose, reason }) {
    const [query, search] = state(''), [page, turn] = state(0), [view, move] = state({ x: 0, y: 0, z: 1 })
    const canvas = ref(null), drag = ref(null), arrow = 'dls-arrow-' + React.useId().replace(/[^\w-]/g, '')
    const matches = memo(() => nodes.filter(n => `${n.name} ${n.detail} ${n.id}`.toLowerCase().includes(query.trim().toLowerCase())), [nodes, query])
    const size = 40, last = Math.max(0, Math.ceil(matches.length / size) - 1), p = Math.min(page, last)
    const scene = memo(() => layout(matches.slice(p * size, p * size + size), edges), [p, matches, edges])
    function fit(all) {
      if (!canvas.current) return
      const { clientWidth: w, clientHeight: h } = canvas.current
      const z = all ? Math.min(1.35, w / scene.width, h / scene.height) : Math.max(.72, Math.min(1, w / scene.width))
      move({ x: (w - scene.width * z) / 2, y: Math.max(0, (h - scene.height * z) / 2), z })
    }
    function zoom(factor, x = canvas.current.clientWidth / 2, y = canvas.current.clientHeight / 2) {
      move(v => {
        const z = clamp(v.z * factor, .015, 4)
        return { x: x - (x - v.x) * z / v.z, y: y - (y - v.y) * z / v.z, z }
      })
    }
    effect(() => {
      const el = canvas.current
      function wheel(e) {
        e.preventDefault()
        const box = el.getBoundingClientRect()
        zoom(e.deltaY > 0 ? .87 : 1.15, e.clientX - box.left, e.clientY - box.top)
      }
      el.addEventListener('wheel', wheel, { passive: false })
      return () => el.removeEventListener('wheel', wheel)
    }, [])
    effect(() => { fit(false) }, [scene])
    effect(() => {
      const n = scene.nodes.find(item => item.id === selected)
      if (!n || !canvas.current) return
      const { clientWidth: w, clientHeight: h } = canvas.current
      move(v => {
        const x = v.x + n.x * v.z, y = v.y + (n.y + 28) * v.z
        if (x >= 90 * v.z && x <= w - 90 * v.z && y >= 28 * v.z && y <= h - 28 * v.z - 48) return v
        return { ...v, x: w / 2 - n.x * v.z, y: (h - 42) / 2 - (n.y + 28) * v.z }
      })
    }, [selected, scene])
    effect(() => {
      const i = matches.findIndex(n => n.id === selected)
      if (i >= 0) turn(Math.floor(i / size))
    }, [selected])
    function locate() {
      const i = nodes.findIndex(n => n.id === selected)
      if (i < 0) return
      search('')
      turn(Math.floor(i / size))
      const node = layout(nodes.slice(i - i % size, i - i % size + size), edges).nodes[i % size]
      return node
    }
    const [focus, center] = state(null)
    effect(() => {
      if (!focus) return
      move({ x: canvas.current.clientWidth / 2 - focus.x, y: canvas.current.clientHeight / 2 - focus.y - 28, z: 1 })
      center(null)
    }, [focus])
    return div('graph', div('tools',
      h('input', { type: 'search', placeholder: t('搜索节点'), 'aria-label': t('搜索节点'), value: query, onChange: e => { search(e.target.value); turn(0) } }),
      btn('上一页', () => turn(p - 1), { disabled: !p }), `${p + 1}/${last + 1}`, btn('下一页', () => turn(p + 1), { disabled: p === last })),
    div('canvas', h('svg', { ref: canvas, width: '100%', height: '100%', tabIndex: 0, 'aria-label': t('依赖图，方向键平移，加减键缩放'),
      onPointerDown(e) {
        if (e.button !== 0 || e.target.closest('[role=button]')) return
        e.currentTarget.setPointerCapture(e.pointerId)
        drag.current = [e.clientX - view.x, e.clientY - view.y]
      },
      onPointerMove(e) { if (drag.current) move({ ...view, x: e.clientX - drag.current[0], y: e.clientY - drag.current[1] }) },
      onLostPointerCapture() { drag.current = null },
      onKeyDown(e) {
        const delta = { ArrowUp: [0, 45], ArrowDown: [0, -45], ArrowLeft: [45, 0], ArrowRight: [-45, 0] }[e.key]
        if (delta) { e.preventDefault(); move({ ...view, x: view.x + delta[0], y: view.y + delta[1] }) }
        if (e.key === '+' || e.key === '-') zoom(e.key === '+' ? 1.2 : 1 / 1.2)
      } },
      h('defs', null, h('marker', { id: arrow, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' }, h('path', { d: 'M0 0L10 5L0 10Z', fill: 'context-stroke' }))),
      h('g', { transform: `translate(${view.x} ${view.y}) scale(${view.z})` },
        scene.lines.map(([a, b], i) => h('path', { key: i, className: 'dls-edge', 'data-lit': a.id === selected || b.id === selected, markerEnd: `url(#${arrow})`, d: `M${a.x} ${a.y + 56} C${a.x} ${a.y + 91} ${b.x} ${b.y - 35} ${b.x} ${b.y}` })),
        scene.nodes.map(n => h('g', { key: n.id, transform: `translate(${n.x - 90} ${n.y})`, className: 'dls-node', role: 'button', tabIndex: 0, 'aria-pressed': selected === n.id, 'data-alert': !!n.alert,
          onClick: () => choose(n), onKeyDown(e) { if (['Enter', ' '].includes(e.key)) { e.preventDefault(); choose(n) } } },
        h('title', null, `${n.alert ? '异常 · ' : ''}${n.name} · ${n.detail}`), h('rect', { width: 180, height: 56, rx: 9 }),
        h('text', { x: 13, y: 22 }, n.alert ? `! ${shorten(n.name,16)}` : shorten(n.name, 19)), h('text', { x: 13, y: 41 }, shorten(n.detail, 23))))),
    ), !scene.nodes.length && div('empty', nodes.length ? t('没有匹配的节点') : reason,
      !!query && btn('清除筛选并定位',()=>{search('');turn(0);if(selected!=null)center(locate())})),
    !!scene.nodes.length && div('zoom', btn('−', () => zoom(.8), { title: t('缩小') }), `${Math.round(view.z * 100)}%`, btn('+', () => zoom(1.25), { title: t('放大') }), btn('适配', () => fit(true)), btn('定位', () => center(locate()), { disabled: selected == null }))),
    hint(`${t('本页节点')} ${scene.nodes.length} / ${matches.length} · ${t('页内边')} ${scene.lines.length} / ${edges.length} · ${t('仅连接可见节点，拖动平移，滚轮缩放')}`))
  }

  function Tree({ ix, current, select, scopeId }) {
    const scope=memo(()=>studioTreeScope(ix,scopeId),[ix,scopeId])
    const [query, search] = state(''), [fold, collapse] = state(()=>new Set([...ix.branches].filter(Boolean))), [limit, more] = state(100)
    effect(()=>{search('');more(100)},[scopeId])
    effect(()=>{
      if(!current?.path)return
      collapse(old=>{
        const next=new Set(old)
        let path=current.path
        while(path){path=path.split('.').slice(0,-1).join('.');next.delete(path)}
        return next.size===old.size?old:next
      })
    },[current])
    const rows = memo(() => {
      const q = query.trim().toLowerCase()
      return Array.from(ix.paths).filter(([path, m]) => {
        if(scope && (!scope.members.has(m) || m.path!==path))return false
        if(scope?.root===m)return true
        if (q) return `${path} ${m.type}`.toLowerCase().includes(q)
        while (path) {
          path = path.split('.').slice(0, -1).join('.')
          if(scope && path===scope.root?.path)break
          if(scope && !scope.members.has(ix.paths.get(path)))continue
          if (fold.has(path)) return false
        }
        return true
      })
    }, [ix, query, fold,scope])
    return div('tree', div('tools', h('strong', null, t('模块层级')), fmt(scope?.members.size??ix.modules.size), btn('折叠', () => collapse(new Set(ix.branches)), { disabled: !!query }), btn('展开', () => collapse(new Set()), { disabled: !!query })),
      h('input', { type: 'search', value: query, placeholder: t('筛选路径或类型'), 'aria-label': t('筛选路径或类型'), onChange: e => { search(e.target.value); more(100) } }),
      div('scroll', rows.slice(0, limit).map(([path, m]) => {
        const depth = Math.max(0,(path ? path.split('.').length : 0)-(scope?.root?.path?.split('.').filter(Boolean).length || 0))
        return h('div', { key: path, className: 'dls-row', style: { paddingInlineStart: query ? 0 : Math.min(depth, 8) * 11 }, 'data-active': current === m },
          ix.branches.has(path) && !query && scope?.root!==m ? btn(fold.has(path) ? '›' : '⌄', () => {
            const next = new Set(fold)
            if (next.has(path)) next.delete(path); else next.add(path)
            collapse(next)
          }, { 'aria-expanded': !fold.has(path), 'aria-label': path || m.type }) : h('span', { className: 'dls-indent' }),
          h('button', { type: 'button', onClick: () => select(m,scope), title: `${ix.static?'#'+m.id+' · ':''}${path} · ${m.type}` }, h('span', null, (query ? path : path.split('.').pop()) || m.type), h('small', null, ix.static ? (m.layers>1?`${m.layers}×`:m.layerNumber||'') : scope?m.instances.filter(c=>scope.calls.has(c.id)).length:m.calls ?? '—')))
      }), !rows.length && hint(t('没有可显示的模块')), rows.length > limit && btn('加载更多', () => more(limit + 100))), hint(t(ix.static?'按源码定义展开 · 未运行项目':'按实例去重 · 右侧为记录调用数')))
  }

  function tensors(name, list) {
    return div('group', h('strong', null, t(name)), !list?.length && hint(t(list ? '无张量' : '未采集，需重新诊断')),
      list?.map((x, i) => {
        const s = x.stats || {}
        return h('details', { key: i, open: i === 0 || !!bad(s), className: 'dls-tensor' },
          h('summary', null, x.path, ' · ', `[${x.shape?.join(' × ') ?? '?'}]`, bad(s) && h('b', null, ' !')),
          hint(`${x.dtype} · ${x.device} · ${label(s.mode || 'missing')} ${fmt(s.sampled)} / ${fmt(s.total)}`),
          s.total === 0 ? hint(t('空张量')) : s.mode !== 'missing' && s.mode && div('stats',
            kv([['最小值', fmt(s.min)], ['最大值', fmt(s.max)], ['均值', fmt(s.mean)], ['标准差', fmt(s.std)], ['有限值', fmt(s.finite)], ['NaN', fmt(s.nan)], ['+Inf', fmt(s.posInf)], ['−Inf', fmt(s.negInf)]]),
            s.finite === 0 && hint(t('观测范围内无有限值')), s.constant === true && hint(t('观测范围内有限值相同'))),
          x.slice ? h('details', null, h('summary', null, `${t('本地切片，起点')} ${x.slice.start}`), h('pre', null, pretty(x.slice.values))) : hint(t('无可用切片')))
      }))
  }

  function Trace({ record, ix, cursor, go }) {
    const [page, turn] = state(Math.floor(Math.max(0, cursor) / 50))
    effect(() => { if (cursor >= 0) turn(Math.floor(cursor / 50)) }, [cursor])
    const start = page * 50, events = record.events
    if (!events.length) return hint(t('没有调用事件，可检查采集范围和运行错误'))
    return div('trace', div('tools', btn('上一页', () => turn(page - 1), { disabled: !page }), `${start + 1}–${Math.min(events.length, start + 50)} / ${events.length}`,
      btn('下一页', () => turn(page + 1), { disabled: start + 50 >= events.length })),
      div('scroll', events.slice(start, start + 50).map((e, i) => {
        const c = ix.calls.get(e.callId)
        let depth = 0, parent = c.parent
        while (parent && depth < 8) { depth++; parent = ix.calls.get(parent)?.parent }
        return h('button', { key: i, type: 'button', 'aria-pressed': cursor === start + i, onClick: () => go(start + i),
          ref: el => { if (el && cursor === start + i) el.scrollIntoView?.({ block: 'nearest' }) } },
        h('small', null, e.seq), label(e.kind), h('span', { style: { paddingInlineStart: 10 * depth } }, title(c.m)), `#${e.callId}`, ix.markers.includes(start + i) && h('b', null, '!'))
      })))
  }

  function Compare({ base, record, pin, pinnedCall, call }) {
    const diff = memo(() => base && api.compare(base, record), [base, record])
    const reference = memo(() => base && indexRecord(base), [base])
    const matches = reference && call ? Array.from(reference.calls.values()).filter(c => c.m.path === call.m.path &&
      c.m.type === call.m.type && c.occurrence === call.occurrence) : []
    return div('scroll', div('group', h('strong', null, t('记录对照')), hint(t('固定当前记录后，打开历史、导入另一份记录或重新诊断。')),
      div('tools', btn('设为对照记录', () => pin(record)), base && btn('清除对照', () => pin(null))),
      diff && div('group', kv([['基准', base.runId], ['当前', record.runId], ['输入摘要', !base.inputDigest || !record.inputDigest ? t('无法确认') : base.inputDigest === record.inputDigest ? t('一致') : t('不同')]]),
        div(diff.comparable ? 'ok' : 'warn', t(diff.comparable ? '满足记录对照条件' : '条件不足，不能直接比较结果')),
        diff.changes.length ? h('ul', null, diff.changes.map((x, i) => h('li', { key: i }, x))) : hint(t('已检查项未发现变化'))),
      base && call && div('group',h('strong', null,t('跨运行调用对照')),
        hint(`${title(call.m)} · ${t('第')} ${call.occurrence} ${t('次调用，按路径、类型及次序对齐')}`),
        matches.length !== 1 ? hint(t('没有唯一对应的基准调用，不推测匹配。')) :
          div('pair',[matches[0],call].map((c,i)=>h('section',{key:i},h('strong',null,`${t(i?'当前':'基准')} #${c.id}`),tensors('输入',c.inputs),tensors('输出',c.outputs))))),
      h('strong', null, t('同次运行的调用对照')), hint(t('在属性栏固定一次调用，再定位其他调用。')),
      pinnedCall && call && div('pair', [pinnedCall, call].map((c, i) => h('section', { key: i }, h('strong', null, `${t(i ? '当前' : '固定')} #${c.id} · ${title(c.m)}`), tensors('输入', c.inputs), tensors('输出', c.outputs))))))
  }

  function Resize({ side, set }) {
    const origin = ref(null), sign = side === 'left' ? 1 : -1
    return h('button', { className: 'dls-grip', type: 'button', 'aria-label': t(side === 'left' ? '调整层级栏宽度' : '调整属性栏宽度'),
      onPointerDown(e) { e.currentTarget.setPointerCapture(e.pointerId); origin.current = e.clientX },
      onPointerMove(e) {
        if (origin.current == null) return
        const dx = (e.clientX - origin.current) * sign
        origin.current = e.clientX
        set(w => clamp(w + dx, 190, 520))
      }, onLostPointerCapture() { origin.current = null },
      onKeyDown(e) { if (['ArrowLeft', 'ArrowRight'].includes(e.key)) set(w => clamp(w + (e.key === 'ArrowLeft' ? -16 : 16) * sign, 190, 520)) }
    })
  }

  function SingleGrant({record,call,execute,busy}) {
    const [fields,setFields]=state(null), input=ref(null)
    return h('details',null,h('summary',null,t('单独授权小张量原值')),
      hint(t('仅适用于刚接入的可信记录。选择同一原始诊断文件在本地核对，默认不开放任何原值。仅完整采集、至多 128 个有限值的根输入或本次输出可选。')),
      h('input',{type:'file',hidden:true,ref:input,accept:'.json',onChange:e=>{
        const file=e.target.files?.[0];e.target.value=''
        setFields(null)
        if(file) execute('核对原始记录',async()=>setFields(await api.previewFields(record,call.id,file)))
      }}),
      btn('选择原始记录预览',()=>input.current.click(),{disabled:!!busy}),
      fields && !fields.length && hint(t('没有可授权的完整小张量。未保存、超限或部分切片无法共享。')),
      fields?.map(item=>h('section',{key:`${item.kind}-${item.index}`},
        h('pre',null,pretty(item)),
        hint(t('授权后，本会话下一次调用工具时将把所示数值写入会话并交给所选 AI。授权限本次调用，采集或接入五分钟后过期，已发送内容无法收回。')),
        btn(item.kind==='input'?'仅授权这份原始输入一次':'仅授权此完整输出张量一次',()=>execute('授权所选字段',async()=>{
          const notice=await api.grant(record,item);setFields(null);return notice
        }),{disabled:!!busy}))))
  }

  function Domains({record,execute}) {
    const [rev,refresh] = state(0), input=ref(null)
    const reg=api.extensions, project=record.projectId
    const details=memo(()=>reg.describe(record),[record,rev])
    const change=fn=>execute('更新扩展',async()=>{await fn();refresh(x=>x+1)})
    return div('group',h('strong',null,t('项目扩展')),
      hint(t('导入可信的维度声明，再为当前项目启用。仅在本次工作台使用，按模型根输入输出及形状匹配，不解释隐藏通道。')),
      h('input',{type:'file',ref:input,hidden:true,accept:'.json',onChange:e=>{
        const file=e.target.files?.[0]; e.target.value=''
        if(file) change(async()=>{
          if(file.size>65536) throw new Error(t('扩展声明过大'))
          reg.register(JSON.parse(await file.text()))
        })
      }}),btn('导入扩展声明',()=>input.current.click()),
      reg.list(project).map(item=>h('section',{key:item.id},h('strong',null,`${item.title} · ${item.version}`),hint(item.dataset),
        div('tools',btn(item.active?'停用':'启用',()=>change(()=>reg.toggle(project,item.id,!item.active))),
          btn('移除声明',()=>change(()=>reg.remove(item.id)))))),
      details.map(d=>h('section',{key:`${d.id}-${d.side}-${d.index}`},hint(`${d.id} · ${t(d.side==='inputs'?'输入':'输出')} ${d.index+1}`),
        d.available?kv(d.axes.map((a,i)=>[`${i+1} ${a.name}`,a.labels?.join(' · ')||a.size])):hint(t('形状不符或没有对应证据，未应用标签。')))))
  }

  function Review({ record: r, trusted, busy, execute, base, pin, shared, setShared, setReference, visible, embedded=false }) {
    const ix = memo(() => indexRecord(r), [r])
    const overview=memo(()=>studioReplayOverview(r,ix),[r,ix])
    const [group,showGroup]=state(null),[entry,drill]=state(null)
    const [cursor, seek] = state(()=>r.status==='failed'&&ix.markers.length?ix.markers[0]:r.events.length?0:-1), [module, pick] = state(r.modules[0]?.id)
    const [fx, symbol] = state(null), [page, navigate] = state(overview?'简图':'详细数据流'), [graph, mode] = state('实际传递')
    const [inspector, inspect] = state('属性'), [pinned, fix] = state(null), [marks, mark] = state([])
    const [left, sizeLeft] = state(206), [right, sizeRight] = state(286), [tree, toggleTree] = state(!embedded), [detail, toggleDetail] = state(false)
    const events = r.events, event = events[cursor], call = ix.calls.get(event?.callId), m = call?.m || ix.modules.get(module)
    const symbolic = graph === 'FX 符号', active = page === '依赖图' && symbolic ? fx : null
    const summary = memo(() => inspector === '会话引用' && !active && call ? api.summary(r, call.id) : null, [inspector, active, call, r])
    const next = ix.markers.find(i => i > cursor), bookmark = marks.find(i => i > cursor) ?? marks[0]
    const [focusKey, setFocus] = state(0)
    const [scopeId,setScopeId]=state(null)
    const selectCode = React.useCallback(snippet => setReference(studioCodeReference(r,snippet)),[r,setReference])
    function chooseCall(id) {
      const target=ix.calls.get(id)
      if (!target) return
      go(target.first)
    }
    function switchPage(value) {
      symbol(null); navigate(value)
      if(value==='详细数据流' && page==='简图')drill(group)
      if(value==='源码') setReference(null)
      else if (call) setReference(studioModuleReference(r,call,api.summary))
    }
    function goIssue(i) {
      if (!events[i]) return
      navigate('依赖图'); mode('实际传递'); inspect('属性'); toggleDetail(true)
      setFocus(k=>k+1); go(i)
    }
    function go(i) {
      if (!events[i]) return
      seek(i); symbol(null)
      setReference(studioModuleReference(r,ix.calls.get(events[i].callId),api.summary))
      if (page === '依赖图') mode('实际传递')
    }
    function select(item,scope) {
      symbol(null); pick(item.id); inspect('属性'); toggleDetail(true);setReference(null)
      const hits=scope?item.instances.filter(c=>scope.calls.has(c.id)):item.instances
      if (hits.length === 1) go(hits[0].first)
      else seek(-1)
    }
    const links = (text, ids) => div('tools', h('small', null, t(text)), ids.length ? ids.map((id, i) => btn(`#${id}`, () => go(ix.calls.get(id)?.first), { key: i })) : '—')
    function properties() {
      if (active) {
        const match = active.op === 'call_module' && ix.paths.get(active.target)
        return div('group', kv([['符号节点', active.id], ['操作', active.op], ['目标', active.target]]), hint(t('符号节点不能证明本次输入经过此处。')),
          match && btn('按注册路径查看模块', () => { mode('实际传递'); select(match) }))
      }
      return div('group', m && div('group', h('strong', null, title(m)), kv([['模块类型', m.type], ['注册路径', m.path || t('根模块')], ['别名', m.aliases?.filter(x => x !== m.path).join(' · ') || '—'], ['直接参数', fmt(m.directParams)], ['子树去重', fmt(m.params)], ['可训练', fmt(m.trainable)], ['调用次数', fmt(m.calls)]]),
        m.instances.length > 1 && h('select', { value: call?.id ?? '', 'aria-label': t('选择具体调用'), onChange: e => go(ix.calls.get(Number(e.target.value))?.first) },
          h('option', { value: '', disabled: true }, t('多次调用，请选择')), m.instances.map(c => h('option', { key: c.id, value: c.id }, `#${c.id} · ${t('次序')} ${c.occurrence}`))),
        btn('查看源码', () => switchPage('源码'))),
      !call ? hint(t(m?.instances.length ? '请指定调用以查看张量。' : '本次记录未覆盖该模块。')) : div('group',
        div('tools', h('strong', null, `${t('调用')} #${call.id}`), btn(pinned === call ? '取消固定' : '固定调用', () => fix(pinned === call ? null : call)), pinned && btn('对照', () => navigate('对照'))),
        call.error && div('warn', call.error), call.end == null && hint(t('未记录退出事件')),
        ix.markers.includes(cursor) && div('warn',`${t('异常事件')} #${event.seq} · ${label(event.kind)} · ${t('仅表示已观测范围')}`),
        links('父调用', call.parent ? [call.parent] : []), links('已知上游', call.up), links('已知下游', call.down),
        call.parameters?.length>0 && div('group',h('strong',null,t('实测参数')),archParameters(call).map((label,i)=>h('code',{key:i},label))),
        tensors('输入', call.inputs), tensors('输出', call.outputs), hint(t('显示整次调用的已有证据。推理未采集梯度。'))))
    }
    function panel() {
      if (inspector === '属性') return properties()
      if (inspector === '扩展') return h(Domains,{record:r,execute})
      if (inspector === '会话引用') return div('group', h('strong', null, t('脱敏预览')), summary ? h('pre', null, summary) : hint(t('请选择一条实际调用事件。')),
        hint(t(trusted ? '绑定后，当前会话工具可读取该选区。移动游标不会自动更换绑定。' : '仅限预览，需打开当前会话中的记录才能绑定。')),
        hint(shared ? `${t('已授权')} ${shared.runId.slice(0,12)} · #${shared.callId}` : t('暂无已核实的授权选区')),
        trusted && summary && shared?.runId===r.runId && shared.callId===call.id && h(SingleGrant,{record:r,call,execute,busy}),
        div('tools', btn('绑定选区', () => execute('绑定选区', async () => {
          setShared(null)
          const text = await api.share(r, call.id)
          setShared({runId:r.runId,callId:call.id}); return text
        }), { disabled: !trusted || !summary || !!busy, className: 'dls-primary' }),
          btn('撤销选区', () => execute('撤销选区', async () => { const notice=await api.revoke(); setShared(null); return notice }), { disabled: !api.context().connected || !!busy }),
          btn('返回会话', () => execute('返回会话', () => api.chat()), { disabled: !api.context().connected || !!busy })))
      return div('group', kv([['项目', r.projectId], ['记录', r.runId], ['时间', r.createdAt], ['种子', r.seed], ['代码', r.source?.codeDigest], ['配置', r.source?.configDigest], ['权重文件', r.source?.weightsDigest], ['参数与缓冲区', r.source?.stateDigest], ['输入', r.inputDigest], ['输出', r.outputDigest]]),
        hint(t('当前工作区与记录的版本一致性尚未确认。源码需逐文件核验。')), h('strong', null, t('环境与采集预算')), h('pre', null, pretty({ environment: r.environment, capture: r.capture })),
        h('strong', null, t('覆盖与限制')), hint(t('函数式操作和直接调用 forward 可能缺失。仅显示能确认的依赖。')),
        r.error && div('warn', r.error), r.warnings?.map((w, i) => h('p', { key: i }, w)), r.graph?.reason && hint(r.graph.reason))
    }
    function content() {
      if (page === '轨迹') return h(Trace, { record: r, ix, cursor, go })
      if (page === '源码') return h(Source, { record: r, ix, m, call, go, select, trusted, onSelection:selectCode })
      if (page === '对照') return h(Compare, { record: r, base, pin, pinnedCall: pinned, call })
      return div('plot', div('tools', tabs(['实际传递', 'FX 符号'], graph, value => { symbol(null); mode(value) }), symbolic && label(r.graph?.status)),
        hint(symbolic ? r.graph?.reason || t('独立符号追踪，分支受追踪条件限制。') : t('本次输入 · 仅显示已证实的张量传递，空白表示关系未知。')),
        h(Graph, { key: graph + focusKey, nodes: symbolic ? ix.symbolic : ix.actual, edges: symbolic ? r.graph?.edges || [] : r.edges,
          selected: symbolic ? fx?.id : call?.id, reason: t(symbolic ? '无符号节点，可切换到实际传递或轨迹' : '未记录调用，请检查记录状态'),
          choose(n) { toggleDetail(true); inspect('属性'); if (symbolic) {symbol(n.node);setReference(null)} else go(ix.calls.get(n.id).first) } }))
    }
    const jump = call?.end == null ? null : call.end + 1
    return div('review', div('bar', btn('层级', () => toggleTree(!tree), { 'aria-pressed': tree }),
      tabs([...(overview?['简图']:[]),'详细数据流','依赖图', '轨迹', '源码', '对照'], page, switchPage),
      btn('检查器', () => toggleDetail(!detail), { 'aria-pressed': detail })),
      h('div', { className: 'dls-panes', style: { '--dls-left': left + 'px', '--dls-right': right + 'px' } },
        tree && h(Tree, { ix, current: m, select,scopeId:page==='详细数据流'?scopeId:page==='简图'?group:null }), tree && h(Resize, { side: 'left', set: sizeLeft }),
        div('center',page==='简图'&&overview&&h('div',{className:'dls-model-stage'},h(api.panelBoundary,{key:'summary'},h(ReplayOverview,{
            graph:overview.graph,measuredFlow:overview.flow,topic:0,scopeId:group,onScope:showGroup,selected:call?.id,
            select:chooseCall,active:visible,onSource:id=>{chooseCall(id);navigate('源码');setReference(null)},
            onDetail:id=>{chooseCall(id);drill(ix.calls.get(id)?.parent?id:null);navigate('详细数据流')}}))),
          page==='详细数据流'&&h('div',{className:'dls-model-stage'},h(api.panelBoundary,{key:'detail'},h(Architecture,{record:r,ix,
            initialScope:entry,selected:call?.id??null,select:chooseCall,onScope:setScopeId,onSource:()=>switchPage('源码'),active:visible}))),
          !['简图','详细数据流'].includes(page)&&h(api.panelBoundary,{key:page},content())), detail && h(Resize, { side: 'right', set: sizeRight }),
        detail && div('inspector', tabs(['属性', '会话引用', '记录','扩展'], inspector, inspect), h('div', { className: 'dls-scroll', key: `${inspector}/${cursor}/${m?.id}/${active?.id}` }, panel()))),
      div('playback', div('tools', h('strong', null, t('回放')), `${cursor + 1} / ${events.length}`,
        h('input', { type: 'range', min: 0, max: Math.max(0, events.length - 1), value: Math.max(0, cursor), disabled: !events.length, 'aria-label': t('回放事件'), onChange: e => go(Number(e.target.value)) }),
        event && h('code', null, `#${event.callId} · ${label(event.kind)} · ${shorten(title(m), 30)}`)),
      div('tools', btn('上一步', () => go(cursor - 1), { disabled: cursor <= 0 }), btn('下一步', () => go(cursor + 1), { disabled: !events[cursor + 1] }),
        btn('进入子调用', () => go(cursor + 1), { disabled: !call || events[cursor + 1]?.parentCallId !== call.id || events[cursor + 1]?.kind !== 'enter' }),
        btn('跳过调用', () => go(jump), { disabled: !events[jump] }),
        btn(marks.includes(cursor) ? '移除标记' : '标记', () => mark(marks.includes(cursor) ? marks.filter(i => i !== cursor) : [...marks, cursor].sort((a,b) => a-b)), { disabled: !event }),
        btn('下一标记', () => go(bookmark), { disabled: bookmark == null }),
        btn('首次可见异常', () => goIssue(ix.markers[0]), { disabled: !ix.markers.length, title: t('仅含可见的非有限值和异常事件，不能据此判定根因') }),
        btn('下一异常', () => goIssue(next), { disabled: next == null }),
        btn('采集说明', () => { toggleDetail(true); inspect('记录') }), `${ix.markers.length} ${t('异常事件')} · ${r.warnings?.length || 0} ${t('警告')}`)))
  }

  function ReferenceCard({record,reference,clear,trusted,busy,execute,current}) {
    const [expanded,expand]=state(false)
    effect(()=>{expand(false)},[reference])
    if(!reference || reference.runId!==record?.runId) return h('div',{className:'dls-ref-empty'},t('选中模型模块或一段源码，即可在这里预览引用。'))
    const code=reference.kind==='code'
    return h('section',{className:'dls-ref-card','aria-label':'当前引用'},
      h('div',{className:'dls-ref-title'},h('strong',null,t(code?'代码选区':'已选模块')),
        h('span',{title:reference.title},reference.title),
        btn('×',clear,{'aria-label':t('移除引用预览'),title:t('移除引用预览')})),
      h('pre',{className:expanded?'is-open':''},reference.text),
      !trusted && h('small',null,t('仅本地预览。请用“接入项目记录”核实来源后再加入对话。')),
      h('div',{className:'dls-ref-tools'},btn(expanded?'收起预览':'查看全文',()=>expand(!expanded),{'aria-expanded':expanded}),
        btn('加入对话草稿',()=>execute('核验选区',async()=>{
          await appendStudioReference(api,record,reference,()=>current.current)
          clear()
          return t('已加入草稿，尚未发送。可在右侧编辑或移除。')
        }),{className:'dls-add-quote',disabled:busy||!trusted||!api.context().connected || reference.tooLong || reference.text.length>16000}),
        reference.text.length>16000 && h('small',null,t('选区过长，请缩短后再试。'))))
  }

  return function Workbench({platform}) {
    const { connected, workspace, connectionError } = api.context()
    const [settings, configure] = state({ python: '', config: '' }), [receipt, preview] = state(null)
    const [path, setPath] = state('')
    const [opened, update] = state(null), [base, pin] = state(null), [history, list] = state(null)
    const [project,showProject]=state(connected && !['diagnostic','history'].includes(api.binding.mode))
    const [forwardBusy,onPending]=state(false)
    const [modelPane,onModelPane]=state(false)
    const [sourceRecord,useRecord]=state(null)
    const [skill,draft]=state(api.binding.created?studioSkillRetry('create','正在准备技能草稿…'):null)
    const [created,showCreated]=state(api.binding.created)
    const preparing=ref(false),autoPrepared=ref(false)
    const [reference,setReference]=state(null), current=ref(null)
    current.current=reference
    const changeReference=React.useCallback(value=>{current.current=value;setReference(value)},[])
    // 只有在用户选择工作区后才发出只读分析。AI 授权仍须单独查询。
    const [shared,setShared] = state(undefined)
    const [busy, wait] = state(''), [notice, notify] = state(null), [setup, edit] = state(true), [canceling, cancel] = state(false)
    const root = ref(null), file = ref(null), locked = ref(false), serial = ref(0)
    const r = opened?.record
    const [restore,setRestore]=state(api.binding.runId || (api.binding.mode==='history'?'history':null))
    function projectMode(value){
      changeReference(null);showProject(value);list(null);notify(null)
      if(!value && !r)edit(true)
    }
    async function prepare(kind){
      if(!platform?.active||preparing.current||busy||forwardBusy)return
      preparing.current=true;draft({text:'正在检查目标会话的技能…'})
      try {
        const route=await api.prepareSkill(kind)
        draft({alias:route==='alias',text:kind==='create'?'已用随包技能准备标准 v1 初始化草稿。请补充目标后手动发送。写入项目分工规则需另行批准。':
          kind==='audit'?'已用随包技能准备标准 v1 只读检查草稿。请在当前对话手动发送，改造需另行批准。':
          '已按当前会话的技能准备分工检查草稿，未核验随包版本。请核对后手动发送，写入前另行批准。'})
        api.revealConversation?.()
      }
      catch(e){draft(studioSkillRetry(kind,e.message || '技能草稿尚未就绪。'))}
      finally{preparing.current=false}
    }
    api.onChatReady=created&&!autoPrepared.current?()=>{autoPrepared.current=true;prepare('create')}:null
    api.onChatFailure=created?()=>draft(studioSkillRetry('create','会话未就绪，稍后可重新准备草稿。')):null
    effect(()=>{
      if(restore && connected && !project){
        setRestore(null)
        if(restore==='history')execute('正在读取历史',async()=>list(await api.list()))
        else execute('正在恢复记录',async()=>open(await api.open(restore),false))
      }
    },[restore])
    function error(e) { notify({ error: true, text: String(e?.message || e) }) }
    async function execute(action, work) {
      if (locked.current) return
      locked.current = true
      wait(action); notify(null)
      try {
        const result = await work()
        if (typeof result === 'string' && result) notify({ text: result })
      } catch (e) { error(e) } finally { wait(''); locked.current = false }
    }
    function open(record, local, synthetic=false, graph=null) {
      if (record.schemaVersion !== 1) throw new Error(`${t('仅支持版本 1 的诊断记录')} · ${record.schemaVersion} · ${record.runId || ''}`)
      changeReference(null)
      update({ record, local, synthetic, graph, serial: ++serial.current })
      showProject(false);edit(false); preview(null); list(null)
    }
    function field(key, text) {
      return h('label', null, t(text), h('input', { type: 'text', value: settings[key], autoComplete: 'off', spellCheck: false,
        disabled: !!busy || !connected, onChange: e => { configure({ ...settings, [key]: e.target.value }); preview(null) } }))
    }
    function start() {
      const ticket = receipt.ticket
      preview(null)
      execute('正在执行诊断', async () => open(await api.run(settings, ticket), false))
    }
    const importButton = btn('导入诊断 JSON', () => file.current.click(), { disabled: !!busy, className: connected ? '' : 'dls-primary' })
    const main=h('div', { className: 'dls-root' },
      h('input', { hidden: true, type: 'file', ref: file, accept: '.json,application/json', onChange(e) {
        const chosen = e.target.files?.[0]
        e.target.value = ''
        if (chosen) execute('正在校验记录', async () => open(await api.loadFile(chosen), true))
      } }),
      !platform && div('header', div('identity', h('svg', { width: 32, height: 32, viewBox: '0 0 32 32', 'aria-hidden': true, fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinejoin: 'round' },
        h('path', { d: 'M16 3 30 10 16 17 2 10Z M2 16l14 7 14-7 M2 22l14 7 14-7' })),
        div('name', h('strong', null, api.binding.title || t('深度学习工作台')), h('small', { title: workspace }, connected ? workspace || t('当前会话') : t('未连接会话 · 本地只读')))),
      div('tools',btn('切换工作区',api.goHome,{disabled:!!busy}),
        btn('全屏', () => execute('全屏', () => document.fullscreenElement === root.current ? document.exitFullscreen() : root.current.requestFullscreen())))),
      (created||skill)&&div('project-created',created&&h('strong',null,created.git?t('项目已创建 · Git 已初始化'):t('项目已创建 · Git 尚未初始化')),' ',(created?.warnings||[]).join(' '),' ',h('span',{role:'status'},t(skill.text)),
        skill.alias&&h('span',null,t('当前会话的主名称未指向随包版，草稿使用已核验的 /dlstudio-algorithm-development。')),
        skill.retry&&btn(skill.label,()=>prepare(skill.retry),{disabled:preparing.current||!!busy||forwardBusy}),
        btn('关闭提示',()=>{showCreated(null);draft(null)},{disabled:preparing.current})),
      div('project-nav',connected && btn('项目模型',()=>projectMode(true),{'aria-pressed':project}),
        btn('推理诊断',()=>projectMode(false),{'aria-pressed':!project,disabled:forwardBusy}),
        btn('历史', () => history ? list(null) : execute('正在读取历史', async () => list(await api.list())), { disabled: !connected || !!busy || forwardBusy, 'aria-pressed': !!history }),
        connected&&platform&&!created&&btn('检查项目规范',()=>prepare('audit'),{disabled:preparing.current||!!busy||forwardBusy,
          title:t('按实验项目标准 v1 只读检查整个项目并给出改造建议。仅准备草稿，由你手动发送。')}),
        connected&&platform&&!created&&btn('检查项目分工',()=>prepare('review'),{disabled:preparing.current||!!busy||forwardBusy,
          title:t('仅准备 /algorithm-development 检查草稿。由你发送，写入项目指令需另行批准。')}),
        !project && h('span',{className:'dls-divider'}),
        !project && r && btn(setup ? '返回记录' : '新建诊断', () => { edit(!setup); preview(null); list(null);changeReference(null) }, { disabled: !!busy }), !project&&importButton,
        !project && connected && btn(shared===undefined?'查询引用授权':shared===null?'未绑定 · 刷新':`已绑定 ${shared.runId.slice(0,8)} #${shared.callId}`,()=>execute('正在核对授权',async()=>{
          setShared(undefined)
          const selection=await api.selection()
          setShared(selection ?? null)
          return selection ? `此会话已绑定调用 #${selection.callId}` : t('此会话没有已绑定选区。')
        }),{disabled:!!busy}),
        !project && connected && shared!==null && btn('撤销引用授权', () => execute('撤销选区', async () => {const msg=await api.revoke();setShared(null);return msg}), {disabled:!!busy}),
        !project && r && btn('导出无切片记录', () => execute('正在导出', () => api.exportRecord(r)), { disabled: !!busy, title:t('包含模块名、相对路径与统计，请勿直接当作 AI 摘要') })),
      busy && div('tools', t(busy), h('progress', { 'aria-label': t(busy) }), busy === '正在执行诊断' && btn('取消诊断', async () => {
        cancel(true)
        try { await api.cancel() } catch (e) { error(e) } finally { cancel(false) }
      }, { disabled: canceling })),
      notice && h('div', { role: 'status', className: notice.error ? 'dls-warn' : 'dls-ok' }, notice.text, btn('关闭', () => notify(null))),
      history && div('history', div('bar', h('strong', null, t('会话历史')), btn('关闭', () => list(null))), !history.length && hint(t('此会话还没有诊断记录。')),
        history.map(x => btn(`${x.createdAt} · ${x.synthetic?t('合成前向')+' · ':''}${label(x.status)} · ${x.runId}`, () => execute('正在读取记录', async () => open(await api.open(x.runId), false,x.synthetic)), { key: x.runId, disabled: !!busy||forwardBusy }))),
      connected && h(api.panelBoundary,null,h(ProjectModels,{visible:project && !!platform?.active,modelPane,setReference:changeReference,onRecord:useRecord,
        forwardBusy,onPending,diagnose:()=>projectMode(false),
        renderMeasured:record=>h(Review,{key:record.runId,record,trusted:true,embedded:true,busy,execute,base,pin,shared,setShared,
          setReference:changeReference,visible:project&&!!platform?.active})})),
      !project && setup && div('welcome', div('intro', h('small', null, t('本地推理诊断')), h('h2', null, t('从一次前向推理开始')), hint(t('检查模型层级、追踪张量传递，逐步回放已记录的调用。')),
        !connected && div('warn', connectionError || t('请在上方选择项目会话。未绑定时可导入记录并在本地回放。')),
        h('details',null,h('summary',null,t('快速开始与最小适配示例')),
          hint(t('导入 weather-fault.json，点击“首次可见异常”。在对照页固定记录，再导入 weather-studio.json。')),
          hint(t('预检使用当前项目内的配置，如 studio.json。Python 入口必须来自你信任的项目。')),
          h('pre',null,pretty({version:1,model:{file:'model.py',factory:'build_model'},input:{file:'model.py',factory:'build_input'},config:{},device:'cpu',seed:17})),
          hint(t('本地导入不会绑定会话。需源码与 AI 协作时，在项目目录中准备去掉原值的诊断记录，再选择“接入项目记录”。'))),
        div('group', field('python', 'Python 解释器绝对路径'), field('config', '项目内配置相对路径'),
          hint(t('静态预检读取配置和源文件。请只使用可信项目与解释器。')),
          div('tools', btn('静态预检', () => execute('正在预检', async () => { preview(null); preview(await api.preflight(settings)) }),
            { disabled: !connected || !!busy || !settings.python.trim() || !settings.config.trim(), className: 'dls-primary' }), importButton)),
        receipt && div('group', h('strong', null, t('核对入口、输入、读取范围与预算')), h('pre', null, pretty(receipt.summary)),
          !receipt.ticket && div('warn', t('未授予执行票据。可接入项目内已完成的离线记录。')),
          receipt.ticket && hint(t('本次将执行项目代码和配置中启用的追踪。文件保护不保证网络隔离。')),
          div('tools', btn('确认执行一次诊断', start, { disabled: !!busy || !connected || !receipt.ticket || !receipt.summary, className: 'dls-primary' }), btn('放弃', () => preview(null)))),
        connected && div('group', h('label', null, t('离线诊断记录 · 工作区相对路径'),
          h('input', { type: 'text', value: path, autoComplete: 'off', placeholder: t('项目内的 .json 文件'), onChange: e => setPath(e.target.value), disabled: !!busy })),
          div('tools', btn('接入项目记录', () => execute('正在接入项目记录', async () => open(await api.adopt(path.trim()), false)), { disabled: !!busy || !/\.json$/i.test(path.trim()) })),
          hint(t('由宿主校验后接入当前会话。仅本地查看请使用导入诊断 JSON。'))))),
      r && h('div', { hidden: setup||project, className: 'dls-record' },
        div('status', h('strong', { className: r.status === 'completed' ? 'dls-good' : 'dls-alert' }, label(r.status)),
          h('span', { title: r.runId }, r.runId), opened.local ? t('本地导入') : opened.synthetic?t('合成前向 · 实测记录'):t('会话记录'),
          h('span', null, `${t('输入')} ${r.inputDigest?.slice(0, 10) || t('未知')}`),
          h('span', { title: pretty(r.environment) }, r.environment?.python || 'Python', ' · ', r.environment?.torch || 'PyTorch'), t('工作区版本待核验')),
        opened.graph && r.status!=='failed' && div('measured',h('code',null,(r.events[0]?.inputs||[]).map(x=>`[${x.shape.join(', ')}]`).join(' + ')),
          h(DiagramExport,{key:r.runId,graph:opened.graph,runId:r.runId})),
        r.error && div('warn', r.error,opened.synthetic&&btn('返回模型修改输入',()=>projectMode(true))),
        h(Review, { key: opened.serial, record: r, trusted: connected && !opened.local, busy, execute, base, pin, shared, setShared, setReference:changeReference,visible:!setup&&!project })))
    if(!platform)return h('div',{className:'dls-desktop',ref:root},main)
    const doc=project?sourceRecord:r
    const hasPreview=!!(reference && doc && reference.runId===doc.runId && (project||!setup))
    const previewCard=h(ReferenceCard,{record:doc,reference,clear:()=>changeReference(null),trusted:project||!opened?.local,busy:!!busy,execute,current})
    return h(StudioColumns,{platform,main,preview:previewCard,hasPreview,forwardBusy,onModelPane})
  }
}
