import { studioDtypes, studioPortKind, studioPortShape, resolveStudioDraft, studioSmallShapes, studioInputBytes } from '../plugin/core/input-spec.js'
import { studioStepAvailability } from './debug.mjs'

const forwardShape = dims => dims ? `[${dims.map(n=>n??'?').join(', ')}]` : ''
const forwardKinds = port => {
  const kind=studioPortKind(port)
  const kinds=kind==='unknown'?['tensor','bool','scalar']:[kind]
  return port.optional && port.default==null ? ['none',...kinds] : kinds
}
const forwardTypes={tensor:'张量',bool:'布尔值',scalar:'数值',none:'不传张量（None）'}
const forwardUnknown=axis=>axis==null || axis==='?'
function forwardTemplate(port,rows,i){
  if(!forwardKinds(port).includes('tensor'))return {shape:''}
  const fixed=studioPortShape(port,rows)
  const preferred=port.recommendedShape || port.example
  // 未知轴使用独立符号，只有明确采纳后才参与绑定。未知秩仅展示可改写的示例布局。
  const dims=(fixed || preferred || ['B','D']).map((axis,j)=>{
    if(!forwardUnknown(axis))return axis
    return preferred?.length===fixed?.length && !forwardUnknown(preferred?.[j])?preferred[j]:`D${i+1}_${j+1}`
  })
  const shape=forwardShape(dims)
  return {shape,suggestedShape:!fixed || fixed.some(forwardUnknown)?shape:null}
}
export function studioForwardRows(ports,suppliedShapes){
  const rows=ports.map((port,i)=>{
    const supplied=Array.isArray(suppliedShapes?.[i])
    const suggestedDtype=port.dtype?null:port.recommendedDtype || null
    return {name:port.name,kind:supplied?'tensor':forwardKinds(port)[0],dtype:port.dtype || suggestedDtype || 'float32',suggestedDtype,fill:'zeros',
      value:typeof port.default==='boolean'?port.default:typeof port.default==='number'?String(port.default):''}
  })
  return rows.map((row,i)=>({...row,...(Array.isArray(suppliedShapes?.[i])?
    {shape:forwardShape(suppliedShapes[i]),supplied:true}:forwardTemplate(ports[i],rows,i))}))
}
export function studioForwardEdit(ports,rows,i,patch){
  const next=rows.map((row,j)=>i===j?{...row,...patch}:row)
  if('shape' in patch)Object.assign(next[i],{suggestedShape:null,supplied:false,edited:true})
  if('fill' in patch)next[i].fillEdited=true
  if('dtype' in patch || 'suggestedDtype' in patch)Object.assign(next[i],{suggestedDtype:null,dtypeEdited:true})
  for(const [j,port] of ports.entries()){
    if(port.whenNone && !next[j].edited && !next[j].supplied && studioPortShape(port,rows)!==studioPortShape(port,next))
      next[j]={...next[j],...forwardTemplate(port,next,j)}
  }
  return next
}
export function studioForwardSummary(port,row,concrete,t=s=>s){
  const off=row.kind==='none',kind=off?forwardKinds(port)[1]:row.kind
  const parts=[row.name,off && 'None →',t(forwardTypes[kind])]
  if(kind==='tensor'){
    parts.push(row.dtype,forwardShape(concrete) || row.shape || t('待填写'))
    if(row.suggestedShape || row.suggestedDtype)parts.push(t('建议待确认'))
    if(row.supplied)parts.push(t('会话'))
    const hint=off && port.recommendation?.split('。',1)[0]
    if(hint && hint.length<=24)parts.push(`· ${hint}`)
  }else if(!off && row.value!=='')parts.push(String(row.value))
  return parts.filter(Boolean).join(' ')
}
export function studioForwardGate(preview,trust){
  return preview?.allowed===true && typeof preview.ticket==='string' && !!preview.ticket &&
    (preview.expires===undefined || preview.expires>Date.now()) && (preview.partial===false || (preview.partial===true && trust===true))
}
const debugReady=analysis=>analysis?.phase==='ready' || analysis?.phase==='idle'
export function studioDebugGate({debug,analysis,permit,preview,trust,scope,live}){
  return debug?.status==='idle' && !debug.active && !debug.pending && debugReady(analysis) &&
    !permit && !live?.armed && studioForwardGate(preview,trust) && preview.expires>Date.now() &&
    preview.scope===scope && live?.ticket===preview.ticket
}
export function studioConsumeDebugTicket(state,live,manual){
  if(manual!==true || !studioDebugGate({...state,live:live.current}))return null
  live.current=null
  return {ticket:state.preview.ticket,trustPartial:state.preview.partial && state.trust}
}
export function studioDebugPoints({breakpoints,hit}){
  return breakpoints.map(point=>({...point,hit:hit.some(item=>item.path===point.path && item.kind===point.kind && item.occurrence===point.occurrence)}))
}
export const studioDebugControls=studioStepAvailability
export function studioDebugTensors(event){
  return event.tensors.map(item=>[item.path,forwardShape(item.shape),item.dtype,item.device].filter(Boolean).join('  '))
}
export function studioSmallRows(ports,draft,bindings=''){
  const shapes=studioSmallShapes(ports,draft,bindings)
  return draft.map((row,i)=>{
    if(row.kind!=='tensor')return row
    const port=ports[i], dims=shapes[i], template=studioPortShape(port,draft)
    const next={...row}
    if(!row.fillEdited){
      const sdpa=/scaled_dot_product_attention/.test(port.recommendation || port.evidence || '')
      next.fill=row.dtype==='bool' && sdpa?'ones':row.dtype.includes('float') && !/mask/i.test(port.name) && !sdpa?'small':'zeros'
    }
    if(!row.dtypeEdited && !port.dtype)next.suggestedDtype=row.dtype
    if(row.supplied && !template && !row.edited)next.suggestedShape=row.shape
    if(!row.edited && !row.supplied && dims){
      next.shape=forwardShape(dims)
      next.suggestedShape=!template || template.some(forwardUnknown)?next.shape:null
    }
    return next
  })
}
function studioForwardDecision(permit,analysis,visible,scope,now){
  if(!permit)return 'none'
  if(!visible || !analysis || !/^[a-f0-9]{32}$/.test(permit.requestId) || permit.requestId!==analysis.requestId ||
    !(permit.expires>now) || permit.scope!==scope || (permit.mode && permit.mode!==analysis.mode))return 'revoke'
  if((analysis.phase==='choice' && !analysis.mode) || (analysis.phase==='waiting' && analysis.mode==='ai'))return 'wait'
  if(analysis.phase!=='ready' || (analysis.shapes?.length && JSON.stringify(analysis.shapes)!==permit.shapes))return 'revoke'
  if(analysis.mode==='ai' && typeof analysis.displayId==='string' && analysis.displayId)return 'consume'
  if(analysis.mode==='program' && analysis.displayId==='')return 'consume'
  return 'revoke'
}
export function studioForwardTransition(permit,analysis,visible,scope,now=Date.now()){
  const action=studioForwardDecision(permit,analysis,visible,scope,now)
  const next=action==='wait'?(analysis.mode && !permit.mode?{...permit,mode:analysis.mode}:permit):null
  return {action,next}
}
export function createForward(React,api){
  const {createElement:h,useEffect,useMemo,useRef,useState}=React
  const {t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  const note=text=>h('small',null,text)
  const field=(label,value,change,props)=>h('label',null,t(label),h('input',{value,onChange:e=>change(e.target.value),autoComplete:'off',...props}))
  const select=(label,value,options,change)=>h('label',null,t(label),h('select',{value,onChange:e=>change(e.target.value)},
    ...options.map(([key,text])=>h('option',{key,value:key},t(text)))))
  const formatSource=s=>s?.file?`${s.file} · L${s.line}`:typeof s==='string'?s:''
  const showError=e=>String(e?.message || e)
  let trustedPython=null

  function EnvironmentPicker({active,path,onPath,inputRef}){
    const [result,setResult]=useState(null),[loading,setLoading]=useState(false)
    const [refresh,requestRefresh]=useState(0),lastRefresh=useRef(0)
    useEffect(()=>{
      if(!active)return
      let current=true
      setLoading(true)
      const force=refresh!==lastRefresh.current
      lastRefresh.current=refresh
      api.pythonEnvironments(force).then(data=>{
        if(current)setResult(data)
      },()=>{
        if(current)setResult({items:[],failed:true})
      }).finally(()=>{if(current)setLoading(false)})
      return ()=>{current=false}
    },[active,refresh])
    const items=result?.items || []
    const selected=items.find(item=>item.path===path.trim())
    const placeholder=items.length?`${t('选择环境')} (${items.length})`:t('选择环境')
    const status=loading||!result?t('正在检测环境…'):result.failed?t('检测失败，可刷新或手填路径。'):
      result.partial?t('检测未完成，可刷新或手填路径。'):!items.length?t('未找到环境，可手填路径。'):
      items.some(item=>item.torch)?t('仅检查包文件，未验证能否导入 PyTorch。'):t('未发现 PyTorch 包文件，请核对所选环境。')
    return h('div',{className:'dls-python'},
      h('label',null,t('项目外 PyTorch 解释器'),
        h('select',{'aria-label':t('选择已有 Python 环境'),value:selected?.path || '',disabled:!items.length,
          title:selected?.path || placeholder,onChange:e=>{if(e.target.value)onPath(e.target.value)}},
          h('option',{value:'',disabled:true},placeholder),
          ...items.map(item=>h('option',{key:item.path,value:item.path,title:item.path},
            `${item.name} · ${item.source}${item.torch?t(' · 检出 PyTorch 文件'):''} · ${item.path}`)))),
      button('刷新',()=>requestRefresh(n=>n+1),
        {disabled:loading,title:t('重新检测本机 Python 环境'),'aria-label':t('刷新 Python 环境')}),
      h('input',{ref:inputRef,value:path,onChange:e=>onPath(e.target.value),autoComplete:'off',className:'dls-forward-path',
        'aria-label':t('Python 可执行文件的绝对路径'),placeholder:t('也可手填 Python 可执行文件的绝对路径'),title:path}),
      h('small',{role:'status'},status))
  }

  const boundary=point=>`${point.path || t('根模块')} · ${t(point.kind==='enter'?'输入前':'输出后')} · ${point.occurrence?`${t('第')} ${point.occurrence} ${t('次')}`:t('每次')}`
  const reasons={entry:'根输入',breakpoint:'断点命中',step:'单步'}
  const eventTitle=event=>`#${event.seq}  ${boundary(event)} · ${t('深度')} ${event.depth}${event.reason?` · ${t(reasons[event.reason])}`:''}`
  const debugLimit='累计运行上限 120 秒，不计暂停。每次暂停最多 5 分钟，期间仍占用进程和内存。离开模型页会结束调试，控制页面断连 30 秒后自动停止。'
  function Points({debug,editing=false,disabled=false}){
    const points=studioDebugPoints(debug)
    return h('div',{className:'dls-forward-points'},points.map((point,i)=>{
      const label=boundary(point)
      return h('div',{key:label},h('code',null,label),editing?
        button('删除',()=>debug.setBreakpoints(debug.breakpoints.filter((_,j)=>j!==i)),{disabled,'aria-label':`${t('删除断点')} ${label}`}):
        h('strong',null,t(point.hit?'已命中':debug.active?'未命中':'本次未命中')))
    }))
  }
  function Tensors({event}){
    return h('div',{className:'dls-forward-tensors'},event.tensors.length?
      studioDebugTensors(event).map((text,i)=>h('code',{key:i},text)):note(t('此边界未记录到张量')))
  }
  function RecentEvent({event}){
    const [open,expand]=useState(false)
    return h('details',{onToggle:e=>expand(e.currentTarget.open)},h('summary',null,eventTitle(event)),open && h(Tensors,{event}))
  }
  function DebugPanel({debug}){
    const {current,events,status,active,expires,breakpoints}=debug
    const {paused}=studioDebugControls(debug)
    const body=useRef(null)
    useEffect(()=>{if(paused && body.current)body.current.scrollTop=0},[paused,current?.seq])
    const states={starting:'正在启动',running:'运行中',paused:paused?'已暂停':'等待暂停回执',stopping:'正在停止',completed:'已完成',failed:'调试失败',stopped:'已停止'}
    const misses=studioDebugPoints(debug).filter(point=>!point.hit).length
    return h('section',{className:'dls-forward dls-forward-debug'},
      h('div',{className:'dls-forward-controls'},
        h('strong',{role:'status'},t('前向调试'),' · ',t(debug.pending&&status==='running'?'正在发送指令':states[status])),
        active?(!paused || debug.pending) && h('progress',{'aria-label':t(debug.pending?'正在发送控制命令':states[status])}):
          button('收起调试结果',()=>debug.dismiss()),
        active && note(paused?`${t('仍占用进程和内存 · 暂停最多 5 分钟')}${expires?` · ${t('截止')} ${new Date(expires).toLocaleTimeString()}`:''}`:t('运行上限 120 秒，不计暂停')),
        active && note(t('离开模型页会停止调试'))),
      h('div',{className:'dls-forward-debug-body',ref:body},
        debug.error && h('p',{role:'alert'},debug.error),
        debug.skipped>0 && note(`${t('高频事件已合并')} ${debug.skipped} · ${t('完整调用请在运行后查看本次实测')}`),
        current && h('div',{key:current.seq},h('strong',null,t(paused?'当前实测':'最近实测'),' · ',eventTitle(current)),h(Tensors,{event:current})),
        !!breakpoints.length && h('details',null,h('summary',null,`${t('断点')} ${breakpoints.length} · ${t('未命中')} ${misses}`),h(Points,{debug})),
        !active && misses>0 && note(t('未命中可能因未调用该模块、调用次数不足或路径绕过模块钩子。')),
        !!events.length && h('details',null,h('summary',null,`${t('最近事件')} · ${events.length}`),
          [...events].sort((a,b)=>b.seq-a.seq).map(event=>h(RecentEvent,{key:event.seq,event})))))
  }

  function Editor({graph,visible,modelPane=true,python,onRecord,onShapes,onPending,onInvalidate,onDirty,signature,suppliedShapes,analysis,onArmed,debug}){
    const {entry,inputs:ports}=signature
    const early=analysis?.phase==='choice' || analysis?.phase==='waiting', ready=analysis?.phase==='ready'
    const {sessionId,workspace}=api.context()
    const project=sessionId && workspace && JSON.stringify([sessionId,workspace])
    const reused=project && trustedPython?.project===project?trustedPython.path:''
    const [draft,setRows]=useState(()=>studioForwardRows(ports,suppliedShapes))
    const [small,setSmall]=useState(!!analysis),[adopted,adopt]=useState(false)
    const [params,setParams]=useState(()=>Object.fromEntries((entry.required||[]).map(k=>[k,''])))
    const [bindings,setBindings]=useState(''),[path,setPath]=useState(reused || python || '')
    const [open,expand]=useState(false),[preview,show]=useState(null),[trust,accept]=useState(false)
    const [pending,wait]=useState(''),[error,report]=useState(''),[status,say]=useState('')
    const request=useRef(null),resultPanel=useRef(null),live=useRef(null),touched=useRef(false)
    const interpreterBox=useRef(null),setupBox=useRef(null),handledCheck=useRef(0),handledOpen=useRef(0)
    const [permit,arm]=useState(null)
    const [debugMode,setDebugMode]=useState(false)
    const canDebug=debugReady(analysis) && !!debug && !debug.locked && !debug.active && !debug.pending && !permit && !pending
    const debugging=debugMode && debugReady(analysis) && !!debug && !permit
    const rows=useMemo(()=>small?studioSmallRows(ports,draft,bindings):draft,[ports,draft,bindings,small])
    const validPath=/^(?:[a-z]:[\\/]|\/(?!\/))/i.test(path.trim()) && !/[\x00-\x1f]/.test(path)
    const resolved=useMemo(()=>{
      try{
        const conflict=signature.warnings?.find(text=>text.includes('静态维度约束冲突'))
        if(conflict)return {error:conflict}
        return resolveStudioDraft(signature,rows,bindings,params)
      }catch(e){return {error:showError(e)}}
    },[signature,rows,bindings,params])
    const inputShapes=resolved.inputs?.map(row=>row.shape??null)
    const shapes=JSON.stringify(((adopted || !small) && inputShapes) || suppliedShapes || [])
    const scope=JSON.stringify([project,graph.id,graph.revision,path.trim(),resolved])
    useEffect(()=>{onShapes(previous=>JSON.stringify(previous)===shapes?previous:JSON.parse(shapes))},[shapes,onShapes])
    const supplied=JSON.stringify(suppliedShapes || [])
    useEffect(()=>{
      if(!ready)return
      if(!live.current)say('')
      if(!touched.current && !live.current)setRows(studioForwardRows(ports,JSON.parse(supplied)))
    },[ready,supplied])
    function revoke(ticket){if(ticket)api.quickRevoke(ticket).catch(()=>{})}
    function release(){
      const prior=live.current
      live.current=null
      revoke(prior?.ticket)
      if(prior?.armed)onArmed?.(false)
    }
    function leave(){
      const token=request.current
      if(token?.action==='after')revoke(token.ticket)
      if(token && !token.run)token.ignore=true
      reset()
    }
    useEffect(()=>{
      const hide=()=>{if(document.hidden)leave()}
      document.addEventListener('visibilitychange',hide)
      window.addEventListener('pagehide',leave)
      return ()=>{
        window.removeEventListener('pagehide',leave)
        document.removeEventListener('visibilitychange',hide)
        if(request.current?.action==='after')revoke(request.current.ticket)
        request.current=null;release();onPending(false)
      }
    },[onPending])
    useEffect(()=>{if(!visible)leave()},[visible])
    useEffect(()=>{
      if(!preview?.ticket)return
      const expire=()=>{
        if(live.current?.ticket!==preview.ticket)return
        const prior=live.current.armed
        reset();report(t(prior?'预约已过期，本次不会自动运行。请重新预检。':'预检已过期，请重新预检。'))
      }
      const timer=setTimeout(expire,Math.max(0,preview.expires-Date.now()))
      return ()=>clearTimeout(timer)
    },[preview])
    useEffect(()=>{
      if(!visible || !live.current || request.current)return
      const {action,next}=studioForwardTransition(permit,analysis,!document.hidden,scope)
      const mismatch=ready && analysis.shapes?.length && JSON.stringify(analysis.shapes)!==JSON.stringify(inputShapes)
      if(action==='revoke' || preview?.scope!==scope || (preview?.early && ((!early && !ready) || mismatch))){
        if(mismatch)adopt(false)
        reset();report(t(mismatch?'会话形状与预检不符。已保留填写的输入，请核对后重新预检。':'本轮分析或输入已变化，预检已失效。请重新预检。'))
      }else if(action==='consume'){
        if(modelPane&&api.modelPaneActive?.())submit('after')
      }
      else if(next!==permit)arm(next)
    },[visible,modelPane,permit,analysis,scope,preview,pending,early,ready])
    useEffect(()=>{if(visible && (preview || error))resultPanel.current?.scrollIntoView({block:'nearest'})},[preview,error,visible])
    function reset(){release();arm(null);show(null);accept(false);report('');say('')}
    function switchDebug(next){
      if(!canDebug || request.current || live.current?.armed)return
      if(debug.status!=='idle')debug.dismiss()
      if(next)debug.enterDetail()
      setDebugMode(next);expand(true);accept(false);say('')
    }
    useEffect(()=>{
      if(debug?.openToken>0 && visible && modelPane){
        if(!debugging)switchDebug(true)
        else expand(true)
      }
    },[debug?.openToken])
    // Adding a breakpoint only prepares the editor. The two launch buttons
    // can also request a read-only preflight, never a forward or a trust grant.
    useEffect(()=>{
      if(!debugging||!open||!visible||!modelPane||debug.openToken===handledOpen.current)return
      handledOpen.current=debug.openToken
      if(debug.preflightToken===handledCheck.current){
        if(setupBox.current)setupBox.current.parentElement.scrollTop=0
        return
      }
      handledCheck.current=debug.preflightToken
      if(preview?.ticket){resultPanel.current?.scrollIntoView({block:'nearest'});return}
      if(resolved.error){setupBox.current?.scrollIntoView({block:'start'});return}
      if(!validPath){interpreterBox.current?.focus();return}
      if(!pending&&!request.current&&!debug.locked)submit('preview')
    },[debugging,open,visible,modelPane,debug?.openToken,debug?.preflightToken])
    const debugState={debug,analysis,permit,preview,trust,scope}
    async function startDebug(event){
      if(!debugging || debug.locked || !visible || !modelPane || document.hidden || request.current || resolved.error || !validPath)return
      const confirmation=studioConsumeDebugTicket(debugState,live,event.isTrusted)
      if(!confirmation)return
      const token=request.current={run:true,action:'debug'}
      reset();expand(false);setDebugMode(false)
      try{await debug.start(confirmation.ticket,confirmation.trustPartial)}
      catch(e){if(request.current===token)report(showError(e))}
      finally{if(request.current===token)request.current=null}
    }
    function change(set,value){reset();onInvalidate(null);onDirty?.(true);set(value)}
    function edit(i,patch){
      touched.current=true
      if('suggestedShape' in patch)Object.assign(patch,{shape:rows[i].shape,edited:true})
      change(setRows,studioForwardEdit(ports,draft,i,patch))
    }
    function skip(){reset();adopt(false);expand(false);setDebugMode(false);say('已跳过一次前向')}
    async function submit(action){
      if(!visible || !modelPane || document.hidden || request.current || resolved.error || !validPath)return
      const run=action==='run' || action==='after'
      if(action!=='preview' && (!studioForwardGate(preview,trust) || preview.scope!==scope || live.current?.ticket!==preview.ticket))return
      if(action==='after' && (!live.current.armed || studioForwardTransition(permit,analysis,visible,scope).action!=='consume'))return
      if(action==='arm' && (!early || !(preview.expires>Date.now()) || !/^[a-f0-9]{32}$/.test(analysis.requestId)))return
      if(action==='run' && (early || permit))return
      const token=request.current={run,action,ticket:preview?.ticket}
      expand(true)
      onPending(true);onInvalidate(null);onDirty?.(true);touched.current=true;adopt(true)
      if(run){live.current=null;onArmed?.(false)}
      if(action!=='arm')reset()
      wait(run?'正在执行一次前向…':action==='arm'?'正在预约…':'正在预检…')
      try{
        if(action==='preview'){
          const result=await api.quickPreview({model:graph.id,revision:graph.revision,python:path.trim(),inputs:resolved.inputs,params:resolved.params})
          if(request.current!==token || token.ignore || token.cancelling){revoke(result.ticket);return}
          if(result.allowed && result.ticket && project)trustedPython={project,path:path.trim()}
          live.current=result.ticket?{ticket:result.ticket}:null
          show({...result,scope,early})
          return
        }
        if(action==='arm'){
          const result=await api.quickArm(preview.ticket,analysis.requestId,preview.partial && trust)
          if(request.current!==token || token.ignore || token.cancelling || live.current?.ticket!==preview.ticket){revoke(preview.ticket);return}
          if(result.armed!==true || !(result.expires>Date.now()))throw new Error(t('预约无效，请重新预检。'))
          live.current.armed=true
          arm({scope,shapes:JSON.stringify(inputShapes),requestId:analysis.requestId,mode:analysis.mode,expires:result.expires})
          show({...preview,expires:result.expires});onArmed?.(true);expand(false);say('已预约分析完成后运行一次')
          return
        }
        const record=action==='after'?await api.quickRunAfter(preview.ticket,analysis.requestId,analysis.mode,analysis.displayId):
          await api.quickRun(preview.ticket,preview.partial && trust)
        if(request.current!==token)return
        if(token.cancelling){say('已取消');return}
        if(record.status==='completed')say('前向完成')
        else report(record.error || t('前向未完成，请查看调用记录并修正输入'))
        if(record.status==='completed' || record.events?.length)onRecord(record)
      }catch(e){if(request.current===token){reset();if(token.cancelling || token.ignore)say('已取消');else report(showError(e))}}
      finally{if(request.current===token){request.current=null;wait('');onPending(false)}}
    }
    async function cancel(){
      const token=request.current
      if(!token || token.cancelling)return
      token.cancelling=true;wait('正在取消…')
      if(token.action==='arm'){reset();say('已撤回预约');return}
      try{
        const result=await api.cancel()
        if(request.current===token && !result?.cancellationRequested){token.cancelling=false;wait('正在核对结果…')}
      }catch(e){if(request.current===token){token.cancelling=false;report(showError(e));wait('等待任务结束…')}}
    }
    function portEditor(port,i){
      const row=rows[i], kinds=forwardKinds(port), dims=studioPortShape(port,rows)
      const constraints=Object.entries(port.divisible || {}).map(([axis,n])=>`第 ${Number(axis)+1} 轴须能被 ${n} 整除`)
      for(const [axis,n] of Object.entries(port.minimum||{}))constraints.push(`第 ${Number(axis)+1} 轴至少为 ${n}`)
      const tensor=kinds.includes('tensor'), pendingAdvice=row.suggestedShape || row.suggestedDtype
      const source=[formatSource(port.source),Array.isArray(port.evidence)?port.evidence.join(' · '):port.evidence,port.recommendation].filter(Boolean).join(' · ')
      const suggestion=tensor && forwardTemplate(port,rows,i).suggestedShape
      return h('div',{key:port.name,className:'dls-forward-port'},
        h('div',null,h('strong',null,port.name),port.optional && note(t(kinds.includes('none')?'可选 · 默认 None':'可选')),port.keywordOnly && note(t('仅限关键字参数')),
          note(t(studioPortKind(port)==='unknown'?'建议张量，可更改类型':forwardTypes[studioPortKind(port)])),
          dims && h('code',null,forwardShape(dims)),suggestion && note(`${t(dims?'建议补全':'建议形状')} ${suggestion}`),
          tensor && !dims && !port.recommendedShape && !port.example && note(t('秩未知，请按实际轴数修改')),
          row.supplied && row.kind==='tensor' && note(t('会话指定形状')),
          port.whenNone && note(`${port.whenNone.param}=None 时 ${forwardShape(port.whenNone.shape)}`),
          constraints.length>0 && note(constraints.join(' · '))),
        source && note(source),
        h('div',null,kinds.length>1 && select('类型',row.kind,kinds.map(k=>[k,forwardTypes[k]]),kind=>edit(i,{kind,value:''})),
          row.kind==='none' && tensor && button(`${t('启用张量')} ${row.dtype} ${row.shape}`,()=>edit(i,{kind:'tensor'})),
          row.kind==='tensor' && field('形状',row.shape,shape=>edit(i,{shape}),{className:'dls-forward-shape',placeholder:t('请填写各轴尺寸'),maxLength:512}),
          row.kind==='tensor' && select('数据类型',row.dtype,Object.keys(studioDtypes).map(k=>[k,k]),dtype=>edit(i,{dtype,fill:['randn','small'].includes(row.fill) && !dtype.includes('float')?'zeros':row.fill})),
          row.kind==='tensor' && select('填充',row.fill,[['zeros','全零'],['ones','全一'],...(row.dtype.includes('float')?[['small','小随机数 0.01～0.1'],['randn','标准正态']]:[])],fill=>edit(i,{fill})),
          row.kind==='tensor' && pendingAdvice && button(row.suggestedShape?(row.suggestedDtype?'确认形状和数据类型建议':'确认形状建议'):'确认数据类型建议',()=>edit(i,{suggestedShape:null,suggestedDtype:null})),
          row.kind==='bool' && select('布尔值',String(row.value),[['','请选择'],['true','True'],['false','False']],v=>edit(i,{value:v===''?'':v==='true'})),
          row.kind==='scalar' && field('数值',row.value,value=>edit(i,{value})),
          row.kind==='tensor' && Array.isArray(port.example) && button(`使用示例 ${forwardShape(port.example)}`,()=>edit(i,{shape:forwardShape(port.example)}))))
    }
    const summary=rows.map((row,i)=>h('code',{key:row.name,title:[ports[i].recommendation,ports[i].evidence,formatSource(ports[i].source)].filter(Boolean).join(' · ')},
      studioForwardSummary(ports[i],row,resolved.inputs?.[i]?.shape,t),row.kind==='tensor' && ` · ${{small:'0.01～0.1',randn:'标准正态',zeros:'全零',ones:'全一'}[row.fill]}`))
    const estimate=inputShapes?`${studioInputBytes(resolved.inputs).toLocaleString()} ${t('字节')}`:''
    const missing=resolved.error || (!validPath && t('请选择项目外 Python 环境或手填解释器绝对路径。'))
    const interpreterField=()=>h('div',null,
      h(EnvironmentPicker,{key:project,active:visible&&modelPane,path,onPath:v=>change(setPath,v),inputRef:interpreterBox}),
      reused && (path===reused?note(t('本会话在此项目中已通过预检')):button('复用上次解释器',()=>change(setPath,reused))))
    const preflight=()=>button(small?'预检小尺寸输入':'预检输入',()=>submit('preview'),{disabled:!!missing})
    const withdraw=()=>button('撤回预约',()=>{reset();say('已撤回预约')})
    if(debug && (debug.active || debug.status!=='idle'))return h(DebugPanel,{debug})
    return h('section',{className:'dls-forward','data-preparing':debugging&&open},
      h('div',{className:'dls-forward-head'},
        h('button',{type:'button',className:'dls-forward-line','aria-expanded':open,disabled:!!pending,onClick:()=>expand(!open)},
          h('strong',null,t(debugging?'前向调试':early?'提前设置一次前向':ready?'一次前向':'入口输入')),
          h('span',{className:'dls-forward-summary'},summary.length?summary:t('未解析输入'),estimate && note(estimate)),
          h('span',null,t(pending || (open?'收起':status || (error?'查看错误':preview?'查看预检':'编辑输入'))),open?' ▴':' ▾')),
        !open && permit && withdraw(),
        pending && button('取消',cancel),
        canDebug && button(debugging?'切回普通前向':'前向调试',()=>switchDebug(!debugging),{className:debugging?'':'dls-primary'}),
        !open && ready && !debugging && !pending && !permit && !status && h('div',{className:'dls-forward-actions'},
          missing || preview?button(missing?'补全输入':'查看预检',()=>expand(true)):preflight(),button('跳过',skip))),
      !open && !status && (error || (ready&&missing)) && h('small',{className:'dls-forward-hint',role:'status'},error || missing),
      open && h('div',{className:'dls-forward-body'},
        debugging && h('div',{className:'dls-forward-setup',ref:setupBox},
          h('strong',{role:'status'},t('调试尚未启动'),' · ',t(debug.stopOnEntry?'先停在根模块输入，可从第一层步入':'启动后运行到第一个命中的断点')),
          debug.breakpoints.length>0&&h(Points,{debug,editing:true,disabled:!!pending}),
          h('span',null,t(missing||(!preview?'请预检输入，再确认启动。':'请核对下方预检结果。'))),
          debug.breakpoints.length>0&&h('label',null,h('input',{type:'checkbox',checked:debug.stopOnEntry,disabled:!!pending,
            onChange:e=>debug.preferEntry(e.target.checked)}),t('从入口单步，保留已设断点'))),
        debugging && h('fieldset',{disabled:!!pending},interpreterField()),
        note([entry.name,entry.preset?.name,formatSource(entry),entry.reason].filter(Boolean).join(' · ')),
        ...(signature.warnings || []).map((text,i)=>h('p',{key:i},text)),
        h('fieldset',{disabled:!!pending},
          h('div',null,!small && button('建议小尺寸输入',()=>{adopt(false);change(setSmall,true)}),
            small && note(t('批次优先取 1，序列参考 8，空间轴参考 32，按示例、共享维和整除要求调整。请核对窗口、步长、最小尺寸和掩码语义。')),
            small && !adopted && !resolved.error && button('将形状用于静态图',()=>{touched.current=true;change(adopt,true)})),
          ...ports.map(portEditor),
          h('div',null,field('维度绑定',bindings,value=>{touched.current=true;change(setBindings,value)},{placeholder:'B=1, H=224, W=224',maxLength:2048}),note(t('可直接修改建议，或将符号替换为正整数。待确认建议不会自动用于预检。'))),
          ...Object.keys(params).map(key=>h('div',{key},field(key,params[key],v=>change(setParams,{...params,[key]:v}),{placeholder:t('构造参数，整数或 true / false')}))),
          !debugging && interpreterField()),
        estimate && note(`${t('预计合成输入')} ${estimate} · `),missing && note(missing),
        preview && h('div',{className:'dls-forward-preview',ref:resultPanel},h('strong',null,t(permit?'已预约 · 分析完成后运行一次':'预检结果 · 尚未执行')),h('pre',null,preview.summary),
          debugging && h('div',null,h('strong',null,t(debug.stopOnEntry?'确认后先停在根模块输入。':'确认后运行到所设断点。')),t(debugLimit)),
          preview.ticket && note(`${t('有效至')} ${new Date(preview.expires).toLocaleTimeString()}`),
          preview.partial && h('p',null,t('仅部分保护。项目代码可能访问网络或读写文件。仅完全访问会话可对可信入口逐次确认。')),
          !preview.allowed && h('p',{role:'alert'},t('当前权限或保护条件不允许运行。')),
          preview.partial && preview.allowed && h('label',null,h('input',{type:'checkbox',checked:trust,disabled:!!pending,onChange:e=>permit?reset():accept(e.target.checked && (!debugging || e.isTrusted))}),t('我信任这个入口，愿意承担本次运行的网络和文件风险'))),
        error && h('p',{role:'alert',ref:resultPanel},error),
        h('div',{className:'dls-forward-actions'},pending?h('progress',{'aria-label':t(pending)}):permit?withdraw():preflight(),
          !pending && !permit && preview && (debugging?button('确认启动一次前向调试',startDebug,{className:'dls-primary',disabled:debug.locked||!studioDebugGate({...debugState,live:live.current})}):
            button(early?'分析完成后运行一次':'确认运行一次前向',()=>submit(early?'arm':'run'),{className:'dls-primary',disabled:!studioForwardGate(preview,trust)})),
          !pending && !early && !debugging && button('跳过',skip),
          note(t(pending || status || (debugging?(missing || (preview?.partial&&!trust?'核对项目后请手动确认信任，再启动调试。':debug.stopOnEntry?'从入口单步 · 等待确认':'运行到断点 · 等待确认')):'CPU 单线程 · 种子 17 · 限时 120 秒 · 64 MiB 仅限制合成输入，不含模型内存'))))))
  }
  return function Forward(props){
    const {graph,displayId}=props, signature=graph?.nodes?.[0]?.signature
    if(!signature?.entry || !Array.isArray(signature.inputs))return props.debug?.active?h(DebugPanel,{debug:props.debug}):
      h('div',{className:'dls-forward'},note(t('未解析到入口签名，请重新扫描或使用诊断配置。')))
    return h(Editor,{...props,signature,key:JSON.stringify([graph.id,graph.revision,props.analysis?.requestId || displayId])})
  }
}
