import { studioDtypes, studioPortKind, studioPortShape, resolveStudioDraft, studioSmallShapes, studioInputBytes } from '../plugin/core/input-spec.js'
import { studioStepAvailability, studioDebugActions } from './debug.mjs'
import { studioComplexGap, studioMeasuredRound } from './analysis.mjs'
import { studioExperimentContext, studioExperimentLabel, studioExperimentCost, studioExperimentHold, useStudioExperimentMatch } from './experiment-client.mjs'
import { createForwardReview, studioForwardApproval, studioForwardStatus, studioReviewPreflight } from './forward-review.mjs'
import { architectureBreakpoint, architectureBreakpointLimit, architectureObservation } from './architecture.mjs'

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
export function studioLaunchStep(resolved,validPath,preview){
  if(resolved.error)return {field:resolved.field||'summary',message:resolved.error}
  if(!validPath)return {field:'python',message:'请选择项目外 Python 环境或手填解释器绝对路径。'}
  if(preview?.ticket && preview.expires>Date.now())return {field:'confirmation'}
  return {field:'preview'}
}
function studioPauseShapes(debug){
  return studioStepAvailability(debug).paused?architectureObservation(debug,debug.current.path):null
}
export function studioPauseSummary(debug,t=s=>s){
  const pair=studioPauseShapes(debug)
  if(!pair)return ''
  const shape=event=>event?event.tensors.map(item=>item.shape.join('×')||t('标量')).join(' + ')||t('无张量'):t('未采集')
  const hit=debug.current
  return `${hit.path||t('根模块')} #${hit.occurrence} · ${t(hit.kind==='enter'?'输入前':'输出后')}　${shape(pair.enter)} → ${pair.exit?shape(pair.exit):t('待计算')}`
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
  if(analysis.phase==='choice' && !analysis.mode)return 'wait'
  if(analysis.displayId!=='' || (analysis.shapes?.length && JSON.stringify(analysis.shapes)!==permit.shapes))return 'revoke'
  if(analysis.mode==='ai' && analysis.phase==='forward')return 'consume'
  if(analysis.mode==='program' && analysis.phase==='ready')return 'consume'
  return 'revoke'
}
export function studioForwardTransition(permit,analysis,visible,scope,now=Date.now()){
  const action=studioForwardDecision(permit,analysis,visible,scope,now)
  const next=action==='wait'?permit:null
  return {action,next}
}
export async function studioForwardRun(api,analysis,after,ticket,trust){
  const ai=analysis?.mode==='ai'&&analysis.phase==='forward'
  if(analysis&&!ai&&(!debugReady(analysis)||(after&&(analysis.mode!=='program'||analysis.phase!=='ready'))))
    throw Error('本轮分析不接受前向执行。')
  if(after)return api.quickRunAfter(ticket,analysis.requestId,ai?'ai-first':analysis.mode,'')
  return ai?api.quickRun(ticket,trust,analysis.requestId):api.quickRun(ticket,trust)
}
export function studioAutoPreflight(analysis,launch,{visible,modelPane,permit,preview,pending,scope,previous}){
  return analysis?.mode==='ai'&&analysis.phase==='forward'&&visible&&modelPane&&!permit&&!preview&&!pending&&
    launch.field==='preview'&&previous!==scope
}
export function studioCancelledForward(round,state,record,error){
  const reason=state==='failed'?'撤销请求失败。':state==='ended'?'撤销时已无运行中的任务。':''
  // A cancellation acknowledgement only says that a stop was requested. The
  // original command determines whether execution actually published a record.
  if(!record)return {message:reason+error}
  const completed=record.status==='completed'
  const complexGap=studioComplexGap(record)
  const message=reason+(completed?'前向已完成，已保留本次记录。':complexGap?'前向已返回，复数统计缺失，已保留本次记录。':'前向未完成。'+(record.error||''))+'未写入绘图草稿。'
  return {message,next:completed||complexGap?{...round,phase:'idle',stopped:true}:null}
}
export function createForward(React,api){
  const {createElement:h,useEffect,useMemo,useRef,useState}=React
  const ForwardReview=createForwardReview(React,api)
  const {t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  const note=text=>h('small',null,text)
  const field=(label,value,change,props)=>h('label',null,t(label),h('input',{value,onChange:e=>change(e.target.value),autoComplete:'off',...props}))
  const select=(label,value,options,change)=>h('label',null,t(label),h('select',{value,onChange:e=>change(e.target.value)},
    ...options.map(([key,text])=>h('option',{key,value:key},t(text)))))
  const formatSource=s=>s?.file?`${s.file} · L${s.line}`:typeof s==='string'?s:''
  const showError=e=>String(e?.message || e)
  let trustedPython=null

  function EnvironmentPicker({active,path,onPath}){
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
      h('input',{value:path,onChange:e=>onPath(e.target.value),autoComplete:'off',className:'dls-forward-path',
        'aria-label':t('Python 可执行文件的绝对路径'),placeholder:t('也可手填 Python 可执行文件的绝对路径'),title:path}),
      h('small',{role:'status'},status))
  }

  const boundary=point=>`${point.path || t('根模块')} · ${t(point.kind==='enter'?'输入前':'输出后')} · ${point.occurrence?`${t('第')} ${point.occurrence} ${t('次')}`:t('每次')}`
  const reasons={entry:'根输入',breakpoint:'断点命中',step:'单步'}
  const eventTitle=event=>`#${event.seq}  ${boundary(event)} · ${t('深度')} ${event.depth}${event.reason?` · ${t(reasons[event.reason])}`:''}`
  const debugLimit='累计运行上限 120 秒，不计暂停。每次暂停最多 5 分钟，期间仍占用进程和内存。离开模型页会结束调试，控制页面断连 30 秒后自动停止。'
  function Points({debug,editing=false}){
    const points=studioDebugPoints(debug)
    return h('div',{className:'dls-forward-points'},points.map((point,i)=>{
      const label=boundary(point)
      return h('div',{key:`${point.path}/${point.kind}`},h('code',null,label),editing?
        h(React.Fragment,null,h('label',null,t('调用序号'),h('input',{type:'number',min:0,max:10000,step:1,value:point.occurrence,
          'aria-label':`${label} ${t('调用序号')}`,disabled:debug.locked,onFocus:e=>e.target.select(),onChange:e=>{
            const next=architectureBreakpoint(debug,point.path,point.kind,Number(e.target.value))
            if(next!==debug.breakpoints)debug.setBreakpoints(next)
          }})),button('删除',()=>debug.setBreakpoints(debug.breakpoints.filter((_,j)=>j!==i)),{disabled:debug.locked,'aria-label':`${t('删除断点')} ${label}`})):
        h('strong',null,t(point.hit?'已命中':debug.active?'未命中':'本次未命中')))
    }))
  }
  function Breakpoints({debug,graph}){
    const node=graph.nodes.find(item=>item.id===debug.selected) || graph.nodes[0]
    const reason=architectureBreakpointLimit(node),path=node.path
    const control=kind=>{
      const point=debug.breakpoints.find(item=>item.path===path&&item.kind===kind)
      return button(kind==='enter'?'输入断点':'输出断点',()=>{
        debug.setBreakpoints(architectureBreakpoint(debug,path,kind,point?null:0))
      },{disabled:!!reason||debug.locked||(!point&&debug.breakpoints.length>=32),'aria-pressed':!!point})
    }
    return h('div',{className:'dls-breakpoints'},
      h('strong',null,t('当前模块'),' · ',path||t('根模块')),
      h('div',null,control('enter'),control('exit')),
      reason&&note(t(reason)),
      h('strong',null,`${t('断点')} ${debug.breakpoints.length}/32`),
      note(t('点击卡片的「入」或「出」切换断点。调用序号为 0 时每次都停。')),
      h(Points,{debug,editing:true}))
  }
  function Tensors({event}){
    return h('div',{className:'dls-forward-tensors'},event.tensors.length?
      studioDebugTensors(event).map((text,i)=>h('code',{key:i},text)):note(t('此边界未记录到张量')))
  }
  function RecentEvent({event}){
    const [open,expand]=useState(false)
    return h('details',{onToggle:e=>expand(e.currentTarget.open)},h('summary',null,eventTitle(event)),open && h(Tensors,{event}))
  }
  function DebugPanel({debug,close}){
    const {current,events,status,active,expires,breakpoints}=debug
    const {paused}=studioDebugControls(debug)
    const body=useRef(null)
    useEffect(()=>{if(paused && body.current)body.current.scrollTop=0},[paused,current?.seq])
    const states={starting:'正在启动',running:'运行中',paused:paused?'已暂停':'等待暂停回执',stopping:'正在停止',completed:'已完成',failed:'调试失败',stopped:'已停止'}
    const misses=studioDebugPoints(debug).filter(point=>!point.hit).length
    const pair=studioPauseShapes(debug)
    return h('section',{className:'dls-forward-debug'},
      h('div',{className:'dls-forward-controls'},
        h('strong',{role:'status'},t('前向调试'),' · ',t(debug.pending&&status==='running'?'正在发送指令':states[status])),
        active?(!paused || debug.pending) && h('progress',{'aria-label':t(debug.pending?'正在发送控制命令':states[status])}):
          button('清除调试标记',()=>{debug.dismiss();close()}),
        active && note(paused?`${t('仍占用进程和内存 · 暂停最多 5 分钟')}${expires?` · ${t('截止')} ${new Date(expires).toLocaleTimeString()}`:''}`:t('运行上限 120 秒，不计暂停')),
        active && note(t('离开模型页会停止调试'))),
      h('div',{className:'dls-forward-debug-body',ref:body},
        debug.error && h('p',{role:'alert'},debug.error),
        debug.skipped>0 && note(`${t('高频事件已合并')} ${debug.skipped} · ${t('完整调用请在运行后查看本次实测')}`),
        current && h('div',{key:current.seq},h('strong',null,t(paused?'当前实测':'最近实测'),' · ',eventTitle(current)),
          pair?h('div',null,h('b',null,t('输入')),pair.enter?h(Tensors,{event:pair.enter}):note(t('未采集')),
            h('b',null,t('输出')),pair.exit?h(Tensors,{event:pair.exit}):note(t('待计算'))):h(Tensors,{event:current})),
        !!breakpoints.length && h('details',null,h('summary',null,`${t('断点')} ${breakpoints.length} · ${t('未命中')} ${misses}`),h(Points,{debug})),
        !active && misses>0 && note(t('未命中可能因未调用该模块、调用次数不足或路径绕过模块钩子。')),
        !!events.length && h('details',null,h('summary',null,`${t('最近事件')} · ${events.length}`),
          [...events].sort((a,b)=>b.seq-a.seq).map(event=>h(RecentEvent,{key:event.seq,event})))))
  }

  function DebugToolbar({debug,visible,section,toggle,message,alert,pending,cancel,locked,controls}){
    const lastAction=useRef(null),{active,current,status,breakpoints}=debug
    const paused=studioDebugControls(debug).paused
    React.useLayoutEffect(()=>{
      if(!paused||!visible||document.activeElement!==document.body)return
      const button=lastAction.current
      const target=button?.isConnected&&!button.disabled?button:controls.current
      target?.focus({preventScroll:true})
    },[paused,visible,current?.seq])
    const result=status!=='idle',count=breakpoints.length
    const launch=(fromEntry,primary)=>button(fromEntry?'从入口单步':'运行到断点',()=>debug.open(fromEntry),{
      disabled:locked,className:primary?'dls-primary':'',title:t(fromEntry?'预检并确认后，先停在根模块输入':'预检并确认后，运行到首个命中断点'),
      'aria-keyshortcuts':primary?'F5':undefined})
    const panel=(id,label)=>button(label,()=>toggle(id),{'aria-expanded':section===id,disabled:!!pending||(locked&&id!=='events'&&section!==id)})
    const info=studioPauseSummary(debug,t)
    const state=debug.error || (debug.pending?t('正在发送指令…'):paused?`${t('已暂停')} · ${info}`:
      t(({starting:'正在启动调试…',running:'运行中，等待下一个停点…',stopping:'正在停止…',failed:'调试失败',stopped:'已停止',completed:'调试完成'})[status]||''))
    const misses=result&&!active&&studioDebugPoints(debug).filter(point=>!point.hit).length
    const text=result?state+(misses?` · ${misses} ${t('个断点未命中')}`:''):message
    return h('div',{className:'dls-stepbar',role:'group','aria-label':t('前向单步调试'),ref:controls,tabIndex:-1},
      !active&&count>0&&launch(false,!debug.stopOnEntry),!active&&launch(true,debug.stopOnEntry),
      active&&studioDebugActions(debug).map(({action,label,key,enabled,help})=>h('button',{type:'button',key:action,
        'data-action':action,'aria-keyshortcuts':key,disabled:!enabled,title:`${t(help)} (${key})`,
        onClick:e=>{lastAction.current=e.currentTarget;debug.control(action)}},t(label),h('kbd',{'aria-hidden':true},key))),
      !active&&panel('points',`${t('断点')} ${count}`),
      !active&&panel('debug','调试设置'),!active&&panel('forward','一次前向'),
      pending&&button('取消',cancel),
      result&&panel('events','调试详情'),
      h('span',{role:debug.error||(!result&&alert)?'alert':'status',title:text,'data-paused':paused},text))
  }

  function Editor({graph,visible,modelPane=true,python,onRecord,onShapes,onPending,onInvalidate,onDirty,signature,suppliedShapes,analysis,onArmed,onRetry,debug,onSourceOnly,
                   fields,restored,onFailure,onBegin,hasFailure,repairBusy,onExperimentUse}){
    const {entry,inputs:ports}=signature
    const early=analysis?.phase==='choice', ready=analysis?.phase==='ready',ai=analysis?.phase==='forward'&&analysis.mode==='ai'
    const checking=analysis?.phase==='reuse'
    const {sessionId,workspace}=api.context()
    const project=sessionId && workspace && JSON.stringify([sessionId,workspace])
    const reused=project && trustedPython?.project===project?trustedPython.path:''
    const {plan,experiment,match:matchSource}=studioExperimentContext(analysis)
    const initial=restored?.settings??plan?.settings
    const [draft,setRows]=useState(()=>initial?.rows??studioForwardRows(ports,suppliedShapes))
    const [small,setSmall]=useState(initial?.small??!!analysis),[adopted,adopt]=useState(!!initial)
    const [params,setParams]=useState(()=>initial?.params??Object.fromEntries((entry.required||[]).map(k=>[k,''])))
    const [bindings,setBindings]=useState(initial?.bindings??''),[path,setPath]=useState(initial?.path??(reused || python || ''))
    const [open,expand]=useState(!!initial),[preview,show]=useState(null)
    const [review,showReview]=useState(false)
    const prompted=useRef(false),needsRescan=useRef(false)
    const [pending,wait]=useState(''),[error,report]=useState(''),[status,say]=useState('')
    const request=useRef(null),resultPanel=useRef(null),live=useRef(null),touched=useRef(!!initial)
    const drawer=useRef(null),controls=useRef(null),autoScope=useRef(null)
    const handledCheck=useRef(debug?.preflightToken||0),[attempt,refocus]=useState(0)
    const [aux,inspect]=useState('')
    const [permit,arm]=useState(null)
    const [debugMode,setDebugMode]=useState(!!restored?.debugMode)
    const canDebug=debugReady(analysis) && !!debug && !debug.locked && !debug.active && !debug.pending && !permit && !pending
    const debugging=debugMode && debugReady(analysis) && !!debug && !permit
    const rows=useMemo(()=>small?studioSmallRows(ports,draft,bindings):draft,[ports,draft,bindings,small])
    const validPath=/^(?:[a-z]:[\\/]|\/(?!\/))/i.test(path.trim()) && !/[\x00-\x1f]/.test(path)
    const resolved=useMemo(()=>{
      try{
        const conflict=signature.warnings?.find(text=>text.includes('静态维度约束冲突'))
        if(conflict)return {error:conflict}
        return resolveStudioDraft(signature,rows,bindings,params)
      }catch(e){return {error:showError(e),field:e.field}}
    },[signature,rows,bindings,params])
    const inputShapes=resolved.inputs?.map(row=>row.shape??null)
    const shapes=JSON.stringify(((adopted || !small) && inputShapes) || suppliedShapes || [])
    const scope=JSON.stringify([project,graph.id,graph.revision,path.trim(),resolved,experiment])
    const match=useStudioExperimentMatch(React,api,graph,resolved,matchSource,visible&&modelPane)
    const hold=studioExperimentHold(match)
    const hideEnvironment=checking||hold||!!(matchSource&&resolved.error)
    const manualRecovery=useRef(!!restored)
    const edited=useRef(!!initial),modified=useRef(!!restored)
    React.useLayoutEffect(()=>{
      if(!fields)return
      fields.current={
        snapshot:()=>({form:{rows,params,bindings,path,small},inputs:resolved.inputs,params:resolved.params,error:resolved.error,edited:edited.current,modified:modified.current}),
        discardPreview:()=>reset(),
        release:()=>{reset();manualRecovery.current=true},
        edit(){
          reset();inspect('');expand(true);setDebugMode(false);manualRecovery.current=true
          refocus(n=>n+1)
          requestAnimationFrame(()=>{
            const box=drawer.current
            if(!box||box.querySelector('[data-problem=true]'))return
            const target=box.querySelector('.dls-forward-shape:enabled')||box.querySelector('input:enabled,select:enabled')
            target?.focus({preventScroll:true});target?.scrollIntoView({block:'nearest'})
          })
        },
        prepare(preflight){
          expand(true);refocus(n=>n+1)
          if(preflight&&!resolved.error&&validPath)submit('preview')
        }
      }
      return ()=>{fields.current=null}
    })
    const current=useRef(null)
    React.useLayoutEffect(()=>{
      current.current={scope,visible:visible&&modelPane,requestId:analysis?.requestId}
      return ()=>{current.current=null}
    },[scope,visible,modelPane,analysis?.requestId])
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
      if(token?.run)token.away=true
      if(token?.action==='after')revoke(token.ticket)
      if(token && !token.run)token.ignore=true
      // Keep only the explanation while the user visits DSH's permission
      // menu. Neither a signed ticket nor an armed run may survive leaving.
      release();arm(null);showReview(false);report('');say('')
      show(previous=>previous?.allowed===false&&!previous.ticket?previous:null)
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
    useEffect(()=>{if(!visible||!modelPane)leave()},[visible,modelPane])
    useEffect(()=>{
      if(!preview?.ticket)return
      const expire=()=>{
        if(live.current?.ticket!==preview.ticket)return
        const prior=live.current.armed
        reset(true);report(t(prior?'预约已过期，本次不会自动运行。请重新预检。':'预检已过期，请重新预检。'))
      }
      const timer=setTimeout(expire,Math.max(0,preview.expires-Date.now()))
      return ()=>clearTimeout(timer)
    },[preview])
    useEffect(()=>{
      if(!visible || !live.current || request.current)return
      const {action,next}=studioForwardTransition(permit,analysis,!document.hidden,scope)
      const mismatch=(ready && analysis.shapes?.length && JSON.stringify(analysis.shapes)!==JSON.stringify(inputShapes)) ||
        (permit && permit.shapes!==JSON.stringify(inputShapes))
      if(action==='revoke' || preview?.scope!==scope || (preview?.early && ((!early && !ready && !ai) || mismatch))){
        if(mismatch)adopt(false)
        reset();report(t(mismatch?'会话形状与预检不符。已保留填写的输入，请核对后重新预检。':'本轮分析或输入已变化，预检已失效。请重新预检。'))
      }else if(action==='consume'){
        if(modelPane&&api.modelPaneActive?.())submit('after')
      }
      else if(next!==permit)arm(next)
    },[visible,modelPane,permit,analysis,scope,preview,pending,early,ready])
    const launch=studioLaunchStep(resolved,validPath,preview)
    useEffect(()=>{
      if(!ai)return
      expand(true);refocus(n=>n+1)
    },[ai])
    // Only preflight once per edit. Expiry, cancellation and failed runs require a manual retry.
    useEffect(()=>{
      if(hold||manualRecovery.current||hasFailure||repairBusy||!studioAutoPreflight(analysis,launch,{visible,modelPane,permit,preview,pending,scope,previous:autoScope.current}))return
      const timer=setTimeout(()=>{
        if(!document.hidden&&api.modelPaneActive?.()&&!request.current&&!live.current)submit('preview',false,true)
      },400)
      return ()=>clearTimeout(timer)
    },[ai,visible,modelPane,permit,preview,pending,launch.field,scope,hasFailure,repairBusy,hold])
    const result=debug&&debug.status!=='idle'
    const section=aux==='events'&&!result?'':aux||(open&&!result?(debugging?'debug':'forward'):'')
    function closeDrawer(){
      inspect('');expand(false);controls.current?.focus({preventScroll:true})
    }
    function toggle(id){
      if(pending)return
      if(section===id){closeDrawer();return}
      if(id==='points'||id==='events'){
        if(id==='points')debug.enterDetail()
        inspect(id);expand(false);return
      }
      switchDebug(id==='debug')
    }
    React.useLayoutEffect(()=>{
      if(!visible||!modelPane||!open||review)return
      if(preview||error){resultPanel.current?.scrollIntoView({block:'nearest'});return}
      if(!attempt||!drawer.current)return
      const issue=drawer.current.querySelector('[data-problem=true]')
      if(!issue)return
      const parent=issue.closest('details')
      if(parent)parent.open=true
      const target=issue?.matches('input,select,button')?issue:issue?.querySelector('[data-confirm],.dls-forward-shape,.dls-forward-path')||
        issue?.querySelector('input:enabled,select:enabled,button:enabled,summary')||issue
      target?.focus({preventScroll:true});target?.scrollIntoView({block:'center'})
    },[attempt,preview,error,visible,modelPane,open,debugging,ai,review])
    function reset(keepReview=false){
      release();arm(null);show(null);report('');say('')
      if(!keepReview)showReview(false)
    }
    function showPreflight(result,automatic=false){
      const state=studioForwardStatus({preview:result})
      needsRescan.current=!!state.manual
      if(state.kind==='ready' && project)trustedPython={project,path:path.trim()}
      live.current=state.kind==='ready'?{ticket:result.ticket}:null
      show({...result,scope,early})
      if(state.manual){
        if(result.ticket)revoke(result.ticket)
        showReview(false)
        onFailure?.({phase:'preview',blocked:state.kind,inputs:resolved.inputs})
        return
      }
      if((!automatic||!prompted.current)&&!document.hidden&&api.modelPaneActive?.()){
        prompted.current=true;showReview(true)
      }
    }
    function switchDebug(next){
      if(!canDebug || request.current || live.current?.armed)return
      if(debug.status!=='idle')debug.dismiss()
      if(next)debug.enterDetail()
      inspect('');setDebugMode(next);expand(true);say('')
    }
    // Only an explicit launch request opens the drawer and attempts a read-only preflight.
    // A repeat click must direct the user to the blocker even when the drawer was already open.
    useEffect(()=>{
      if(!debug){handledCheck.current=0;return}
      if(debug.preflightToken===handledCheck.current)return
      handledCheck.current=debug.preflightToken
      if(!debug.preflightToken||!visible||!modelPane||!canDebug||request.current||document.hidden)return
      inspect('');setDebugMode(true);expand(true);refocus(n=>n+1);say('');report('')
      if(preview&&studioForwardStatus({preview}).manual)recheck()
      else if(preview)showReview(true)
      else if(launch.field==='preview')submit('preview')
    },[debug?.preflightToken])
    async function startDebug(event,trust){
      if(!debugging || debug.locked || !visible || !modelPane || document.hidden || request.current || resolved.error || !validPath)return
      const confirmation=studioConsumeDebugTicket({debug,analysis,permit,preview,trust,scope},live,event.isTrusted)
      if(!confirmation)return
      const token=request.current={run:true,action:'debug'}
      reset();closeDrawer();setDebugMode(false)
      try{await debug.start(confirmation.ticket,confirmation.trustPartial)}
      catch(e){if(request.current===token){report(showError(e));setDebugMode(true);expand(true)}}
      finally{if(request.current===token)request.current=null}
    }
    function change(set,value){
      if(set!==setPath){edited.current=true;modified.current=true;touched.current=true}
      autoScope.current=null;reset();onInvalidate(null);onDirty?.(true);set(value)
    }
    function edit(i,patch){
      touched.current=true
      if('suggestedShape' in patch)Object.assign(patch,{shape:rows[i].shape,edited:true})
      change(setRows,studioForwardEdit(ports,draft,i,patch))
    }
    function skip(){reset();adopt(false);expand(false);setDebugMode(false);say('已跳过一次前向')}
    async function submit(action,trust=false,automatic=false){
      if(hold || !visible || !modelPane || document.hidden || request.current || resolved.error || !validPath || repairBusy)return
      if(action==='preview'&&needsRescan.current)return recheck(automatic)
      const run=action==='run' || action==='after'
      if(action==='after')trust=permit?.trustPartial===true
      if(action!=='preview' && (!studioForwardGate(preview,trust) || preview.scope!==scope || live.current?.ticket!==preview.ticket))return
      if(action==='after' && (!live.current.armed || studioForwardTransition(permit,analysis,visible,scope).action!=='consume'))return
      if(action==='arm' && (!early || !(preview.expires>Date.now()) || !/^[a-f0-9]{32}$/.test(analysis.requestId)))return
      if(action==='run' && (early || permit))return
      if(ai)autoScope.current=scope
      const token=request.current={run,action,ticket:preview?.ticket,measurementId:ai&&run?analysis.requestId:null}
      if(run||action==='preview')onBegin?.()
      expand(true)
      onPending(true);onInvalidate(null);onDirty?.(true);touched.current=true;adopt(true)
      if(run){live.current=null;onArmed?.(false)}
      if(action!=='arm')reset()
      else showReview(false)
      wait(run?'正在执行一次前向…':action==='arm'?'正在预约…':'正在预检…')
      try{
        if(action==='preview'){
          const result=await api.quickPreview({model:graph.id,revision:graph.revision,python:path.trim(),inputs:resolved.inputs,params:resolved.params,...(experiment?{experiment}:{})})
          if(request.current!==token || token.ignore || token.cancelling || token.stop){
            revoke(result.ticket);if(request.current===token)say('已放弃预检结果，未运行前向');return
          }
          showPreflight(result,automatic)
          return
        }
        if(action==='arm'){
          const result=await api.quickArm(preview.ticket,analysis.requestId,preview.partial && trust)
          if(request.current!==token || token.ignore || token.cancelling || live.current?.ticket!==preview.ticket){revoke(preview.ticket);return}
          if(result.armed!==true || !(result.expires>Date.now()))throw new Error(t('预约无效，请重新预检。'))
          live.current.armed=true
          arm({scope,shapes:JSON.stringify(inputShapes),requestId:analysis.requestId,mode:analysis.mode,expires:result.expires,trustPartial:preview.partial&&trust===true})
          show({...preview,expires:result.expires});onArmed?.(true);expand(false);say('已预约，选择分析方式后运行一次')
          return
        }
        const result=await studioForwardRun(api,analysis,action==='after',preview.ticket,preview.partial && trust)
        if(request.current!==token || token.cancelling || token.stop){
          if(ai&&(token.cancelling||token.stop))api.revokeMeasurement(analysis.requestId).catch(()=>{})
          if(request.current===token&&ai){
            const {next,message}=studioCancelledForward(analysis,token.stop,result.record)
            if(next){expand(false);onRecord(result.record,next,message)}
            else{onRetry(analysis.requestId);report(message)}
          }else if(request.current===token&&result.status==='completed')onRecord(result)
          return
        }
        token.record=ai?result.record:result
        if(ai){
          const next=studioMeasuredRound(analysis,result,inputShapes)
          if(token.away||document.hidden||!api.modelPaneActive?.())next.phase='waiting'
          expand(false)
          onRecord(result.record,next,result.measurementNotice)
          return
        }
        const record=result
        if(record.status==='completed')say('前向完成')
        else if(studioComplexGap(record))say('前向已返回，复数统计缺失。')
        else{
          onFailure?.({phase:'run',record,inputs:resolved.inputs})
          report(record.error || t('采集不完整，请查看调用记录和采集说明。'))
        }
        if(record.status==='completed' || record.events?.length)onRecord(record)
      }catch(e){
        if(ai&&run&&(request.current===token&&!token.away||token.stop))api.revokeMeasurement(analysis.requestId).catch(()=>{})
        if(request.current===token){
          if(ai&&run)onRetry(analysis.requestId)
          reset()
          if(token.stop)report(studioCancelledForward(analysis,token.stop,null,showError(e)).message)
          else if(token.ignore)say('已放弃本次请求')
          else{
            if(run||action==='preview')onFailure?.({phase:run?'run':'preview',record:token.record,message:showError(e),inputs:resolved.inputs})
            report(showError(e))
          }
        }
      }
      finally{if(request.current===token){request.current=null;wait('');onPending(false)}}
    }
    async function cancel(){
      const token=request.current
      if(!token || token.cancelling)return
      if(token.action==='recheck'){
        token.ignore=true;token.cancelling=true;showReview(false);wait('正在结束重新检查…');return
      }
      token.cancelling=true;if(ai)token.stop='pending';wait('正在取消…')
      if(token.measurementId)api.revokeMeasurement(token.measurementId).catch(()=>{})
      if(token.action==='arm'){reset();say('已撤回预约');return}
      try{
        const result=await api.cancel()
        if(request.current!==token)return
        if(ai)token.stop=result?.cancellationRequested?'requested':'ended'
        if(!result?.cancellationRequested){token.cancelling=false;wait('任务已结束，正在核对结果…')}
      }catch(e){if(request.current===token){
        if(ai)token.stop='failed'
        token.cancelling=false;report(t('撤销请求失败。')+showError(e));wait('等待任务结束…')
      }}
    }
    function dismissReview(){
      const token=request.current
      if(token?.action==='recheck')token.ignore=true
      showReview(false)
    }
    async function recheck(automatic=false){
      if(hold||request.current||!visible||!modelPane||document.hidden||resolved.error||!validPath||repairBusy)return
      const token=request.current={action:'recheck'}
      const valid=()=>request.current===token&&!token.ignore&&current.current?.visible===true&&
        current.current.scope===scope&&current.current.requestId===analysis?.requestId&&!document.hidden&&api.modelPaneActive?.()===true
      reset(true);expand(true);onBegin?.();onPending(true);onInvalidate(null);onDirty?.(true);touched.current=true;adopt(true)
      if(ai)autoScope.current=scope
      wait('正在重新核对入口和输入…')
      try{
        const result=await studioReviewPreflight(api,{valid,graph,python,inputs:resolved.inputs,params:resolved.params,path:path.trim(),experiment})
        if(!valid()||!result){
          if(result?.ticket)revoke(result.ticket)
          if(request.current===token)say('已放弃重新检查，未运行前向。')
          return
        }
        showPreflight(result,automatic)
      }catch(e){
        if(request.current===token&&!token.ignore){
          showReview(false);report(showError(e))
          onFailure?.({phase:'preview',message:showError(e),inputs:resolved.inputs})
        }
      }finally{
        if(request.current===token){request.current=null;wait('');onPending(false)}
      }
    }
    function approve(event){
      if(!review||request.current||permit||pending||resolved.error||!validPath)return
      const confirmation=studioForwardApproval({event,preview,scope,live:live.current,status:step,
        visible:visible&&modelPane&&!document.hidden&&api.modelPaneActive?.()===true})
      if(!confirmation){
        if(event.isTrusted&&event.detail<=1){reset(true);report(t('本次预检已失效，请重新检查。'))}
        return
      }
      if(debugging)return startDebug(event,confirmation.trustPartial)
      return submit(early?'arm':'run',confirmation.trustPartial)
    }
    function portEditor(port,i){
      const row=rows[i], kinds=forwardKinds(port), dims=studioPortShape(port,rows)
      const constraints=Object.entries(port.divisible || {}).map(([axis,n])=>`第 ${Number(axis)+1} 轴须能被 ${n} 整除`)
      for(const [axis,n] of Object.entries(port.minimum||{}))constraints.push(`第 ${Number(axis)+1} 轴至少为 ${n}`)
      const tensor=kinds.includes('tensor'), pendingAdvice=row.suggestedShape || row.suggestedDtype
      const source=[formatSource(port.source),Array.isArray(port.evidence)?port.evidence.join(' · '):port.evidence,port.recommendation].filter(Boolean).join(' · ')
      const suggestion=tensor && forwardTemplate(port,rows,i).suggestedShape
      const problem=launch.field===`input:${i}`
      const details=[source,port.keywordOnly&&t('仅限关键字参数'),row.supplied&&t('会话指定形状'),
        suggestion&&`${t(dims?'建议补全':'建议形状')} ${suggestion}`,port.whenNone&&`${port.whenNone.param}=None 时 ${forwardShape(port.whenNone.shape)}`,
        ...constraints].filter(Boolean)
      return h('div',{key:port.name,className:'dls-forward-port','data-problem':problem||undefined},
        h('div',{className:'dls-port-heading'},h('strong',null,port.name),dims&&h('code',null,forwardShape(dims)),
          !dims&&row.kind==='tensor'&&note(t('请核对轴数与尺寸')),
          row.kind==='none'&&note(t('本次省略')),studioPortKind(port)==='unknown'&&note(t('可更改类型'))),
        h('div',{className:'dls-port-fields'},kinds.length>1 && select('类型',row.kind,kinds.map(k=>[k,forwardTypes[k]]),kind=>edit(i,{kind,value:''})),
          row.kind==='none' && tensor && note(`${row.dtype} ${row.shape}`),
          row.kind==='tensor' && field('形状',row.shape,shape=>edit(i,{shape}),{className:'dls-forward-shape',placeholder:t('请填写各轴尺寸'),maxLength:512}),
          row.kind==='tensor' && select('数据类型',row.dtype,Object.keys(studioDtypes).map(k=>[k,k]),dtype=>edit(i,{dtype,fill:['randn','small'].includes(row.fill) && !dtype.includes('float')?'zeros':row.fill})),
          row.kind==='tensor' && select('填充',row.fill,[['zeros','全零'],['ones','全一'],...(row.dtype.includes('float')?[['small','小随机数 0.01～0.1'],['randn','标准正态']]:[])],fill=>edit(i,{fill})),
          row.kind==='bool' && select('布尔值',String(row.value),[['','请选择'],['true','True'],['false','False']],v=>edit(i,{value:v===''?'':v==='true'})),
          row.kind==='scalar' && field('数值',row.value,value=>edit(i,{value}))),
        row.kind==='tensor' && pendingAdvice && button(row.suggestedShape?(row.suggestedDtype?'确认形状和数据类型建议':'确认形状建议'):'确认数据类型建议',()=>edit(i,{suggestedShape:null,suggestedDtype:null}),{'data-confirm':true}),
        problem&&h('small',{className:'dls-field-error'},missing),
        (details.length>0||Array.isArray(port.example))&&h('details',{className:'dls-port-explanation'},h('summary',null,t('形状依据')),
          ...details.map((text,index)=>h('p',{key:index},text)),
          row.kind==='tensor' && Array.isArray(port.example) && button(`使用示例 ${forwardShape(port.example)}`,()=>edit(i,{shape:forwardShape(port.example)}))))
    }
    const summary=rows.map((row,i)=>h('code',{key:row.name},row.kind==='none'?`${row.name} = None`:
      studioForwardSummary(ports[i],row,resolved.inputs?.[i]?.shape,t),row.kind==='tensor' && ` · ${{small:'0.01～0.1',randn:'标准正态',zeros:'全零',ones:'全一'}[row.fill]}`))
    const cost=inputShapes?studioInputBytes(resolved.inputs):experiment?studioExperimentCost(rows):null
    const estimate=cost==null?'':`${cost.toLocaleString()} ${t('字节')}`
    const missing=launch.message&&t(launch.message)
    const step=studioForwardStatus({preview,missing,field:launch.field,pending,error,permit,debugging,early,locked:debug?.locked})
    const required=[],options=[]
    for(const [i,port] of ports.entries())(port.optional?options:required).push(i)
    const optionalNames=options.map(i=>ports[i].name).join('、')
    const interpreterField=()=>h('div',{'data-problem':launch.field==='python'||undefined},
      h(EnvironmentPicker,{key:project,active:visible&&modelPane,path,onPath:v=>change(setPath,v)}),
      reused && (path===reused?note(t('本会话在此项目中已通过预检')):button('复用上次解释器',()=>change(setPath,reused))))
    const withdraw=()=>button('撤回预约',()=>{reset();say('已撤回预约')})
    const next=()=>{
      if(missing){expand(true);refocus(n=>n+1);return}
      if(permit){reset();say('已撤回预约');return}
      if(step.manual)return recheck()
      if(error&&hasFailure){recheck();return}
      if(preview||error){showReview(true);return}
      submit('preview')
    }
    const docked=!!debug&&!early&&!permit
    const alert=!!error||!!(debugging&&open&&(missing||preview&&!preview.allowed))
    const message=pending||error||status||(permit?t('已预约，等待分析完成'):debug?.locked?t('请先完成当前操作或处理新图解。'):
      preview?t(step.title):
      debugging&&open?missing||t('已就绪，请预检输入。'):
      debug?.breakpoints.length?`${debug.breakpoints.length} ${t('个断点')} · F5 ${t(debug.stopOnEntry?'从入口单步':'运行到断点')}`:
      `${ports.length} ${t('个输入')} ${estimate} · ${t('在详细图点击「入」或「出」设断点')}`)
    const titles={debug:'调试设置',points:'断点管理',events:'调试详情',forward:'一次前向'}
    const heading=docked&&section&&h('div',{className:'dls-drawer-title'},
      h('strong',null,t(titles[section])),button('关闭',closeDrawer,{'aria-label':t('关闭侧栏'),disabled:!!pending}))
    const keyDown=e=>{if(e.key==='Escape'&&!pending&&!review){e.stopPropagation();closeDrawer()}}
    const panelProps={className:'dls-debug-drawer',onKeyDown:keyDown,'aria-label':t(titles[section]||'调试设置')}
    const paramFields=Object.keys(params).map(key=>{
      const problem=launch.field===`param:${key}`
      return h('div',{key},field(key,params[key],v=>change(setParams,{...params,[key]:v}),
        {placeholder:t('必填，整数或 true / false'),'data-problem':problem||undefined,'aria-invalid':problem||undefined}))
    })
    const attention=['error','readonly','blocked','expired','missing','constraint','locked'].includes(step.kind)
    const executionHint=debugging?t(debug.stopOnEntry?'确认后先停在根模块输入。':'确认后运行到所设断点。')+t(debugLimit):''
    const sourceOnly=ai&&onSourceOnly?()=>{reset();onSourceOnly()}:null
    const decision=h('div',{className:'dls-forward-decision','data-state':step.kind,ref:resultPanel},
      h('div',{className:'dls-forward-feedback',role:attention?'alert':'status'},
        h('strong',null,t(step.title)),step.hint&&h('span',null,t(step.hint)),
        step.kind==='readonly'&&note(t('可在当前项目会话输入 /permission 查看可用权限。')),
        status&&!pending&&!permit&&!preview&&!error&&note(t(status))),
      h('div',{className:'dls-forward-actions'},pending?h(React.Fragment,null,h('progress',{'aria-label':t(pending)}),
        !docked&&button('取消',cancel)):
        h(React.Fragment,null,
          sourceOnly&&button('仅按源码分析',sourceOnly,{title:t('跳过实测，准备不关联运行记录的绘图草稿')}),
          !early&&!debugging&&!ai&&!permit&&button('跳过',skip),
          step.kind!=='locked'&&button(error&&hasFailure&&!missing?'重新预检':step.action,next,{disabled:repairBusy,className:permit?'':'dls-primary','aria-haspopup':missing||permit||step.manual?undefined:'dialog'}))))
    const visibleForm=open||ai||checking
    return h('section',{className:`dls-forward${docked?' dls-docked':''}`},
      docked?h(DebugToolbar,{debug,visible,section,toggle,message,alert,pending,cancel,locked:!canDebug,controls}):!ai&&!checking&&h('div',{className:'dls-forward-head'},
        h('button',{type:'button',className:'dls-forward-line','aria-expanded':open,disabled:!!pending,onClick:()=>expand(!open)},
          h('strong',null,t(early?'提前设置一次前向':ready?'一次前向':'入口输入')),
          h('span',{className:'dls-forward-summary'},`${ports.length} ${t('个输入')}`,estimate && note(estimate)),
          h('span',null,t(pending || (open?'收起':status || (error?'查看错误':preview?'查看预检':'编辑输入'))),open?' ▴':' ▾')),
        !open && permit && withdraw(),
        pending && !open && button('取消',cancel),
        !open && ready && !pending && !permit && !status && h('div',{className:'dls-forward-actions'},
          button(step.action,next),button('跳过',skip))),
      docked&&(section==='points'||section==='events')&&h('aside',panelProps,heading,section==='points'?
        h(Breakpoints,{debug,graph}):h(DebugPanel,{debug,close:closeDrawer})),
      !docked&&!visibleForm && !status && (error || (ready&&missing)||preview) && h('small',{className:'dls-forward-hint',role:'status'},error || missing || t(step.title)),
      visibleForm && !result && h('div',docked?{...panelProps,ref:drawer}:{className:'dls-inline-forward',ref:drawer},heading,
      match&&h('div',{className:'dls-forward-decision'},
        h('div',{className:'dls-forward-feedback',role:match.error?'alert':'status'},
          match.pending?h('progress',{'aria-label':t('正在核对实验实测')}):null,
          h('strong',null,t(match.pending?'正在匹配当前输入…':match.error?'无法匹配，请核对配置和输入':match.row?'已找到匹配实测，无需解释器':'准备一次前向')),
          h('span',null,match.error||match.notice||match.row?.summary||(!match.pending&&t('未找到匹配实测。请选择运行环境。'))),
          match.row&&note([match.row.runId.slice(0,8),match.row.environment].filter(Boolean).join(' · '))),
        h('div',{className:'dls-forward-actions'},
          match.error&&button('重新匹配',match.retry,{disabled:repairBusy}),
          match.row&&button('主动重测',match.retest,{disabled:repairBusy}),
          match.row&&button('复用并准备草稿',()=>onExperimentUse(match.row),{disabled:repairBusy,className:'dls-primary'}))),
       !checking&&!hold&&!(ai&&experiment&&cost>64*1024*1024)&&decision,
       cost>64*1024*1024&&h('p',{role:'alert',className:'dls-field-error'},t(ai&&experiment?.mode==='original'?'合成输入超过 64 MiB，无法运行。请在上方切换到轻量验证，保留当前入口与预设。':'合成输入超过 64 MiB，无法运行。请核对配置或减小输入尺寸。')),
      h('div',{className:'dls-forward-body'},
        debugging&&h('div',{className:'dls-forward-setup'},
          h('strong',null,t(debug.stopOnEntry?'从入口单步':'运行到断点')),
          debug.breakpoints.length>0&&note(`${debug.breakpoints.length} ${t('个断点')}`)),
        (!hideEnvironment||paramFields.length>0)&&h('fieldset',{disabled:!!pending||repairBusy,className:'dls-run-group'},h('legend',null,t(hideEnvironment?'必填构造参数':'运行环境')),
          !hideEnvironment&&interpreterField(),!hideEnvironment&&paramFields.length>0&&h('strong',null,t('必填构造参数')),...paramFields,
          h('details',null,h('summary',null,t('模型入口')),note([entry.name,entry.preset?.name,formatSource(entry),entry.reason].filter(Boolean).join(' · ')))),
        launch.field==='summary'?h('details',{className:'dls-run-fold','data-problem':true},h('summary',null,t('入口约束与处理方法')),
          h('p',null,missing),h('p',null,t('核对入口和共享维度。至少启用一个张量输入。若源码中的维度约束冲突，请核对当前模型配置后重新分析。')),
          ...(signature.warnings||[]).filter(text=>text!==missing).map((text,i)=>h('p',{key:i},text))):
          (signature.warnings||[]).map((text,i)=>h('p',{key:i},text)),
        h('fieldset',{disabled:!!pending||repairBusy,className:'dls-run-group'},
          h('legend',null,t('合成输入'),note(`  ${required.length} ${t('个必填')} · ${options.length} ${t('个可选')}${estimate?' · '+estimate:''}`)),
          ...required.map(i=>portEditor(ports[i],i)),
          options.length>0&&h('details',{className:'dls-run-fold'},h('summary',null,t('可选输入'),'　',note(optionalNames)),
            ...options.map(i=>portEditor(ports[i],i))),
          h('details',{className:'dls-run-fold'},h('summary',null,t('维度绑定与输入建议'),bindings&&note(`  ${bindings}`)),
            field('维度绑定',bindings,value=>{touched.current=true;change(setBindings,value)},{placeholder:'B=1, H=224, W=224',maxLength:2048,'data-problem':launch.field==='bindings'||undefined}),
            !small && !experiment && button('建议小尺寸输入',()=>{adopt(false);change(setSmall,true)}),
            small&&h('p',null,t('批次优先取 1，序列参考 8，空间轴参考 32。请核对固定轴、整除要求和掩码。')),
            small&&!ai&&!checking&&!adopted&&!resolved.error&&button('将形状用于静态图',()=>{touched.current=true;change(adopt,true)}))),
        note(t('CPU 单线程 · 种子 17 · 仅合成输入限 64 MiB，不含模型内存')))),
      review&&!step.manual&&visible&&modelPane&&h(ForwardReview,{state:step,preview,project:workspace,graph,entry,path:path.trim(),summary,estimate,
        early,ai,debugging,experimentLabel:experiment&&studioExperimentLabel(experiment),settings:plan?.summary,effective:plan?.effective,
        debugHint:executionHint,onDismiss:dismissReview,onRecheck:recheck,onApprove:approve,onSourceOnly:sourceOnly}))
  }
  return function Forward(props){
    const {graph,displayId}=props, signature=graph?.nodes?.[0]?.signature
    if(!signature?.entry || !Array.isArray(signature.inputs))return props.debug?.active?h(DebugPanel,{debug:props.debug}):
      h('div',{className:'dls-forward'},note(t('未解析到入口签名，请重新扫描或使用诊断配置。')))
    return h(Editor,{...props,signature,key:JSON.stringify([graph.id,graph.revision,props.analysis?.editorId || props.analysis?.requestId || displayId])})
  }
}
