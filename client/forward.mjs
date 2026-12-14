import { studioDtypes, studioPortKind, studioPortShape, resolveStudioDraft } from '../plugin/core/input-spec.js'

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
  if('dtype' in patch)next[i].suggestedDtype=null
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
    (preview.partial===false || (preview.partial===true && trust===true))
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

  function Editor({graph,visible,python,onRecord,onShapes,onPending,onInvalidate,onDirty,signature,suppliedShapes}){
    const {entry,inputs:ports}=signature
    const [rows,setRows]=useState(()=>studioForwardRows(ports,suppliedShapes))
    // 会话形状已通过静态校验。缺少运行参数或超过合成预算时仍可用于图解。
    const [initialShapes,retain]=useState(()=>suppliedShapes || [])
    const [params,setParams]=useState(()=>Object.fromEntries((entry.required||[]).map(k=>[k,''])))
    const [bindings,setBindings]=useState(''),[path,setPath]=useState(python || '')
    const [open,expand]=useState(false),[preview,show]=useState(null),[trust,accept]=useState(false)
    const [pending,wait]=useState(''),[error,report]=useState(''),[status,say]=useState('')
    const request=useRef(null),resultPanel=useRef(null)
    const validPath=/^(?:[a-z]:[\\/]|\/(?!\/))/i.test(path.trim()) && !/[\x00-\x1f]/.test(path)
    const resolved=useMemo(()=>{
      try{return resolveStudioDraft(signature,rows,bindings,params)}catch(e){return {error:showError(e)}}
    },[signature,rows,bindings,params])
    const shapes=JSON.stringify(resolved.inputs?.map(row=>row.shape??null) || initialShapes)
    useEffect(()=>{onShapes(previous=>JSON.stringify(previous)===shapes?previous:JSON.parse(shapes))},[shapes,onShapes])
    useEffect(()=>()=>{request.current=null;onPending(false)},[onPending])
    useEffect(()=>{
      if(!visible){
        show(null);accept(false)
        if(request.current && !request.current.run)request.current.ignore=true
      }
    },[visible])
    useEffect(()=>{if(visible && (preview || error))resultPanel.current?.scrollIntoView({block:'nearest'})},[preview,error,visible])
    function reset(){show(null);accept(false);report('');say('')}
    function change(set,value){reset();onInvalidate(null);onDirty?.(true);set(value)}
    function edit(i,patch){
      if('kind' in patch || 'shape' in patch)retain([])
      change(setRows,studioForwardEdit(ports,rows,i,patch))
    }
    async function submit(run){
      if(!visible || request.current || resolved.error || !validPath || (run && !studioForwardGate(preview,trust)))return
      const token=request.current={run}
      onPending(true);onInvalidate(null);reset();wait(run?'正在执行一次前向…':'正在预检…')
      try{
        if(!run){
          const result=await api.quickPreview({model:graph.id,revision:graph.revision,python:path.trim(),inputs:resolved.inputs,params:resolved.params})
          if(request.current===token && !token.ignore && !token.cancelling)show(result)
          return
        }
        const record=await api.quickRun(preview.ticket,preview.partial && trust)
        if(request.current!==token||token.cancelling)return
        if(record.status==='completed')say('前向完成')
        else report(record.error || t('前向未完成，请查看调用记录并修正输入'))
        if(record.status==='completed' || record.events?.length)onRecord(record)
      }catch(e){if(request.current===token){if(token.cancelling)say('已取消');else report(showError(e))}}
      finally{if(request.current===token){request.current=null;wait('');onPending(false)}}
    }
    async function cancel(){
      const token=request.current
      if(!token || token.cancelling)return
      token.cancelling=true;wait('正在取消…')
      try{
        const result=await api.cancel()
        if(request.current===token && !result?.cancellationRequested){token.cancelling=false;wait('正在核对结果…')}
      }catch(e){if(request.current===token){token.cancelling=false;report(showError(e));wait('等待任务结束…')}}
    }
    function portEditor(port,i){
      const row=rows[i], kinds=forwardKinds(port), dims=studioPortShape(port,rows)
      const constraints=Object.entries(port.divisible || {}).map(([axis,n])=>`第 ${Number(axis)+1} 轴须能被 ${n} 整除`)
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
        h('div',null,kinds.length>1 && select('类型',row.kind,kinds.map(k=>[k,forwardTypes[k]]),kind=>edit(i,{kind,value:kind==='bool'?false:''})),
          row.kind==='none' && tensor && button(`${t('启用张量')} ${row.dtype} ${row.shape}`,()=>edit(i,{kind:'tensor'})),
          row.kind==='tensor' && field('形状',row.shape,shape=>edit(i,{shape}),{className:'dls-forward-shape',placeholder:t('请填写各轴尺寸'),maxLength:512}),
          row.kind==='tensor' && select('数据类型',row.dtype,Object.keys(studioDtypes).map(k=>[k,k]),dtype=>edit(i,{dtype,fill:row.fill==='randn' && !dtype.includes('float')?'zeros':row.fill})),
          row.kind==='tensor' && select('填充',row.fill,[['zeros','全零'],['ones','全一'],...(row.dtype.includes('float')?[['randn','标准正态']]:[])],fill=>edit(i,{fill})),
          row.kind==='tensor' && pendingAdvice && button(row.suggestedShape?(row.suggestedDtype?'确认形状和数据类型建议':'确认形状建议'):'确认数据类型建议',()=>edit(i,{suggestedShape:null,suggestedDtype:null})),
          row.kind==='bool' && select('布尔值',String(row.value),[['','请选择'],['true','True'],['false','False']],v=>edit(i,{value:v===''?'':v==='true'})),
          row.kind==='scalar' && field('数值',row.value,value=>edit(i,{value})),
          row.kind==='tensor' && Array.isArray(port.example) && button(`使用示例 ${forwardShape(port.example)}`,()=>edit(i,{shape:forwardShape(port.example)}))))
    }
    const summary=rows.map((row,i)=>h('code',{key:row.name,title:[ports[i].recommendation,ports[i].evidence,formatSource(ports[i].source)].filter(Boolean).join(' · ')},
      studioForwardSummary(ports[i],row,resolved.inputs?.[i]?.shape,t)))
    return h('section',{className:'dls-forward'},
      h('button',{type:'button',className:'dls-forward-line','aria-expanded':open,disabled:!!pending,onClick:()=>expand(!open)},
        h('strong',null,t('入口输入')),h('span',{className:'dls-forward-summary'},summary.length?summary:t('未解析输入')),
        h('span',null,t(pending || (open?'收起':status || (error?'查看错误':preview?'查看预检':'填写并预检'))),open?' ▴':' ▾')),
      open && h('div',{className:'dls-forward-body'},
        note([entry.name,entry.preset?.name,formatSource(entry),entry.reason].filter(Boolean).join(' · ')),
        ...(signature.warnings || []).map((text,i)=>h('p',{key:i},text)),
        h('fieldset',{disabled:!!pending},...ports.map(portEditor),
          h('div',null,field('维度绑定',bindings,value=>{retain([]);change(setBindings,value)},{placeholder:'B=1, H=224, W=224',maxLength:2048}),note(t('可直接修改建议，或将符号替换为正整数。待确认建议不会自动用于预检。'))),
          ...Object.keys(params).map(key=>h('div',{key},field(key,params[key],v=>change(setParams,{...params,[key]:v}),{placeholder:t('构造参数，整数或 true / false')}))),
          h('div',null,field('项目外 PyTorch 解释器',path,v=>change(setPath,v),{placeholder:t('Python 可执行文件的绝对路径'),className:'dls-forward-path'}))),
        (resolved.error || !validPath) && note(resolved.error || t('请填写项目外 Python 解释器的绝对路径。')),
        preview && h('div',{className:'dls-forward-preview',ref:resultPanel},h('strong',null,t('预检结果 · 尚未执行')),h('pre',null,preview.summary),
          preview.partial && h('p',null,t('仅部分保护。项目代码可能访问网络或读写文件。仅完全访问会话可对可信入口逐次确认。')),
          !preview.allowed && h('p',{role:'alert'},t('当前权限或保护条件不允许运行。')),
          preview.partial && preview.allowed && h('label',null,h('input',{type:'checkbox',checked:trust,onChange:e=>accept(e.target.checked)}),t('我信任这个入口，愿意承担本次运行的网络和文件风险'))),
        error && h('p',{role:'alert',ref:resultPanel},error),
        h('div',{className:'dls-forward-actions'},pending?h('progress',{'aria-label':t(pending)}):button('预检输入',()=>submit(false),{disabled:!!resolved.error || !validPath}),
          pending?button('取消',cancel):preview && button('确认运行一次前向',()=>submit(true),{className:'dls-primary',disabled:!studioForwardGate(preview,trust)}),
          note(t(pending || status || 'CPU 单线程 · 种子 17 · 合成输入最多 64 MiB · 限时 120 秒')))))
  }
  return function Forward(props){
    const {graph,displayId}=props, signature=graph?.nodes?.[0]?.signature
    if(!signature?.entry || !Array.isArray(signature.inputs))return h('div',{className:'dls-forward'},note(t('未解析到入口签名，请重新扫描或使用诊断配置。')))
    return h(Editor,{...props,signature,key:JSON.stringify([graph.id,graph.revision,displayId])})
  }
}
