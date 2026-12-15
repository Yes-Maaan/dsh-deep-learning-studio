import {studioDisplayFlow,studioTopicFlow} from '../core/shape-flow.js'
import {studioParameterRows} from '../core/records.js'

export const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
export const positive=v=>Number.isSafeInteger(v)&&v>0
const privateName=/(?:password|api[_-]?key|secret|access[_-]?token|credential|(?:^|[^a-z0-9])(?:sk[-_]|gh[pousr]_|github_pat_|AKIA)[\w-]{8,})/i
export const label=(s,fallback='未知')=>typeof s==='string' && /^[\p{L}\p{N}_][\p{L}\p{M}\p{N}_.\[\]-]{0,511}$/u.test(s) && !privateName.test(s)?s:fallback
export function location(value){
  const {file,line}=value||{}
  if(!positive(line)||typeof file!=='string'||!file.endsWith('.py')||privateName.test(file))return
  const parts=file.split(/[/\\]/)
  if(parts.every(p=>/^[\p{L}\p{N}_-][\p{L}\p{M}\p{N}_. -]*$/u.test(p)))return {file:parts.join('/'),line}
}
const list=v=>Array.isArray(v)?v:[]
const numeric=v=>Number.isSafeInteger(v)&&v>=0
const symbol=v=>typeof v==='string' && (v==='?'||/^[\p{L}_][\p{L}\p{M}\p{N}_]{0,63}$/u.test(v)&&!privateName.test(v))
const shape=(v,valid=numeric)=>Array.isArray(v)&&v.length<=64&&v.every(valid)?v:null
const dims=v=>shape(v,d=>numeric(d)||symbol(d))
export const topicTitle=s=>typeof s==='string'&&/^[\p{L}\p{M}\p{N}_ .·＋+×→()（）、，：:【】\[\]—,=＝%％÷*\/／−–-]{1,128}$/u.test(s)&&
  !/(?:^|[\s(（=])\/[\w.]+(?:\/|$)|\/\/|\.\.\/|:\//u.test(s)&&!privateName.test(s)?s.trim():''
const shapeLabel=v=>typeof v==='string'&&/^\[[\p{L}\p{N}_, ?…×*()+/-]*\]$/u.test(v)&&v.length<=401&&!privateName.test(v)&&!/(?:\[|,)\/|\/\/|\/[a-zA-Z]+\//.test(v)
const computed=v=>shape(v,d=>numeric(d)||symbol(d)||typeof d==='string'&&/^[\p{L}\p{N}_…⌊⌋⌈⌉()·×*+/?-]{1,96}$/u.test(d)&&!privateName.test(d))
const fieldNames={layers:'层数',numHeads:'注意力头数',embedDim:'通道宽度',windowSize:'窗口',shiftSize:'配置位移',inFeatures:'输入特征',outFeatures:'输出特征',inChannels:'输入通道',outChannels:'输出通道',kernelSize:'卷积核',stride:'步长',padding:'填充',dilation:'膨胀率',outputPadding:'输出填充',outputSize:'输出尺寸',normalizedShape:'归一化维度',startDim:'起始轴',endDim:'结束轴',dim:'轴',kdim:'键宽度',vdim:'值宽度'}
export function metadata(n,supplemental){
  const {id,parent}=n
  const result={id,parent,path:n.path===''?'':label(n.path,`模块${id}`),type:label(n.type)}
  if(supplemental){
    result.type=topicTitle(n.type)||result.type
    if(n.inheritedInput===true)result.inheritedInput=true
    for(const key of ['inputLabel','outputLabel'])if(topicTitle(n[key]))result[key]=topicTitle(n[key])
    if(typeof n.inputHint==='string'&&shapeLabel(n.inputHint.replace(/^推荐 /,'')))result.inputHint=n.inputHint
  }
  for(const key of ['source','site','conditionalSite','functionalSite'])result[key]=location(n[key])
  const sites=list(n.derivedPorts?.callSites).slice(0,32).map(location).filter(Boolean)
  if(sites.length)result.callSites=sites
  for(const key of ['inputs','outputs'])result[key]=list(n[key]).map(v=>supplemental&&shapeLabel(v)?v:label(v))
  if(n.external)result.external=label(n.external)
  if(n.conditional)result.conditional=true
  if(positive(n.layers))result.layers=n.layers
  if(typeof n.layerNumber==='string' && /^\d+\/\d+$/.test(n.layerNumber))result.layerNumber=n.layerNumber
  if(n.operator){
    result.operator={kind:label(n.operator.kind)}
    for(const key of ['batchFirst','ceilMode','windowAttention'])if(typeof n.operator[key]==='boolean')result.operator[key]=n.operator[key]
    if(['same','valid'].includes(n.operator.padding))result.operator.padding=n.operator.padding
  }
  for(const key of [...Object.keys(fieldNames),'dims','embeddingDim']){
    if(key==='layers')continue
    const v=n[key]??n.operator?.[key]
    if(Number.isSafeInteger(v)||(Array.isArray(v)&&v.length<=8&&v.every(Number.isSafeInteger)))(result.operator||result)[key]=v
  }
  return result
}

function readSignature(raw){
  if(!raw)return
  const entry=raw.entry
  return {entry:{...location(entry),name:label(entry?.name,''),kind:label(entry?.kind,'')},
    outputs:list(raw.outputs).map(v=>({name:label(v?.name),recommendedShape:dims(v?.recommendedShape)})),inputs:list(raw.inputs).map(v=>({
    name:label(v?.name),kind:['tensor','scalar','bool'].includes(v?.kind)?v.kind:'unknown',
    shape:dims(v?.shape),dtype:label(v?.dtype,''),optional:v?.optional===true,example:shape(v?.example),source:location(v?.source),
    recommendedShape:dims(v?.recommendedShape),recommendedDtype:label(v?.recommendedDtype,''),
    whenNone:dims(v?.whenNone?.shape)?{param:label(v.whenNone.param),shape:dims(v.whenNone.shape)}:null,
    divisible:Object.entries(v?.divisible||{}).filter(([axis,size])=>/^\d{1,2}$/.test(axis)&&positive(size)&&Number(axis)<dims(v.shape)?.length)
  }))}
}

// Keep untrusted descriptions, diagnostics and graph files out of the serialized record.
// Measure calls stay separate even when paths or tensor dimensions happen to match.
export function evidence(raw,nodes,layoutNodes,edges,{notes,shapes,measured,supplemental,topics,portShapes}){
  const signature=readSignature(raw.nodes[0].signature)
  if(signature)layoutNodes[0].signature=signature
  // Explicit null chooses the None branch. Missing or invalid dimensions do not.
  const given=list(shapes).map(s=>s===null?null:shape(s,positive)??undefined)
  const graph={nodes:layoutNodes,edges}
  const result=supplemental?studioTopicFlow(graph):studioDisplayFlow(graph,given,topics,portShapes)
  const flow={nodes:{},gaps:list(result.gaps).length}
  const byPath=new Map(),ids=new Set(nodes.map(n=>n.id))
  for(const [i,n] of nodes.entries()){
    if(n.path===raw.nodes[i].path)byPath.set(n.path,byPath.has(n.path)?null:n.id)
    const record=result.nodes[n.id]
    function origin(src){
      if(!src)return {}
      const where=src.kind==='local'&&location(src)
      return {origin:where?{kind:'local',...where,...(numeric(src.sharedWith)?{sharedWith:src.sharedWith}:{})}:{kind:'unresolved'}}
    }
    const ports=key=>list(record?.[key]).map((v,k)=>({
      ...origin(v.origin),
      name:(supplemental&&topicTitle(v.name))||label(v.name,n[key][k]||`${key==='inputs'?'输入':'输出'} ${k+1}`),shape:computed(v.shape),...(v.isNone?{isNone:true}:{}),
      ...(v.upstream?{upstream:computed(v.upstream)}:{}),...(v.control?{control:v.control}:{}),
      ...(label(v.whenEnabled,'')?{whenEnabled:v.whenEnabled}:{}),
      ...(v.control&&label(v.name,'')&&(typeof v.value==='boolean'||computed([v.value]))?{value:v.value}:{}),
      evidence:i===0&&key==='inputs'&&given[k]?'given':['declared','inferred','given','recommended','topic','ai'].includes(v.evidence)?v.evidence:'unknown'
    }))
    flow.nodes[n.id]={inputs:ports('inputs'),outputs:ports('outputs'),conditional:!!record?.conditional}
  }
  const calls=[],observed=new Set(list(measured).map(c=>c?.callId).filter(positive))
  for(const row of list(measured)){
    if(!positive(row?.callId)||row.modulePath!==''&&!label(row.modulePath,''))continue
    const {modulePath,callId}=row
    const io=key=>list(row[key]).map(v=>shape(v))
    const upstream=list(row.upstream).filter(id=>observed.has(id)&&id!==callId)
    const parameters=studioParameterRows(row.parameters)
    calls.push({modulePath,callId,moduleId:byPath.get(modulePath),inputs:io('inputs'),outputs:io('outputs'),
      ...(parameters.length?{parameters}:{}),...(upstream.length?{upstream}:{})})
  }
  const revisions=[]
  const plain=s=>typeof s==='string' && s.trim() && !privateName.test(s) && !/(?:[A-Za-z]:[\\/]|\\\\|(?:^|[\s(])(?:\.\.[\\/]|\/(?:[^\s/]+\/)+)|Bearer\s+\S+|-----BEGIN [^\n]*KEY-----)/i.test(s)
  for(const note of list(notes)){
    if(!ids.has(note?.moduleId)||!plain(note.text)||!plain(note.title))continue
    const {moduleId,title,text,kind}=note
    if(!['overview','module','formula','training','loss','rollout','shape'].includes(kind))continue
    const source=location(note.source)
    if(!source&&['training','loss','rollout'].includes(kind))continue
    revisions.push({moduleId,title,text,kind,source})
  }
  const root=raw.nodes[0]
  const refs=key=>list(root[key]).filter(r=>Array.isArray(r)&&numeric(r[0])&&ids.has(r[1]))
  const conditional=new Set(refs('conditionalOutRefs').map(([port,id])=>`${port}/${id}`))
  const outputRefs=refs('outRefs').map(([port,id])=>[port,id,conditional.has(`${port}/${id}`)])
  const routes=[]
  for(const owner of layoutNodes){
    const incoming=new Map()
    for(const edge of [...list(owner.portEdges),...list(owner.derivedPorts?.edges)]){
      const {from,to,fromPort,toPort,toCall=0}=edge
      if(!ids.has(from)||!ids.has(to)||![fromPort,toPort,toCall].every(numeric))continue
      const key=`${to}/${toPort}/${toCall}`
      if(!incoming.has(key))incoming.set(key,{owner:owner.id,to,toPort,links:[]})
      const inputName=i=>flow.nodes[owner.id].inputs[i]?.name||`输入 ${i+1}`
      const transforms=list(edge.transforms).map(op=>{
        if(op?.kind==='Broadcast')return `${positive(op.count)?op.count:2} 路${op.operation==='add'?'相加':'广播运算'}`
        if(op?.kind==='GridSample'&&numeric(op.gridPort))return `网格采样（${inputName(op.gridPort)}）`
        if(op?.kind==='PatchMergingPad')return '补齐后合并相邻块'
        if(!['Flatten','Permute','Transpose','Movedim','Reshape','Unsqueeze','Squeeze'].includes(op?.kind))return '中间变换'
        const axes=shape(op.dims,Number.isSafeInteger)
        return op.kind+(axes?`(${axes.join(', ')})`:'')
      })
      const when=edge.when
      const conditional=numeric(when?.port)&&typeof when.isNone==='boolean'?`${inputName(when.port)} ${when.isNone?'为空':'非空'}`:edge.conditional?'条件':''
      incoming.get(key).links.push({from,fromPort,conditional,transforms})
    }
    for(const item of incoming.values())if(item.links.length>1||item.links.some(e=>e.conditional||e.transforms.length))routes.push(item)
  }
  return {signature,given,flow,calls,revisions,outputRefs,routes}
}

const math=new Map(Object.entries({
  Linear:['y = xWᵀ + b','最后一轴从输入特征数变为输出特征数。关闭偏置时去掉 b。'],
  Conv2d:['L′ = ⌊(L + 2p − d(k − 1) − 1) / s⌋ + 1','对高度和宽度分别计算。k、s、p、d 为该轴的核长、步长、对称填充和膨胀率。same 模式保持空间尺寸。'],
  LayerNorm:['y = γ ⊙ (x − μ) / √(σ² + ε) + β','在声明的末尾维度上计算均值与方差。γ 和 β 为可选仿射参数。'],
  RMSNorm:['yᵢ = γᵢ xᵢ / √(Σⱼ xⱼ² / N + ε)','N 为归一化维度内的元素数。关闭仿射时 γ 取 1。'],
  MultiheadAttention:['A = softmax(QKᵀ / √dₖ) V','每头使用投影后的查询、键和值，拼接后做输出投影。这里省略掩码和随机失活。'],
  ReLU:['y = max(0, x)','逐元素保留正值。'],SiLU:['y = x / (1 + exp(−x))','逐元素计算。'],
  GELU:['y = x Φ(x)','Φ 为标准正态分布函数。这里列出精确形式，近似模式依配置而定。'],
  Sigmoid:['y = 1 / (1 + exp(−x))','逐元素计算。'],Softmax:['yᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)','沿配置轴归一化。'],
  MSELoss:['ℓᵢ = (xᵢ − yᵢ)²','逐元素平方误差。'],L1Loss:['ℓᵢ = |xᵢ − yᵢ|','逐元素绝对误差。'],
  CrossEntropyLoss:['ℓ = −log softmax(x)ᵧ','这里列出类别索引目标、无权重、无平滑时的单样本形式。']
}))
const show=s=>s?`[${s.join(', ')}]`:''
const where=s=>s?.file?`${esc(s.file)} · L${s.line}`:''
const tag={declared:'声明',inferred:'推导',given:'给定',recommended:'推荐',topic:'专题',ai:'AI 补充',unknown:''}
function recommendation(v){
  const text=[show(v?.recommendedShape),v?.recommendedDtype].filter(Boolean).join(' · ')
  return text?(v.optional?'启用时推荐 ':'推荐 ')+text:''
}
const flowText=ports=>ports.map(p=>[p.name,p.isNone?'None':p.whenEnabled?`${p.whenEnabled} 开启时 ${show(p.shape)}，否则 None`:p.upstream?'上游 '+show(p.upstream):p.value!=null?'参数 '+p.value:p.control==='bool'?'布尔开关':p.control?'标量':show(p.shape),(p.shape||p.value!=null)&&tag[p.evidence]].filter(Boolean).join(' · ')).join('\n')
const props=n=>Object.entries(fieldNames).flatMap(([key,name])=>{
  const val=n[key]??n.operator?.[key]
  return val==null?[]:[`${name} ${Array.isArray(val)?val.join(' × '):val}`]
}).join(' · ')
function table(head,rows){
  return `<div class="scroll"><table><thead><tr>${head.map(s=>`<th>${s}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(s=>`<td>${s??''}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
}
function toolbar(id,index){
  return `<div class="controls"><button data-size>原尺寸 / 适应宽度</button><button data-save="svg" data-model="${index}" data-page="${id}">导出 SVG</button><button data-save="png" data-model="${index}" data-page="${id}">导出 PNG · 2×</button></div>`
}
export function sections(model,index,topics=[]){
  const {nodes,edges,rootId,pages,signature,given,flow,calls,revisions}=model
  const byId=new Map(nodes.map(n=>[n.id,n])),children=new Map(),chapters=[]
  for(const n of nodes){
    if(!children.has(n.parent))children.set(n.parent,[])
    children.get(n.parent).push(n)
  }
  const jump=n=>`<button class="jump" data-jump="${n.id}">${esc(n.path||n.type)}</button>`
  const ref=n=>where(n.site||n.source||n.conditionalSite||n.functionalSite)
  const chapter=(key,title,body)=>{if(body)chapters.push({key:`c${index}-${key}`,title,body})}
  const notesFor=kind=>revisions.filter(v=>v.kind===kind&&v.source).map(note).join('')
  function note(v){return `<div class="note" data-note="${v.moduleId}"><b>${esc(v.title)}</b> · ${jump(byId.get(v.moduleId))}<p>${esc(v.text)}</p><small>对话补充 · 非实测 · ${where(v.source)||'未附位置'}</small></div>`}
  const graph=(id,caption,idx=index,title=byId.get(id)?.path||model.name)=>`<figure><div class="bar"><strong>${esc(title)}</strong>${toolbar(id,idx)}</div><div class="diagram" data-model="${idx}" data-figure="${id}"></div><figcaption>${caption}</figcaption></figure>`
  chapter('topics','专题图',topics.map((topic,k)=>{
    const links=topic.nodes.slice(1).map((n,i)=>[
      `${i+1} · ${esc(n.type)}${n.conditional?'（条件）':''}`,n.inputs.map(esc).join('\n'),n.outputs.map(esc).join('\n'),ref(n)])
    const caption=`对话技能补充 · 非实测 · <button class="jump" data-switch="${k+1}">展开专题</button><details><summary>逐步核对形状和出处</summary>${table(['步骤','输入','输出','位置'],links)}</details>`
    return graph(topic.rootId,caption,k+1,topic.name)
  }).join(''))
  const inputs=signature?.inputs||[]
  const entry=signature?.entry
  const root=nodes[0]
  const portRows=(inputs.length?inputs:root.inputs.map(name=>({name}))).map((v,i)=>[
    `${v.name}${v.optional?' · 可选':''}`,[({tensor:'张量',scalar:'标量',bool:'布尔'})[v.kind],v.dtype].filter(Boolean).join(' · '),
    [show(v.shape),v.whenNone?`${v.whenNone.param} 为空时 ${show(v.whenNone.shape)}`:'',...list(v.divisible).map(([axis,size])=>`${v.shape[axis]} 须能被 ${size} 整除`)].filter(Boolean).join('\n'),[show(v.example),recommendation(v)].filter(Boolean).join('\n'),given[i]===null&&v.optional&&v.kind==='tensor'?'None':show(given[i]),where(v.source)])
  chapter('input','入口与输入',`<p>${[entry?.kind,entry?.name,where(entry)||where(model.entry)].filter(Boolean).join(' · ')}</p>`+
    (portRows.length?table(['参数','类型','声明形状','示例与推荐','给定尺寸','依据'],portRows):'')+notesFor('overview'))

  // Pick one representative per expanded type. Keep every instance in the explorer.
  const groups=nodes.filter(n=>pages[n.id]&&n.id!==rootId&&children.has(n.id))
  const stacks=groups.filter(n=>n.layers>1||/^(backbone|encoder|features|blocks|layers)$/i.test(n.path.split('.').at(-1)))
  const primary=stacks[0]
  const shown=new Set(),key=[]
  for(const n of groups){
    if(n===primary||shown.has(n.type)||key.length>=4)continue
    shown.add(n.type);key.push(n)
  }
  const caption=n=>{
    const sub=children.get(n.id)||[],row=flow.nodes[n.id]
    return [jump(n),`${sub.length} 个直接子模块`,props(n),flowText(row.inputs),flowText(row.outputs),ref(n)].filter(Boolean).join(' · ')
  }
  chapter('modules','关键子图',key.map(n=>graph(n.id,caption(n))).join('')+notesFor('module'))
  const outputs=flow.nodes[root.id].outputs
  const outputRows=model.outputRefs.map(([port,id,conditional])=>[outputs[port]?.name||root.outputs[port]||`输出 ${port+1}`,jump(byId.get(id))+(conditional?'（条件）':''),show(outputs[port]?.shape)])
  const backbone=primary?graph(primary.id,caption(primary)):''
  chapter('backbone','主干与输出',backbone+(outputRows.length?table(['返回端口','上游模块','形状'],outputRows):outputs.length?`<p>${flowText(outputs)}</p>`:''))
  const joins=new Map()
  for(const edge of edges){
    if(!joins.has(edge.to))joins.set(edge.to,[])
    joins.get(edge.to).push(edge)
  }
  const branchRows=[...joins].filter(([,links])=>links.length>1||links.some(e=>e.conditional)).map(([id,links])=>[
    jump(byId.get(id)),links.map(e=>jump(byId.get(e.from))+(e.conditional?'（条件）':'')).join(' · '),ref(byId.get(id))])
  const routeRows=model.routes.map(({owner,to,toPort,links})=>{
    const port=(id,key,i)=>`${jump(byId.get(id))} · ${flow.nodes[id][key][i]?.name||`${key==='inputs'?'输入':'输出'} ${i+1}`}`
    const dest=owner===to?'outputs':'inputs'
    return [port(to,dest,toPort),links.map(e=>port(e.from,e.from===owner?'inputs':'outputs',e.fromPort)+(e.conditional?`（${e.conditional}）`:'')).join('\n'),
      [...new Set(links.map(e=>e.transforms.join(' → ')).filter(Boolean))].join('\n'),show(flow.nodes[to][dest][toPort]?.shape)]
  })
  chapter('branches','分支与汇合',(branchRows.length?table(['接收模块','上游依赖','位置'],branchRows):'')+
    (routeRows.length?table(['接收端口','来源端口','中间变换','接收形状'],routeRows):''))
  const rows=nodes.map(n=>{
    const row=flow.nodes[n.id]
    const hints=n===root?inputs.filter(v=>recommendation(v)).map(v=>v.name+' · '+recommendation(v)):[]
    return [jump(n),[n.type,n.layerNumber,row.conditional||n.conditional?'条件路径':'',props(n)].filter(Boolean).join(' · '),[flowText(row.inputs),...hints].filter(Boolean).join('\n'),flowText(row.outputs),ref(n)]
  })
  const shapeIntro=model.supplemental?'本专题由对话技能补充。图中维度为说明用符号，未经前向实测。':'声明来自源码，推导使用算子规则。专题指会话补充，未经前向实测。上游只标记变换前的形状。'
  chapter('shapes','形状总表',`<p>${shapeIntro}</p>`+table(['模块','类型与参数','输入','输出','位置'],rows)+notesFor('shape'))
  if(calls.length)chapter('measured','前向实测',`<p>${model.partial?'采集不完整，请查看工作台原记录中的采集说明。':''}本次合成前向记录了 ${calls.length} 次调用。共享模块按调用编号分列。上游仅给出有张量传递证据的调用编号，空白表示未确认。</p>`+table(['调用','模块路径','上游调用','输入','输出','实测参数'],calls.map(c=>[c.callId,c.moduleId?jump(byId.get(c.moduleId)):c.modulePath||'入口',(c.upstream||[]).map(n=>'#'+n).join(' · '),c.inputs.map(show).join('\n'),c.outputs.map(show).join('\n'),(c.parameters||[]).map(p=>`${p.name} = ${p.value??'None'}`).join('\n')])))
  const formulas=new Map(),losses=[]
  for(const n of nodes){
    const kind=n.operator?.kind
    if(!kind)continue
    if(/Loss$/.test(kind))losses.push(n)
    if(math.has(kind)&&!formulas.has(kind))formulas.set(kind,n)
  }
  const equations=[...formulas].map(([kind,n])=>{
    const [eq,description]=math.get(kind)
    return `<div class="formula"><h3>${kind} · ${jump(n)}</h3><div class="math">${eq}</div><p>${description}</p><small>${[props(n),ref(n)].filter(Boolean).join(' · ')}</small></div>`
  }).join('')
  chapter('formula','算子公式',(equations?`<div class="grid">${equations}</div>`:'')+notesFor('formula'))
  for(const [kind,title] of [['training','训练'],['rollout','推理与递推'],['loss','损失']]){
    const notes=revisions.filter(v=>v.kind===kind&&v.source)
    const targets=new Set(notes.map(v=>v.moduleId))
    if(kind==='loss')for(const n of losses)targets.add(n.id)
    const views=new Map()
    for(const id of targets){
      const n=byId.get(id),scope=pages[id]?id:n.parent??rootId
      if(!views.has(scope))views.set(scope,[])
      views.get(scope).push(jump(n))
    }
    chapter(kind,title,[...views].map(([id,names])=>graph(id,`相关模块 · ${names.join(' · ')}。图中保留源码依赖。`)).join('')+notes.map(note).join(''))
  }
  chapter('notes','补充说明',revisions.filter(v=>!v.source).map(note).join(''))
  const sources=nodes.filter(n=>n.source||n.site||n.conditionalSite||n.functionalSite)
  chapter('sources','源码依据',`<p>位置相对工程根目录。${where(model.entry)}</p>`+(sources.length?table(['模块','定义或声明','引用','条件路径','参数引用'],sources.map(n=>[jump(n),where(n.source),where(n.site),where(n.conditionalSite),where(n.functionalSite)])):''))
  const nav=chapters.map(c=>`<button data-scroll="${c.key}">${c.title}</button>`).join('')
  return `<div id="book${index}" hidden><nav class="toc"><button data-scroll="overall">全景</button>${nav}</nav>${chapters.map(({key,title,body})=>`<section class="chapter" id="${key}"><h2>${title}</h2>${body}</section>`).join('')}</div>`
}
