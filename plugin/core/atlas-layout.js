// 由 scripts/build-atlas.mjs 从画布源码生成，请修改对应源码后重新生成。

import {studioArgumentKind} from './shape-flow.js'

function studioDistinctSites(sites,files) {
  const seen=new Set()
  return sites.filter(site=>{
    if(typeof site?.file!=='string'||!site.file||!Number.isSafeInteger(site.line)||site.line<1)return false
    if(files&&!Object.hasOwn(files,site.file))return false
    const key=`${site.file}:${site.line}`
    if(seen.has(key))return false
    seen.add(key)
    return true
  })
}

// A measured invocation with no location cannot borrow a sibling's call site.
function studioSourceLocations(m,call) {
  const definition=m?.source??null
  const sites=call?.callSites??studioDistinctSites(call?[call.source]:(m?.instances??[]).flatMap(c=>c.callSites??[c.source]))
  const location=sites.length>1?null:sites[0]??definition
  return {sites,definition,location}
}

// The shared views look up modules by path and locations by node ID. Keep the
// cyclic view index separate from the serializable, event-free source record.
function studioSourceIndex(graph) {
  const modules = new Map(), paths = new Map(), branches = new Set(), calls = new Map()
  const record = {
    static:true, runId:graph.id, name:graph.name, source:{files:graph.files},
    modules:[], events:[], edges:graph.edges, warnings:[...graph.warnings]
  }
  for (const raw of graph.nodes) {
    const routes=raw.derivedPorts?.routing
    const node=routes?{...raw,inputs:routes.inputs??raw.inputs,portEdges:routes.portEdges??raw.portEdges,
      inRefs:routes.inRefs??raw.inRefs,conditionalInRefs:routes.conditionalInRefs??raw.conditionalInRefs}:raw
    const {id,parent,path,type,source,operator,layers,layerNumber,site,inputs=[],outputs=[]} = node
    const {external,conditional,conditionalSite,inRefs=[],conditionalInRefs=[],conditionalOutRefs=[]}=node
    const outRefs=[...(node.outRefs||[])]
    for(const {index,from} of node.derivedPorts?.returns||[]){
      if(!outRefs.some(([i,id])=>i===index&&id===from))outRefs.push([index,from])
    }
    const item = {static:true,id,path,type,source,operator,layers,layerNumber,external,conditional}
    record.modules.push(item)
    const m = {...item,instances:[]}
    modules.set(id,m)
    paths.set(path,m)
    const functionalSite=node.functionalSite
    const callSites=studioDistinctSites(node.derivedPorts?.callSites??[site,conditionalSite,functionalSite],graph.files)
    const location = {static:true,id,parent,m,callSites,source:callSites[0]??null,conditional,conditionalSite,functionalSite,
      inputs,outputs,inRefs,outRefs,conditionalInRefs,conditionalOutRefs,merges:routes?.merges,
      portEdges:node.derivedPorts?.edges?.length?[...(node.portEdges||[]),...node.derivedPorts.edges]:node.portEdges,up:[],down:[]}
    calls.set(id,location)
    m.instances.push(location)
  }
  const children=new Map()
  for (const {parent,m} of calls.values()) {
    if (modules.has(parent)) branches.add(modules.get(parent).path)
    if(!children.has(parent))children.set(parent,[])
    children.get(parent).push(m)
  }
  // Older graphs put the loop header on the collection and the actual call
  // on each child. Never infer calls from child definitions or descendants.
  const collections=new Map()
  for(const node of graph.nodes){
    if(node.parent==null||node.derivedPorts?.callSites||!['ModuleList','ModuleDict','LayerList','CellList'].includes(node.type))continue
    const sites=studioDistinctSites((children.get(node.id)??[]).flatMap(child=>calls.get(child.id).callSites))
    if(sites.length)collections.set(node.id,sites)
  }
  for(const [id,sites] of collections)Object.assign(calls.get(id),{callSites:sites,source:sites[0]})
  for (const [id,nodes] of children) {
    const m=modules.get(id), only=nodes[0]
    if(m?.path && !m.layers && nodes.length===1 && only.type==='ModuleList' && only.layers>1 && calls.get(only.id).source) {
      m.layers=only.layers
    }
  }
  for (const {from,to} of record.edges) {
    if (!calls.has(from) || !calls.has(to)) continue
    calls.get(from).down.push(to)
    calls.get(to).up.push(from)
  }
  const ix = {static:true,graph,modules,paths,branches,calls,markers:[],actual:[],symbolic:[]}
  return {record,ix}
}

// Intern child signatures bottom up. Each registered path contributes once,
// including descendants that were never entered (e.g. fused projections).
function studioLayerMembers(modules) {
  const paths = new Map()
  for (const m of modules.values()) {
    for (const path of new Set([m.path, ...(m.aliases || [])])) {
      paths.set(path, {path, m, children:new Map()})
    }
  }
  for (const node of paths.values()) {
    if (!node.path) continue
    const dot = node.path.lastIndexOf('.')
    node.parent = paths.get(node.path.substring(0, dot))
    node.parent?.children.set(node.path.slice(dot + 1), node)
  }

  const signatures = new Map(), members = new Map()
  for (const node of [...paths.values()].sort((a,b)=>b.path.length-a.path.length)) {
    const {m, children} = node
    const key = JSON.stringify([m.type, m.source?.file, m.source?.line, m.directParams, m.params,
      m.operator, Array.from(children, ([name, child])=>[name, child.signature])])
    if (!signatures.has(key)) signatures.set(key, signatures.size)
    node.signature = signatures.get(key)

    if (children.size < 2 || !children.has('0')) continue
    const first = children.get('0')
    if (!first.m.type) continue
    const layers = []
    for (let i=0; i<children.size; i++) {
      const layer = children.get(String(i))
      // An alias cannot identify which registered slot was invoked.
      if (!layer || layer.signature !== first.signature || layer.m.aliases?.length > 1) break
      layers.push(layer.m)
    }
    if (layers.length !== children.size) continue
    layers.forEach((layer, index)=>members.set(layer.id, {container:node, index}))
  }
  return members
}

function studioCounts(record, ix) {
  // Source stacks carry explicit layers/ordinal metadata, never execution counts.
  const members = record.static ? new Map() : studioLayerMembers(ix.modules)
  const totals = new Map(), groups = new Map(), result = new Map()
  for (const event of record.events) {
    if (event.kind !== 'enter') continue
    const call = ix.calls.get(event.callId)
    if (!call?.m || call.m.id !== event.moduleId) continue
    totals.set(call.m.id, (totals.get(call.m.id) || 0) + 1)
    const member = members.get(call.m.id)
    if (!member) continue
    const {container, index} = member
    const parent = ix.calls.get(call.parent)?.m
    // ModuleList often has no forward call. Its owner invokes each layer directly.
    if (!parent || (parent.id !== container.m.id &&
        !(container.m.type === 'ModuleList' && parent.id === container.parent?.m.id))) continue
    if (!groups.has(call.parent)) groups.set(call.parent, new Map())
    const byContainer = groups.get(call.parent)
    if (!byContainer.has(container)) byContainer.set(container, new Map())
    const slots = byContainer.get(container)
    slots.set(index, slots.has(index) ? null : call.id)
  }

  for (const {id, m} of ix.calls.values()) {
    const count = totals.get(m?.id)
    const kind=m?.operator?.kind
    const heads = kind==='MultiheadAttention' || (record.static && /^(?:Shifted)?WindowAttention(?:V2)?$/.test(kind)) ? m.operator.numHeads : 0
    const item = {layers:0, calls:count > 1 ? count : 0,
      heads:Number.isSafeInteger(heads) && heads > 0 ? heads : 0, layerIds:[]}
    for (const [container, slots] of groups.get(id) || []) {
      if (slots.size !== container.children.size || [...slots.values()].includes(null)) continue
      // One badge has room for one unambiguous stack only.
      if (item.layers) {
        item.layers = 0
        item.layerIds = []
        break
      }
      item.layers = slots.size
      item.layerIds = Array.from({length:slots.size}, (_,i)=>slots.get(i))
    }
    result.set(id, item)
  }
  return result
}

// Configuration only. A shift can be disabled at runtime by input geometry.
function windowAttentionLabel(operator) {
  if (!['WindowAttention','ShiftedWindowAttention','ShiftedWindowAttentionV2'].includes(operator?.kind)) return null
  const vector=(values,min,join)=>Array.isArray(values) && values.length &&
    values.every(v=>Number.isSafeInteger(v) && v>=min) ? values.join(join) : '未知'
  return `窗口 ${vector(operator.windowSize,1,'×')} · 配置位移 ${vector(operator.shiftSize,0,'、')}`
}

// Matrix sizes in the illustration are per sample and head. The source
// analyser does not establish whether extra bias/zero keys are appended.
function attentionMatrices(op,count,inputs,output) {
  const width=op.embedDim
  if(!count || !Number.isSafeInteger(width) || width<=0 || width%count ||
    (op.numHeads!=null && op.numHeads!==count))return null
  const shapes=inputs.map(p=>p?.shape)
  const rank=shapes[0]?.length
  if(rank!==2 && !(rank===3 && typeof op.batchFirst==='boolean'))return null
  const sizes=[width,op.kdim,op.vdim]
  const valid=d=>Number.isSafeInteger(d) ? d>0 : typeof d==='string' && !!d.trim() && !/[?…]/.test(d)
  if(shapes.some((s,i)=>!Array.isArray(s) || s.length!==rank || !s.every(valid) ||
    (Number.isSafeInteger(s.at(-1)) && sizes[i]!=null && s.at(-1)!==sizes[i])))return null
  const [q,k,v]=shapes
  const seq=rank===2 || !op.batchFirst ? 0 : 1
  if(rank===3 && shapes.some(s=>s[1-seq]!==q[1-seq]))return null
  if(k[seq]!==v[seq])return null
  if(Array.isArray(output?.shape) && !output.shape.includes('…') &&
    (output.shape.length!==rank || output.shape.some((d,i)=>d!==q[i])))return null
  const head=width/count, score=`${q[seq]}×${k[seq]}`
  const query=`${q[seq]}×${head}`, memory=`${k[seq]}×${head}`
  return {'proj-Q':query,'proj-K':memory,'proj-V':memory,score,scale:score,mask:score,softmax:score,
    value:query,concat:`${q[seq]}×${width}`,'output-projection':`${q[seq]}×${width}`}
}

// This diagram is a mathematical expansion of one call. Its parts are local
// diagram keys only and never enter the execution tree, replay, or AI grants.
function attentionStructure(call, detail=false, heads=0, ports) {
  const m=call?.m
  if (m?.type!=='MultiheadAttention' || (m.operator && m.operator.kind!==m.type)) return null
  const source=!!call.static
  if (source && !m.operator) return null
  const verified=!source && m.operator?.kind===m.type
  const inputs=call.inputs || []
  const arg=(index,key)=>inputs.find(t=>t.path===`args[${index}]` || t.path===`kwargs['${key}']`)
  const mask=verified && (arg(5,'attn_mask') || arg(3,'key_padding_mask'))
  const shape=t=>Array.isArray(t?.shape)?t.shape.join('×')||'标量':'未采集'
  const count=(source || verified) && Number.isSafeInteger(heads) && heads>0 ? heads : null
  const boundary=source ? [ports?.inputs?.[0],ports?.inputs?.[1],ports?.inputs?.[2],ports?.outputs?.[0]] : []
  const matrices=source && attentionMatrices(m.operator,count,boundary.slice(0,3),boundary[3])
  const origins={declared:'源码声明',given:'指定输入',recommended:'推荐输入',inferred:'静态推导',topic:'会话补充'}
  const evidence=boundary.map(p=>Array.isArray(p?.shape) && origins[p.evidence]).filter(Boolean)
  const note=source ? ['静态示意（非实测）',[...new Set(evidence)].join('、'),matrices && '单样本每头，省略附加键值'].filter(Boolean).join(' · ') : null
  const portLabel=i=>Array.isArray(boundary[i]?.shape) ? shape(boundary[i]) : '未知'
  const bindings=['query','key','value'].map((k,i)=>verified ? shape(arg(i,k)) : '未核实')
  const output=shape(call.outputs?.find(t=>['outputs[0]','outputs'].includes(t.path)))
  const nodes=[],wires=[]
  const add=(id,kind,title,subtitle,x,y,w,h,tone)=>{
    const module=kind && {id:`illustration.${id}`,path:subtitle,type:kind,operator:{kind,...(kind==='Softmax'?{dim:-1}:{})}}
    if (source && module) module.static=true
    if(matrices?.[id]){
      const short={score:'QKᵀ',scale:'缩放',mask:'掩码后得分',softmax:'沿键归一化',value:'权重乘 V'}
      if(id.startsWith('proj-')){
        title=`Linear · ${id.slice(-1)}`
        subtitle=matrices[id]
      }else subtitle=`${short[id] || subtitle} · ${matrices[id]}`
    }
    const port=boundary[['Q','K','V','out'].indexOf(id)]
    const origin=Array.isArray(port?.shape) && origins[port.evidence]
    nodes.push({id,module,title,subtitle,x,y,w,h,tone,...(origin && {origin})})
  }
  // Coordinates are centres. Increased height is reserved only by the nested
  // scaled dot-product panel. Both levels keep exactly the same outer ports.
  const wire=(from,to,x,y,endY,via)=>wires.push({from,to,d:`M${x} ${y}${via||''}V${endY}`})
  const upper=221, lower=detail?634:309, height=lower+170
  add('out',null,'输出',source ? portLabel(3) : output,280,47,174,38,'mint')
  add('output-projection','Linear','Linear','输出投影',280,109,224,46,'sky')
  add('concat','Concat','Concat','拼接各头',280,177,224,46,'gold')
  wire('output-projection','out',280,86,68)
  wire('concat','output-projection',280,154,134)
  wire('attention','concat',280,upper,202)
  const xs=[101,280,459]
  for (const [i,key] of ['Q','K','V'].entries()) {
    const x=xs[i]
    add(key,null,key,source ? portLabel(i) : bindings[i],x,lower+132,148,46,'mint')
    add(`proj-${key}`,'Linear','Linear',`${key} 投影`,x,lower+56,148,50,'sky')
    wire(key,`proj-${key}`,x,lower+109,lower+83)
    wire(`proj-${key}`,'attention',x,lower+31,lower+2)
  }
  if(detail){
    add('value','ValueMatMul','MatMul','注意力权重与 V 相乘',280,upper+83,254,48,'lilac')
    add('softmax','Softmax','Softmax','沿键的维度归一化',190,upper+153,232,48,'mint')
    add('mask','Mask','Mask',mask?`掩码输入 ${shape(mask)}`:'可选掩码',190,upper+223,232,48,'rose')
    add('scale','Scale','Scale','按每头键维数缩放',190,upper+293,232,48,'gold')
    add('score','ScoreMatMul','MatMul','Q 与转置后的 K 相乘',190,upper+363,232,48,'lilac')
    wire('value','attention-output',280,upper+59,upper+46)
    wire('softmax','value',190,upper+129,upper+109)
    wire('mask','softmax',190,upper+199,upper+179)
    wire('scale','mask',190,upper+269,upper+249)
    wire('score','scale',190,upper+339,upper+319)
    wire('head-Q','score',101,lower,upper+389)
    wire('head-K','score',280,lower,upper+389)
    wire('head-V','value',459,lower,upper+109,`V${upper+121}H366`)
  }
  const name=m.path||m.type
  const owner=!source && m.instances?.length>1?`${name} · #${call.id}`:name
  return {width:560,height,links:[],nodes:[],attention:{owner,nodes,wires,upper,lower,detail,count,verified,mask:!!mask,call,note}}
}

// Each frame owns a local diagram. A nested edge is routed once, at the
// lowest visible frame containing both calls, never through a child label.
function archTone(c) {
  const key = `${c.m?.type} ${c.m?.path?.split('.').pop()}`.toLowerCase()
  if (/attn|attention/.test(key)) return 'gold'
  if (/decoder|conv|linear|projection|feedforward|ffn/.test(key)) return 'peach'
  if (/norm|pool|check|add/.test(key)) return 'mint'
  if (/softmax|relu|sigmoid|dropout|tanh|activation/.test(key)) return 'lilac'
  return 'sky'
}
function archShape(t) {
  return Array.isArray(t?.shape) ? t.shape.join('×') || '标量' : '未采集'
}
function archEvidence(evidence){
  return ({measured:'实测',declared:'声明',recommended:'推荐',inferred:'推导',given:'给定',topic:'专题',ai:'AI 补充',uncovered:'未覆盖'})[evidence]
}
function archPortShape(port){
  if(port.isNone)return '可选 None'
  if(port.evidence==='uncovered'||port.uncovered)return '未覆盖'
  if(port.control){
    const value=port.value, source=archEvidence(port.evidence)
    const label=value==null || value==='' ? (port.control==='bool'?'参数（布尔开关）':'参数') : `参数 ${value}`
    return source ? `${label} · ${source}` : label
  }
  if(!port.shape)return port.upstream?`上游 ${archShape({shape:port.upstream})}`:'未知'
  if(port.whenEnabled)return `${port.whenEnabled} 开启时 ${archShape(port)}，否则 None`
  if(port.evidence==='topic')return `专题 [${port.shape.join(',')}]`
  return (['recommended','ai','measured'].includes(port.evidence)?archEvidence(port.evidence)+' ':'')+archShape(port)
}
function archParameters(call){
  return (call.parameters || []).map(({name,value})=>`${name} = ${value===null?'None':value}`)
}
function archExtent(s) {
  return Array.from(s).reduce((n, ch) => n + (ch.charCodeAt(0) > 255 ? 16 : 9), 0)
}
function archPorts(call, field, flow, boundary=false) {
  const list = call[field]
  if (call.static) {
    const known=flow?.nodes[call.id]?.[field]
    if(known?.length)return known.map((port,i)=>{
      const name=boundary || list[i] || known.length>1 || port.control || port.isNone ? port.name || list[i] : ''
      const dims=archPortShape(port)
      return name ? `${name} · ${dims}` : dims
    })
    if(field==='inputs' && call.m.operator?.kind==='MultiheadAttention' && list.length<3)
      return ['query','key','value'].map((name,i)=>list[i] || name)
    if(list.length)return list
    const op=call.m.operator
    const dim=field==='inputs'?op?.inFeatures:op?.outFeatures
    if(op?.kind==='Linear' && Number.isSafeInteger(dim) && dim>0)return [`…×${dim}`]
    return ['未知']
  }
  return list?.length ? list.map(archShape) : [list ? '无张量' : '未采集']
}
// Preserve signature indices for tracing and live args[i]. Only tensor-like
// slots need label columns. A scalar tensor (shape []) is still a tensor.
function archSlots(labels,known) {
  const data=[],args=[],pins=[]
  labels.forEach((_,i)=>(studioArgumentKind(known?.[i])?args:data).push(i))
  return {data,args,pins}
}
const pinGap=14
function archSpan(labels,slots) {
  return slots.data.length * Math.max(0,...slots.data.map(i=>archExtent(labels[i])+18)) + 30 + slots.pins.length*pinGap
}
function archOrigin(port,full=false) {
  const src=port?.origin
  if(!src)return ''
  return src.kind==='local'?`局部赋值 ${full?src.file+' · ':''}L${src.line}`:'来源待核对'
}
function archInputOrigins(ports){
  const groups=new Map()
  for(const [i,p] of (ports||[]).entries())if(p.origin){
    const key=p.origin.kind==='local'?p.origin.sharedWith??i:'unresolved'
    if(!groups.has(key))groups.set(key,[])
    groups.get(key).push(p)
  }
  const rows=[...groups.values()].map(group=>{
    const names=group.map(p=>p.name).join('、')
    const shared=group.length>1&&group[0].origin.kind==='local'
    return `${names.length>26?names.slice(0,24)+'…':names} · ${archOrigin(group[0])}${shared?'（共用）':''}`
  })
  return rows.length>2?[rows[0],`另有 ${rows.length-1} 处来源，详见形状表`]:rows
}
function archCard(call, children, inside, counts, fused, flow) {
  const type = String(call.m?.type || '未登记模块').split('.').pop()
  const path = call.m?.path || type, repeated = !call.static && call.m?.instances?.length > 1
  const name = path + (repeated ? ` 第 ${call.occurrence} 次` : '')
  const inputs = archPorts(call,'inputs',flow), outputs = archPorts(call,'outputs',flow)
  const known=call.static && flow?.nodes[call.id]
  const slots={inputs:archSlots(inputs,known?.inputs),outputs:archSlots(outputs,known?.outputs)}
  const parameters=call.static ? [...slots.inputs.args.map(i=>inputs[i]),...slots.outputs.args.map(i=>outputs[i])] :
    archParameters(call).map(label=>`实测参数 · ${label}`)
  const short = path.length > 24 ? '…' + path.slice(-23) : path
  const caption = call.static ? short : `${short}  ·  #${call.id}` + (repeated ? `  (${call.occurrence}/${call.m.instances.length})` : '')
  const badges=[], details=archInputOrigins(known?.inputs)
  if(call.static)for(const item of (call.merges||[]).slice(0,4)){
    if(!Number.isInteger(item.count)||item.count<2||item.count>8||!Number.isInteger(item.index)||!inputs[item.index])continue
    const name=flow?.nodes[call.id]?.inputs?.[item.index]?.name || call.inputs[item.index]
    details.push(`${name} · ${item.count} 路${item.operation==='add'?'相加':'逐元素运算'}${item.reordered?'后换轴':''}`)
  }
  const windowLabel=call.static && windowAttentionLabel(call.m.operator)
  if(windowLabel)details.push(windowLabel)
  if(call.static && call.m.external){
    const ext=call.m.external.split('.').pop()
    details.push(`${ext===type?'外部模块':'外部父类'} · ${ext}`)
  }
  if(call.static && call.conditional)details.push('条件调用')
  else if(call.static && flow?.nodes[call.id]?.conditional)details.push('条件路径')
  if(call.static && call.functionalSite)details.push('参数引用')
  const layers=call.static ? call.m.layers : counts?.layers
  if(layers>1 || (call.static && layers===1))badges.push([layers,'层'])
  else if(call.static && type==='ModuleList' && !children && layers==null)badges.push([null,'层数未知'])
  if(!call.static && counts?.calls>1)badges.push([counts.calls,'调用'])
  if(counts?.heads>0)badges.push([counts.heads,'头'])
  else if(fused || windowLabel)badges.push([null,'头数未知'])
  const badgeWidth=badges.length?Math.max(...badges.map(([number,key])=>archExtent((number?`${number}× `:'')+key)))+20:0
  const title = call.m?.layerNumber ? `${type}  ${call.m.layerNumber}` : type
  const width = Math.max(216, ...details.map(s=>archExtent(s)+90+badgeWidth), archExtent(title) + 92+badgeWidth, archExtent(caption) + 90+badgeWidth, (inside?.width || 0) + 36)
  const header=Math.max(50+details.length*18,10+badges.length*25)
  const height=inside ? inside.height+header+16 : Math.max(94,header+40)
  return { id:call.id, call, name, type, caption, details, inputs, outputs, slots, parameters, children, inside, width, height, header, badges,badgeWidth,fused, tone:archTone(call) }
}
function archEnds(parent, field, flow) {
  const input = field === 'inputs', label = input ? '输入' : '输出'
  return archPorts(parent,field,flow,true).map((full,i,all)=>{
    const p=parent.static && flow?.nodes[parent.id]?.[field]?.[i]
    const argument=studioArgumentKind(p),shape=argument?p.name||label:full
    return {id:field+i,field,port:i,call:parent,shape,argument,full:argument?`${label} ${i+1} · ${full}`:full,
      name:argument?'参数':label+(all.length>1?` ${i+1}`:''),path:parent[field]?.[i]?.path,
      width:Math.max(argument?88:136,archExtent(shape)+36),height:46,
      inputs:[''],outputs:[''],tone:input?'sky':'mint'}
  })
}

// Group port evidence by lifetime. Two producers (including a passed-through
// input) make the source ambiguous. Explicit call edges remain authoritative.
function archLinks(parent, nodes, inputs, outputs, explicit) {
  const sources = new Map(), links = [], connected = new Set()
  const valid = t => Number.isSafeInteger(t?.tensorId) && t.tensorId >= 0
  function offer(t, node, port) {
    if (valid(t)) sources.set(t.tensorId, sources.has(t.tensorId) ? null : { node, port })
  }
  function accept(t, b, input) {
    const origin = valid(t) && sources.get(t.tensorId)
    if (!origin) return
    const { node:a, port:output } = origin
    links.push({ a, b, input, output, tensorId:t.tensorId })
    connected.add(`${a.id}/${b.id}`)
  }
  parent?.inputs?.forEach((t,i) => offer(t, inputs[i], 0))
  for (const node of nodes) {
    const call = node.call
    call.inputs?.forEach((t,i) => accept(t, node, i))
    call.outputs?.forEach((t,i) => offer(t, node, i))
  }
  parent?.outputs?.forEach((t,i) => accept(t, outputs[i], 0))
  for (const {a,b,from,to} of explicit) {
    const key = `${a.id}/${b.id}`
    if (connected.has(key)) continue
    connected.add(key)
    // Legacy edges have call-level precision. Use a common junction, not
    // any particular tensor slot, when one side has multiple ports.
    links.push({a,b,from,to})
  }
  return links
}
function archPort(node, output, index) {
  if (index == null) return node.x + node.width / 2
  const field=output?'outputs':'inputs',slots=node.slots?.[field]
  const column=slots?slots.data.indexOf(index):index
  if(column<0){
    const pin=slots.pins.indexOf(index)
    return node.x+(pin<0?node.width/2:node.width-12-pinGap*pin)
  }
  const count=slots?slots.data.length:node[field].length
  return node.x+15+(node.width-30-(slots?.pins.length||0)*pinGap)*(column+.5)/count
}

// A column stores the original index, shared by labels, trace and live values.
// Sweep one side at a time so a reversed pair cannot swap at both ends. A
// bypass approaches from its lane, even if the remote card is on the other side.
function archOrderPorts(links,output,guides){
  const field=output?'outputs':'inputs',groups=new Map()
  for(const [i,e] of links.entries()){
    const n=output?e.a:e.b,index=output?e.output:e.input
    const data=n.slots?.[field].data
    if(index==null||!data||data.length<2||!data.includes(index))continue
    if(!groups.has(n))groups.set(n,new Map())
    const ports=groups.get(n)
    if(!ports.has(index))ports.set(index,[])
    ports.get(index).push(guides?.[i].lane??(output?archPort(e.b,false,e.input):archPort(e.a,true,e.output)))
  }
  let changed=false
  for(const [n,ports] of groups){
    if(ports.size<2)continue
    const slots=n.slots[field],aim=new Map()
    for(const [index,xs] of ports){
      xs.sort((a,b)=>a-b)
      aim.set(index,(xs[(xs.length-1)>>1]+xs[xs.length>>1])/2)
    }
    // Ties retain the prior order. Leave unused columns and control pins put.
    const order=slots.data.filter(i=>aim.has(i)).sort((a,b)=>aim.get(a)-aim.get(b))
    let j=0
    const data=slots.data.map(i=>aim.has(i)?order[j++]:i)
    if(data.every((i,k)=>i===slots.data[k]))continue
    n.slots={...n.slots,[field]:{...slots,data}}
    changed=true
  }
  return changed
}

// Two streams that meet at a single cross-link can stand side by side. The
// bridge bends through the gap between them, preserving its exact target port.
function archColumns(nodes, inputs, links, streams, widths) {
  const columns = [[],[]]
  for (const node of nodes) columns[streams.get(node)].push(node)
  const bridges = links.filter(e=>streams.get(e.a)!==streams.get(e.b))
  if (bridges.length!==1 || columns.some(col=>col.length<2)) return null
  const bridge=bridges[0]
  if (bridge.a.field || bridge.b.field || columns[streams.get(bridge.a)].at(-1)!==bridge.a ||
      columns[streams.get(bridge.b)][1]!==bridge.b) return null
  for(const col of columns) for(let i=1;i<col.length;i++) {
    const parents = links.filter(e=>e.b===col[i] && e!==bridge)
    if(parents.length!==1 || parents[0].a!==col[i-1])return null
  }
  const gap=86, clearance=38, width=widths[0]+widths[1]+gap
  let height=0
  for (const [side,col] of columns.entries()) {
    let y=0
    for (const n of col) {
      n.x=(side===0 ? 0 : widths[0]+gap)+(widths[side]-n.width)/2
      y+=n.height; n.y=y; y+=n.field==='inputs'?60:clearance
    }
    height=Math.max(height,y)
  }
  for (const n of nodes) n.y=height-n.y
  archOrderPorts(links,false)
  const peer=inputs[streams.get(bridge.b)]
  const peerEdge=links.find(e=>e.a===peer&&e.b===bridge.b)
  const direction=streams.get(bridge.b)===1?1:-1
  const far=(archPort(bridge.b,false,bridge.input)-archPort(bridge.b,false,peerEdge.input))*direction>0
  const pad=far?Math.max(0,18-Math.min(peer.x,width-peer.x-peer.width)):0
  if(pad)for(const n of nodes)n.x+=pad
  for (const e of links) {
    e.x1=archPort(e.a,true,e.output);e.x2=archPort(e.b,false,e.input)
    const start=e.a.y, end=e.b.y+e.b.height
    if (e===bridge) {
      const lane=pad+widths[0]+gap/2
      e.cross=true
      // If the bridge enters the far port, go around the external input
      // instead of drawing through its connection to the nearer port.
      const outer=direction>0?Math.max(e.x2,peer.x+peer.width+18):Math.min(e.x2,peer.x-18)
      const detour=far?`V${height+18}H${outer}`:''
      e.path=`M${e.x1} ${start}V${start-22}H${lane}${detour}V${end+19}H${e.x2}V${end+3}`
    } else {
      e.path=`M${e.x1} ${start}V${(start+end)/2}H${e.x2}V${end+3}`
    }
  }
  return {nodes,links,width:width+2*pad,height:height+(far?26:0)}
}
// Pack boundary cards in port order. Balance a crowded cluster around its
// targets without moving the well-separated inputs to either side of it.
function archPack(plan){
  const packs=[]
  let x=0
  for(const item of plan){
    item.x=x
    const pack={total:item.aim-x-item.n.width/2,count:1}
    x+=item.n.width+26
    while(packs.length && packs.at(-1).mean>pack.total/pack.count){
      const last=packs.pop();pack.total+=last.total;pack.count+=last.count
    }
    pack.mean=pack.total/pack.count;packs.push(pack)
  }
  let i=0
  for(const pack of packs)for(let k=0;k<pack.count;k++){
    const {n,x}=plan[i++];n.x=x+pack.mean
  }
}

// Keep cards in model order for tracing and keyboard navigation. Only their
// coordinates change. A late external input belongs beside its first producer
// row, just below the port that reads it. Other rows keep a common centreline.
function archPlaceInputs(rows,inputs,outputs,links) {
  const feeds=new Map(inputs.map(p=>[p,[]])),returns=new Map(outputs.map(p=>[p,[]]))
  for(const e of links){feeds.get(e.a)?.push(e);returns.get(e.b)?.push(e)}
  const centre=n=>n.x+n.width/2
  const middle=xs=>xs.sort((a,b)=>a-b)[Math.floor((xs.length-1)/2)]
  // Order parallel branches by their receiving ports. Avoid moving independent
  // siblings with no evidence, and keep back edges out of the ranking pass.
  const next=new Map()
  for(const e of links)if(!e.feedback && !e.a.field && !e.b.field){
    if(!next.has(e.a))next.set(e.a,[])
    next.get(e.a).push(e)
  }
  for(let i=rows.length-1;i>=0;i--){
    const row=rows[i],items=row.items.filter(n=>!n.field)
    if(items.length<2)continue
    const aim=new Map(items.map(n=>[n,middle((next.get(n)||[]).map(e=>archPort(e.b,false,e.input)))??centre(n)]))
    let x=items[0].x
    for(const n of items.sort((a,b)=>aim.get(a)-aim.get(b))){n.x=x;x+=n.width+26}
  }
  const placements=new Map()
  function add(n,rank,aim){
    if(!placements.has(rank))placements.set(rank,[])
    placements.get(rank).push({n,aim})
  }
  // Compare each delayed input to the other sources of the same consumer.
  // The geometry of a receiving slot, not the signature index, determines which
  // side it approaches from. Set these positions before aligning the first row.
  const delayed=[]
  for(const [p,targets] of feeds){
    const first=targets.reduce((r,e)=>Math.min(r,e.b.rank),Infinity)
    const edges=targets.filter(e=>e.b.rank===first)
    if(edges.length&&first>1)delayed.push({p,edges,rank:first-1})
    else add(p,0,centre(p))
  }
  const aimOf=edges=>{
    const xs=edges.map(e=>archPort(e.b,false,e.input)).sort((a,b)=>a-b)
    return (xs[0]+xs.at(-1))/2
  }
  for(const {p,edges,rank} of delayed.sort((a,b)=>b.rank-a.rank)){
    const aim=aimOf(edges),fixed=rows[rank].items
    if(fixed.length===1){
      const other=fixed[0],shared=next.get(other)?.filter(e=>e.b===edges[0].b)
      if(shared?.length){
        const outside=aimOf(shared)-aim
        if((centre(other)-aim)*outside<0)other.x=aim+Math.sign(outside)*48-other.width/2
      }
    }
    add(p,rank,aim)
  }
  for(const item of placements.get(0)||[]){
    const direct=feeds.get(item.n).filter(e=>e.b.rank===1)
    if(direct.length)item.aim=aimOf(direct)
  }
  for(const [p,origins] of returns)if(origins.length)add(p,p.rank,middle(origins.map(e=>archPort(e.a,true,e.output))))
  for(const [rank,plan] of placements){
    const row=rows[rank],fixed=row.items.filter(n=>!n.field || (n.field==='outputs'&&!returns.get(n)?.length))
    plan.sort((a,b)=>a.aim-b.aim)
    if(!fixed.length)archPack(plan)
    else{
      let left=Math.min(...fixed.map(n=>n.x)),right=Math.max(...fixed.map(n=>n.x+n.width))
      const mid=(left+right)/2
      for(const {n,aim} of plan.filter(v=>v.aim<mid).reverse()){
        n.x=Math.min(left-28-n.width,aim-n.width/2);left=n.x
      }
      for(const {n,aim} of plan.filter(v=>v.aim>=mid)){
        n.x=Math.max(right+28,aim-n.width/2);right=n.x+n.width
      }
    }
    for(const {n} of plan)if(rank!==n.rank){n.rank=rank;row.items.push(n)}
  }
  for(const [rank,row] of rows.entries()){
    row.items=row.items.filter(n=>n.rank===rank)
    row.height=row.items.reduce((h,n)=>Math.max(h,n.height),0)
  }
}

// A horizontal branch is shared only by wires leaving the exact same port.
// Reserve space for the arrow tips. Disjoint horizontal spans may reuse a row.
function archTracks(row) {
  const groups=new Map()
  for(const segment of row.segments||[]){
    const {from,to,key}=segment
    if(!groups.has(key))groups.set(key,{from,lo:from,hi:from,segments:[]})
    const g=groups.get(key)
    g.lo=Math.min(g.lo,to);g.hi=Math.max(g.hi,to);g.segments.push(segment)
  }
  const bars=[...groups.values()].filter(g=>g.lo!==g.hi)
  // When two left turns overlap, let the left-hand source turn first. Reverse
  // the order for right turns so neither bar cuts through the other's stem.
  bars.sort((a,b)=>{
    const da=a.lo+a.hi-2*a.from,db=b.lo+b.hi-2*b.from
    return (da>0)-(db>0)||(da>0?b.from-a.from:a.from-b.from)
  })
  const tracks=[]
  for(const bar of bars){
    let i=0
    if(bars.length>256)i=tracks.length
    else for(let j=0;j<tracks.length;j++)if(tracks[j].some(g=>bar.lo<g.hi+10&&bar.hi>g.lo-10))i=j+1
    if(!tracks[i])tracks[i]=[]
    tracks[i].push(bar)
    for(const segment of bar.segments)segment.edge[segment.property]=i
    const destinations=new Map(bar.segments.map(s=>[s.to,s]))
    if(destinations.size<2)continue
    // Only a genuine branch of a common source receives a junction dot.
    const forks=[...destinations.keys()].filter(x=>x>bar.lo&&x<bar.hi)
    if(bar.from>bar.lo&&bar.from<bar.hi&&!destinations.has(bar.from))forks.push(bar.from)
    for(const x of forks){
      const segment=destinations.get(x)||bar.segments[0]
      const edge=segment.edge
      if(!edge.forks)edge.forks=[]
      edge.forks.push({x,atEnd:segment.property==='endTrack'})
    }
  }
  row.tracks=tracks.length
}

// Keep a skip connection in a free vertical corridor across just the rows
// it spans. A connection spanning several rows needs the *same* gap in all
// of them. Distinct trunks with overlapping lifetimes need separate lanes.
function archCorridor(route,nodes,links,lanes,fallback,alternate){
  if(route.feedback)return fallback
  const blocked=[]
  for(const n of nodes)if(n.rank>route.lo&&n.rank<route.hi)blocked.push([n.x-12,n.x+n.width+12])
  for(const lane of lanes)if(lane.hi>=route.lo&&lane.lo<=route.hi)blocked.push([lane.x-12,lane.x+12])
  const start=route.edges[0]
  for(const e of links){
    // A free gap between cards is not free if it continues another port's
    // vertical stem in the first or last channel.
    if(e.a.rank===route.lo && (e.a!==start.a||e.output!==start.output||!!e.conditional!==!!start.conditional))
      blocked.push([e.x1-10,e.x1+10])
    if(e.b.rank===route.hi&&!route.edges.includes(e))blocked.push([e.x2-10,e.x2+10])
  }
  const points=route.edges.flatMap(e=>[e.x1,e.x2]).sort((a,b)=>a-b)
  const middle=points[Math.floor(points.length/2)]
  let low=middle,high=middle
  blocked.sort((a,b)=>a[0]-b[0])
  for(const [l,r] of blocked)if(l<high&&high<r)high=r
  for(let i=blocked.length-1;i>=0;i--){
    const [l,r]=blocked[i]
    if(l<low&&low<r)low=l
  }
  const cost=x=>points.reduce((total,p)=>total+Math.abs(x-p),0)
  const delta=cost(low)-cost(high)
  return (delta<0||delta===0&&route.side==='left')!==alternate?low:high
}

function archRoute(nodes,rows,links,local=false,detour){
  const sides={left:[],right:[]}
  let left=Infinity,right=-Infinity
  for(const n of nodes){left=Math.min(left,n.x);right=Math.max(right,n.x+n.width)}
  if(!nodes.length)return {nodes,links,width:0,height:0}
  // Give long connections a lane on the side of their receiving port. Reuse
  // the same lane for non-overlapping residuals and identical source ports.
  const routes=new Map()
  // When a legacy edge has only module-level evidence, a multi-output
  // producer does not tell us which output it used. Keep these lines separate.
  const origin=(e,i)=>`${e.a.id}/${e.output??(e.a.outputs.length===1?0:`unknown-${i}`)}/${!!e.conditional}`
  for(const [i,e] of links.entries()){
    e.x1=archPort(e.a,true,e.output);e.x2=archPort(e.b,false,e.input)
    if(!e.feedback && e.b.rank<=e.a.rank+1)continue
    const offset=e.x2-(e.b.x+e.b.width/2)
    const side=e.feedback?'right':offset<0?'left':offset>0?'right':
      e.x1+e.x2<left+right?'left':'right'
    const key=`${origin(e,i)}/${side}`
    if(!routes.has(key))routes.set(key,{side,edges:[],lo:e.a.rank,hi:e.a.rank})
    const route=routes.get(key)
    if(e.feedback)route.feedback=true
    route.lo=Math.min(route.lo,e.b.rank);route.hi=Math.max(route.hi,e.b.rank);route.edges.push(e)
  }
  const occupied=[]
  for(const route of [...routes.values()].sort((a,b)=>
    (local&&Number(!!b.feedback)-Number(!!a.feedback))||a.lo-b.lo||a.hi-b.hi)){
    const lanes=sides[route.side]
    let i=lanes.length>256?-1:lanes.findIndex(last=>last<route.lo)
    if(i<0)i=lanes.length
    lanes[i]=route.hi
    const outer=route.side==='left'?left-22-i*15:right+22+i*15
    const x=local?archCorridor(route,nodes,links,occupied,outer,route.edges.includes(detour)):outer
    if(local)occupied.push({x,lo:route.lo,hi:route.hi})
    for(const e of route.edges)e.lane=x
  }
  const margin=lanes=>lanes.length?30+(lanes.length-1)*15:0
  if(local)for(const {x} of occupied){left=Math.min(left,x-8);right=Math.max(right,x+8)}
  else {left-=margin(sides.left);right+=margin(sides.right)}
  const dx=-left,width=right-left
  for(const n of nodes)n.x+=dx
  // A cycle closing at a first or last rank needs its own outer gutter.
  const bottom={tracks:0},top=rows.at(-1)
  const segment=(row,edge,from,to,key,property)=>{
    if(!row.segments)row.segments=[]
    row.segments.push({edge,from,to,key,property})
  }
  for(const [i,e] of links.entries()){
    e.x1+=dx;e.x2+=dx
    const key=origin(e,i)
    if(e.lane!=null){
      e.lane+=dx
      segment(rows[e.b.rank-1]||bottom,e,e.lane,e.x2,`lane/${e.lane}/${key}`,'endTrack')
    }
    segment(rows[e.a.rank],e,e.x1,e.lane??e.x2,key,'track')
  }
  for(const row of [...rows,bottom])archTracks(row)
  const gap=row=>row.tracks?44+(row.tracks-1)*14:30
  let height=top.tracks?gap(top):0
  for(let r=rows.length-1;r>=0;r--){
    const row=rows[r]
    row.top=height
    for(const n of row.items)n.y=height+(n.field==='inputs'?0:(row.height-n.height)/2)
    height+=row.height
    if(r&&rows[r-1].items.length)height+=gap(rows[r-1])
  }
  if(bottom.tracks)height+=gap(bottom)
  bottom.top=height
  const level=(row,i=0)=>row.top-20-14*i
  for(const e of links){
    const bend=level(rows[e.a.rank],e.track),end=level(rows[e.b.rank-1]||bottom,e.endTrack)
    const via=e.lane!=null?`H${e.lane}V${end}`:''
    for(const f of e.forks||[])f.y=f.atEnd?end:bend
    e.path=`M${e.x1} ${e.a.y}V${bend}${via}H${e.x2}V${e.b.y+e.b.height+3}`
  }
  return {nodes,links,width,height}
}

// Evaluate the routed geometry, not just inversions of card centres. Shared
// fan-outs cost no crossing, and crossings at a common position count once.
function archRouteCost(scene,rows){
  const horizontal=[],vertical=[],crossings=new Set(),contacts=new Set()
  let length=0
  function bar(x,z,y,i){
    if(x!==z)horizontal.push([Math.min(x,z),Math.max(x,z),y,i])
    length+=Math.abs(z-x)
  }
  function stem(x,y,z,i){
    if(y!==z)vertical.push([x,Math.min(y,z),Math.max(y,z),i])
    length+=Math.abs(y-z)
  }
  for(const [i,e] of scene.links.entries()){
    const turn=rows[e.a.rank].top-20-14*(e.track||0)
    const end=e.lane==null?turn:(rows[e.b.rank-1]?.top??scene.height)-20-14*(e.endTrack||0)
    stem(e.x1,e.a.y,turn,i)
    bar(e.x1,e.lane??e.x2,turn,i)
    if(e.lane!=null){stem(e.lane,turn,end,i);bar(e.lane,e.x2,end,i)}
    stem(e.x2,end,e.b.y+e.b.height+3,i)
  }
  for(const [l,r,y,i] of horizontal)for(const [x,t,b,j] of vertical){
    // Reversed, equally spaced ports may overlap exactly along a stem.
    // Count the resulting T contacts, except for a genuine shared receiver.
    if(x<l||x>r||y<t||y>b||i===j)continue
    const a=scene.links[i],other=scene.links[j]
    if(a.a===other.a && a.output===other.output && (a.output!=null||a.a.outputs.length===1) && !!a.conditional===!!other.conditional)continue
    if(a.b===other.b&&a.input===other.input&&(a.input!=null||a.b.inputs.length===1)&&x===a.x2)continue
    const points=x>l&&x<r&&y>t&&y<b?crossings:contacts
    points.add(`${x}/${y}`)
  }
  return [crossings.size,contacts.size,length,scene.width+scene.height]
}

function archBetter(cost,score){
  if(!score)return true
  const i=cost.findIndex((v,i)=>v!==score[i])
  return i>=0&&cost[i]<score[i]
}

// Sort coordinates, never the calls or their ports. Account for both ends
// of each wire so a multi-output producer can guide the next row as well.
function archSweep(rows,links,forward,guides){
  const adjacent=new Map()
  for(const e of links)if(!e.feedback){
    const n=forward?e.b:e.a
    if(!adjacent.has(n))adjacent.set(n,[])
    adjacent.get(n).push(e)
  }
  for(const row of forward?rows:[...rows].reverse()){
    if(row.items.length<2)continue
    let middle
    const ranked=row.items.map(n=>{
      let sum=0,total=0
      for(const e of adjacent.get(n)||[]){
        const shift=archPort(e.a,true,e.output)-(guides?.get(e)??archPort(e.b,false,e.input))
        const weight=1/(e.b.rank-e.a.rank)
        sum+=shift*weight;total+=weight
      }
      // An unconnected boundary (e.g. a boolean switch) need not push the
      // first or last wired input off its preferred column.
      if(guides&&!total&&n.field==='inputs'){
        middle??=(Math.min(...row.items.map(x=>x.x))+Math.max(...row.items.map(x=>x.x+x.width)))/2
        return {n,aim:middle}
      }
      return {n,aim:n.x+n.width/2+(total?(forward?sum:-sum)/total:0)}
    })
    ranked.sort((a,b)=>a.aim-b.aim||a.n.x-b.n.x)
    if(guides||row.items.every(n=>n.field)){archPack(ranked);continue}
    let x=Math.min(...row.items.map(n=>n.x))
    for(const {n} of ranked){
      n.x=x;x+=n.width+26
    }
  }
}

function archSelectRoute(nodes,rows,links,columns,search){
  // Bound the pairwise crossing check and reserve the fast path for chains.
  const sweep=!columns&&rows.some(row=>row.items.length>1&&row.items.some(n=>!n.field))
  const multi=nodes.some(n=>n.slots&&(n.slots.inputs.data.length>1||n.slots.outputs.data.length>1))
  if(links.length>120||nodes.length>96||!sweep&&!multi&&!search.best){
    if(multi){archOrderPorts(links,false);archOrderPorts(links,true)}
    return archRoute(nodes,rows,links)
  }
  let best,score
  function consider(local,detour){
    const copies=new Map(nodes.map(n=>[n,{...n}]))
    const trialRows=rows.map(row=>({...row,items:row.items.map(n=>copies.get(n))}))
    const trialLinks=links.map(e=>({...e,a:copies.get(e.a),b:copies.get(e.b)}))
    const trial=archRoute([...copies.values()],trialRows,trialLinks,local,detour==null?null:trialLinks[detour])
    const cost=archRouteCost(trial,trialRows)
    if(archBetter(cost,score)){
      best=trial;score=cost
      if(archBetter(cost,search.score)){search.best=trial;search.score=cost}
    }
  }
  const conflicts=()=>score[0]||score[1]
  consider(false)
  // A straight residual chain with one delayed input can already have a
  // single aligned rail and zero crossings. Keep that rail continuous.
  if(!conflicts()&&(!sweep||!rows.some(row=>row.items.filter(n=>!n.field).length>1)))return best
  if(sweep){
    consider(true)
    for(const forward of [true,false]){
      archSweep(rows,links,forward)
      consider(true)
    }
  }
  // The final receiver may sit behind another card. Order bypasses by their
  // actual vertical lanes so late boundary inputs can sit between them.
  if(sweep&&conflicts()){
    const guides=new Map()
    best.links.forEach((e,i)=>{if(e.lane!=null&&!e.feedback)guides.set(links[i],e.lane)})
    if(guides.size){
      best.nodes.forEach((n,i)=>{nodes[i].x=n.x})
      archSweep(rows,links,false,guides)
      consider(true)
    }
  }
  // Keep the best existing card placement. Compare a bounded set of port
  // sweeps on the actual paths, including frames with one card per rank.
  if(multi&&conflicts()){
    const base=best
    for(const first of [false,true]){
      if(!conflicts())break
      base.nodes.forEach((n,i)=>{nodes[i].x=n.x;nodes[i].slots=n.slots})
      for(const output of [first,!first]){
        if(!archOrderPorts(links,output,base.links))continue
        consider(false)
        if(conflicts())consider(true)
        if(!conflicts())break
      }
    }
  }
  if(search.small&&sweep&&conflicts()){
    // Try both orientations of shared-source groups, with the longest
    // bypasses outside. Each adjacent swap starts from the best trial so far.
    const restore=()=>best.nodes.forEach((n,i)=>{nodes[i].x=n.x;nodes[i].slots=n.slots})
    const source=new Map(),reach=new Map()
    for(const {a,b,output} of links){
      const key=output==null?null:`${a.id}/${output}`
      source.set(b,source.has(b)&&source.get(b)!==key?null:key)
      reach.set(a,Math.max(reach.get(a)||0,b.rank))
    }
    const span=n=>reach.get(n)??n.rank
    for(const row of rows){
      if(row.items.length<2||!row.items.some(n=>!n.field))continue
      restore()
      const ordered=[...row.items].sort((a,b)=>a.x-b.x),groups=new Map()
      for(const n of ordered){
        const key=source.get(n)??n
        if(!groups.has(key))groups.set(key,[])
        groups.get(key).push(n)
      }
      const spread=[...groups.values()].sort((a,b)=>b.length-a.length||Math.max(...a.map(span))-Math.max(...b.map(span)))
      const grouped=spread.flatMap(g=>g.sort((a,b)=>span(b)-span(a)))
      const left=ordered[0].x
      function tryOrder(group){
        restore()
        let x=left
        for(const n of group){n.x=x;x+=n.width+26}
        archOrderPorts(links,false);archOrderPorts(links,true)
        if(rows[0].items.every(n=>n.field))archSweep([rows[0]],links,false)
        consider(true)
        if(conflicts())consider(false)
      }
      tryOrder([...grouped].reverse());tryOrder(grouped)
      for(let i=1;i<row.items.length&&conflicts();i++){
        restore()
        const swapped=[...row.items].sort((a,b)=>a.x-b.x)
        swapped.splice(i-1,2,swapped[i],swapped[i-1])
        tryOrder(swapped)
      }
    }
    // Move one trunk at a time to the other free side of its obstacle.
    for(let i=0;i<links.length&&conflicts();i++)if(best.links[i].lane!=null){
      restore();consider(true,i)
    }
  }
  return best
}

function archArrange(inputs, cards, outputs, links) {
  // Resolve links before filtering boundary boxes. A connected non-tensor
  // keeps its own small anchor, never a new column or a neighbouring tensor's slot.
  const connected=new Set()
  function attach(node,field,index){
    if(node.field){connected.add(node);return}
    const slots=node.slots[field]
    if(slots.args.includes(index)&&!slots.pins.includes(index))slots.pins.push(index)
  }
  for(const e of links){attach(e.a,'outputs',e.output);attach(e.b,'inputs',e.input)}
  for(const card of cards){
    for(const field of ['inputs','outputs']){
      const row=card.slots[field]
      row.pins.sort((a,b)=>b-a)
      card.width=Math.max(card.width,archSpan(card[field],row))
    }
  }
  function visible(list){
    const shown=list.filter(n=>!n.argument||connected.has(n))
    const first=shown.find(n=>!n.argument)||shown[0]
    if(first)first.firstBoundary=true
    return shown
  }
  inputs=visible(inputs);outputs=visible(outputs)
  const nodes = [...inputs,...cards,...outputs], preceding = new Map()
  for (const link of links) {
    if (link.feedback) continue
    if (!preceding.has(link.b)) preceding.set(link.b, [])
    preceding.get(link.b).push(link.a)
  }
  // Keep the compact three-card layout as a candidate. Only small DAGs
  // compare it with uncapped longest-path ranks and a reverse consumer pass.
  const search={small:nodes.length<=32&&links.length<=40&&!links.some(e=>e.feedback)}
  const slots=search.small&&cards.map(n=>n.slots)
  function arrange(ranks){
    if(ranks)cards.forEach((n,i)=>{n.slots=slots[i]})
    return archLayer(inputs,cards,outputs,links,nodes,preceding,search,ranks)
  }
  const baseline=arrange()
  if(!search.small||!search.best)return baseline
  const ranks=new Map(inputs.map(p=>[p,0])),next=new Map()
  for(const e of links)if(!e.b.field){
    if(!next.has(e.a))next.set(e.a,[])
    next.get(e.a).push(e.b)
  }
  for(const n of cards)ranks.set(n,Math.max(inputs.length?1:0,...(preceding.get(n)||[]).map(a=>ranks.get(a)+1)))
  if(cards.some(n=>ranks.get(n)!==n.rank))arrange(ranks)
  if(!search.score[0]&&!search.score[1])return search.best
  // A terminal branch can share a predecessor with a continuing branch.
  // Give the latter an extra channel without inferring a link between them.
  const sinks=new Set(cards.filter(n=>!links.some(e=>e.a===n)).map(n=>ranks.get(n)))
  if(sinks.size)arrange(new Map(cards.map(n=>[n,ranks.get(n)+(sinks.has(ranks.get(n))&&next.has(n)?1:0)])))
  const latest=new Map(ranks)
  for(const n of [...cards].reverse())if(next.has(n))latest.set(n,Math.min(...next.get(n).map(b=>latest.get(b)-1)))
  if(cards.some(n=>latest.get(n)!==ranks.get(n)))arrange(latest)
  return search.best
}

function archLayer(inputs,cards,outputs,links,nodes,preceding,search,ranks){
  const rows=[],limit=ranks?Infinity:3
  function place(node, rank) {
    node.rank = rank
    const row = rows[rank] ||= { items:[], width:0, height:0, tracks:0 }
    row.width += (row.items.length ? 26 : 0) + node.width
    row.height = Math.max(row.height,node.height)
    row.items.push(node)
  }
  for (const p of inputs) place(p,0)
  let floor = inputs.length ? 1 : 0
  for (const n of cards) {
    let rank = ranks?.get(n)??floor
    for (const a of preceding.get(n) || []) rank = Math.max(rank,a.rank+1)
    while (rows[rank]?.items.length >= limit) rank++
    place(n,rank)
    while (rows[floor]?.items.length >= limit) floor++
  }
  const last = rows.length
  for (const p of outputs) place(p,last)
  let width = Math.max(0,...rows.map(row => row.width))
  // Keep independent input streams in distinct columns when every layer
  // has a unique column. A merge stays over its direct external input.
  const streams = new Map(inputs.map((node,i)=>[node,i]))
  const widths = inputs.map(n=>n.width)
  let columns = inputs.length === 2 && !links.some(link=>link.feedback)
  if (columns) for (const n of [...cards,...outputs]) {
    const parents = preceding.get(n) || []
    const boundary = parents.filter(p=>p.field==='inputs')
    const sources = new Set((boundary.length ? boundary : parents).map(p=>streams.get(p)))
    if (sources.size!==1 || sources.has(undefined)) { columns=false; break }
    const [column] = sources
    streams.set(n,column)
    widths[column] = Math.max(widths[column],n.width)
  }
  if (columns) columns = rows.every(row=>new Set(row.items.map(n=>streams.get(n))).size===row.items.length)
  if (columns && cards.some(node=>node.inside)) {
    const split=archColumns(nodes,inputs,links,streams,widths)
    if(split) return split
  }
  if (columns) width = widths[0]+widths[1]+48
  for (const row of rows) {
    let x = (width - row.width)/2
    for (const n of row.items) {
      const col = streams.get(n)
      n.x = columns ? (col ? widths[0]+48 : 0) + (widths[col]-n.width)/2 : x
      x += n.width + 26
    }
  }
  archPlaceInputs(rows,inputs,outputs,links)
  return archSelectRoute(nodes,rows,links,columns,search)
}

// Collapse parallel evidence at frame boundaries. Multiple descendants may
// feed one sibling, but grouping never adds a dependency within a container.
function archSourceLinks(parent,inputs,outputs,owner,edges) {
  const links=new Map(), ports=new Map()
  for(const e of parent?.portEdges||[]){
    const a=e.from===parent.id?inputs[e.fromPort]:owner.get(e.from)
    const b=e.to===parent.id?outputs[e.toPort]:owner.get(e.to)
    if(!a||!b||a===b)continue
    const key=`${a.id}/${b.id}`
    const output=a.field?0:e.fromPort, input=b.field?0:e.toPort
    if(!Number.isSafeInteger(output)||output<0||output>=a.outputs.length ||
       !Number.isSafeInteger(input)||input<0||input>=b.inputs.length)continue
    if(!ports.has(key))ports.set(key,new Map())
    const slots=ports.get(key), point=`${output}/${input}`
    slots.set(point,{input,output,exact:true,conditional:!!e.conditional && slots.get(point)?.conditional!==false})
  }
  function connect(a,b,props,conditional) {
    if(!a || !b || a===b)return
    const key=`${a.id}/${b.id}/${props.output??''}/${props.input??''}`
    const link=links.get(key)
    const evidence=conditional?{...props,conditional:true}:props
    if(link) {
      link.conditional &&= !!conditional
      link.evidence.push(evidence)
    } else links.set(key,{a,b,...props,conditional:!!conditional,evidence:[evidence]})
  }
  function add(a,b,props,conditional){
    if(!a||!b||a===b)return
    const slots=ports.get(`${a.id}/${b.id}`)
    if(!slots)return connect(a,b,props,conditional)
    for(const {input,output,exact,conditional:optional} of slots.values()){
      connect(a,b,{...props,input,output,exact},conditional||optional)
    }
  }
  for(const {a,b,from,to,conditional} of edges)add(a,b,{from,to},conditional)
  for(const input of [true,false]) {
    const refs=input?parent?.inRefs:parent?.outRefs
    const conditions=input?parent?.conditionalInRefs:parent?.conditionalOutRefs
    const optional=new Set(conditions?.map(([port,id])=>`${port}/${id}`))
    for(const [port,id] of refs || []) {
      const conditional=optional.has(`${port}/${id}`)
      if(input)add(inputs[port],owner.get(id),{output:0,slot:true,to:id},conditional)
      else add(owner.get(id),outputs[port],{input:0,slot:true,from:id},conditional)
    }
  }
  return [...links.values()]
}

// Registration order can differ from forward dependencies.
function archSourceOrder(cards, links) {
  const next = new Map(cards.map(card=>[card,[]])), pending = new Map(cards.map(card=>[card,0]))
  for (const {a,b} of links) {
    next.get(a).push(b)
    pending.set(b,pending.get(b)+1)
  }
  const order = cards.filter(card=>!pending.get(card))
  for (const card of order) for (const b of next.get(card)) {
    pending.set(b,pending.get(b)-1)
    if (!pending.get(b)) order.push(b)
  }
  return order.concat(cards.filter(card=>pending.get(card)))
}

function architectureLayout(record, ix, opened = new Set(), counts=studioCounts(record,ix), scopeId=null, {flow}={}) {
  const children = new Map(), roots = []
  for (const c of ix.calls.values()) {
    const p = ix.calls.get(c.parent)
    if (!p || (!record.static && p.first >= c.first)) roots.push(c)
    else {
      if (!children.has(p)) children.set(p,[])
      children.get(p).push(c)
    }
  }
  const scope=ix.calls.get(scopeId)
  if(scope) roots.splice(0,roots.length,scope)
  const rootOperator=record.static && windowAttentionLabel(roots[0]?.m?.operator)
  const flatten=scope || (!rootOperator && !roots[0]?.m?.layers && !counts.get(roots[0]?.id)?.layers)
  const root = roots.length === 1 && children.has(roots[0]) && flatten ? roots[0] : null
  const layerNumbers = new Map()
  for (const info of counts.values()) info.layerIds.forEach((id,i)=>layerNumbers.set(id,`${i+1}/${info.layers}`))
  const outgoing = new Map()
  for (const edge of record.edges || []) {
    if (!outgoing.has(edge.from)) outgoing.set(edge.from,[])
    outgoing.get(edge.from).push(edge)
  }
  function frame(parent, list) {
    const inputs = parent ? archEnds(parent,'inputs',flow) : []
    const outputs = parent ? archEnds(parent,'outputs',flow) : []
    const owner = new Map(), explicit = []
    const cards = list.map(c => {
      const kids = children.get(c) || []
      const fused=!kids.length && c.m?.type==='MultiheadAttention' && ((!record.static && !c.m.operator) || c.m.operator?.kind===c.m.type)
      const metric=counts.get(c.id)
      let inside=null
      if (opened.has(c.id)) {
        if(kids.length) inside=frame(c,kids)
        else if(fused) inside=attentionStructure(c,opened.has(`dot:${c.id}`),metric?.heads,flow?.nodes[c.id])
      }
      const card = archCard(c,kids.length,inside,metric,fused,flow)
      if (record.static) card.layerNumber=c.m.layerNumber
      else if (layerNumbers.has(c.id)) card.layerNumber=layerNumbers.get(c.id)
      const queue = [c]
      for (const child of queue) {
        owner.set(child.id,card)
        for (const sub of children.get(child) || []) queue.push(sub)
      }
      return card
    })
    for (const [from,a] of owner) for (const {to,conditional} of outgoing.get(from) || []) {
      const b = owner.get(to)
      if (record.static) {
        if(b && a!==b)explicit.push({a,b,from,to,conditional})
      } else if (b && a.call.first < b.call.first) explicit.push({a,b,from,to})
    }
    if (record.static) {
      const links=archSourceLinks(parent,inputs,outputs,owner,explicit)
      const order = archSourceOrder(cards,links.filter(e=>!e.slot))
      const rank = new Map(order.map((card,i)=>[card,i]))
      // Reusing a module at multiple sites may close a cycle. Route the
      // returning edge around the frame rather than inventing another node.
      for (const edge of links) if (!edge.slot && rank.get(edge.a)>rank.get(edge.b)) edge.feedback=true
      return archArrange(inputs,order,outputs,links)
    }
    return archArrange(inputs,cards,outputs,archLinks(parent,cards,inputs,outputs,explicit))
  }
  let scene = frame(root,root ? children.get(root) : roots)
  if (!root && roots.length===1) {
    // A model may itself be a leaf operator. Its own boundary slots need
    // no inferred relation to any other invocation.
    const c = roots[0], node = scene.nodes[0]
    const inputs = archEnds(c,'inputs',flow), outputs = archEnds(c,'outputs',flow)
    const links = record.static ? [] : [
      ...(c.inputs || []).map((_,input)=>({a:inputs[input],b:node,input,output:0,slot:true})),
      ...(c.outputs || []).map((_,output)=>({a:node,b:outputs[output],input:0,output,slot:true}))
    ]
    scene = archArrange(inputs,[node],outputs,links)
  }
  const positions = new Map()
  function locate(group,x,y) {
    for (const n of group.nodes) if (!n.field) {
      positions.set(n.id,{x:x+n.x+n.width/2,y:y+n.y+(n.inside ? n.header/2 : n.height/2),node:n})
      if (n.inside) locate(n.inside,x+n.x+(n.width-n.inside.width)/2,y+n.y+n.header+4)
    }
  }
  locate(scene,0,0)
  return {...scene,positions,root,boundary:roots.length===1?roots[0]:null}
}

function architectureAncestors(ix,selected,root) {
  const parents=[],seen=new Set([selected])
  let call=ix.calls.get(selected)
  while(call) {
    const parent=ix.calls.get(call.parent)
    if(!parent || parent===root || seen.has(parent.id))break
    parents.push(parent.id)
    seen.add(parent.id)
    call=parent
  }
  return new Set(parents.reverse())
}

export {studioSourceIndex, studioCounts, architectureLayout, archPort}
