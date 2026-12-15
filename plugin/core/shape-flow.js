// Ports are local to a call. In a frame the owner is both the input source
// and the output sink. Other endpoints are direct children, never descendants.
const index = n => Number.isSafeInteger(n) && n >= 0
const positive = n => index(n) && n > 0
const fact = (shape, evidence) => ({shape:shape ?? null, evidence:shape ? evidence : 'unknown'})
const measured = t => fact(Array.isArray(t?.shape) ? t.shape : null, 'measured')
// A tensor of rank zero has a shape. Keep unknown slots visible unless
// the signature or the call provides positive evidence of an argument.
export function studioArgumentKind(port){
  if(Array.isArray(port?.shape))return null
  if(port?.isNone)return 'none'
  return port?.control==='bool'||port?.control==='scalar'?port.control:null
}
const axis = (v,i) => Array.isArray(v) ? v[i] : v
const spatial = /^(ConvTranspose|Conv|(?:Adaptive)?(?:Max|Avg)Pool)([123])d$/
const preserves = /^(Identity|ReLU6?|LeakyReLU|PReLU|GELU|ELU|SELU|SiLU|Sigmoid|Tanh|Softmax|LogSoftmax|Dropout[123]?d?|LayerNorm|RMSNorm|(?:Instance|Batch)Norm[123]d|GroupNorm)$/
const supported = kind => preserves.test(kind) || spatial.test(kind) || ['Linear','Flatten','Embedding','MultiheadAttention','Permute','Transpose','Movedim','PatchMergingPad','Reshape','Unsqueeze','Squeeze','TransformerEncoder','TransformerDecoder','TransformerEncoderLayer','TransformerDecoderLayer'].includes(kind)

function studioFlowOperator(m) {
  const op=m?.operator || {}
  if(/^torchvision\.models\.swin_transformer\.SwinTransformerBlock(?:V2)?$/.test(m?.external)){
    if(op.kind==='StochasticDepth')return {kind:'Identity'}
    if(/^ShiftedWindowAttention(?:V2)?$/.test(op.kind))return {...op,windowAttention:true}
  }
  if(op.kind==='StochasticDepth' && /^(?:torchvision\.)?ops\.stochastic_depth\.StochasticDepth$/.test(m.external))return {kind:'Identity'}
  if(op.kind==='MLP' && /^(?:torchvision\.)?ops\.misc\.MLP$/.test(m.external) && positive(op.outFeatures))return {...op,kind:'Linear'}
  return op
}

function declared(op, port, output=false) {
  let width
  if (op.kind==='Linear') width=output ? op.outFeatures : op.inFeatures
  if (op.kind==='MultiheadAttention') width=output || port===0 ? op.embedDim : [null,op.kdim,op.vdim][port]
  if (output && op.kind==='Embedding') width=op.embeddingDim
  if (positive(width)) return fact(['…',width],'declared')
  const dims=spatial.exec(op.kind)?.[2], channels=output ? op.outChannels : op.inChannels
  if (dims && positive(channels)) return fact(['…',channels,...Array(Number(dims)).fill('?')],'declared')
  if (Array.isArray(op.normalizedShape)) return fact(['…',...op.normalizedShape],'declared')
  return fact(null)
}

function spatialSize(op,size,i) {
  if (op.kind.startsWith('Adaptive')) {
    const out=axis(op.outputSize,i)
    return positive(out) ? out : '?'
  }
  const k=axis(op.kernelSize,i), s=axis(op.stride,i), d=axis(op.dilation,i)
  const p=op.padding==='valid' ? 0 : axis(op.padding,i)
  if (op.padding==='same' && s===1) return size
  if (![k,s,d].every(positive) || !index(p)) return '?'
  const receptive=d*(k-1)+1
  if (!positive(size)) {
    if (!size || size==='?' || typeof size!=='string' || size.length>48 || op.ceilMode ||
        op.kind.startsWith('ConvTranspose') || (op.kind.includes('Pool') && op.ceilMode!==false)) return '?'
    const shift=2*p-receptive+s
    const numerator=shift ? `${size}${shift>0?'+':''}${shift}` : size
    if (s===1) return shift ? `(${numerator})` : size
    if (shift===s-1) return `⌈${size}/${s}⌉`
    return `⌊${shift?`(${numerator})`:size}/${s}⌋`
  }
  let result
  if (op.kind.startsWith('ConvTranspose')) {
    const extra=axis(op.outputPadding,i)
    if (!index(extra)) return '?'
    result=(size-1)*s-2*p+receptive+extra
  } else {
    if (op.kind.includes('Pool') && typeof op.ceilMode!=='boolean') return '?'
    result=Math.floor((size+2*p-receptive+(op.ceilMode ? s-1 : 0))/s)+1
    if (op.ceilMode && (result-1)*s>=size+p) result--
  }
  return positive(result) ? result : '?'
}

function studioFlowProduct(dims) {
  if(dims.includes('?'))return '?'
  const n=dims.reduce((v,d)=>index(d)?v*d:v,1)
  if(!index(n))return '?'
  const factors=dims.filter(d=>!index(d))
  if(!factors.length || !n)return n
  if(n!==1)factors.unshift(n)
  const product=factors.join('·')
  return product.length<=64 ? product : '?'
}

function studioFlowBroadcast(a,b) {
  if(!a || !b || a.includes('…') || b.includes('…'))return null
  const out=[]
  for(let i=1;i<=Math.max(a.length,b.length);i++) {
    const left=a.at(-i) ?? 1, right=b.at(-i) ?? 1
    if(left===right || right===1)out.unshift(left)
    else if(left===1)out.unshift(right)
    else return null
  }
  return out
}

// Multi-source expressions are evaluated in two stages. Each incoming edge
// describes the SAME operation on all operands, followed by one layout change.
// Transforming the operands separately would be wrong for different ranks.
function studioMergedShape(group) {
  const first=group[0], count=first.ops[0].count??2
  if(!index(count)||count<2||count>64||group.length!==count||first.ops.length>8)return null
  const spec=JSON.stringify(first.ops)
  if(group.some(v=>JSON.stringify(v.ops)!==spec))return null
  let dims=group.map(v=>v.shape).reduce(studioFlowBroadcast)
  for(const op of first.ops.slice(1)){
    if(!dims||!op)return null
    if(op.kind==='Identity')continue
    if(!['Permute','Transpose','Movedim'].includes(op.kind))return null
    dims=studioFlowTransform(dims,op)
  }
  return dims
}

// Overlay only verified, non-executable routes. Original arrays still take
// part in the session revision so old diagrams can be reopened unchanged.
export function studioRoutedNode(node){
  const routes=node.derivedPorts?.routing
  if(!routes)return node
  const result={...node}
  for(const field of ['inputs','portEdges','inRefs','conditionalInRefs'])if(Array.isArray(routes[field]))result[field]=routes[field]
  return result
}

function studioFlowTransform(x,op) {
  const {kind,dims}=op, rank=x.length
  const dim=(i,n=rank)=>Number.isInteger(i) && i>=-n && i<n ? i<0 ? n+i : i : null
  if(kind==='PatchMergingPad' && rank>=3) {
    const half=d=>index(d) ? Math.ceil(d/2) : d==='?' || d.length>48 ? '?' : `⌈${d}/2⌉`
    return [...x.slice(0,-3),half(x.at(-3)),half(x.at(-2)),studioFlowProduct([4,x.at(-1)])]
  }
  if(kind==='Flatten') {
    const a=dim(op.startDim), b=dim(op.endDim)
    if(a===null || b===null || b<a)return null
    return [...x.slice(0,a),studioFlowProduct(x.slice(a,b+1)),...x.slice(b+1)]
  }
  if(kind==='Unsqueeze' || kind==='Squeeze') {
    const insert=kind==='Unsqueeze', i=dim(op.dim,rank+Number(insert))
    if(i===null || (!insert && !index(x[i])))return null
    const out=x.slice()
    if(insert)out.splice(i,0,1)
    else if(x[i]===1)out.splice(i,1)
    return out
  }
  if(!Array.isArray(dims) || dims.length>64)return null
  if(kind==='Reshape') {
    if(!dims.every(d=>positive(d) || d===-1) || dims.filter(d=>d===-1).length>1)return null
    const size=studioFlowProduct(x), divisor=studioFlowProduct(dims.filter(d=>d!==-1))
    if(!positive(divisor))return null
    if(!dims.includes(-1))return index(size) && size!==divisor ? null : dims.slice()
    if(index(size) && size%divisor)return null
    const known=x.filter(index).reduce((v,d)=>v*d,1)
    const quotient=index(known) && known%divisor===0 ? studioFlowProduct([known/divisor,...x.filter(d=>!index(d))]) : '?'
    return dims.map(d=>d===-1 ? quotient : d)
  }
  const axes=dims.map(i=>dim(i))
  if(axes.includes(null))return null
  if(kind==='Permute' && axes.length===rank && new Set(axes).size===rank)return axes.map(i=>x[i])
  if(kind==='Transpose' && axes.length===2) {
    const [i,j]=axes
    return x.map((v,k)=>k===i?x[j]:k===j?x[i]:v)
  }
  if(kind==='Movedim' && axes.length===2) {
    const out=x.slice(), [i,j]=axes
    out.splice(j,0,...out.splice(i,1))
    return out
  }
  return null
}

function studioFlowGridSample(x,grid) {
  const n=x.length
  if(![4,5].includes(n) || grid?.length!==n || grid.at(-1)!==n-2 || grid.includes('…'))return null
  if(index(x[0]) && index(grid[0]) && x[0]!==grid[0])return null
  return [...x.slice(0,2),...grid.slice(1,-1)]
}

function infer(op,inputs,warn) {
  const x=inputs.get(0)?.shape, fallback=declared(op,0,true)
  // The length of attention's context is determined by Q, never by K/V.
  if (!x || x.includes('…')) return preserves.test(op.kind) && x ? fact(x,'inferred') : fallback
  const inferred = shape => fact(shape,'inferred')
  if (preserves.test(op.kind) || /^Transformer(Encoder|Decoder)(Layer)?$/.test(op.kind)) return inferred(x)
  if (op.kind==='Embedding' && positive(op.embeddingDim)) return inferred([...x,op.embeddingDim])
  if (op.kind==='Linear' || op.kind==='MultiheadAttention') {
    const width=op.inFeatures ?? op.embedDim
    if (!x.length || (positive(width) && index(x.at(-1)) && width!==x.at(-1))) {
      warn('输入末维与声明不符')
      return fact(null)
    }
    return inferred([...x.slice(0,-1),op.outFeatures ?? op.embedDim ?? '?'])
  }
  const dims=Number(spatial.exec(op.kind)?.[2])
  if (dims) {
    const c=x.length-dims-1
    if ((c!==0 && c!==1) || (positive(op.inChannels) && index(x[c]) && op.inChannels!==x[c])) {
      warn('维数或通道数与声明不符')
      return fact(null)
    }
    const channels=op.kind.includes('Pool') ? x[c] : op.outChannels ?? '?'
    return inferred([...x.slice(0,c),channels,...x.slice(c+1).map((n,i)=>spatialSize(op,n,i))])
  }
  return inferred(studioFlowTransform(x,op))
}

function inputsOf(call, parent, isStatic, known) {
  const ports=call.inputs || [], op=call.m?.operator || {}
  let count=Math.max(ports.length,known?.length || 0)
  if (isStatic) {
    if (op.kind==='MultiheadAttention') count=Math.max(count,3)
    else if (supported(op.kind) && !call.portEdges) count=Math.max(count,1)
    for (const e of parent?.portEdges || []) if (e.to===call.id && index(e.toPort)) count=Math.max(count,e.toPort+1)
    for (const e of call.portEdges || []) if (e.from===call.id && index(e.fromPort)) count=Math.max(count,e.fromPort+1)
  }
  return Array.from({length:Math.min(count,4096)},(_,i)=>{
    const label=op.kind==='MultiheadAttention' && ['query','key','value'][i]
    const name=isStatic ? ports[i] || label : ports[i]?.path
    return {index:i,name:name || `输入 ${i+1}`,...(isStatic ? known?.[i] || declared(op,i) : measured(ports[i]))}
  })
}

// Resolve identities only within one boundary. Duplicate producers, aliases
// and missing lifetimes cannot be disambiguated with shapes or event order.
export function observedEdges(owner,children,warn) {
  const sources=new Map(), edges=[]
  function offer(t,from,fromPort) {
    if (!index(t?.tensorId)) return
    sources.set(t.tensorId,sources.has(t.tensorId) ? null : {from,fromPort})
  }
  function accept(t,to,toPort) {
    const origin=sources.get(t?.tensorId)
    if (origin===null) warn('同一张量有多个来源，已停止该处追踪')
    if (origin) edges.push({...origin,to,toPort})
  }
  owner.inputs?.forEach((t,i)=>offer(t,owner.id,i))
  for (const child of children) {
    child.inputs?.forEach((t,i)=>accept(t,child.id,i))
    child.outputs?.forEach((t,i)=>offer(t,child.id,i))
  }
  owner.outputs?.forEach((t,i)=>accept(t,owner.id,i))
  return edges
}

function markEdge(keys,owner,{from,fromPort,to,toPort}) {
  const a=from===owner ? `${owner}:in:${fromPort}` : from
  const b=to===owner ? `${owner}:out:${toPort}` : to
  keys.add(`${a}/${b}`)
  keys.add(`${from===owner ? a : `${a}:${fromPort}`}/${to===owner ? b : `${b}:${toPort}`}`)
}

function put(map,port,value) {
  const prior=map.get(port)
  if (!prior) map.set(port,value)
  else {
    const same=JSON.stringify(prior.shape)===JSON.stringify(value.shape)
    map.set(port,{...(same ? prior : fact(null)),conditional:prior.conditional || value.conditional})
  }
}

// A bounded expression describes how a size depends on a particular entry
// axis. Re-evaluate it after editing the inputs, without evaluating source text.
function studioDerivedPorts(graph,seeds){
  const resolved=new Map(), repeated=new Map()
  let budget=100000
  for(const owner of graph.nodes)for(const e of owner.portEdges||[]){
    if(e.fromCall>0&&e.from!==owner.id)repeated.set(e.from,Math.max(repeated.get(e.from)||0,e.fromCall+1))
    if(e.toCall>0&&e.to!==owner.id)repeated.set(e.to,Math.max(repeated.get(e.to)||0,e.toCall+1))
  }
  function size(expr,ctx,depth=0){
    if(--budget<0||depth>24)return null
    if(index(expr))return expr<=2**31?expr:null
    if(!Array.isArray(expr))return null
    const [op,a,b]=expr
    if(op==='ifNone'&&expr.length===4&&index(a)){
      const port=seeds[a]
      if(!port)return null
      if(!port.isNone&&port.evidence!=='given')ctx.weak=true
      return size(port.isNone?b:expr[3],ctx,depth+1)
    }
    if(expr.length!==3)return null
    if(op==='axis'){
      const port=index(a)&&seeds[a]
      if(!port||port.isNone||!Number.isInteger(b)||b< -16||b>=16)return null
      if(port.evidence==='recommended')ctx.weak=true
      const d=port.shape?.at(b)
      return positive(d)||typeof d==='string'&&/^[\p{L}_][\p{L}\p{N}_]{0,63}$/u.test(d)?d:null
    }
    const x=size(a,ctx,depth+1),y=size(b,ctx,depth+1)
    if(x==null||y==null||!['add','sub','mul','floor','ceil','mod'].includes(op))return null
    if(['floor','ceil','mod'].includes(op)&&!positive(y))return null
    if(typeof x==='number'&&typeof y==='number'){
      const d=op==='mul'?x*y:op==='add'?x+y:op==='sub'?x-y:op==='ceil'?Math.ceil(x/y):op==='floor'?Math.floor(x/y):((x%y)+y)%y
      return Number.isSafeInteger(d)&&Math.abs(d)<=2**31?d:null
    }
    if(op==='mul'&&x===1)return y
    if((op==='mul'||op==='floor'||op==='ceil')&&y===1)return x
    if(op==='mod')return null
    const text=op==='floor'?`⌊${x}/${y}⌋`:op==='ceil'?`⌈${x}/${y}⌉`:op==='mul'?`${x}·${y}`:`(${x}${op==='add'?'+':'-'}${y})`
    return text.length<=96?text:null
  }
  for(const n of graph.nodes){
    const meta=n.derivedPorts
    if(!meta||(repeated.has(n.id)&&meta.commonCalls!==repeated.get(n.id))||budget<0)continue
    const row={inputs:new Map(),outputs:new Map()}
    for(const field of ['inputs','outputs']){
      if(!Array.isArray(meta[field]))continue
      const seen=new Set()
      for(const entry of meta[field].slice(0,512)){
        const i=entry?.index,name=entry?.name||n[field]?.[i]||(!i?(field==='outputs'?'output':'input'):'')
        if(!index(i)||i>=512||typeof name!=='string'||!/^[_\p{L}][_\p{L}\p{M}\p{N}]{0,127}$/u.test(name))continue
        if(seen.has(i)){row[field].delete(i);continue}
        seen.add(i)
        const ctx={weak:entry.recommended===true},p={name}
        if(Object.hasOwn(entry,'value')){
          const v=entry.value
          if(v===null)Object.assign(p,{isNone:true,evidence:'declared'})
          else if(typeof v==='boolean')Object.assign(p,{control:'bool',value:v,evidence:'declared'})
          else {
            const d=size(v,ctx)
            p.control='scalar'
            if(positive(d)||typeof d==='string'||d===0)Object.assign(p,{value:d,evidence:ctx.weak?'recommended':Array.isArray(v)?'inferred':'declared'})
          }
        }else if(Array.isArray(entry.shape)&&entry.shape.length<=16){
          const dims=entry.shape.map(d=>size(d,ctx))
          if(dims.every(d=>positive(d)||typeof d==='string'))Object.assign(p,fact(dims,ctx.weak?'recommended':'inferred'))
        }else if(entry.isNone===true)Object.assign(p,{isNone:true,evidence:'declared'})
        else if(['bool','scalar'].includes(entry.control))p.control=entry.control
        if(field==='outputs'&&index(entry.residualInput))p.residualInput=entry.residualInput
        if(field==='outputs'&&index(entry.whenEnabled)&&n.signature?.inputs?.[entry.whenEnabled]?.kind==='bool'){
          p.whenEnabled=n.signature.inputs[entry.whenEnabled].name
        }
        // A container has no forward of its own. Optional parameters of a
        // child are not additional incoming tensors on the collapsed card.
        if(field==='inputs'&&n.type==='ModuleList'&&i>=(n.inputs?.length||0)&&!p.control&&!p.shape&&!p.isNone)continue
        row[field].set(i,p)
      }
    }
    if(row.inputs.size||row.outputs.size)resolved.set(n.id,row)
  }
  return resolved
}

function studioApplyDerived(map,details,inputs){
  if(!details)return
  for(const [i,p] of details){
    const known=map.get(i)||fact(null)
    if(known.isNone||known.control)continue
    if(p.isNone||p.control){
      if(!known.shape)map.set(i,{...known,...p})
      continue
    }
    if(p.shape&&studioRefines(known,p.shape))map.set(i,{...known,...fact(p.shape,p.evidence),...(p.whenEnabled?{whenEnabled:p.whenEnabled}:{})})
    // An unresolved residual operand could still broadcast. Such a return is
    // a recommendation, never a proof or a link to a different output slot.
    else if(!p.shape&&inputs&&index(p.residualInput)){
      const candidate=inputs.get(p.residualInput)?.shape
      if(candidate&&candidate.length&&!candidate.includes('?')&&studioRefines(known,candidate))map.set(i,{...known,...fact(candidate,'recommended')})
    }
  }
}

// All-port inference and single-port tracing share the same scheduling,
// call-site separation, transform rules and missing-evidence semantics.
export function studioShapeFlow(graph,shapes=[]) {
  if(graph.nodes.some(n=>n.derivedPorts?.routing))graph={...graph,nodes:graph.nodes.map(studioRoutedNode)}
  const nodes={}, calls=new Map(), root=graph.nodes[0]
  if(!root)return {nodes,gaps:[]}
  for(const m of graph.nodes)calls.set(m.id,{...m,m,portEdges:m.derivedPorts?.edges?.length?[...(m.portEdges||[]),...m.derivedPorts.edges]:m.portEdges})
  const signature=root.signature?.inputs || []
  const count=Math.max(signature.length,root.inputs?.length||0)
  const seeds=Array.from({length:count},(_,i)=>{
    const entry=signature[i], given=shapes?.[i], dims=given===undefined ? entry?.shape??entry?.recommendedShape : given
    const shape=Array.isArray(dims) ? dims.map(d=>index(d) || (typeof d==='string' && d.length) ? d : '?') : null
    return {name:entry?.name || root.inputs?.[i] || `输入 ${i+1}`,...fact(shape,Array.isArray(given)?'given':entry?.shape?'declared':'recommended'),
      ...(given===null && (!entry?.kind || ['tensor','unknown'].includes(entry.kind)) ? {isNone:true} : {})}
  })
  const flow={nodes,gaps:[]},derived=studioDerivedPorts(graph,seeds)
  const save=(call,values,outputs,conditional)=>{
    const prior=nodes[call.id], op=studioFlowOperator(call.m)
    const details=derived.get(call.id)
    studioApplyDerived(values,details?.inputs)
    studioApplyDerived(outputs,details?.outputs,values)
    function ports(field,map) {
      const names=call[field] || [], previous=prior?.[field], output=field==='outputs'
      const origins=new Map()
      if(!output && Array.isArray(call.derivedPorts?.origins))for(const item of call.derivedPorts.origins.slice(0,64)){
        if(!index(item?.index))continue
        if(item.kind==='local'&&typeof item.file==='string'&&positive(item.line)){
          origins.set(item.index,{kind:'local',file:item.file,line:item.line,...(index(item.sharedWith)?{sharedWith:item.sharedWith}:{})})
        }else if(item.kind==='unresolved')origins.set(item.index,{kind:'unresolved'})
      }
      let size=Math.max(names.length,previous?.length || 0,output ? 1 : 0)
      if(details)for(const i of details[field].keys())size=Math.max(size,i+1)
      for(const i of map.keys())size=Math.max(size,i+1)
      if(!output && op.kind==='MultiheadAttention')size=Math.max(size,3)
      else if(!output && supported(op.kind))size=Math.max(size,1)
      return Array.from({length:Math.min(size,4096)},(_,i)=>{
        const label=output ? '输出' : '输入'
        const role=!output && op.kind==='MultiheadAttention' && ['query','key','value'][i]
        const name=(!output && call.id===root.id && seeds[i]?.name) || (!output&&call.derivedPorts?.routing?.inputs?.[i]) ||
          details?.[field].get(i)?.name || names[i] || role || `${label} ${i+1}`
        const value=map.get(i) || (output && (i || call.portEdges) ? fact(null) : declared(op,i,output))
        // A reused module has one card. Differing invocations must not make
        // that card silently show the last invocation's dimensions.
        if(prior && JSON.stringify(previous[i]?.shape)!==JSON.stringify(value.shape))return {name,...fact(null)}
        const origin=!value.control&&!value.isNone&&origins.get(i)
        return {name,shape:value.shape,evidence:value.evidence,...(origin?{origin}:{}),...(value.isNone ? {isNone:true} : {}),
          ...(value.whenEnabled?{whenEnabled:value.whenEnabled}:{}),
          ...(value.control?{control:value.control}:{}),...(value.value!=null?{value:value.value}:{})}
      })
    }
    nodes[call.id]={inputs:ports('inputs',values),outputs:ports('outputs',outputs),conditional:!!(conditional || prior?.conditional)}
  }
  flow.gaps=studioFlowTrace({static:true},{calls},root.id,null,null,null,{seeds,save,derived}).gaps
  for(const call of calls.values())if(!nodes[call.id])save(call,new Map(),new Map(),call.conditional)
  for(const [i,field] of signature.entries()){
    const p=nodes[root.id].inputs[i]
    if(p&&!p.shape&&!p.isNone&&['bool','scalar'].includes(field.kind))p.control=field.kind
  }
  const bindings=new Map()
  for(const [i,port] of signature.entries())if(Array.isArray(shapes?.[i])){
    port.shape?.forEach((axis,j)=>{if(typeof axis==='string'&&axis!=='?'&&index(shapes[i][j]))bindings.set(axis,shapes[i][j])})
  }
  for(const [i,out] of (root.signature?.outputs||[]).entries()){
    const port=nodes[root.id].outputs[i]
    if(port && !port.shape && Array.isArray(out.recommendedShape)){
      Object.assign(port,{name:out.name||port.name,...fact(out.recommendedShape.map(d=>bindings.get(d)??d),'recommended')})
    }
  }
  return flow
}

// The topic graph stores labelled dimensions, not Python argument names. Decode
// only the non-executable axis grammar accepted by the drawing tool.
function studioTopicDims(value){
  if(typeof value!=='string'||value.length>410)return null
  const match=/^(?:推荐 )?\[([^\[\]]*)\]$/u.exec(value)
  if(!match)return null
  const axes=match[1]?match[1].split(',').map(v=>v.trim()):[]
  if(axes.length>16||!axes.every(v=>/^[A-Za-z0-9_?×*()+\/-]{1,24}$/u.test(v)))return null
  return axes.map(v=>/^\d+$/.test(v)&&Number(v)<=2**30?Number(v):v)
}

export function studioTopicFlow(graph){
  const nodes={},root=graph.nodes[0],byId=new Map(graph.nodes.map(n=>[n.id,n]))
  const bound=(refs,i)=>byId.get(refs?.find(([port])=>port===i)?.[1])
  for(const n of graph.nodes){
    const ports=field=>(n[field]||[]).map((value,i)=>{
      const input=field==='inputs'
      const step=n===root?bound(input?root.inRefs:root.outRefs,i):n
      const label=input?step?.inputLabel:step?.outputLabel
      const shape=studioTopicDims(value),hint=input&&(n===root||i===0)?step?.inputHint:null
      return {name:label||`${input?'输入':'输出'} ${i+1}`,
        ...fact(shape||studioTopicDims(hint),!shape&&hint?.startsWith('推荐 ')?'recommended':'topic')}
    })
    nodes[n.id]={inputs:ports('inputs'),outputs:ports('outputs'),conditional:!!n.conditional}
  }
  return {nodes,gaps:[]}
}

// Show a supplemental dimension only where it refines a missing/partial fact.
// Never feed it back to the scanner, an execution request, or a measured call.
function studioRefines(known,dims){
  if(!dims||known?.isNone||!known||dims.includes('…'))return false
  if(!known.shape)return true
  const prior=known.shape,partial=prior[0]==='…'
  if(!partial&&!prior.includes('?'))return false
  const tail=partial?prior.slice(1):prior
  if(partial?dims.length<tail.length:dims.length!==tail.length)return false
  return tail.every((d,i)=>d==='?'||d===dims[dims.length-tail.length+i])
}

// Detail, trace, overview and offline pages share this read-only projection.
// An explicit topics argument comes from the already checked export payload.
export function studioDisplayFlow(graph,shapes=[],topics,portShapes,base){
  const flow=base||studioShapeFlow(graph,shapes),drawing=graph.drawing
  if(!topics && drawing && graph.id && graph.revision && drawing.model===graph.id && drawing.revision===graph.revision &&
      JSON.stringify(drawing.shapes||[])===JSON.stringify(shapes||[])){
    topics=drawing.topics
    portShapes=drawing.portShapes
  }
  const byId=new Map(graph.nodes.map(n=>[n.id,n])),root=graph.nodes[0]
  if(!root)return flow
  if(topics?.length||portShapes?.length){
    const candidates=new Map(),reused=new Set(),next=new Map(),incoming=new Map(),queue=[]
    const inputSlots=new Map()
    function registerSlot(id,i){
      if(!index(i))return
      if(!inputSlots.has(id))inputSlots.set(id,new Set())
      inputSlots.get(id).add(i)
    }
    const key=(id,field,i)=>`${id}/${field}/${i}`
    const port=(id,field,i)=>flow.nodes[id]?.[field]?.[i]
    const joins=new Map()
    for(const owner of graph.nodes.map(studioRoutedNode))for(const e of [...(owner.portEdges||[]),...(owner.derivedPorts?.edges||[])]){
      if(e.from===owner.id)registerSlot(owner.id,e.fromPort)
      if(e.to!==owner.id)registerSlot(e.to,e.toPort)
      if(e.transforms!=null&&!Array.isArray(e.transforms))continue
      for(const op of e.transforms||[])if(index(op?.gridPort))registerSlot(owner.id,op.gridPort)
      if(e.fromCall>0&&e.from!==owner.id)reused.add(e.from)
      if(e.toCall>0&&e.to!==owner.id)reused.add(e.to)
      const target=key(e.to,e.to===owner.id?'outputs':'inputs',e.toPort)
      incoming.set(target,(incoming.get(target)||0)+1)
      if(e.conditional||e.when||e.fromCall||e.toCall)continue
      const ops=e.transforms||[]
      if([e.from,e.to].some(id=>id!==owner.id&&byId.get(id)?.parent!==owner.id))continue
      const source=key(e.from,e.from===owner.id?'inputs':'outputs',e.fromPort)
      if(ops[0]?.kind==='Broadcast'){
        if(!joins.has(target))joins.set(target,{dest:[e.to,e.to===owner.id?'outputs':'inputs',e.toPort],sources:[]})
        joins.get(target).sources.push({ops,port:port(e.from,e.from===owner.id?'inputs':'outputs',e.fromPort)})
        if(!next.has(source))next.set(source,[])
        next.get(source).push({dest:joins.get(target).dest,join:joins.get(target),ops:[]})
        continue
      }
      if((e.modified&&!ops.length)||ops.length>32||!ops.every(t=>supported(t?.kind)))continue
      if(!next.has(source))next.set(source,[])
      next.get(source).push({dest:[e.to,e.to===owner.id?'outputs':'inputs',e.toPort],ops})
    }
    function transfer(shape,ops){
      for(const op of ops){
        if(!shape||shape.includes('…'))return null
        const result=infer(op,new Map([[0,{shape}]]),()=>{})
        if(result.evidence!=='inferred')return null
        shape=result.shape
      }
      return shape
    }
    // A summary may include an earlier reshape in its description of a block.
    // Check the first direct consumers' declared suffix before using that input.
    const compatible=(k,shape)=>{
      for(const {dest,ops,join} of next.get(k)||[]){
        if(join)continue
        const other=port(...dest)
        if(other?.isNone)return false
        if(other?.shape?.[0]==='…'&&!studioRefines(other,transfer(shape,ops)))return false
      }
      return true
    }
    for(const diagram of topics||[]){
      const steps=diagram.nodes.slice(1),local=studioTopicFlow(diagram).nodes
      const ids=steps.map(n=>Number(/^步骤[1-9]\d*\.模块([1-9]\d*)$/u.exec(n.path)?.[1]))
      const counts=new Map()
      for(const id of ids)counts.set(id,(counts.get(id)||0)+1)
      for(const [j,step] of steps.entries()){
        const id=ids[j],node=byId.get(id),row=flow.nodes[id]
        // Several operations can be anchored to a single enclosing class.
        // Their dimensions remain step annotations, never arbitrary port facts.
        if(!node||counts.get(id)!==1||reused.has(id)||step.conditional||node.conditional||node.functionalSite)continue
        if(id===root.id&&steps.length!==1)continue
        for(const field of ['inputs','outputs']){
          const values=local[step.id][field]
          // The order of a summary's upstream steps does not specify Python
          // argument positions. Multi-source inputs arrive via exact links.
          if(values.length!==1||field==='inputs'&&step.inheritedInput)continue
          const slots=inputSlots.get(id)
          const single=field==='inputs'&&slots?.size===1&&node.portEdges?.length
          if(row[field].length!==1&&!single)continue
          const p=values[0],i=single?[...slots][0]:0
          if(!p.shape||p.evidence!=='topic'||(p.shape.length&&p.shape.every(d=>d==='?')))continue
          const k=key(id,field,i),prior=candidates.get(k)
          if(!compatible(k,p.shape))continue
          if(prior&&JSON.stringify(prior.shape)!==JSON.stringify(p.shape))prior.conflict=true
          if(!prior)candidates.set(k,{id,field,i,shape:p.shape})
        }
      }
    }
    // A named port is more precise than a summary step. Require both the
    // position and its verified name. Never infer an edge from this metadata.
    const explicit=new Set()
    for(const entry of Array.isArray(portShapes)?portShapes.slice(0,256):[]){
      const {moduleId:id,field,index:i,name,shape}=entry||{}
      if(!byId.has(id)||!['inputs','outputs'].includes(field)||!index(i)||reused.has(id))continue
      const p=port(id,field,i),k=key(id,field,i)
      if(!p||p.name!==name||p.control||p.isNone||!Array.isArray(shape)||!shape.length||shape.length>16||
          !shape.every(d=>index(d)&&d<=2**30||typeof d==='string'&&/^[A-Za-z0-9_?×*()+\/-]{1,24}$/u.test(d))||
          !studioRefines(p,shape)||!compatible(k,shape))continue
      const conflict=explicit.has(k)&&JSON.stringify(candidates.get(k).shape)!==JSON.stringify(shape)
      if(!explicit.has(k))candidates.set(k,{id,field,i,shape,evidence:'ai'})
      else if(conflict)candidates.get(k).conflict=true
      explicit.add(k)
    }
    function offer(id,field,i,dims,evidence='topic'){
      const p=port(id,field,i),k=key(id,field,i),candidate=candidates.get(k)
      if(!studioRefines(p,dims)||['topic','ai'].includes(p.evidence)||p.control||reused.has(id)||candidate?.conflict||
          (byId.get(id)?.conditional&&!explicit.has(k)))return
      if(candidate&&JSON.stringify(candidate.shape)!==JSON.stringify(dims))return
      Object.assign(p,{shape:dims.slice(),evidence})
      queue.push({id,field,i,k,shape:p.shape,evidence})
    }
    for(const {id,field,i,shape,evidence} of candidates.values())offer(id,field,i,shape,evidence)
    for(const {id,field,i,k,shape,evidence} of queue){
      for(const {dest,ops,join} of next.get(k)||[]){
        const count=incoming.get(key(...dest))
        if(join){
          if(join.sources.length!==count||count>64)continue
          const dims=studioMergedShape(join.sources.map(v=>({ops:v.ops,shape:v.port?.shape})))
          if(dims)offer(...dest,dims,join.sources.some(v=>v.port?.evidence==='ai')?'ai':evidence)
        }else if(count===1)offer(...dest,transfer(shape,ops),evidence)
      }
      const node=byId.get(id),op=studioFlowOperator(node)
      if(field==='inputs')for(const out of node.derivedPorts?.outputs||[]){
        if(out.residualInput===i&&!out.shape)offer(id,'outputs',out.index,shape,'recommended')
      }
      if(field==='inputs'&&i===0&&!node.portEdges&&supported(op.kind)){
        const result=infer(op,new Map([[0,{shape}]]),()=>{})
        if(result.evidence==='inferred')offer(id,'outputs',0,result.shape,evidence)
      }
    }
  }
  // An intervening reshape may make the output different. Preserve the
  // producer's hint as such instead of asserting it is the return shape.
  for(const n of graph.nodes){
    const row=flow.nodes[n.id]
    for(const [i,p] of row.outputs.entries())if(!p.shape&&!p.isNone){
      const refs=(n.outRefs||[]).filter(([slot])=>slot===i)
      if(refs.length!==1)continue
      const source=flow.nodes[refs[0][1]]?.outputs
      if(source?.length===1&&source[0].shape)p.upstream=source[0].shape
    }
  }
  return flow
}

// scopeId always identifies a call (a source node for static records). A null
// selection lists the available ports. Optional dimensions apply only to source.
export function studioFlowTrace(record,ix,scopeId,inputIndex,shape,flow,all) {
  const scope=ix.calls.get(scopeId), isStatic=!!record.static
  const inputs=scope ? inputsOf(scope,ix.calls.get(scope.parent),isStatic,all?.seeds || flow?.nodes[scopeId]?.inputs) : []
  const steps=[], nodeIds=new Set(), edgeIds=new Set(), gaps=[]
  const result={inputs,steps,nodeIds,edgeIds,gaps}
  if (!all && inputIndex==null) return result
  if (!all && (!index(inputIndex) || !inputs[inputIndex])) {
    gaps.push('所选输入端口不存在')
    return result
  }
  const children=new Map()
  for (const c of ix.calls.values()) {
    if (!children.has(c.parent)) children.set(c.parent,[])
    children.get(c.parent).push(c)
  }
  const seed=inputs[inputIndex]
  if (isStatic && Array.isArray(shape) && shape.every(d=>index(d) || d==='?')) Object.assign(seed,fact(shape,'declared'))
  let budget=50000, edgeBudget=250000
  function visit(call,values,callIndex,depth,merge=false) {
    const {id,m}=call, op=studioFlowOperator(m), outputs=new Map()
    const warn=text=>{
      const message=`${m?.path || m?.type || id} · ${text}`
      if (gaps.length<64 && !gaps.includes(message)) gaps.push(message)
    }
    if (depth>64 || --budget<0) { warn('达到追踪上限'); return outputs }
    if(all?.derived)studioApplyDerived(values,all.derived.get(id)?.inputs)
    const ports=[...values.keys()].sort((a,b)=>a-b), first=ports[0]
    for (const i of ports) {
      const v=values.get(i)
      if (isStatic && !v.shape && !v.control && !v.isNone) Object.assign(v,declared(op,i))
    }
    const input=values.get(first) || fact(null), conditional=!!call.conditional || [...values.values()].some(v=>v.conditional)
    const step={id,callIndex,layerNumber:m?.layerNumber,inputIndex:first,inputIndices:ports,
      inputShape:input.shape,inputEvidence:input.evidence,conditional,branch:false,merge:merge || ports.length>1}
    if(!all) {
      steps.push(step)
      nodeIds.add(id)
    }
    const nested=children.get(id) || []
    if(isStatic && op.windowAttention===true) {
      // The verified operator restores the unpadded layout. Its functional
      // weight references are not module invocations or this boundary shape.
      const x=values.get(0)?.shape, c=x?.at(-1)
      const ok=x?.length===4 && !x.includes('…') && !(index(c) &&
        ((positive(op.embedDim) && op.embedDim!==c) || (positive(op.numHeads) && c%op.numHeads!==0)))
      if(!ok)warn('窗口注意力的输入维数或通道无法确认')
      outputs.set(0,{...fact(ok?x:null,'inferred'),conditional})
    } else if (isStatic ? Array.isArray(call.portEdges) : nested.length>0) {
      const edges=isStatic ? call.portEdges : observedEdges(call,nested,warn)
      route(call,values,outputs,edges,step,depth,warn)
    } else if (!isStatic) {
      const list=call.outputs || []
      const attention=op.kind==='MultiheadAttention'
      for (const [i,t] of list.entries()) {
        const aliases=call.inputs.flatMap((x,j)=>index(t.tensorId) && x.tensorId===t.tensorId ? [j] : [])
        if (aliases.length ? aliases.length===1 && values.has(aliases[0]) : list.length===1 || (attention && (!i || ports.some(p=>p!==2)))) {
          outputs.set(i,measured(t))
        }
      }
      if (!outputs.size) warn('输出未采集或多输出依赖不明确')
    } else if (supported(op.kind)) {
      const context=new Map(values)
      const query=flow?.nodes[id]?.inputs[0]
      if(!context.has(0) && query)context.set(0,query)
      outputs.set(0,{...infer(op,context,warn),conditional})
      if (op.kind==='MultiheadAttention' && ports.some(p=>p!==2)) {
        // need_weights may be false. Only expose the optional return if used.
        const used=ix.calls.get(call.parent)?.portEdges?.some(e=>e.from===id && e.fromPort===1 && (e.fromCall ?? 0)===callIndex)
        if (used) outputs.set(1,{...fact(null),conditional})
      }
    } else warn('缺少可确认的算子或端口依赖')
    step.outputIndices=[...outputs.keys()].sort((a,b)=>a-b)
    if(!all)step.outputPorts=step.outputIndices.map(i=>{
      const value=outputs.get(i),port=isStatic?flow?.nodes[id]?.outputs?.[i]:call.outputs?.[i]
      const name=isStatic?(port?.name||call.outputs?.[i]):port?.path
      const refine=isStatic&&!Array.isArray(shape)&&port?.shape&&
        (studioRefines(value,port.shape)||JSON.stringify(value.shape)===JSON.stringify(port.shape))
      return {index:i,name:name||`输出 ${i+1}`,shape:refine?port.shape:value.shape,evidence:refine?port.evidence:value.evidence}
    })
    const output=outputs.get(step.outputIndices[0]) || fact(null)
    step.outputShape=output.shape
    step.outputEvidence=step.evidence=output.evidence
    all?.save(call,values,outputs,step.conditional)
    return outputs
  }

  // Schedule sibling invocations by their local dependencies, including
  // unselected predecessors. Each invocation has a separate input/output map.
  function route(owner,values,outputs,edges,step,depth,warn) {
    edgeBudget-=edges.length
    if (edgeBudget<0) { warn('达到端口追踪上限'); return }
    const jobs=new Map(), ready=[], returns=new Map(), operands=new Map()
    const entry={id:owner.id,outs:values,next:[]}
    const context=port=>values.get(port) || flow?.nodes[owner.id]?.inputs[port]
    function job(id,n=0) {
      if (id===owner.id) return entry
      const key=`${id}/${n}`
      if (!jobs.has(key)) jobs.set(key,{id,n,pending:0,values:new Map(),next:[],incoming:0})
      return jobs.get(key)
    }
    for (const e of edges) {
      if (![e.fromPort,e.toPort].every(index)) continue
      if ([e.from,e.to].some(id=>id!==owner.id && ix.calls.get(id)?.parent!==owner.id)) continue
      if(e.when) {
        const arg=context(e.when.port)
        const none=arg?.isNone ? true : arg?.evidence==='given' ? false : undefined
        if(none!==undefined && none!==e.when.isNone)continue
      }
      const a=job(e.from,e.fromCall), b=job(e.to,e.toCall)
      a.next.push({e,b})
      if (b!==entry) { b.pending++; b.incoming++ }
      else returns.set(e.toPort,(returns.get(e.toPort) || 0)+1)
    }
    function forward(a) {
      const targets=new Map()
      for (const {e,b} of a.next) {
        // The global table includes every possible producer. A missing
        // branch must not make a different branch look definitive.
        const gridPort=e.transforms?.find(t=>t?.kind==='GridSample')?.gridPort
        const viaGrid=!all && a===entry && index(gridPort) && !a.outs.has(e.fromPort) && values.has(gridPort)
        const src=a.outs.get(e.fromPort) || (all ? fact(null) : viaGrid ? context(e.fromPort) || fact(null) : null)
        if (src) {
          if(!all)markEdge(edgeIds,owner.id,viaGrid ? {...e,fromPort:gridPort} : e)
          let conditional=!!(src.conditional || e.conditional || owner.conditional || e.when)
          if (b===entry) {
            step.conditional ||= conditional
            step.merge ||= returns.get(e.toPort)>1
          }
          let v
          if (!isStatic) v=measured(b===entry ? owner.outputs?.[e.toPort] : ix.calls.get(b.id).inputs?.[e.toPort])
          else if(e.transforms?.[0]?.kind==='Broadcast') {
            // Only the joint pass sees both operands. A single-input trace
            // can use the result without adding the other operand's path.
            if(all) {
              const key=`${b.id}/${b.n}/${e.toPort}`
              if(!operands.has(key))operands.set(key,[])
              const group=operands.get(key), count=e.transforms[0].count ?? 2
              group.push({shape:src.shape,conditional,ops:e.transforms})
              if(!index(count) || count<2 || count>64 || group.length>count)v=fact(null)
              else if(group.length===count) {
                conditional ||= group.some(p=>p.conditional)
                const dims=studioMergedShape(group)
                v=fact(dims,'inferred')
              }
            } else {
              const port=!Array.isArray(shape)&&flow?.nodes[b.id]?.[b===entry ? 'outputs' : 'inputs'][e.toPort]
              v=port || fact(null)
            }
            if(v && !v.shape)warn('缺少可确认的广播维度')
          } else if(e.modified || e.transforms?.length) {
            v=fact(null)
            if(Array.isArray(e.transforms) && e.transforms.length>0 && e.transforms.length<=32) {
              v=src
              for(const op of e.transforms) {
                if(!v.shape || v.shape.includes('…') || !op){v=fact(null);break}
                if(op.kind==='GridSample' && index(op.gridPort))v=fact(studioFlowGridSample(v.shape,context(op.gridPort)?.shape),'inferred')
                else if(supported(op.kind))v=infer(op,new Map([[0,v]]),warn)
                else {v=fact(null);break}
              }
            }
            if(!v.shape){
              const field=b===entry?'outputs':'inputs'
              const p=all?.derived?.get(b.id)?.[field].get(e.toPort) || (!Array.isArray(shape)&&flow?.nodes[b.id]?.[field]?.[e.toPort])
              if(p?.shape&&['inferred','recommended'].includes(p.evidence))v={...fact(p.shape,p.evidence),...(p.whenEnabled?{whenEnabled:p.whenEnabled}:{})}
              else warn('中间表达式改变了值，无法沿用形状')
            }
          } else v=src
          if(v)put(b===entry ? outputs : b.values,e.toPort,{...v,conditional})
          if (!targets.has(e.fromPort)) targets.set(e.fromPort,new Set())
          targets.get(e.fromPort).add(b)
        }
        if (b!==entry && --b.pending===0) ready.push(b)
      }
      if (a.step && [...targets.values()].some(set=>set.size>1)) a.step.branch=true
      if (a!==entry && a.outs.size && !targets.size) {
        const module=ix.calls.get(a.id).m
        warn(`${module?.path || a.id} 的输出没有后续端口证据`)
      }
    }
    entry.step=step
    forward(entry)
    for (const j of jobs.values()) if (!j.incoming) ready.push(j)
    for (const j of ready) {
      const c=ix.calls.get(j.id)
      if(all?.derived&&!j.incoming&&!j.n)studioApplyDerived(j.values,all.derived.get(j.id)?.inputs)
      const pos=steps.length
      j.outs=j.values.size ? visit(c,j.values,isStatic ? j.n : (c.occurrence || 1)-1,depth+1,j.incoming>1) : new Map()
      j.step=steps[pos]
      forward(j)
    }
    if (ready.length!==jobs.size) warn('存在无法区分调用的循环依赖')
    if (!outputs.size) warn(isStatic ? '没有可确认的输出端口路径' : '张量身份缺失或变化，未追踪到模块输出')
  }
  visit(scope,new Map(all ? inputs.map((v,i)=>[i,{...v}]) : [[inputIndex,{...seed}]]),(scope.occurrence || 1)-1,0)
  // Reconcile only the ports actually visited. A topic must never supply an
  // extra dependency, change the selected path, or replace a measured tensor.
  if(isStatic&&!all&&flow&&!Array.isArray(shape))for(const step of steps){
    for(const side of ['input','output']){
      const slot=side==='input'?step.inputIndex:step.outputIndices?.[0]
      const p=flow.nodes[step.id]?.[`${side}s`]?.[slot]
      const known=step[`${side}Shape`]
      if(!p?.shape||!['topic','ai','recommended','inferred'].includes(p.evidence))continue
      if(!known||studioRefines({shape:known},p.shape)||JSON.stringify(known)===JSON.stringify(p.shape)){
        step[`${side}Shape`]=p.shape;step[`${side}Evidence`]=p.evidence
        if(side==='output')step.evidence=p.evidence
      }
    }
  }
  if (!isStatic) steps.sort((a,b)=>ix.calls.get(a.id).first-ix.calls.get(b.id).first)
  return result
}
