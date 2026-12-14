// Ports are local to a call. In a frame the owner is both the input source
// and the output sink. Other endpoints are direct children, never descendants.
const index = n => Number.isSafeInteger(n) && n >= 0
const positive = n => index(n) && n > 0
const fact = (shape, evidence) => ({shape:shape ?? null, evidence:shape ? evidence : 'unknown'})
const measured = t => fact(Array.isArray(t?.shape) ? t.shape : null, 'measured')
const axis = (v,i) => Array.isArray(v) ? v[i] : v
const spatial = /^(ConvTranspose|Conv|(?:Adaptive)?(?:Max|Avg)Pool)([123])d$/
const preserves = /^(Identity|ReLU6?|LeakyReLU|PReLU|GELU|ELU|SELU|SiLU|Sigmoid|Tanh|Softmax|LogSoftmax|Dropout[123]?d?|LayerNorm|RMSNorm|(?:Instance|Batch)Norm[123]d|GroupNorm)$/
const supported = kind => preserves.test(kind) || spatial.test(kind) || ['Linear','Flatten','Embedding','MultiheadAttention','Permute','Transpose','Movedim','PatchMergingPad','Reshape','Unsqueeze','Squeeze','TransformerEncoder','TransformerDecoder','TransformerEncoderLayer','TransformerDecoderLayer'].includes(kind)

function studioFlowOperator(m) {
  const op=m?.operator || {}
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

// All-port inference and single-port tracing share the same scheduling,
// call-site separation, transform rules and missing-evidence semantics.
export function studioShapeFlow(graph,shapes=[]) {
  const nodes={}, calls=new Map(), root=graph.nodes[0]
  if(!root)return {nodes,gaps:[]}
  for(const m of graph.nodes)calls.set(m.id,{...m,m})
  const signature=root.signature?.inputs || []
  const count=Math.max(signature.length,root.inputs?.length||0)
  const seeds=Array.from({length:count},(_,i)=>{
    const entry=signature[i], given=shapes?.[i], dims=given===undefined ? entry?.shape??entry?.recommendedShape : given
    const shape=Array.isArray(dims) ? dims.map(d=>index(d) || (typeof d==='string' && d.length) ? d : '?') : null
    return {name:entry?.name || root.inputs?.[i] || `输入 ${i+1}`,...fact(shape,Array.isArray(given)?'given':entry?.shape?'declared':'recommended'),
      ...(given===null && (!entry?.kind || ['tensor','unknown'].includes(entry.kind)) ? {isNone:true} : {})}
  })
  const flow={nodes,gaps:[]}
  const save=(call,values,outputs,conditional)=>{
    const prior=nodes[call.id], op=studioFlowOperator(call.m)
    function ports(field,map) {
      const names=call[field] || [], previous=prior?.[field], output=field==='outputs'
      let size=Math.max(names.length,previous?.length || 0,output ? 1 : 0)
      for(const i of map.keys())size=Math.max(size,i+1)
      if(!output && op.kind==='MultiheadAttention')size=Math.max(size,3)
      else if(!output && supported(op.kind))size=Math.max(size,1)
      return Array.from({length:Math.min(size,4096)},(_,i)=>{
        const label=output ? '输出' : '输入'
        const role=!output && op.kind==='MultiheadAttention' && ['query','key','value'][i]
        const name=(!output && call.id===root.id && seeds[i]?.name) || names[i] || role || `${label} ${i+1}`
        const value=map.get(i) || (output && (i || call.portEdges) ? fact(null) : declared(op,i,output))
        // A reused module has one card. Differing invocations must not make
        // that card silently show the last invocation's dimensions.
        if(prior && JSON.stringify(previous[i]?.shape)!==JSON.stringify(value.shape))return {name,...fact(null)}
        return {name,shape:value.shape,evidence:value.evidence,...(value.isNone ? {isNone:true} : {})}
      })
    }
    nodes[call.id]={inputs:ports('inputs',values),outputs:ports('outputs',outputs),conditional:!!(conditional || prior?.conditional)}
  }
  flow.gaps=studioFlowTrace({static:true},{calls},root.id,null,null,null,{seeds,save}).gaps
  for(const call of calls.values())if(!nodes[call.id])save(call,new Map(),new Map(),call.conditional)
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
    const ports=[...values.keys()].sort((a,b)=>a-b), first=ports[0]
    for (const i of ports) {
      const v=values.get(i)
      if (isStatic && !v.shape) Object.assign(v,declared(op,i))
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
          else if(e.transforms?.length===1 && e.transforms[0]?.kind==='Broadcast') {
            // Only the joint pass sees both operands. A single-input trace
            // can use the result without adding the other operand's path.
            if(all) {
              const key=`${b.id}/${b.n}/${e.toPort}`
              if(!operands.has(key))operands.set(key,[])
              const group=operands.get(key), count=e.transforms[0].count ?? 2
              group.push({shape:src.shape,conditional,count})
              if(!index(count) || count<2 || count>64 || group.length>count)v=fact(null)
              else if(group.length===count) {
                conditional ||= group.some(p=>p.conditional)
                const dims=group.every(p=>p.count===count) ? group.map(p=>p.shape).reduce(studioFlowBroadcast) : null
                v=fact(dims,'inferred')
              }
            } else {
              const port=flow?.nodes[b.id]?.[b===entry ? 'outputs' : 'inputs'][e.toPort]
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
            if(!v.shape)warn('中间表达式改变了值，无法沿用形状')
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
      const pos=steps.length
      j.outs=j.values.size ? visit(c,j.values,isStatic ? j.n : (c.occurrence || 1)-1,depth+1,j.incoming>1) : new Map()
      j.step=steps[pos]
      forward(j)
    }
    if (ready.length!==jobs.size) warn('存在无法区分调用的循环依赖')
    if (!outputs.size) warn(isStatic ? '没有可确认的输出端口路径' : '张量身份缺失或变化，未追踪到模块输出')
  }
  visit(scope,new Map(all ? inputs.map((v,i)=>[i,{...v}]) : [[inputIndex,{...seed}]]),(scope.occurrence || 1)-1,0)
  if (!isStatic) steps.sort((a,b)=>ix.calls.get(a.id).first-ix.calls.get(b.id).first)
  return result
}
