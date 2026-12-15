import { attentionStructure, drawStudioAttention, windowAttentionLabel } from './attention.mjs'
import { studioCounts } from './repetition.mjs'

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
export function archPortShape(port){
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
export function archParameters(call){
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
export function archPort(node, output, index) {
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
export function archOrderPorts(links,output,guides){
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

export function architectureLayout(record, ix, opened = new Set(), counts=studioCounts(record,ix), scopeId=null, {flow}={}) {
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

export function architectureAncestors(ix,selected,root) {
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
// atlas-layout-end

import { createTrainingCards } from './training.mjs'
import { traceStudioInput } from './trace.mjs'
import { studioDisplayFlow, studioTopicFlow, studioArgumentKind } from '../plugin/core/shape-flow.js'
import { studioNodeKey } from './arrangement.mjs'
import { useStudioArrangement } from './diagram-editor.mjs'

export function architectureShapeLabel(port,t=text=>text){
  if(port.control || port.isNone || port.whenEnabled || port.uncovered || !Array.isArray(port.shape))return archPortShape(port)
  return (port.shape.join('×') || t('标量'))+' '+t(archEvidence(port.evidence) || '未知')
}

export function architectureTraceOutputs(step,call,t=text=>text){
  if(step.outputPorts?.length&&(step.outputPorts.length>1||call?.outputs?.length>1||step.outputPorts[0].index>0)){
    return step.outputPorts.map(p=>`${p.name} · ${architectureShapeLabel(p,t)}`)
  }
  return [architectureShapeLabel({shape:step.outputShape,evidence:step.outputEvidence},t)]
}

export function architectureTopicRows(diagram){
  const flow=studioTopicFlow(diagram)
  const text=ports=>ports.map(p=>p.shape?`[${p.shape.join(',')}]`:'?').join(' + ')
  return diagram.nodes.slice(1).flatMap(n=>{
    const match=/^步骤([1-9]\d*)\.模块([1-9]\d*)$/u.exec(n.path)
    const row=flow.nodes[n.id]
    if(!match||![...row.inputs,...row.outputs].some(p=>p.shape))return []
    return [{step:n.id,id:Number(match[2]),title:`${match[1]} ${n.type}`,
      text:`${text(row.inputs)||'?'} → ${text(row.outputs)||'?'}`}]
  })
}

export function studioShapeHint(text) {
  const value=text.trim()
  if(!value)return undefined
  const dims=value.split(/\s*[xX×,，]\s*|\s+/u)
  if(dims.length>16||dims.some(s=>s!=='?'&&!/^(?:0|[1-9][0-9]{0,8})$/.test(s)))return null
  return dims.map(s=>s==='?'?s:Number(s))
}

export function studioInputRole(call,step){
  if(call?.m?.operator?.kind!=='MultiheadAttention')return ''
  return step.inputIndices.map(i=>['Q','K','V'][i]||'').filter(Boolean).join(' / ')
}

// Keep snapshots keyed by actual calls, including repeated uses of one module.
export function architectureDestination(ix,scopeId,id) {
  if(!ix.calls.has(id))return null
  const scope=ix.calls.get(scopeId)
  if(scopeId!=null && !scope)return null
  if(scope && scope.id!==id && !architectureAncestors(ix,id,null).has(scope.id))return null
  return {id,opened:id===scopeId ? new Set() : architectureAncestors(ix,id,scope)}
}

export function architectureReturn(history,level) {
  const snapshot=history[level]
  return snapshot ? {...snapshot,history:history.slice(0,level)} : null
}

export function architectureTraceLink(edge,trace) {
  const {a,b}=edge
  // Project an exact link onto a collapsed frame only if that evidence exists.
  return (edge.evidence || [edge]).some(({from,to,input,output,exact:byPort})=>{
    const left=a.field ? `${a.call.id}:in:${a.port}` : String(from??a.id)
    const right=b.field ? `${b.call.id}:out:${b.port}` : String(to??b.id)
    const direct=`${left}/${right}`
    const exact=`${a.field||output==null?left:left+':'+output}/${b.field||input==null?right:right+':'+input}`
    return trace.edgeIds.has(exact) || (!byPort && edge.tensorId==null && trace.edgeIds.has(direct))
  })
}

// Ports have frame-local ids. Match their actual scene objects so identically
// numbered ports in another expanded block never inherit the active colour.
export function architectureSelection(group,selected,port,trace,related){
  const current=new Set(),linked=new Set(),lit=new Set(),possible=new Set()
  for(const n of group.nodes){
    if(n.field){
      if(port?.scopeId===n.call.id && port.field===n.field && port.index===n.port)current.add(n)
    }else if(!port && n.id===selected)current.add(n)
    else if(trace && (related?.has(n.id)||trace.possible?.nodeIds.has(n.id)))linked.add(n)
  }
  for(const edge of group.links){
    const match=trace ? architectureTraceLink(edge,trace) : current.has(edge.a)||current.has(edge.b)
    if(!match){
      if(!trace?.possible||!architectureTraceLink(edge,trace.possible))continue
      possible.add(edge)
    }
    lit.add(edge);linked.add(edge.a);linked.add(edge.b)
  }
  return {lit,possible,colour:n=>current.has(n)?'selected':linked.has(n)?'linked':undefined}
}

// The view index merges source locations. Only the original declaration can
// distinguish a parameter reference from a separate call of the same module.
export function architectureBreakpointLimit(node){
  if(['ModuleList','ModuleDict','ParameterList','ParameterDict'].includes(node.type?.split('.').pop()))
    return '此容器通常不会直接调用，请在实际调用的子模块或上级模块设置断点。'
  if(node.functionalSite && !node.site && !node.conditionalSite)
    return '此处只引用参数，请在实际调用的模块设置断点。'
  return null
}

// One breakpoint per module boundary, even when the boundary has many tensors.
export function architectureBreakpoint(debug,path,kind,occurrence){
  const points=debug.breakpoints
  if(debug.locked || typeof path!=='string' || !['enter','exit'].includes(kind))return points
  const index=points.findIndex(p=>p.path===path && p.kind===kind)
  if(occurrence===null)return index<0 ? points : points.filter((_,i)=>i!==index)
  if(!Number.isInteger(occurrence)||occurrence<0||occurrence>10000)return points
  const point={path,kind,occurrence}
  if(index<0)return points.length<32 ? [...points,point] : points
  return points.map((p,i)=>i===index ? point : p)
}

export function architectureObservation(debug,path){
  if(!debug || typeof path!=='string')return null
  const hit=debug.status==='paused' && debug.current?.paused && debug.current.path===path ? debug.current : null
  const pair=debug.byPath?.get(path)
  const enter=hit?.kind==='enter' ? hit : pair?.enter
  const exit=hit?.kind==='exit' ? hit : pair?.exit
  const call=hit || enter || exit
  if(!call || call.path!==path)return null
  const matches=(e,kind)=>e?.kind===kind && e.path===path && e.callId===call.callId && e.occurrence===call.occurrence
  const ordered=!enter || !exit || enter.seq<exit.seq
  return {call,hit,enter:matches(enter,'enter') && (call===enter || ordered)?enter:null,
    exit:hit?.kind!=='enter' && matches(exit,'exit') && (call===exit || ordered)?exit:null}
}

export function architectureMeasuredLabel(event,width,t=text=>text){
  if(!event)return t('未采集')
  const shapes=event.tensors.map(archShape)
  const full=`${t('实测')} ${shapes.join(' / ') || t('无张量')}`
  if(archExtent(full)<=width)return full
  const suffix=shapes.length>1?` +${shapes.length-1}`:''
  let first=shapes[0]||''
  while(first && archExtent(`${t('实测')} ${first}…${suffix}`)>width)first=first.slice(0,-1)
  return `${t('实测')} ${first}${first===shapes[0]?'':'…'}${suffix}`
}

// The recorder flattens tensors only. A positional gap may be a scalar or
// optional argument, so neither array position nor equal shapes identify a port.
export function architectureLivePorts(call,field,observed,flow,t=text=>text){
  if(!observed?.hit || observed.hit.path!==call.m.path)return null
  const input=field==='inputs',kind=input?'enter':'exit',event=observed[kind]
  const known=flow?.nodes[call.id]?.[field], names=call[field] || []
  const attention=call.m.operator?.kind==='MultiheadAttention'
  const count=known?.length || Math.max(names.length,input&&attention?3:1)
  const labels=Array.from({length:count},(_,i)=>known?.[i]?.name || names[i] ||
    (input&&attention&&['query','key','value'][i]) || `${t(input?'输入':'输出')} ${i+1}`)
  const bound=new Map()
  for(const tensor of event?.tensors || []){
    if(count===1 && event.tensors.length>1 && !attention)break
    const path=tensor.path
    const index=(input?/^args\[(\d+)\]$/:/^outputs\[(\d+)\]$/).exec(path)
    const kw=input && /^kwargs\[(['"])([^'"]+)\1\]$/.exec(path)
    let i=-1
    if(index && (input || count>1 || attention))i=Number(index[1])
    else if(!input && count===1 && path==='outputs')i=0
    else if(kw && labels.indexOf(kw[2])===labels.lastIndexOf(kw[2]))i=labels.indexOf(kw[2])
    if(i<0 || i>=count || known?.[i]?.control || known?.[i]?.isNone)continue
    bound.set(i,bound.has(i)?null:tensor)
  }
  return labels.map((name,i)=>{
    const tensor=bound.get(i), pending=!input && observed.hit.kind==='enter'
    const state=pending?'pending':!tensor?'missing':observed.hit.kind===kind?'current':'paired'
    const value=pending?t('待计算'):tensor?archShape(tensor):!event?t('未采集'):event.tensors.length?t('未对应'):t('无张量')
    const title=[name,tensor&&t('实测'),value,tensor?.path,tensor?.dtype].filter(Boolean).join(' · ')
    return {name,state,value,title}
  })
}

function archLiveFit(label,width){
  if(archExtent(label)<=width)return label
  let short='',remaining=width-archExtent('…')
  for(const ch of label){
    remaining-=archExtent(ch)
    if(remaining<0)break
    short+=ch
  }
  return short+'…'
}

export function architectureLiveLabel(port,width,t=text=>text){
  const {name,state,value}=port
  const measured=state==='current'||state==='paired'
  const full=`${name} · ${measured?t('实测')+' ':''}${value}`
  if(archExtent(full)<=width)return full
  const available=width-archExtent(value+' ')
  if(available>=archExtent(name)||available>=25)return `${archLiveFit(name,available)} ${value}`
  return archLiveFit(value,width)
}

// The expanded attention illustration has fixed Q/K/V and primary output
// slots. Its mathematical internals remain static even while paused.
export function architectureLiveAttention(model,observed,flow,t=text=>text){
  const inputs=architectureLivePorts(model.call,'inputs',observed,flow,t)
  if(!inputs)return model
  const outputs=architectureLivePorts(model.call,'outputs',observed,flow,t)
  const ports={Q:inputs[0],K:inputs[1],V:inputs[2],out:outputs[0]}
  const nodes=model.nodes.map(node=>{
    const port=ports[node.id]
    if(!port)return node
    const measured=port.state==='current'||port.state==='paired'
    return {...node,title:measured?`${node.title} · ${t('实测')}`:node.title,subtitle:port.value,
      origin:port.title,tone:port.state==='current'?'gold':measured?'mint':'sky'}
  })
  return {...model,nodes,note:t('仅边界显示本次观测，内部为静态示意')}
}

// In expanded frames the boundary can be several screens from the header.
export function architecturePausePoint(scene,id,kind,observed,flow){
  const point=scene.positions.get(id)
  const group=point?.node.inside || (scene.root?.id===id?scene:null)
  if(!group)return point||null
  const left=point?point.x-group.width/2-(group.left||0):0,top=point?point.y+point.node.header/2+4-(group.top||0):0
  if(group.attention){
    const port=group.attention.nodes.find(n=>n.id===(kind==='enter'?'K':'out'))
    return port?{x:left+port.x,y:top+port.y,node:{width:port.w,height:port.h}}:point
  }
  const field=kind==='enter'?'inputs':'outputs'
  const ends=group.nodes.filter(n=>n.field===field)
  if(!ends.length)return point||null
  const live=architectureLivePorts(ends[0].call,field,observed,flow)
  const node=ends.find(n=>live?.[n.port]?.state==='current')||ends.find(n=>n.firstBoundary)||ends[0]
  return {x:left+node.x+node.width/2,y:top+node.y+node.height/2,node}
}

export function createArchitecture(React, api, Formula) {
  const {createElement:h,useMemo,useState,useRef,useLayoutEffect} = React
  const TrainingCards=createTrainingCards(React,api)
  const t = text => api.t?.(text) || text
  const at = (x,y) => `translate(${x} ${y})`
  const text = (x,y,value,cls) => h('text',{x,y,className:cls,textAnchor:'middle'},value)
  const btn = (name,label,onClick,disabled) => h('button',{type:'button','aria-label':t(name),title:t(name),onClick,disabled},t(label))
  return function Architecture({record,ix,selected,select,active,locateToken,onSource,onScope,shapes,initialScope=null,topic=0,topicStep,debug:controller,training}) {
    const debug=record.static ? controller : null
    const limits=useMemo(()=>{
      const blocked=new Map()
      if(debug)for(const node of ix.graph.nodes){
        const reason=architectureBreakpointLimit(node)
        if(reason)blocked.set(node.path,`${node.type} · ${t(reason)}`)
      }
      return blocked
    },[ix,!!debug])
    const pause=debug?.status==='paused' && debug.current?.paused ? debug.current : null
    const pausedId=pause ? ix.paths.get(pause.path)?.id : null
    const followed=useRef(null), flowPanel=useRef(null), pendingPause=useRef(null)
    const [opened,setOpened] = useState(() => new Set())
    const [history,remember]=useState(()=>{
      const parents=[]
      const seen=new Set()
      for(let cursor=ix.calls.get(initialScope);cursor?.parent&&!seen.has(cursor.id);cursor=ix.calls.get(cursor.parent)){
        seen.add(cursor.id)
        const parent=ix.calls.get(cursor.parent)
        parents.unshift({scopeId:parent?.parent?parent.id:null,opened:new Set(),view:null,input:null})
      }
      return parents
    }), [scopeId,setScope]=useState(initialScope)
    useLayoutEffect(()=>{onScope?.(scopeId)},[onScope,scopeId])
    const [input,pickInput]=useState(null)
    const [portFocus,markPort]=useState(null)
    const activePort=portFocus?.atSelection===selected ? portFocus : null
    useLayoutEffect(()=>{if(portFocus && portFocus.atSelection!==selected)markPort(null)},[portFocus,selected])
    const [table,setTable]=useState(false)
    const [showTools,setShowTools]=useState(false)
    const [page,setPage]=useState(0)
    const [formula,show] = useState(null)
    const [view,move] = useState({x:0,y:0,z:1})
    const canvas = useRef(null), focus = useRef(null), run = useRef(record)
    const located=useRef(null), restore=useRef(null), previousSelection=useRef(selected), previousScene=useRef(null)
    const arrow = 'arch-'+React.useId().replace(/[^\w-]/g,'')
    const counts = useMemo(() => studioCounts(record,ix),[record,ix])
    const flow=useMemo(()=>record.static && ix.graph ? studioDisplayFlow(ix.graph,shapes) : null,[record,ix,shapes])
    const drawing=record.static&&ix.graph?.drawing
    const diagram=drawing&&drawing.model===ix.graph.id&&drawing.revision===ix.graph.revision&&drawing.topics?.[topic-1]
    const topicRows=useMemo(()=>diagram?architectureTopicRows(diagram):[],[diagram])
    const [stepChoice,chooseStep]=useState(topicStep)
    const base = useMemo(() => architectureLayout(record,ix,opened,counts,scopeId,{flow}),[record,ix,opened,counts,scopeId,flow])
    const editor=useStudioArrangement(React,{base,record,graph:ix.graph,scopeId,opened,active,view,move,fit,
      clear:()=>show(null),port:archPort,t,pauseId:pause?.seq})
    const {scene}=editor
    const scope=ix.calls.get(scopeId), chosen=ix.calls.get(selected)
    const tableRows=useMemo(()=>table ? [...ix.calls.values()].filter(c=>!scope || c===scope || architectureAncestors(ix,c.id,null).has(scopeId)) : [],[ix,scope,scopeId,table])
    const tableSize=80,tableVisible=table&&active&&(!debug||showTools||!!input)
    useLayoutEffect(()=>{
      if(tableVisible)setPage(Math.floor(Math.max(0,tableRows.findIndex(c=>c.id===selected))/tableSize))
    },[tableVisible,selected,tableRows])
    useLayoutEffect(()=>{
      if(tableVisible)flowPanel.current?.querySelector('.arch-table tr[data-selected=true]')?.scrollIntoView({block:'nearest'})
    },[tableVisible,selected,page])
    const candidates=useMemo(()=>{
      const roots=new Set([base.boundary?.id,input?.scopeId])
      if(!base.boundary) for(const n of base.nodes)roots.add(n.id)
      return [...roots].filter(id=>ix.calls.has(id)).map(id=>({id,inputs:traceStudioInput(record,ix,id,null,undefined,flow).inputs}))
    },[base,record,ix,input?.scopeId,flow])
    const seed=useMemo(()=>record.static && input ? studioShapeHint(input.hint||'') : undefined,[record,input])
    const trace=useMemo(()=>input && ix.calls.has(input.scopeId) ? traceStudioInput(record,ix,input.scopeId,input.index,seed??undefined,flow) : null,[record,ix,input,seed,flow])
    const related=useMemo(()=>{
      const ids=new Set([...(trace?.nodeIds||[]),...(trace?.possible?.nodeIds||[])])
      for(const id of [...ids])for(const parent of architectureAncestors(ix,id,scene.root))ids.add(parent)
      return ids
    },[ix,scene.root,trace])
    const ancestor=!scene.positions.has(selected) && [...architectureAncestors(ix,selected,scene.root)].reverse().find(id=>scene.positions.has(id))
    const lastOpen=[...opened].reverse().find(id=>typeof id==='number' && scene.positions.get(id)?.node.inside)
    const lastGroup=scene.positions.get(lastOpen)?.node
    useLayoutEffect(()=>{ if(formula && (formula.callId!==selected || !active)) show(null) },[selected,formula,active])
    const box = () => ({w:canvas.current.clientWidth,h:canvas.current.clientHeight})
    function fit(all,layout=scene) {
      const {w,h} = box()
      if (!w || !h) return
      const z = Math.max(all ? .00001 : .79,Math.min(1.18,(w-32)/(layout.width||1),(h-30)/(layout.height||1)))
      move({x:(w-layout.width*z)/2-(layout.left||0)*z,y:Math.min((h-layout.height*z)/2,h-16-layout.height*z)-(layout.top||0)*z,z})
    }
    function center(point) {
      if (!point) return
      const {w,h} = box()
      move(v => {
        const z = point.node.inside ? Math.max(.62,Math.min(1.18,(h-42)/point.node.height,(w-48)/point.node.width)) : Math.max(.88,Math.min(1.18,v.z))
        const target = point.node.inside ? Math.min((h-point.node.height*z)/2,h-16-point.node.height*z)+point.node.header*z/2 : h/2
        return {x:w/2-point.x*z,y:target-point.y*z,z}
      })
    }
    function revealPause(point){
      const {w,h}=box()
      move(v=>{
        const z=Math.max(.88,v.z)
        const width=point.node.width*z
        const x=width>w-48 ? 24+width/2 : w/2
        return {x:x-point.x*z,y:h/2-point.y*z,z}
      })
    }
    function zoom(factor,x=box().w/2,y=box().h/2) {
      move(v => {
        const z = Math.min(4,Math.max(.00001,v.z*factor))
        return {x:x-(x-v.x)*z/v.z,y:y-(y-v.y)*z/v.z,z}
      })
    }
    function toggle(id, inner=false) {
      show(null)
      focus.current = id
      const next = new Set(opened)
      const key=inner?`dot:${id}`:id
      if(inner){next.delete(id);next.add(id)}
      if (next.has(key)) {
        next.delete(key)
        if(!inner){
          next.delete(`dot:${id}`)
          const c=ix.calls.get(id)
          for (const child of ix.calls.values()) {
            let descendant=child.first>c.first && child.first<(c.end??Infinity)
            if (record.static) {
              let parent=ix.calls.get(child.parent)
              while(parent && parent!==c) parent=ix.calls.get(parent.parent)
              descendant=parent===c
            }
            if(descendant){
              next.delete(child.id); next.delete(`dot:${child.id}`)
            }
          }
        }
      } else next.add(key)
      setOpened(next)
    }
    function enter() {
      if(!chosen || selected===scopeId)return
      remember([...history,{scopeId,opened,view,input}])
      setScope(selected);setPage(0);setOpened(new Set());pickInput(null);markPort(null);show(null)
    }
    function back(level) {
      const snapshot=architectureReturn(history,level)
      if(!snapshot)return
      restore.current=snapshot.view
      markPort(snapshot.input?{...snapshot.input,field:'inputs',atSelection:selected}:null)
      remember(snapshot.history);setScope(snapshot.scopeId);setPage(0);setOpened(snapshot.opened);pickInput(snapshot.input);show(null)
    }
    function locate(id=selected) {
      if(!ix.calls.has(id))return
      if(scene.positions.has(id))return center(scene.positions.get(id))
      if(scene.root?.id===id)return fit(true)
      let destination=architectureDestination(ix,scopeId,id), base=opened
      // A debugger or tree selection may leave the current subtree.
      if(!destination) {
        const level=history.findLastIndex(frame=>architectureDestination(ix,frame.scopeId,id))
        const frame=architectureReturn(history,level)
        if(!frame)return
        remember(frame.history);setScope(frame.scopeId);pickInput(frame.input)
        base=frame.opened;destination=architectureDestination(ix,frame.scopeId,id)
      }
      focus.current=id
      setOpened(new Set([...base,...destination.opened]))
    }
    function jump(id,source=false) {
      if(!architectureDestination(ix,scopeId,id))return
      markPort(null)
      previousSelection.current=id
      show(null);select(id);locate(id)
      if(source)onSource?.()
    }
    function chooseInput(id,index) {
      pickInput(index==null ? null : {scopeId:id,index})
      markPort(index==null?null:{scopeId:id,index,field:'inputs',atSelection:selected})
      show(null)
    }
    useLayoutEffect(() => {
      if (run.current !== record) {
        run.current = record
        located.current = null
        focus.current = null
        previousSelection.current=selected
        restore.current=null
        remember([]);setScope(null);pickInput(null);markPort(null);setTable(false);setPage(0)
        setOpened(new Set())
        show(null)
      }
    },[record])
    useLayoutEffect(() => {
      if (!active) return
      const el = canvas.current
      let previous = box()
      const target=focus.current
      focus.current = null
      function position({w,h}) {
        if(pendingPause.current?.id===target){
          const hit=architecturePausePoint(scene,target,pendingPause.current.kind,architectureObservation(debug,pause?.path),flow)
          pendingPause.current=null
          if(hit)return revealPause(hit)
        }
        const point=scene.positions.get(target)
        if (record.static && target===scene.root?.id) fit(true)
        else if (point && (record.static || point.node.inside?.attention)) center(point)
        else if (scene.height < h * 1.45 && scene.width < w * 1.35) fit(true)
        else if (point) center(point)
        else fit(false)
      }
      if(restore.current) {
        move(restore.current);restore.current=null
      } else if(previous.w && previous.h && previousScene.current!==base)position(previous)
      previousScene.current=base
      const stage=el.closest('.arch-stage')
      const frameSize=()=>`${stage.clientWidth}/${stage.clientHeight}`
      let frame=frameSize()
      const resize = new ResizeObserver(() => {
        const {w,h} = box()
        if (!w || !h) return
        const dw = w-previous.w, dh = h-previous.h
        const sameFrame=frame===frameSize()
        frame=frameSize()
        if (!previous.w || !previous.h) {
          if(record.static)position({w,h})
          else fit(false)
        }
        else if (dw || dh) move(v => {
          // An input trail can consume another row. Keep a previously fitted
          // model in view, without overriding a manually panned or zoomed view.
          const oldWidth=scene.width*v.z,oldHeight=scene.height*v.z
          const left=v.x+(scene.left||0)*v.z,top=v.y+(scene.top||0)*v.z
          // Opening the training panel changes the viewport only. Preserve
          // zoom and the center so closing it restores the exact position.
          if(!sameFrame&&left>=0&&top>=0&&left+oldWidth<=w-dw+1&&top+oldHeight<=h-dh+1){
            const z=Math.min(v.z,Math.max(.00001,(w-32)/(scene.width||1)),Math.max(.00001,(h-32)/(scene.height||1)))
            return {x:(w-scene.width*z)/2-(scene.left||0)*z,y:(h-scene.height*z)/2-(scene.top||0)*z,z}
          }
          return {...v,x:v.x+dw/2,y:v.y+dh/2}
        })
        previous = {w,h}
      })
      resize.observe(el)
      function wheel(e) {
        e.preventDefault()
        if(editor.gesture.current)return
        const b = el.getBoundingClientRect()
        zoom(e.deltaY>0 ? .88 : 1/.88,e.clientX-b.left,e.clientY-b.top)
      }
      el.addEventListener('wheel',wheel,{passive:false})
      return () => { resize.disconnect(); el.removeEventListener('wheel',wheel) }
    },[base,scene,active])
    useLayoutEffect(()=>{
      if(!active || !ix.calls.has(selected))return
      if(record.static ? !locateToken || located.current===locateToken : previousSelection.current===selected)return
      located.current=locateToken
      previousSelection.current=selected
      show(null)
      locate()
    },[record,ix,active,locateToken,selected,scene.root])
    function followPause(){
      markPort(null);pickInput(null);show(null);setTable(false);setShowTools(false)
      previousSelection.current=pausedId
      select(pausedId)
      const point=architecturePausePoint(scene,pausedId,pause.kind,architectureObservation(debug,pause.path),flow)
      if(point)revealPause(point)
      else {
        pendingPause.current={id:pausedId,kind:pause.kind}
        locate(pausedId)
      }
      if(flowPanel.current)flowPanel.current.scrollTop=0
    }
    useLayoutEffect(()=>{
      if(!active || pausedId==null)return
      const token=`${debug.id}/${pause.seq}`
      if(followed.current===token)return
      followed.current=token
      followPause()
    },[active,debug?.id,pause?.seq,pausedId])
    function reveal(e) {
      const el = e.currentTarget
      if (!el.matches(':focus-visible')) return
      const r = el.getBoundingClientRect(), b = canvas.current.getBoundingClientRect()
      const dx = r.left<b.left || r.right>b.right ? b.left+b.width/2-r.left-r.width/2 : 0
      const dy = r.top<b.top || r.bottom>b.bottom ? b.top+b.height/2-r.top-r.height/2 : 0
      if (dx || dy) move(v=>({...v,x:v.x+dx,y:v.y+dy}))
    }
    const action = (label,fn,props) => ({role:'button',tabIndex:0,'aria-label':label,onClick:fn,onFocus:reveal,
      onKeyDown:e=>{if (e.key==='Enter'||e.key===' ') { e.preventDefault(); e.stopPropagation(); fn() }},...props})
    function portTitle(call,field,i,label){
      const p=flow?.nodes[call.id]?.[field]?.[i]
      if(!record.static)return [call[field]?.[i]?.path,call[field]?.[i]?.shape && t('实测'),label].filter(Boolean).join(' · ')
      const source=p?.shape && archEvidence(p.evidence)
      return [label,source&&!label.includes(source)&&t(source),archOrigin(p,true)].filter(Boolean).join(' · ')
    }
    const boundaryName=kind=>t(kind==='enter'?'输入':'输出')
    const pointAt=(path,kind)=>debug.breakpoints.find(p=>p.path===path && p.kind===kind)
    const change=(path,kind,value)=>{
      if(limits.has(path))return
      const next=architectureBreakpoint(debug,path,kind,value)
      if(next!==debug.breakpoints)debug.setBreakpoints(next)
    }
    const condition=p=>p.occurrence?`${t('第')} ${p.occurrence} ${t('次')}`:t('每次')
    function marker(n,kind,observed){
      const path=n.call.m.path, point=pointAt(path,kind), hit=observed?.hit?.kind===kind
      const reason=limits.get(path)
      const disabled=!!reason || debug.locked || (!point && debug.breakpoints.length>=32)
      const label=reason || [callName(n.call.id),boundaryName(kind),t(point?'移除断点':'添加断点'),point&&condition(point),
        hit&&t('当前暂停'),observed?.[kind]&&architectureMeasuredLabel(observed[kind],Infinity,t),
        disabled&&t(debug.locked?'调试期间已锁定':'最多 32 个断点')].filter(Boolean).join(' · ')
      const y=n.field?n.height/2-12:kind==='enter'?n.height-24:0
      const togglePoint=()=>{
        if(disabled)return
        markPort(null);pickInput(null);show(null)
        previousSelection.current=n.call.id;select(n.call.id)
        change(path,kind,point?null:0)
      }
      return h('g',{className:'arch-break',transform:at(n.inside?-16:-10,y),'data-hit':hit,'data-set':!!point,
        ...action(label,togglePoint,{'aria-disabled':disabled,'aria-pressed':!!point,tabIndex:disabled?-1:0})},
        h('title',null,label),h('rect',{width:28,height:24,rx:8}),
        h('circle',{cx:7,cy:12,r:4}),text(19,16,t(kind==='enter'?'入':'出'),'arch-port-title'))
    }
    // A paused invocation owns exactly one pair of boundaries. Reuse its
    // mapping across every visible port, including the ends of expanded groups.
    const liveBoundaries={}
    function livePorts(call,field,observed){
      if(!observed?.hit)return null
      return liveBoundaries[field]??=architectureLivePorts(call,field,observed,flow,t)
    }
    function ends(n,colour) {
      const observed=architectureObservation(debug,n.call.m?.path)
      const live=n.argument?null:livePorts(n.call,n.field,observed)?.[n.port]
      const withMarker=debug && n.firstBoundary && n.call===scene.root
      const width=n.width-(withMarker?32:16),x=n.width/2+(withMarker?8:0)
      const name=live?archLiveFit(live.name,width):debug && (debug.active||debug.id)?`${n.name} · ${t('静态')}`:n.name
      const measured=live?.state==='current'||live?.state==='paired'
      const value=live?archLiveFit(measured && archExtent(`${t('实测')} ${live.value}`)<=width?`${t('实测')} ${live.value}`:live.value,width):n.shape
      const label=live?`${n.name} · ${live.title}`:n.argument?n.full:`${name} ${n.shape}`
      const canTrace=n.field==='inputs' && (n.port<n.call.inputs?.length ||
        (record.static && !!traceStudioInput(record,ix,n.call.id,null,undefined,flow).inputs[n.port]))
      const pressed=colour==='selected'
      const end=h('g',{key:n.id,className:'arch-end',transform:at(n.x,n.y),'data-tone':n.tone,'data-flow':colour,
        'data-arrange':studioNodeKey(n),
        'data-pause':live?.state==='current'||undefined,'data-live':live?.state,
        ...action(`${t(canTrace?'追踪':'选择')}${label}`,()=>{
          if(pressed)return chooseInput(null,null)
          if(canTrace)return chooseInput(n.call.id,n.port)
          pickInput(null);show(null)
          markPort({scopeId:n.call.id,index:n.port,field:n.field,atSelection:n.call.id});select(n.call.id)
        },{'aria-pressed':pressed})},
        h('title',null,live||n.argument?label:`${name} · ${portTitle(n.call,n.field,n.port,n.shape)}`),
        h('rect',{width:n.width,height:n.height,rx:20}),text(x,18,name,'arch-port-title'),text(x,35,value,'arch-shape'))
      if(!withMarker)return end
      return h('g',{key:n.id},end,h('g',{transform:at(n.x,n.y)},marker(n,n.field==='inputs'?'enter':'exit',observed)))
    }
    function ports(n,out,observed) {
      const y = out ? 16 : n.height-8
      const field=out?'outputs':'inputs'
      const {data,pins}=n.slots[field]
      const live=livePorts(n.call,field,observed),width=(n.width-30-pinGap*pins.length)/Math.max(1,data.length)-10
      return h('g',{className:'arch-ports'},!debug && data.length>0 && text(14,y,out?t('出'):t('入'),'arch-port-title'),
        pins.map(i=>h('rect',{key:`arg-${i}`,className:'arch-arg-pin',x:archPort(n,out,i)-n.x-3,y:(out?0:n.height)-3,width:6,height:6,rx:1},
          h('title',null,n[field][i]))),
        data.map(i=>{
          const s=n[field][i]
          const x = archPort(n,out,i)-n.x
          const port=live?.[i]
          if(port){
            const label=architectureLiveLabel(port,width,t),w=Math.min(width,archExtent(label))+8
            return h('g',{key:i,'data-live':port.state},h('title',null,port.title),
              h('rect',{x:x-w/2,y:y-13,width:w,height:18,rx:5}),
              h('circle',{cx:x,cy:out?0:n.height,r:4}),text(x,y,label,'arch-shape'))
          }
          return h('g',{key:i},h('title',null,portTitle(n.call,field,i,s)),
            h('circle',{cx:x,cy:out?0:n.height,r:3}),text(x,y,s,'arch-shape'))
        }))
    }
    function card(n,colour) {
      if (n.field) return ends(n,colour)
      const control = !!n.children || n.fused
      const desc = !control && n.call.m && api.formulaFor?.(n.call.m)
      const expanded = !!n.inside
      const y = (n.inside ? n.header/2-2 : n.height/2-2)-n.details.length*9
      const pick = () => {
        // Picking the box requests all direct neighbours, including a second
        // input of a merge. Navigating the trace step list stays on its route.
        markPort(null);pickInput(null)
        previousSelection.current=n.id;select(n.id);show(desc && formula?.callId!==n.id ? {callId:n.id} : null)
      }
      const open = () => toggle(n.id)
      const label = `${t(expanded?'收起':'展开')} ${n.name}`
      const header = n.inside ? n.header : n.height
      const observed=architectureObservation(debug,n.call.m?.path)
      const textX=n.width/2+(n.badgeWidth-(control?32:desc?24:0))/2
      return h('g',{key:n.id,transform:at(n.x,n.y),'data-tone':n.tone,'data-flow':colour,'data-related':trace?!!colour:undefined,className:'arch-card','data-pause':observed?.hit?.kind},
        n.inside && h('rect',{className:'arch-frame',width:n.width,height:n.height,rx:16}),
        h('g',{className:'arch-pick','data-arrange':studioNodeKey(n),...action(`${t('选择')} ${n.name}`,pick,{'aria-pressed':colour==='selected','data-containing':!activePort&&n.id===ancestor,'data-alert':!!n.call.alert})},
          h('title',null,[`${n.type} · ${n.name}${record.static?'':` · #${n.id}`}`,...n.details,record.static && n.call.m?.external,
            observed && `${t('实测')} · ${condition(observed.call)} · ${architectureMeasuredLabel(observed.enter,Infinity,t)} → ${observed.hit?.kind==='enter'?t('待计算'):architectureMeasuredLabel(observed.exit,Infinity,t)}`,
            `${debug?t('静态端口')+' · ':''}${n.slots.inputs.data.map(i=>n.inputs[i]).join('  ')} → ${n.slots.outputs.data.map(i=>n.outputs[i]).join('  ')}`,
            ...n.parameters].filter(Boolean).join('\n')),
          h('rect',{className:'arch-body',width:n.width,height:header,rx:12}),
          !n.inside && ports(n,true,observed),
          n.badges.map(([num,kind],i)=>h('g',{key:kind,transform:at(9,header/2+(i-(n.badges.length-1)/2)*25)},
            h('rect',{className:'arch-pill',x:0,y:-11,width:n.badgeWidth,height:22,rx:7}),
            text(n.badgeWidth/2,5,`${num?`${num}× `:''}${t(kind)}`,'arch-count'))),
          text(textX,y+1,n.layerNumber?`${n.type}  ${n.layerNumber}`:n.type,'arch-title'),
          text(textX,y+18,n.id!==ancestor ? n.caption : record.static ? t('内含选中模块') : `${t('内含当前调用')} #${selected}`,'arch-caption'),
          n.details.map((value,i)=>h('text',{key:i,x:textX,y:y+36+i*18,className:'arch-detail',textAnchor:'middle'},value)),
          !n.inside && ports(n,false,observed),
          !control && desc && text(n.width-18,y+9,'ƒ','arch-fn')),
        control && h('g',{className:'arch-toggle',transform:at(n.width-33,y-12),...action(label,open,{'aria-expanded':expanded})},
          h('title',null,label),h('rect',{width:27,height:27,rx:8}),h('path',{d:expanded?'M7 13.5h13':'M7 13.5h13M13.5 7v13'})),
        n.inside && h('g',{transform:at((n.width-n.inside.width)/2-(n.inside.left||0),n.header+4-(n.inside.top||0))},draw(n.inside)),
        debug && marker(n,'enter',observed),debug && marker(n,'exit',observed))
    }
    function wireTitle(edge) {
      if(!record.static)return edge.slot ? t('模型边界') : edge.tensorId!=null ? `Tensor #${edge.tensorId}` : `#${edge.from} → #${edge.to}`
      const lines=edge.evidence.slice(0,8).map(({from,to,conditional})=>{
        const a=ix.calls.get(from)?.m.path || edge.a.name
        const b=ix.calls.get(to)?.m.path || edge.b.name
        return `${conditional?t('条件依赖')+' · ':''}${a} → ${b}`
      })
      if(edge.evidence.length>lines.length)lines.push('…')
      return lines.join('\n')
    }
    function draw(group) {
      if(group.attention){
        const {call}=group.attention,id=call.id
        const model=architectureLiveAttention(group.attention,architectureObservation(debug,call.m?.path),flow,t)
        return drawStudioAttention(model,{h,t,action,arrow,current:formula?.callId===id?formula?.leaf?.id:null,
          onDetail:()=>toggle(id,true),openLeaf:leaf=>{
            markPort(null);pickInput(null)
            previousSelection.current=id
            select(id)
            show(formula?.callId===id && formula.leaf?.id===leaf.id?null:{callId:id,leaf})
          }})
      }
      const {lit,possible,colour}=architectureSelection(group,selected,activePort,trace,related)
      // Draw the active route last, including its matching arrowhead.
      const wires=[[],[]]
      group.links.forEach((edge,i)=>{
        const hot=lit.has(edge),maybe=possible.has(edge)
        wires[Number(hot)].push(h('path',{key:i,className:'arch-link',d:edge.path,markerEnd:`url(#${arrow}${hot?'-lit':''})`,
          'data-conditional':edge.conditional,'data-possible':maybe,'data-lit':hot},
          h('title',null,(maybe?t('可能路径 · 未核实执行')+'\n':'')+wireTitle(edge))))
        for(const {x,y} of edge.forks||[])wires[Number(hot)].push(h('circle',{key:`fork-${i}-${x}-${y}`,cx:x,cy:y,r:hot?4.6:3.2,
          className:'arch-head','data-lit':hot,pointerEvents:'none'}))
      })
      return h('g',null,...wires,group.nodes.map(n=>card(n,colour(n))))
    }
    function callName(id) {
      const c=ix.calls.get(id)
      return (c?.m?.path || c?.m?.type || t('模型')) + (record.static?'':` · #${id}`)
    }
    function shapeLabel(shape,evidence) {
      return architectureShapeLabel({shape,evidence},t)
    }
    function inputEvidence(id,i,evidence) {
      return flow && id===ix.graph.nodes[0]?.id && Array.isArray(shapes?.[i]) ? 'given' : evidence
    }
    function shapeTable() {
      const size=tableSize, pages=Math.ceil(tableRows.length/size), currentPage=Math.min(page,Math.max(0,pages-1))
      const rows=tableRows.slice(currentPage*size,(currentPage+1)*size)
      function cell(call,field) {
        const ports=record.static ? flow?.nodes[call.id]?.[field] : call[field]
        const parameters=!record.static && field==='inputs'?archParameters(call):[]
        const tensors=[]
        for(const [i,p] of (ports||[]).entries()){
          if(record.static&&studioArgumentKind(p)){parameters.push(`${p.name} · ${architectureShapeLabel(p,t)}`);continue}
          tensors.push(h('div',{key:i},h('span',null,record.static?p.name:p.path),' ',h('code',null,record.static?architectureShapeLabel(
            field==='inputs'?{...p,evidence:inputEvidence(call.id,i,p.evidence)}:p,t):shapeLabel(p.shape,'measured')),
            record.static&&p.origin&&h('small',null,' · ',archOrigin(p,true))))
        }
        const empty=record.static?(ports?.length?'无张量':'未知'):(ports?'无张量':'未采集')
        return h('td',null,tensors.length?tensors:t(empty),
          parameters.length>0 && h('div',{className:'arch-parameters'},h('strong',null,t(record.static?'参数':'实测参数')),
            parameters.map((label,i)=>h('code',{key:i},label))))
      }
      return h('div',{className:'arch-table'},
        pages>1 && h('div',{className:'arch-actions'},
          btn('形状表上一页','上一页',()=>setPage(currentPage-1),!currentPage),`${currentPage+1} / ${pages}`,
          btn('形状表下一页','下一页',()=>setPage(currentPage+1),currentPage+1===pages)),
        h('table',{'aria-label':t('模块形状表')},
          h('thead',null,h('tr',null,[record.static?'模块':'调用','输入','输出'].map(s=>h('th',{key:s,scope:'col'},t(s))))),
          h('tbody',null,rows.map(c=>h('tr',{key:c.id,'data-selected':selected===c.id},
            h('th',{scope:'row'},h('button',{type:'button',onClick:()=>jump(c.id)},callName(c.id)),
              flow?.nodes[c.id]?.conditional && h('span',null,t('条件路径')),
              onSource && (c.source || c.m?.source) && btn(`${t('查看源码')} ${callName(c.id)}`,'源码',()=>jump(c.id,true))),
            cell(c,'inputs'),cell(c,'outputs'))))),
        flow?.gaps.length>0 && h('details',{className:'arch-gaps'},h('summary',null,`${t('全图形状证据不足')} · ${flow.gaps.length}`),
          flow.gaps.map((gap,i)=>h('div',{key:i},t(gap)))))
    }
    function topicPanel(){
      if(!topicRows.length)return null
      const focused=topicRows.find(r=>r.step===stepChoice&&r.id===selected)||topicRows.find(r=>r.id===selected)
      const changed=JSON.stringify(drawing.shapes||[])!==JSON.stringify(shapes||[])
      return h('details',{className:'arch-topic-shapes'},
        h('summary',null,t(changed?'专题原形状 · 已更改输入':'专题形状 · 非实测'),'　',focused?.title||diagram.title,
          focused&&h('code',null,'　',focused.text)),
        h('div',{className:'arch-steps'},topicRows.map(row=>h('div',{key:row.step,className:'arch-step'},
          h('button',{type:'button','aria-current':row===focused?'step':undefined,title:`${row.title} · ${row.text}`,
            disabled:!architectureDestination(ix,scopeId,row.id),onClick:()=>{chooseStep(row.step);jump(row.id)}},
            h('strong',null,row.title),h('span',null,row.text))))))
    }
    function tracePanel() {
      const options=candidates.flatMap(({id,inputs})=>inputs.map(({name,shape,control,isNone},index)=>({id,index,
        value:`${id}/${index}`,label:[candidates.length>1 && callName(id),name || `${t('输入')} ${index+1}`,
          control || isNone ? archPortShape(inputs[index]) : Array.isArray(shape) && shapeLabel(shape,inputEvidence(id,index,inputs[index].evidence))].filter(Boolean).join(' · ')})))
      return h('div',{className:'arch-flow',ref:flowPanel},
        topicPanel(),
        h('div',{className:'arch-actions'},
          scope && h('code',{title:callName(scopeId)},callName(scopeId)),
          h('button',{type:'button','aria-expanded':table,onClick:()=>setTable(!table)},t(table?'收起形状表':debug?'静态形状表':'形状表')),
          h('select',{'aria-label':t('追踪输入'),value:input?`${input.scopeId}/${input.index}`:'',disabled:!options.length,
            onChange:e=>{const item=options.find(o=>o.value===e.target.value);chooseInput(item?.id,item?.index)}},
            h('option',{value:''},t(options.length?'追踪输入':'无可追踪输入')),
            options.map(o=>h('option',{key:o.value,value:o.value},o.label))),
          trace && record.static && !ix.graph?.nodes[0]?.signature && h('input',{className:'arch-shape-hint',type:'text','aria-label':t('给定输入形状'),
            title:t('按轴顺序填写形状，未知维用 ?。仅作本地推导，不运行模型。'),maxLength:120,placeholder:t('可选形状，如 1×5×8'),
            value:input.hint||'',onChange:e=>pickInput({...input,hint:e.target.value}),'aria-invalid':seed===null}),
          trace && seed===null && h('span',{role:'alert'},t('形状应为整数或 ?，用 × 分隔。当前只用源码声明。')),
          trace && btn('清除输入追踪','清除',()=>chooseInput(null,null)),
          trace && h('span',{role:'status'},`${trace.steps.length} ${t('步')}`),
          !!trace?.possible?.edgeIds.size && h('span',{title:t('高亮沿已有依赖延伸。路径中的未知形状仍保留为未知。')},t('含可能路径 · 未确认执行'))),
        trace && h('div',{className:'arch-steps',role:'region','aria-label':t('输入路径与形状变化'),key:`${input.scopeId}/${input.index}`},
          trace.steps.map((step,i)=>{
            const id=step.id,c=ix.calls.get(id),name=callName(id)
            const flags=[studioInputRole(c,step),record.static && step.callIndex>0 && `${t('调用点')} ${step.callIndex+1}`,
              step.branch && t('分支'),step.merge && t('合并'),step.conditional && t('条件路径')].filter(Boolean)
            const detail=[name,...flags].join(' · ')
            const outputs=architectureTraceOutputs(step,c,t)
            const incoming=step.inputParameter ? `${step.inputParameter.name} · ${archPortShape(step.inputParameter)}` : shapeLabel(step.inputShape,seed&&i===0?'given':inputEvidence(id,step.inputIndex,step.inputEvidence))
            return h('div',{key:i,className:'arch-step'},
              h('button',{type:'button',onClick:()=>jump(id),'aria-current':id===selected?'step':undefined,title:[detail,incoming,...outputs].join('\n')},
                h('strong',null,`${i+1}  ${detail}`),
                outputs.length===1?h('span',null,incoming,' → ',outputs[0]):[h('span',{key:'in'},incoming),...outputs.map((s,k)=>h('span',{key:k},'→ ',s))]),
              onSource && (c?.source || c?.m?.source) && btn(`${t('查看源码')} ${name}`,'源码',()=>jump(id,true)))
          })),
        trace?.gaps.length>0 && h('details',{className:'arch-gaps'},h('summary',null,`${t('形状或路径证据不足')} · ${trace.gaps.length}`),trace.gaps.map((gap,i)=>h('div',{key:i},t(gap)))),
        table && shapeTable())
    }
    const current = formula && formula.callId===selected && scene.positions.has(selected) ? ix.calls.get(selected) : null
    return h('div',{className:'dls-arch',onKeyDown:e=>{if (e.key==='Escape') show(null)},
      onKeyDownCapture:e=>{if(e.target.closest('.arch-svg,.arch-tools')&&!e.target.isContentEditable)editor.handleKey(e)}},
      h('div',{className:'arch-tools'},
        btn('缩小结构图','−',()=>zoom(.8)),h('span',null,`${Math.round(view.z*100)}%`),btn('放大结构图','＋',()=>zoom(1.25)),
        btn('适应全部结构',scope?'适应':'全图',()=>fit(true)),btn('居中结构图','居中',()=>fit(false)),
        editor.tools,
        btn(record.static?'定位选中模块':'定位选中调用',ancestor?'展开并定位':'定位',()=>locate(),!chosen||selected===scene.root?.id),
        btn('收起一级','收起一级',()=>toggle(lastOpen,opened.has(`dot:${lastOpen}`)),!lastGroup),
        btn('收起全部模块','收起全部',()=>{show(null);setOpened(new Set())},!lastGroup&&!current),
        scope && btn('返回上一级','上一级',()=>back(history.length-1)),
        scope && btn('返回全图','返回全图',()=>back(0)),
        btn(record.static?'只看选中模块':'只看选中调用','只看内部',enter,!chosen || scopeId===selected),
        debug && h('button',{type:'button','aria-expanded':showTools||!!trace,onClick:()=>{
          if(trace)chooseInput(null,null)
          setShowTools(!showTools&&!trace)
        }},t('追踪与形状')),
        pausedId!=null && btn('重新定位当前暂停模块','定位暂停处',followPause),
        pause && pausedId==null && h('span',{role:'status'},t('当前调用未匹配源码模块，请查看实测形状。')),
        record.static && !pause && h('span',{className:'arch-static'},t(debug?'端口默认静态推导':'静态源码 · 未执行')),
        lastGroup && h('code',{className:'arch-location',title:lastGroup.name},lastGroup.name,opened.has(`dot:${lastOpen}`)?'  /  Scaled Dot-Product Attention':'')),
      (!debug||showTools||trace) && tracePanel(),
      h('div',{className:'arch-stage'},h('div',{className:'arch-area'},
        h('svg',{className:'arch-svg',ref:canvas,width:'100%',height:'100%',tabIndex:0,'aria-label':t('模型结构图，方向键平移，加减键缩放'),
          ...editor.props,
          onKeyDown:e=>{
            const delta = {ArrowLeft:[48,0],ArrowRight:[-48,0],ArrowUp:[0,48],ArrowDown:[0,-48]}[e.key]
            if (delta) move(v=>({...v,x:v.x+delta[0],y:v.y+delta[1]}))
            else if (e.key==='+'||e.key==='=') zoom(1.25)
            else if (e.key==='-') zoom(.8)
            else if (e.key==='0') fit(true)
            else return
            e.preventDefault()
          }},
          h('defs',null,[false,true].map(hot=>h('marker',{key:String(hot),id:arrow+(hot?'-lit':''),
            markerWidth:hot?13:8,markerHeight:hot?12:8,refX:hot?12:7,refY:hot?6:4,orient:'auto',markerUnits:'userSpaceOnUse'},
            h('path',{d:hot?'M0 0L13 6L0 12Z':'M0 0L8 4L0 8Z',className:'arch-head','data-lit':hot})))),
          h('g',{transform:`${at(view.x,view.y)} scale(${view.z})`},draw(scene),editor.overlay)),
        editor.feedback&&h('div',{className:'arch-layout-status',role:'status'},editor.feedback),
        !scene.nodes.length && h('div',{className:'arch-none'},t(record.static?'未识别到模块':'未采集到模块调用')),
        current && h('div',{className:'arch-formula',role:'region','aria-label':t('数学定义')},
          h(Formula,{key:`${selected}/${formula.leaf?.id||''}`,module:formula.leaf?.module||current.m,call:current,concept:!!formula.leaf,onClose:()=>show(null)}))),
        training&&h(api.panelBoundary,null,h(TrainingCards,{context:training,active}))),
      h('div',{className:'arch-key'},h('span',{title:editor.hint},t('拖动排布 · Shift 多选 · Alt 取消吸附')),h('span',{className:'arch-swatch','data-flow':'selected'},t('当前选中')),
        h('span',{className:'arch-swatch','data-flow':'linked'},t('关联节点')),
        scene.nodes.some(n=>n.parameters?.length||n.argument)&&h('span',null,t(record.static?'方点 · 参数连接，悬停或看形状表查参数':'实测参数见悬停提示或形状表')),
        h('span',null,t(record.static?'↑ 源码依赖':'↑ 实际传递')),record.static && h('span',null,t('点线箭头 · 条件依赖')),h('span',null,t('┄ 包含子层')),h('span',null,t('虚线箭头 · 数学示意')),h('span',null,t('ƒ 基本算子公式')),h('span',null,t(record.static?'端口按声明和填写值推导 · ? 表示未知维度':'形状来自实测 · 缺少传递证据时留空'))))
  }
}
