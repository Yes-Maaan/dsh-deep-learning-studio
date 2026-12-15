// Both functions are self-contained so the offline atlas can reuse them verbatim.
export function studioOverview(graph,scopeId,flow,options={}) {
  const {topic=false,measured=false,selectedId}=options
  const all=graph.nodes, byId=new Map(all.map(n=>[n.id,n])), children=new Map()
  for(const n of all){
    const p=n.parent??0
    if(!children.has(p))children.set(p,[])
    children.get(p).push(n)
  }
  const raw=byId.get(scopeId??all[0]?.id),root=!measured&&raw?.derivedPorts?.routing?{...raw,...raw.derivedPorts.routing}:raw
  const local=root && root.parent!=null && root.parent!==0
  const items=children.get(root?.id??0) || (root?[root]:[])
  const leaf=items[0]===root, nodes=[], owner=new Map(), edges=[], pairs=new Map()
  const last=n=>String(n.path||'').split('.').pop()
  const shape=value=>Array.isArray(value?.shape)?`[${value.shape.join(',')}]`:
    typeof value==='string' && /^\[.*\]$/.test(value)?value:''
  function dims(n,side,i=0){
    const value=flow?.nodes?.[n.id]?.[side]?.[i]
    if(measured)return value?.evidence==='measured'?shape(value):''
    if(topic)return shape(n[side]?.[i])
    if(value?.control&&value.value!=null)return '参数 '+String(value.value)
    if(value?.whenEnabled&&shape(value))return '启用时 '+shape(value)
    if(value?.evidence==='ai' && shape(value))return 'AI 补充 '+shape(value)
    if(value?.evidence==='topic' && shape(value))return '专题 '+shape(value)
    if(value?.evidence==='recommended' && shape(value))return '推荐 '+shape(value)
    return shape(value)||shape(n[side]?.[i])
  }
  const portName=(value,i)=>typeof value==='string'?value:value?.name||`输入 ${i+1}`
  const inputNodes=[],outputNodes=[]
  const topicSources=topic?new Set((graph.edges||[]).map(e=>e.to)):null
  const topicSinks=topic?new Set((graph.edges||[]).map(e=>e.from)):null
  const sources=topic?items.filter(n=>!topicSources.has(n.id)):[]
  const sinks=topic?items.filter(n=>!topicSinks.has(n.id)):[]
  const clean=(name,fallback)=>!name || /^\[.*\]$|^未知$|^inputs?\[\d+\]$|^outputs?\[\d+\]$/.test(name)?fallback:name
  if(root){
    const signature=measured||local?[]:root.signature?.inputs||graph.signature?.inputs||[]
    const facts=flow?.nodes?.[root.id]?.inputs||[]
    const count=topic?sources.length:Math.max(signature.length,root.inputs?.length||0,facts.length,
      ...(root.inRefs||[]).map(([i])=>Number.isInteger(i)&&i<128?i+1:0),1)
    for(let i=0;i<count;i++){
      const entry=signature[i], origin=sources[i]
      const label=topic?clean(origin.inputLabel||origin.type,`输入 ${i+1}`):entry?.name||clean(portName(facts[i]?.name??root.inputs?.[i],i),`输入 ${i+1}`)
      const hint=shape({shape:entry?.recommendedShape}), value=facts[i]
      const size=topic?shape(origin.inputs?.[0])||origin.inputHint||'':dims(root,'inputs',i)||shape(entry)||(hint?`推荐 ${hint}`:'')
      const dtype=entry?.dtype||(entry?.recommendedDtype?
        (size.startsWith('推荐 ')?'':'推荐 ')+entry.recommendedDtype:'')
      const detail=value?.isNone?'None':[size,dtype].filter(Boolean).join(' · ')||
        (entry?.kind==='bool'?'布尔开关':entry?.kind==='scalar'?'标量':measured?'未采集形状':'维度待核对')
      const n={id:`input-${i}`,port:i,kind:'input',label,members:[],conditional:!!entry?.optional||!!origin?.conditional,
        detail,selected:i===options.selectedPort}
      inputNodes.push(n); nodes.push(n)
    }
  }
  // Only fold indexed siblings. Similar names in two parallel branches do not
  // imply repeated layers. A call record and a topic always keep their own IDs.
  const parts=n=>(children.get(n.id)||[]).map(c=>[last(c),c.type])
  const same=(a,b)=>a.type===b.type && a.source?.file===b.source?.file && a.source?.line===b.source?.line &&
    /^\d+$/.test(last(a)) && +last(b)===+last(a)+1 && /^\d+$/.test(last(b)) &&
    a.path.replace(/\d+$/,'')===b.path.replace(/\d+$/,'') && JSON.stringify(parts(a))===JSON.stringify(parts(b))
  const fold=!topic&&!measured
  for(let i=0;i<items.length;){
    let end=i+1
    while(fold && end<items.length && same(items[end-1],items[end]))end++
    const group=items.slice(i,end), m=group.find(n=>n.id===selectedId)||group[0]
    i=end
    const sub=children.get(m.id)||[], repeated=fold && sub.length>1 && sub.every((n,j)=>!j||same(sub[j-1],n))
    const count=group.length>1?group.length:repeated?sub.length:fold && m.layers>1?m.layers:1
    const name=last(m), named=name && !/^\d+$/.test(name), type=m.type||name||`模块 ${m.id}`
    let label=topic||!named?type:name.replace(/_/g,' ')
    if(repeated && named)label=label.replace(/\bblocks?$/i,'阶段').replace(/\bpixel\b/i,'像素').replace(/^patch\b/i,'Patch').replace('像素 阶段','像素阶段')
    const ownInputs=topic?[...new Set((m.inputs||[]).map(shape).filter(Boolean))].join(' + '):dims(m,'inputs')
    const detail=topic||leaf?[ownInputs,dims(m,'outputs')].filter(Boolean).join(' → '):
      [repeated?sub[0].type:label!==type?type:'',dims(m,'outputs')].filter(Boolean).join(' · ')
    const node={kind:'module',id:m.id,members:group.map(v=>v.id),label,detail,count,expandable:!!sub.length,
      selected:m.id===selectedId,conditional:!!m.conditional,output:false,path:m.path||'',type}
    nodes.push(node)
    for(const v of group)owner.set(v.id,node)
  }
  if(root){
    const facts=flow?.nodes?.[root.id]?.outputs||[]
    const outputs=local||measured?[]:root.signature?.outputs||graph.signature?.outputs||[]
    const count=topic?sinks.length:Math.max(outputs.length,root.outputs?.length||0,facts.length,
      ...(root.outRefs||[]).map(([i])=>Number.isInteger(i)&&i<128?i+1:0),1)
    for(let i=0;i<count;i++){
      const sink=sinks[i],fallback=count>1?`输出 ${i+1}`:local?'模块输出':'模型输出'
      const name=topic?sink.outputLabel||(count>1?sink.type:fallback):outputs[i]?.name||facts[i]?.name||root.outputs?.[i]
      const label=clean(name==='output'?null:name,fallback)
      const size=topic?shape(sink.outputs?.[0]):dims(root,'outputs',i)||shape(outputs[i])
      const producers=(root.outRefs||[]).filter(r=>r[0]===i).map(r=>byId.get(r[1])).filter(Boolean)
      const lastShape=(!measured&&!topic&&producers.length===1)?dims(producers[0],'outputs'):''
      const detail=size || (lastShape?`上游 ${lastShape}`:measured?'未采集形状':'维度待核对')
      const conditional=!!sink?.conditional||!!root.conditionalOutRefs?.some(r=>r[0]===i)
      const node={id:`output-${i}`,port:i,kind:'output',output:true,label,detail,conditional,members:[],selected:i===options.selectedOutput}
      outputNodes.push(node);nodes.push(node)
    }
  }
  // Collapse evidence only at this scope's boundary. No inferred adjacency,
  // transitive closure, or rewiring through an invisible intermediate node.
  function link(a,b,conditional){
    if(!a||!b||a===b)return
    const key=`${a.id}/${b.id}`, prior=pairs.get(key)
    if(prior){prior.conditional&&=!!conditional;return}
    const edge={from:a.id,to:b.id,conditional:!!conditional}
    edges.push(edge);pairs.set(key,edge)
  }
  for(const e of graph.edges||[])link(owner.get(e.from),owner.get(e.to),e.conditional)
  if(root&&topic){
    sources.forEach((node,i)=>link(inputNodes[i],owner.get(node.id),node.conditional))
    sinks.forEach((node,i)=>link(owner.get(node.id),outputNodes[i],node.conditional))
  }else if(root && !leaf){
    const optional=new Set((root.conditionalInRefs||[]).map(([i,id])=>`${i}/${id}`))
    const outputConditions=new Set((root.conditionalOutRefs||[]).map(([i,id])=>`${i}/${id}`))
    for(const [i,id] of root.inRefs||[])link(inputNodes[i],owner.get(id),optional.has(`${i}/${id}`))
    for(const [i,id] of root.outRefs||[])if(owner.has(id)){
      owner.get(id).output=true
      link(owner.get(id),outputNodes[i],outputConditions.has(`${i}/${id}`))
    }
    for(const e of [...(root.portEdges||[]),...(root.derivedPorts?.edges||[])]){
      if(e.to===root.id){
        if(owner.has(e.from))owner.get(e.from).output=true
        link(e.from===root.id?inputNodes[e.fromPort]:owner.get(e.from),outputNodes[e.toPort],e.conditional)
        continue
      }
      link(e.from===root.id?inputNodes[e.fromPort]:owner.get(e.from),owner.get(e.to),e.conditional)
    }
  }
  if(leaf && root){
    const card=owner.get(root.id)
    for(const n of inputNodes)link(n,card,n.conditional)
    for(const n of outputNodes)link(card,n,n.conditional)
  }
  // Walk the original calls, not the collapsed cards. A precise port route
  // supersedes the same pair's coarse summary. Never walk a join backwards.
  const start=inputNodes[options.selectedPort]
  if(start && root){
    const work=[], seen=new Map(), routes=new Map()
    function visit(card,possible){
      if(!card)return
      card.possible=card.active?card.possible&&possible:possible
      card.active=true
    }
    function follow(a,b,possible){
      const edge=pairs.get(`${a?.id}/${b?.id}`)
      if(edge){
        possible||=edge.conditional
        edge.possible=edge.active?edge.possible&&possible:possible
        edge.active=true
      }
      visit(b,possible)
      return possible
    }
    visit(start,start.conditional)
    if(topic){
      const next=new Map()
      for(const e of edges){if(!next.has(e.from))next.set(e.from,[]);next.get(e.from).push(e)}
      const cards=new Map(nodes.map(n=>[n.id,n])), pending=[start]
      for(const a of pending)for(const e of next.get(a.id)||[]){
        const b=cards.get(e.to), before=b.possible
        follow(a,b,a.possible||b.conditional)
        if(before!==b.possible)pending.push(b)
      }
    }else if(leaf){
      const card=owner.get(root.id)
      if(!measured||flow?.nodes?.[root.id]?.inputs?.[start.port]?.evidence==='measured')follow(start,card,start.conditional)
      if(!measured && outputNodes.length===1)follow(card,outputNodes[0],card.possible)
    }else{
      const localEdges=new Map()
      if(!measured)for(const e of graph.edges||[]){
        const parent=byId.get(e.from)?.parent
        if(parent!==byId.get(e.to)?.parent)continue
        if(!localEdges.has(parent))localEdges.set(parent,[])
        localEdges.get(parent).push(e)
      }
      function boundary(node){
        if(routes.has(node.id))return routes.get(node.id)
        const r=measured?node:{...node,...node.derivedPorts?.routing}
        const links=new Map(), exact=new Set(), multi=new Set()
        const key=e=>`${e.from}/${e.to}/${e.from===r.id?e.fromPort:''}/${e.to===r.id?e.toPort:''}`
        function add(e){
          if(!links.has(e.from))links.set(e.from,[])
          links.get(e.from).push(e)
          if(e.fromPort>0)multi.add(e.from)
        }
        for(const e of [...(r.portEdges||[]),...(measured?[]:r.derivedPorts?.edges||[])]){add(e);exact.add(key(e))}
        if(!measured){
          const fallback=e=>{if(!exact.has(key(e)))add(e)}
          for(const [fromPort,to] of r.inRefs||[])fallback({from:r.id,fromPort,to,conditional:r.conditionalInRefs?.some(([p,id])=>p===fromPort&&id===to)})
          for(const [toPort,from] of r.outRefs||[])fallback({from,to:r.id,toPort,conditional:r.conditionalOutRefs?.some(([p,id])=>p===toPort&&id===from)})
          for(const e of localEdges.get(r.id)||[])fallback(e)
        }
        const result={links,multi,returns:[...links.values()].some(list=>list.some(e=>e.to===r.id))}
        routes.set(node.id,result);return result
      }
      work.push({scope:root,id:root.id,port:start.port,call:0,possible:start.conditional})
      let budget=250000
      for(const {scope,id,port,call,possible,outer} of work){
        if(budget<=0)break
        const key=`${outer?.key||''}/${scope.id}/${id}/${port}/${call}`
        if(seen.has(key)&&(!seen.get(key)||possible))continue
        seen.set(key,possible)
        const {links,multi}=boundary(scope)
        for(const e of links.get(id)||[]){
          if(--budget<0)break
          if((e.fromCall??0)!==call || (port!=null && (e.fromPort??(multi.has(id)?null:0))!==port))continue
          const returning=e.to===scope.id, target=byId.get(e.to)
          if(!target||(!returning&&target.parent!==scope.id))continue
          let maybe=possible||!!e.conditional||!!target.conditional
          if(scope===root)maybe=follow(id===scope.id?start:owner.get(id),returning?outputNodes[e.toPort]:owner.get(e.to),maybe)
          if(returning){
            if(outer)work.push({...outer,port:e.toPort,possible:maybe})
            continue
          }
          const next={scope,id:e.to,call:e.toCall??0,possible:maybe,outer}
          const nested=children.has(e.to)&&boundary(target)
          if(nested && (measured||nested.links.has(e.to))){
            const input=e.toPort??(nested.multi.has(e.to)?null:0)
            if(input!=null&&(outer?.depth||0)<64)work.push({scope:target,id:e.to,port:input,call:0,possible:maybe,outer:{...next,depth:(outer?.depth||0)+1,key:`${outer?.key||''}/${e.to}.${next.call}`}})
            if(!measured&&!nested.returns&&!multi.has(e.to)&&Math.max(target.outputs?.length||0,flow?.nodes?.[e.to]?.outputs?.length||0)<=1)
              work.push({...next,possible:true})
          }else if(!multi.has(e.to)&&Math.max(target.outputs?.length||0,flow?.nodes?.[e.to]?.outputs?.length||0)<=1){
            work.push(next)
          }
        }
      }
    }
  }
  const lookup=new Map(nodes.map(n=>[n.id,n])), incoming=new Map(), outgoing=new Map()
  for(const n of nodes){incoming.set(n,[]); outgoing.set(n,[]); n.rank=n.kind==='input'||!inputNodes.length?0:1}
  for(const e of edges){
    const a=lookup.get(e.from), b=lookup.get(e.to)
    incoming.get(b).push(a);outgoing.get(a).push(b)
  }
  // Longest predecessor distance on the DAG. Cyclic reuse stays in the last
  // unresolved band and retains explicit references instead of invented order.
  const pending=new Map(nodes.map(n=>[n,incoming.get(n).length])), queue=nodes.filter(n=>!pending.get(n))
  for(const a of queue)for(const b of outgoing.get(a)){
    b.rank=Math.max(b.rank,a.rank+1)
    pending.set(b,pending.get(b)-1)
    if(!pending.get(b))queue.push(b)
  }
  // Keep all returns in a dedicated last band even when an untraced transform
  // leaves their producers unknown. Missing evidence never creates a wire.
  const lastBand=nodes.reduce((r,n)=>n.kind==='module'?Math.max(r,n.rank):r,0)+1
  for(const n of outputNodes)n.rank=lastBand
  const earliest=nodes.map(n=>n.rank)
  // Place a short independent branch beside the stage that consumes it.
  for(let i=queue.length-1;i>=0;i--){
    const n=queue[i], next=outgoing.get(n)
    if(n.kind==='input'||!next.length||next.some(m=>pending.get(m)))continue
    n.rank=next.reduce((rank,m)=>Math.min(rank,m.rank-1),Infinity)
  }
  // Order branches by neighbouring positions in both directions to align
  // matching input lanes, fan-in and fan-out without modifying any edges.
  function align(rows,adj){
    for(const row of rows){
      for(const n of row){
        const other=adj.get(n).filter(m=>m.rank!==n.rank)
        if(other.length)n.order=other.reduce((v,m)=>v+m.order,0)/other.length
      }
      row.sort((a,b)=>a.order-b.order)
      row.forEach((n,i)=>n.order=(i+.5)/row.length)
    }
  }
  const available=Math.min(1440,Math.max(320,Number(options.width)||1120))
  const capacity=Math.max(1,Math.floor((available-36)/200)), small=nodes.length<=48&&edges.length<=72
  // Record the viewport's original adjacent edges before trying another
  // ranking. Even if one becomes a long edge, it must remain visible.
  const required=new Set()
  function arrange(ranking,expand){
    const ranks=[]
    nodes.forEach((n,i)=>{n.rank=ranking[i];(ranks[n.rank]??=[]).push(n)})
    const levels=ranks.filter(Boolean)
    for(const row of levels)row.forEach((n,i)=>n.order=(i+.5)/row.length)
    align(levels,incoming);align([...levels].reverse(),outgoing);align(levels,incoming)
    const across=levels.length<=capacity && levels.length>1
    const folded=!across && capacity>=2 && levels.length>=4 && levels.slice(1).every(row=>row.length===1) && levels[0].length<=capacity
    const rows=[]
    if(folded){
      const skip=levels[0].length>1?1:0
      if(skip)rows.push(levels[0])
      const perRow=Math.max(levels[0].length,Math.ceil((levels.length-skip)/Math.ceil((levels.length-skip)/capacity)))
      for(let i=skip;i<levels.length;i+=perRow)rows.push(levels.slice(i,i+perRow).flat())
    }else for(const row of levels){
      const size=across||expand?row.length:capacity
      for(let i=0;i<row.length;i+=size)rows.push(row.slice(i,i+size))
    }
    const cols=across?rows.length:Math.max(1,...rows.map(row=>row.length))
    const card=Math.max(cols>2?158:110,Math.min(272,Math.floor((available-36)/cols)-32)), heightCard=88
    const width=Math.max(Math.min(available,480),cols*(card+32)+36), maxRows=Math.max(1,...rows.map(row=>row.length))
    const height=40+(across?maxRows*104+76:Math.max(1,rows.length)*146+24)
    return {rows,across,folded,cols,card,heightCard,width,height,ranking}
  }
  // Score the same polylines the SVG draws. Include contacts and overlapping
  // spans, except for a shared departure at a fork.
  function collisions(p,q,same){
    let count=0
    const turn=([x,y],[u,v],[a,b])=>(u-x)*(b-y)-(v-y)*(a-x)
    for(let i=1;i<p.length;i++)for(let j=1;j<q.length;j++){
      if(same&&i<=2&&j<=2)continue
      const a=p[i-1],b=p[i],c=q[j-1],d=q[j]
      if([0,1].some(k=>Math.max(a[k],b[k])<Math.min(c[k],d[k])||Math.max(c[k],d[k])<Math.min(a[k],b[k])))continue
      if(turn(a,b,c)*turn(a,b,d)<=0&&turn(c,d,a)*turn(c,d,b)<=0)count++
    }
    return count
  }
  function place(layout,baseline=false){
    const {rows,across,folded,cols,card,heightCard,width,height,ranking}=layout
    const maxRows=Math.max(1,...rows.map(row=>row.length))
    nodes.forEach((n,i)=>n.rank=ranking[i])
    const bands=[]
    let serial=0
    rows.forEach((row,r)=>{
      const first=row[0], inputs=first.kind==='input', output=row.every(n=>n.kind==='output')
      const fusion=row.some(n=>incoming.get(n).length>1), repeated=row.some(n=>n.count>1)
      const title=folded&&!row.every(n=>n.kind==='input')?`步骤 ${serial+1}～${serial+row.length}`:inputs?'输入数据':output?'输出数据':repeated?'重复层组':fusion?'多路汇合':topic?'处理步骤':local?'模块内部':r===(inputNodes.length?1:0)?'特征处理':'中间特征'
      const x=across?26+r*(card+32):20, y=across?50:50+r*146
      bands.push({x,y,width:across?card+12:width-40,height:across?height-60:128,title})
      row.forEach((n,i)=>{
        n.serial=++serial;n.row=r;n.width=card;n.height=heightCard
        n.x=across?x+6:Math.round(width/2+(i-(row.length-1)/2)*(card+24)-card/2)
        if(folded)n.x=Math.round(width/2+((r%2?cols-1-i:i)-(cols-1)/2)*(card+24)-card/2)
        n.y=across?Math.round(86+(i+.5)*maxRows*104/row.length-heightCard/2):y+31
        n.fusion=incoming.get(n).length>1;n.references=[]
      })
    })
    const offsets=new Map(), routes=[], jumps=[]
    for(const [node,peers] of incoming){
      const sources=peers.filter(p=>p.row===node.row-1).sort((a,b)=>a.serial-b.serial)
      sources.forEach((p,i)=>offsets.set(pairs.get(`${p.id}/${node.id}`),Math.round((i-(sources.length-1)/2)*Math.min(16,54/sources.length))))
    }
    let visibleCost=0, expandedCost=0, length=0
    function cost(points,e,visible){
      let hits=0
      if(small)for(const r of routes)if(!visible||r.visible)hits+=collisions(points,r.points,e.from===r.e.from)
      return hits
    }
    const distance=p=>p.slice(1).reduce((s,[x,y],i)=>s+Math.hypot(x-p[i][0],y-p[i][1]),0)
    for(const e of edges){
      const a=lookup.get(e.from), b=lookup.get(e.to)
      const adjacent=folded?b.rank===a.rank+1:b.row===a.row+1, offset=offsets.get(e)||0
      if(baseline&&adjacent)required.add(e)
      const visible=adjacent||required.has(e)
      if(!adjacent){jumps.push({a,b,e,visible});continue}
      let points,direction
      if(folded&&a.row===b.row){
        const right=a.x<b.x
        direction=right?'right':'left'
        points=[[right?a.x+card:a.x,a.y+44],[right?b.x:b.x+card,b.y+44]]
      }else if(across){
        const x=a.x+card,y=a.y+44,u=b.x,v=b.y+44+offset
        points=[[x,y],[x+8,y],[u-9,v],[u,v]]
      }else{
        const x=a.x+card/2,y=a.y+heightCard,u=b.x+card/2+offset,v=b.y
        points=[[x,y],[x,y+8],[u,y+28],[u,v]]
      }
      visibleCost+=cost(points,e,true);length+=distance(points)
      routes.push({e,points,direction,visible})
    }
    // Work in (transverse, forward) coordinates for both reading directions.
    // Try the two margins and clear internal slots between intervening cards.
    const center=n=>across?n.y+44:n.x+card/2, depth=n=>across?n.x:n.y
    const extent=across?height:width, half=across?44:card/2
    jumps.sort((a,b)=>Number(b.visible)-Number(a.visible)||a.a.row-b.a.row)
    for(const [index,{a,b,e,visible}] of jumps.entries()){
      if(!small&&!visible&&!e.active&&!a.selected&&!b.selected){routes.push({e,visible});continue}
      const x=center(a),u=center(b),y=depth(a)+(across?card:88),v=depth(b)
      const lanes=new Set([across?72:10,extent-10])
      if(small){
        const blocks=nodes.filter(n=>a.row<b.row?n.row>a.row&&n.row<b.row:n.row>=b.row&&n.row<=a.row)
        for(const lane of [x,u,...blocks.flatMap(n=>[center(n)-half-8,center(n)+half+8])]){
          if(lane>=8&&lane<=extent-8&&blocks.every(n=>Math.abs(center(n)-lane)>=half+6))lanes.add(lane)
        }
      }
      const depthIndex=small?jumps.filter(j=>j.b===b&&j.a.row<a.row).length%3:index%3
      let best
      for(const lane of lanes){
        const side=Math.sign(lane-u)||1
        const tip=u+side*Math.min(half-6,36-5*depthIndex)
        const exit=y+4+index%3*1.5, entry=v-(across?4:10)-depthIndex*(across?1.5:5)
        const path=[[x,y],...(lane===x?[]:[[x,exit],[lane,exit]]),[lane,entry],[tip,entry],[tip,v]]
        const points=across?path.map(([x,y])=>[y,x]):path
        const hits=cost(points,e,false), direct=visible?cost(points,e,true):0, len=distance(points)
        const score=direct*1e8+hits*1e5+len
        if(!best||score<best.score)best={e,points,score,hits,direct,len,visible}
      }
      visibleCost+=best.direct;expandedCost+=best.hits;length+=best.len
      routes.push(best)
    }
    return {bands,routes,visibleCost,expandedCost,length}
  }
  const latest=nodes.map(n=>n.rank), base=arrange(latest,false)
  let chosen=base, result=place(base,true)
  function improve(layout){
    const trial=place(layout)
    const delta=trial.visibleCost-result.visibleCost||trial.expandedCost-result.expandedCost||trial.length-result.length
    if(delta>=0)return false
    chosen=layout;result=trial;return true
  }
  if(small){
    const rankings=latest.some((rank,i)=>rank!==earliest[i])?[latest,earliest]:[latest]
    for(const ranking of rankings){
      const layout=arrange(ranking,true)
      // Wrapped rows can appear cheaper solely because they hide more edges.
      // Compare alternatives with room for all parallel branches instead.
      if(ranking===latest&&!layout.across&&!layout.folded&&layout.cols>capacity){
        chosen=layout;result=place(layout)
      }else if(ranking!==latest)improve(layout)
      // A branch with a skip connection needs a clear side of the join.
      // Move its predecessors together, so an intermediate swap need not
      // introduce a crossing before upstream cards can follow it.
      if(!layout.folded && (result.visibleCost||result.expandedCost)){
        for(const mirror of [false,true]){
          const rows=layout.rows.map(row=>row.slice())
          for(const row of rows.slice().reverse()){
            align([row],outgoing)
            const skips=row.filter(n=>outgoing.get(n).some(m=>m.rank>n.rank+1))
            if(mirror)skips.reverse()
            if(skips.length){
              const middle=row.filter(n=>!skips.includes(n))
              row.splice(0,row.length,...skips.slice(0,1),...middle,...skips.slice(1))
              row.forEach((n,i)=>n.order=(i+.5)/row.length)
            }
          }
          improve({...layout,rows})
        }
      }
    }
    let budget=edges.length>40?8:32
    if(!chosen.folded)for(let pass=0;pass<3&&budget&&(result.visibleCost||result.expandedCost);pass++){
      let changed=false
      for(const row of chosen.rows)for(let i=1;i<row.length&&budget;i++){
        budget--
        const swap=()=>{[row[i-1],row[i]]=[row[i],row[i-1]]}
        swap();if(improve(chosen))changed=true;else swap()
      }
      if(!changed)break
    }
  }
  const {width,height,across}=chosen,{bands,routes}=place(chosen)
  for(const {e,visible,points,direction} of routes){
    const a=lookup.get(e.from), b=lookup.get(e.to)
    e.active=start?!!e.active:a.selected||b.selected
    if(!visible&&!e.active){b.references.push(a.serial);e.hidden=true;continue}
    e.points=points
    if(direction)e.direction=direction
  }
  const boundary=nodes.some(n=>n.possible)?['虚线为条件依赖 · 含可能路径']:[]
  return {width,height,nodes,edges,bands,across,topic,measured,boundary,title:topic?graph.title||graph.name:root?.type||graph.name||'模型结构'}
}

export function studioOverviewSvg(scene){
  const esc=v=>String(v??'').replace(/[\u0000-\u001f]/g,' ').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]))
  const num=v=>Number.isFinite(v)?v:0
  const number=i=>String(i).padStart(2,'0')
  function crop(value,width,size){
    let out='',used=0
    for(const c of String(value||'')){
      const next=used+size*(/[^\x00-\xff]/.test(c)?1:/[MW@]/.test(c)?.93:.61)
      if(next>width)return Array.from(out).slice(0,-1).join('')+'…'
      used=next;out+=c
    }
    return out
  }
  const text=(x,y,s,size,fill,bold=false,anchor='start')=>`<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-weight="${bold?650:450}" text-anchor="${anchor}">${esc(s)}</text>`
  const svg=[`<svg xmlns="http://www.w3.org/2000/svg" class="ov8" width="${num(scene.width)}" height="${num(scene.height)}" viewBox="0 0 ${num(scene.width)} ${num(scene.height)}" aria-label="${esc(scene.title)}" font-family="Segoe UI,Microsoft YaHei,sans-serif">`,
    '<style>.ov8 g[tabindex]{cursor:pointer}.ov8 g[tabindex]:is(:hover,:focus) rect{stroke:#215fb4;stroke-width:2.5}.ov8 text{pointer-events:none}</style>',
    '<rect width="100%" height="100%" fill="#fff"/>']
  const provenance=scene.topic?'对话补充 · 非实测':scene.measured?'实测调用':'源码结构 · 非实测'
  const heading=[scene.title,...scene.boundary].join('    ')
  svg.push(`<title>${esc(heading)}</title>`,text(26,30,crop(heading,num(scene.width)-175,16),16,'#223b55',true),
    text(num(scene.width)-26,30,provenance,13,'#4e667f',false,'end'))
  for(const [i,b] of scene.bands.entries()){
    const x=num(b.x),y=num(b.y)
    svg.push(`<rect x="${x}" y="${y}" width="${num(b.width)}" height="${num(b.height)}" rx="12" fill="#f7f9fc" stroke="#dce5ed" stroke-dasharray="4 4"/>`,text(x+10,y+21,`${number(i+1)}  ${b.title}`,13,'#51637a',true))
  }
  for(const e of scene.edges){
    if(e.hidden)continue
    const points=e.points.map(([x,y])=>[num(x),num(y)]), [u,v]=points.at(-1)
    const color=e.active?e.possible?'#a85408':'#1663ae':e.conditional?'#a16b2c':'#627d94'
    const path='M'+points.join('L')
    svg.push(`<path d="${path}" stroke="${color}" fill="none" stroke-width="${e.active?2.5:1.6}" stroke-linejoin="round"${e.conditional?' stroke-dasharray="5 4"':''}/>`,
      `<path fill="${color}" d="M${u} ${v}${e.direction==='left'?'l8 -4v8':scene.across||e.direction==='right'?'l-8 -4v8':'l-4 -8h8'}z"/>`)
  }
  for(const n of scene.nodes){
    const x=num(n.x),y=num(n.y),w=num(n.width),h=num(n.height),input=n.kind==='input',output=n.kind==='output'
    const [bg,line,ink]=input?['#e8f3ff','#85afd6','#194f7d']:output?['#fff1df','#d8a468','#864920']:
      n.count>1||n.fusion?['#f0ecfc','#ab99d6','#543b85']:n.conditional?['#f1f3f6','#a3afbf','#47566d']:['#e5f5f0','#75b3a4','#165f55']
    const badge=n.count>1?` ×${n.count}`:'',refs=n.references.map(number).join('、')
    const flags=[input?'输入数据':output?'输出数据':'',n.possible?'可能路径':n.conditional?'条件':'',n.fusion?'汇合':'',refs?`另接 ${refs}`:''].filter(Boolean).join(' · ')
    const full=[n.label+badge,n.detail,n.path,flags].filter(Boolean).join(' · ')
    const labelWidth=w-16-badge.length*10
    const size=crop(n.label,labelWidth,16)===n.label?16:14
    const lines=crop(n.detail,w-16,13)===n.detail?[n.detail]:n.detail.split(/ (?=→ |· )/u)
    svg.push(`<g ${input?`data-port="${esc(n.port)}"`:output?`data-output="${esc(n.port)}"`:`data-id="${esc(n.id)}"`} role="button" tabindex="0" aria-label="${esc(full)}"><title>${esc(full)}</title>`,
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9" fill="${bg}" stroke="${n.selected?'#145eae':n.possible?'#a85408':n.active?'#1663ae':line}" stroke-width="${n.selected||n.active?2.8:1.4}"/>`,
      text(x+10,y+18,number(n.serial)+'  '+crop(flags,w-60,12),12,ink),
      text(x+w-10,y+18,n.expandable?'展开 ›':'',12,ink,true,'end'),
      text(x+w/2,y+(n.detail?42:53),crop(n.label,labelWidth,size)+badge,size,ink,true,'middle'),
      text(x+w/2,y+(lines.length>1?61:69),crop(lines[0],w-16,13),13,'#34495d',false,'middle'),
      lines.length>1?text(x+w/2,y+78,crop(lines.slice(1).join(' ').replace(/^· /,''),w-16,13),13,'#34495d',false,'middle'):'','</g>')
  }
  return svg.join('')+'</svg>'
}
