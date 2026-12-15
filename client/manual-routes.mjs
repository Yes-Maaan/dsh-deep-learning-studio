import { archOrderPorts } from './architecture.mjs'

// Coordinates belong to a single frame. The editor reserves 26 px between
// cards, so the 10 px obstacle rims are disjoint even at a tight corner.
export function studioManualRoutes(nodes, links, moved, port) {
  if (!moved.size) return links
  // Dragging one branch can move another wire's port on a stationary card.
  // Keep the original lane as a guide only for unaffected bypasses.
  const nearby=new Set(moved)
  for(const e of links)if(moved.has(e.a)||moved.has(e.b)){
    nearby.add(e.a);nearby.add(e.b)
  }
  for(const output of [false,true]){
    const affected=links.filter(e=>nearby.has(output?e.a:e.b))
    archOrderPorts(affected,output,affected.map(e=>moved.has(e.a)||moved.has(e.b)?{}:e))
  }
  const boxes = nodes.map(n => ({n, left:n.x-10, right:n.x+n.width+10,
    top:n.y-10, bottom:n.y+n.height+10}))
  const changed = boxes.filter(box => moved.has(box.n))
  const between = (v, a, b) => a < v && v < b
  const overlap = (a, b, lo, hi) => Math.min(a,b) < hi && Math.max(a,b) > lo
  const vertical = (box,x,y,end) => between(x,box.left,box.right) && overlap(y,end,box.top,box.bottom)
  const horizontal = (box,y,x,end) => between(y,box.top,box.bottom) && overlap(x,end,box.left,box.right)

  // Preserve the original automatic route unless a moved card covers it.
  function reroute(e) {
    if (moved.has(e.a) || moved.has(e.b) || !e.path) return true
    if(e.x1!==port(e.a,true,e.output)||e.x2!==port(e.b,false,e.input))return true
    let x=e.x1??port(e.a,true,e.output), y=e.a.y
    for (const [,axis,value] of e.path.matchAll(/([HV])(-?[\d.]+(?:e[+-]?\d+)?)/gi)) {
      if (axis==='H') {
        if (changed.some(b => horizontal(b,y,x,+value))) return true
        x=+value
      } else {
        if (changed.some(b => vertical(b,x,y,+value))) return true
        y=+value
      }
    }
    return false
  }

  // A horizontal approach may itself encounter a card in a staggered row.
  // Follow its nearer rim before resuming the approach on the same track.
  function approach(x,y,end) {
    if (x===end) return []
    const right=x<end, points=[]
    const walls=boxes.filter(b => horizontal(b,y,x,end))
    walls.sort((a,b) => right ? a.left-b.left : b.left-a.left)
    for (const b of walls) {
      const near=right?b.left:b.right, far=right?b.right:b.left
      const around=y-b.top<=b.bottom-y?b.top:b.bottom
      points.push([near,y],[near,around],[far,around],[far,y])
    }
    points.push([end,y])
    return points
  }

  // Find a vertical corridor across the whole span, not just the first card.
  // Project the inflated obstacles onto x. Either end of the interval covering
  // the preferred column is a valid detour, even for a reverse or feedback edge.
  function columns(x1,y1,x2,y2) {
    const walls=boxes.filter(b => overlap(y1,y2,b.top,b.bottom)).sort((a,b) => a.left-b.left)
    const mid=(x1+x2)/2
    let left=mid, right=mid
    for (const b of walls) if (between(right,b.left,b.right)) right=b.right
    for (let i=walls.length-1;i>=0;i--) {
      const b=walls[i]
      if (between(left,b.left,b.right)) left=b.left
    }
    return left===right?[mid]:[left,right]
  }

  const runs = new Map(), ids=new Map(nodes.map((n,i)=>[n,i]))
  function source(e) {
    const output=e.output??(e.a.outputs?.length===1?0:null)
    return output==null?null:`${ids.get(e.a)}/${output}`
  }
  // Parallel turns to the right should start with the rightmost wire, and
  // vice versa. Allocate heights in that order without reordering the links.
  const channels=new Map(),turns=new Map(),pending=links.filter(reroute)
  for(const e of pending){
    const start=e.a.y-12,end=e.b.y+e.b.height+12
    const from=port(e.a,true,e.output),to=port(e.b,false,e.input)
    if(start<=end||from===to)continue
    const key=`${start}/${end}`
    if(!channels.has(key))channels.set(key,[])
    channels.get(key).push({e,from,to,start,end})
  }
  for(const group of channels.values()){
    if(group.length<2||group.length>120)continue
    group.sort((a,b)=>(a.from<a.to)-(b.from<b.to)||(a.from<a.to?b.from-a.from:a.from-b.from))
    const tracks=[]
    for(const {e,from,to} of group){
      let track=0
      const origin=source(e)
      for(const prior of tracks)if((!origin||origin!==prior.origin||!!e.conditional!==prior.conditional)&&
        overlap(from,to,prior.left,prior.right))track=Math.max(track,prior.track+1)
      tracks.push({e,track,origin,conditional:!!e.conditional,left:Math.min(from,to),right:Math.max(from,to)})
    }
    const last=Math.max(...tracks.map(t=>t.track)),{start,end}=group[0]
    if(last)for(const {e,track} of tracks)turns.set(e,start-(start-end)*track/last)
  }
  function route(e) {
    const x1=port(e.a,true,e.output), x2=port(e.b,false,e.input)
    const start=e.a.y, end=e.b.y+e.b.height+3
    const top=start-12, bottom=end+9
    let points
    if (top>=bottom) {
      const mid=(top+bottom)/2, origin=source(e)
      // Reserve separate turns for independent signals between the same rows.
      for (const y of new Set([turns.get(e)??mid,mid,top,bottom])) {
        if (runs.get(y)?.some(r=>(!origin || r.origin!==origin || r.conditional!==!!e.conditional) && overlap(x1,x2,r.left,r.right))) continue
        if (boxes.some(b=>vertical(b,x1,top,y)||horizontal(b,y,x1,x2)||vertical(b,x2,y,bottom))) continue
        if (!runs.has(y)) runs.set(y,[])
        runs.get(y).push({origin,conditional:!!e.conditional,left:Math.min(x1,x2),right:Math.max(x1,x2)})
        points=x1===x2?[]:[[x1,y],[x2,y]]
        break
      }
    }
    if (!points) {
      let cost=Infinity
      for (const x of columns(x1,top,x2,bottom)) {
        const path=[[x1,top],...approach(x1,top,x),[x,bottom],...approach(x,bottom,x2)]
        let length=0
        for (let i=1;i<path.length;i++) length+=Math.abs(path[i][0]-path[i-1][0])+Math.abs(path[i][1]-path[i-1][1])
        if (length<cost) { cost=length; points=path }
      }
    }
    let path=`M${x1} ${start}`, x=x1, y=start
    for (const [nx,ny] of points) {
      if (nx!==x) path+=`H${nx}`
      if (ny!==y) path+=`V${ny}`
      x=nx; y=ny
    }
    const {forks,lane,track,endTrack,...rest}=e
    return {...rest,x1,x2,path:path+`V${end}`}
  }

  const affected=new Set(),rerouted=new Set(pending)
  const result=links.map(e=>{
    if (!rerouted.has(e)) return e
    const origin=source(e)
    if (origin) affected.add(origin)
    return route(e)
  })
  // A dot may have belonged to a sibling which used to share a trunk. Mark
  // only genuine divergences on the first stem or its first horizontal run.
  const groups=new Map()
  for (const [i,e] of result.entries()) {
    const origin=source(e)
    if (!affected.has(origin)) continue
    if (e.forks) { const {forks,...rest}=e; result[i]=rest }
    const turn=/^M[^HV]+V([^HV]+)(?:H([^HV]+))?/.exec(e.path)
    if (!turn) continue
    const y=+turn[1]
    const key=`${origin}/${!!e.conditional}`
    if (!groups.has(key)) groups.set(key,{limit:y,turns:new Map()})
    const group=groups.get(key)
    group.limit=Math.min(group.limit,y)
    if (!turn[2] || +turn[2]===e.x1) continue
    if (!group.turns.has(y)) group.turns.set(y,new Map([[e.x1,i]]))
    group.turns.get(y).set(+turn[2],i)
  }
  for (const {limit,turns} of groups.values()) for (const [y,xs] of turns) {
    const forks=[...xs.keys()].sort((a,b)=>a-b).slice(1,-1)
    const stem=xs.keys().next().value
    if (limit<y && !forks.includes(stem)) forks.push(stem)
    for (const x of forks) {
      const i=xs.get(x), edge=result[i]
      result[i]={...edge,forks:[...edge.forks||[],{x,y}]}
    }
  }
  return result
}
