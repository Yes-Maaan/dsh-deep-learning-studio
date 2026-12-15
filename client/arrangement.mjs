import { studioManualRoutes } from './manual-routes.mjs'

// The same input number can occur in every expanded frame. Call ids, unlike
// module paths, also distinguish repeated invocations in a replay.
export function studioNodeKey(node){
  return node.field ? `${node.field}:${node.call.id}:${node.port}` : `call:${node.id}`
}

// Stable across sessions. Only a fingerprint of the source/record and the
// visible scope is stored, never project paths or tensor contents.
export function studioLayoutKey(record,graph,scope,opened){
  const project=record.projectId||graph?.projectId,model=record.runId||graph?.id
  const files=record.source?.files||graph?.files
  const version=record.static && files && Object.keys(files).length ? Object.entries(files).sort():
    record.static?graph?.revision:record.source?.codeDigest||model
  if(!project||!model||!version)return ''
  const text=JSON.stringify([project,!!record.static,model,version,scope,[...opened].sort()])
  let a=2166136261,b=5381
  for(let i=0;i<text.length;i++){
    a=Math.imul(a^text.charCodeAt(i),16777619)
    b=Math.imul(b,33)^text.charCodeAt(i)
  }
  return `${(a>>>0).toString(16)}-${(b>>>0).toString(16)}`
}

const layoutStore='dlstudio:arrangements:1'
const validDelta=v=>Number.isFinite(v)&&Math.abs(v)<=1000000
function storedLayouts(storage){
  const value=storage?.getItem(layoutStore)
  if(!value||value.length>524288)return []
  const rows=JSON.parse(value)
  return Array.isArray(rows)?rows.filter(row=>Array.isArray(row)&&typeof row[0]==='string'&&Array.isArray(row[1])).slice(0,24):[]
}
export function readStudioLayout(storage,key){
  try{
    const points=key&&storedLayouts(storage).find(([id])=>id===key)?.[1]
    if(points&&points.length<=4096&&points.every(row=>Array.isArray(row)&&row.length===2&&
      /^(?:call:\d+|(?:inputs|outputs):\d+:\d+)$/.test(row[0])&&Array.isArray(row[1])&&row[1].length===2&&row[1].every(validDelta)))return new Map(points)
  }catch{}
  return new Map()
}
export function saveStudioLayout(storage,key,points){
  if(!key||!storage||points.size>4096)return false
  try{
    let rows=[]
    try{rows=storedLayouts(storage).filter(([id])=>id!==key)}catch{}
    if(points.size)rows.unshift([key,[...points]])
    rows=rows.slice(0,24)
    while(rows.length>1&&JSON.stringify(rows).length>524288)rows.pop()
    if(rows.length)storage.setItem(layoutStore,JSON.stringify(rows))
    else storage.removeItem(layoutStore)
    return true
  }catch{return false}
}

function layoutBounds(nodes,links){
  let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity
  for(const n of nodes){
    left=Math.min(left,n.x);right=Math.max(right,n.x+n.width)
    top=Math.min(top,n.y);bottom=Math.max(bottom,n.y+n.height)
  }
  for(const edge of links)for(const [,axis,text] of edge.path.matchAll(/([HV])(-?[\d.]+(?:e[+-]?\d+)?)/gi)){
    const value=Number(text)
    if(axis==='H'){left=Math.min(left,value);right=Math.max(right,value)}
    else {top=Math.min(top,value);bottom=Math.max(bottom,value)}
  }
  return {left,top,right,bottom}
}

// Apply changes to a copy of the automatic scene. The local origin stays put
// even when an expanded frame grows to its left or above its header.
export function studioArrangeScene(base,points,port){
  const positions=new Map(),entries=new Map()
  let collision=false
  function layout(group,root){
    if(group.attention)return group
    const moved=new Set(),copies=new Map()
    for(const original of group.nodes){
      const delta=points.get(studioNodeKey(original))
      const inside=original.inside && layout(original.inside,false)
      const node={...original,inside}
      if(delta){node.x+=delta[0];node.y+=delta[1]}
      if(inside&&inside!==original.inside){
        node.x+=inside.left;node.y+=inside.top
        node.width+=inside.width-original.inside.width
        node.height+=inside.height-original.inside.height
      }
      if(node.x!==original.x||node.y!==original.y||node.width!==original.width||node.height!==original.height)moved.add(node)
      copies.set(original,node)
    }
    const nodes=[...copies.values()]
    for(const a of moved)if(nodes.some(b=>b!==a && a.x<b.x+b.width+25.999 && b.x<a.x+a.width+25.999 &&
        a.y<b.y+b.height+25.999 && b.y<a.y+a.height+25.999)) {collision=true;break}
    let links=group.links.map(e=>({...e,a:copies.get(e.a),b:copies.get(e.b)}))
    if(moved.size)links=studioManualRoutes(nodes,links,moved,port)
    if(!moved.size)return {...group,nodes,links,left:0,top:0}
    let {left,top,right,bottom}=layoutBounds(nodes,links)
    if(!root){
      left=Math.min(0,left);top=Math.min(0,top)
      right=Math.max(group.width,right);bottom=Math.max(group.height,bottom)
    }
    return {...group,nodes,links,left,top,width:right-left,height:bottom-top}
  }
  const scene=points.size?layout(base,true):base
  function index(group,x,y){
    if(group.attention)return
    for(const node of group.nodes){
      entries.set(studioNodeKey(node),{node,group,x,y})
      if(!node.field)positions.set(node.id,{x:x+node.x+node.width/2,y:y+node.y+(node.inside?node.header:node.height)/2,node})
      if(node.inside)index(node.inside,x+node.x+(node.width-node.inside.width)/2-(node.inside.left||0),
        y+node.y+node.header+4-(node.inside.top||0))
    }
  }
  index(scene,0,0)
  return {...scene,positions,entries,collision}
}

// Manual paths have no ranks or channel numbers. Compare the final ink in
// each frame, ignoring joins on a shared port. Run only on explicit tidy.
export function studioLayoutConflicts(scene){
  let crossings=0,contacts=0,budget=1_000_000
  function frame(group){
    if(group.attention)return
    const lines=[],cuts=new Set(),touches=new Set()
    for(const e of group.links){
      let x=e.x1,y=e.a.y
      for(const [,axis,value] of e.path.matchAll(/([HV])(-?[\d.]+(?:e[+-]?\d+)?)/gi)){
        const u=axis==='H'?+value:x,v=axis==='V'?+value:y
        if(x===u&&y===v)continue
        // A zero-length turn in SVG can split a straight crossing in two.
        const last=lines.at(-1)
        if(last?.e===e&&last.axis===axis){
          last.x0=Math.min(last.x0,u);last.x1=Math.max(last.x1,u)
          last.y0=Math.min(last.y0,v);last.y1=Math.max(last.y1,v)
        }else lines.push({e,axis,x0:Math.min(x,u),x1:Math.max(x,u),y0:Math.min(y,v),y1:Math.max(y,v)})
        x=u;y=v
      }
    }
    lines.sort((a,b)=>a.x0-b.x0)
    for(let i=0;i<lines.length;i++){
      const a=lines[i],e=a.e
      for(let j=i+1;j<lines.length&&lines[j].x0<=a.x1;j++){
        if(--budget<0)return
        const b=lines[j],f=b.e
        if(e===f||b.y0>a.y1||b.y1<a.y0)continue
        if(e.a===f.a&&e.output===f.output&&(e.output!=null||e.a.outputs?.length===1))continue
        const x=b.x0,y=Math.max(a.y0,b.y0)
        if(e.b===f.b&&e.input===f.input&&x===e.x2&&x===f.x2)continue
        const h=a.axis==='H'?a:b,v=h===a?b:a
        const proper=a.axis!==b.axis&&x>h.x0&&x<h.x1&&y>v.y0&&y<v.y1
        const conflicts=proper?cuts:touches
        conflicts.add(`${x}/${y}`)
      }
    }
    crossings+=cuts.size;contacts+=touches.size
    for(const n of group.nodes)if(n.inside&&budget>=0)frame(n.inside)
  }
  frame(scene)
  return budget<0?null:{crossings,contacts}
}

export function studioPreferManual(current,base){
  if(current.collision)return false
  const auto=studioLayoutConflicts(base)
  if(!auto)return null
  if(!auto.crossings&&!auto.contacts)return false
  const manual=studioLayoutConflicts(current)
  if(!manual)return null
  return manual.crossings<auto.crossings || manual.crossings===auto.crossings&&manual.contacts<auto.contacts
}

function layoutShift(result,node,dx,dy){
  const key=studioNodeKey(node),[x,y]=result.get(key)||[0,0]
  const offset=[x+dx,y+dy]
  if(!offset.every(validDelta))return
  if(offset.every(v=>Math.abs(v)<.001))result.delete(key)
  else result.set(key,offset)
}

// The threshold is in screen pixels. Compare like anchors, so a nearby
// centreline cannot accidentally snap to the edge of a narrow label.
export function shiftStudioNodes(scene,points,keys,dx,dy,zoom,snap=true){
  const selected=keys.map(key=>scene.entries.get(key)),first=selected[0]
  if(!first||selected.some(item=>item?.group!==first.group))return null
  const members=new Set(selected.map(item=>item.node)),result=new Map(points),guides=[]
  function adjust(axis,size,distance){
    const low=Math.min(...selected.map(({node})=>node[axis]))
    const high=Math.max(...selected.map(({node})=>node[axis]+node[size]))
    let offset=0,guide,best=Math.min(48,6/zoom)
    for(const n of first.group.nodes)if(!members.has(n))for(const factor of [0,.5,1]){
      const to=n[axis]+n[size]*factor
      const diff=to-(low+(high-low)*factor+distance)
      if(Math.abs(diff)<best){best=Math.abs(diff);offset=diff;guide=to+first[axis]}
    }
    if(guide!=null)guides.push({axis,value:guide})
    return distance+offset
  }
  if(snap){dx=adjust('x','width',dx);dy=adjust('y','height',dy)}
  for(const node of members)layoutShift(result,node,dx,dy)
  return {points:result,guides}
}

export function alignStudioNodes(scene,points,keys,mode){
  const items=keys.map(key=>scene.entries.get(key))
  if(!items[0]||items.some(item=>item?.group!==items[0].group))return null
  const nodes=items.map(item=>item.node),result=new Map(points)
  const spread=mode==='spaceX'||mode==='spaceY'
  if(nodes.length<(spread?3:2))return null
  const horizontal=['left','centerX','right','spaceX'].includes(mode)
  const axis=horizontal?'x':'y',size=horizontal?'width':'height'
  const min=Math.min(...nodes.map(n=>n[axis])),max=Math.max(...nodes.map(n=>n[axis]+n[size]))
  const factor={left:0,top:0,centerX:.5,centerY:.5,right:1,bottom:1}[mode]
  if(!spread&&factor==null)return null
  const gap=Math.max(26,(max-min-nodes.reduce((sum,n)=>sum+n[size],0))/(nodes.length-1))
  let cursor=min
  for(const n of nodes.sort((a,b)=>a[axis]-b[axis])){
    const delta=(spread?cursor:min+factor*(max-min-n[size]))-n[axis]
    layoutShift(result,n,horizontal?delta:0,horizontal?0:delta)
    cursor+=n[size]+gap
  }
  return result
}
