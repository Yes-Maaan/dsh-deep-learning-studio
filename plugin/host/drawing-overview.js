import {studioArgumentKind,studioShapeFlow} from '../core/shape-flow.js'
import {check} from './storage.js'

// Keep the original node and port numbers. Boundary rows never imply a
// connection across omitted nodes; the full inspector remains authoritative.
export function staticOverview(graph,revision,root,children,flow,hints){
  const counts=new Map(),sample=new Map()
  for(const node of graph.nodes){
    counts.set(node.parent,(counts.get(node.parent)||0)+1)
    if(!sample.has(node.parent))sample.set(node.parent,node.id)
  }
  const signature=root.signature||{}, outputs=[...(root.outRefs||[])]
  for(const {index,from} of root.derivedPorts?.returns||[]){
    if(!outputs.some(([i,id])=>i===index&&id===from))outputs.push([index,from])
  }
  let limited=false
  function take(list=[],max=32){
    if(list.length<=max)return list
    limited=true
    return [...list.slice(0,Math.ceil(max/2)),...list.slice(-Math.floor(max/2))]
  }
  function ports(list){
    if(list.length>12)limited=true
    return list.slice(0,12).map(p=>[p.name,studioArgumentKind(p)??p.shape??null,p.evidence])
  }
  function describe({id,path,type,layers,conditional,source,site,derivedPorts},offset){
    const row=flow.nodes[id],calls=derivedPorts?.callSites
    return {id,path,type,layers,conditional:conditional||undefined,offset,
      inputs:ports(row.inputs),outputs:ports(row.outputs),
      ...(counts.has(id)?{children:counts.get(id),firstChild:sample.get(id)}:{}),
      source,site:calls?.length===1?calls[0]:calls?.length?undefined:site,
      ...(calls?.length>1?{sites:calls.length}:{})}
  }
  const all=children.map((node,i)=>({node,i}))
  const page=take(all,24).map(({node,i})=>describe(node,i))
  const sig=signature.inputs?.slice(0,32).map(({name,kind,shape,dtype,optional,default:initial,divisible,minimum,whenNone,recommendedShape})=>({
    name,kind,shape,dtype,optional,divisible,minimum,whenNone,recommendedShape,
    ...(optional&&initial===null?{default:null}:{})}))
  if(signature.inputs?.length>32)limited=true
  const routes=[...(root.portEdges||[]),...(root.derivedPorts?.edges||[])]
  const ids=new Set(children.map(n=>n.id))
  const edges=graph.edges.filter(e=>ids.has(e.from)&&ids.has(e.to))
  const result={model:graph.id,name:graph.name,revision,static:true,overview:true,
    nodeCount:graph.nodes.length,childCount:children.length,module:describe(root),children:page,
    signature:{entry:signature.entry,inputs:sig},inRefs:take(root.inRefs),outRefs:take(outputs),
    conditionalInRefs:take(root.conditionalInRefs),conditionalOutRefs:take(root.conditionalOutRefs),
    portEdges:take(routes,48).map(e=>[e.from,e.fromPort,e.to,e.toPort,e.transforms||(e.modified?'变换':null),e.when||!!e.conditional]),
    edges:take(edges,48).map(e=>[e.from,e.to,!!e.conditional]),
    missingPorts:take(hints.missingPorts,12),reusedModules:take(hints.reusedModules,32),
    warnings:take([...(signature.warnings||[]),...(graph.warnings||[])],4),
    format:'静态端口 [名称,形状或参数类型,依据]。inRefs/outRefs 为 [入口或返回序号,模块]。portEdges 为 [来源,输出序号,去向,输入序号,变换,条件]。不跨缺口连线。细查去掉 overview，用 moduleId 或 offset。'}
  // Long paths and wide signatures should not crowd out measured evidence.
  const fits=()=>Buffer.byteLength(JSON.stringify(result))<=14*1024-32
  for(const field of ['missingPorts','warnings','edges','signature','portEdges']){
    if(fits())break
    limited=true
    delete result[field]
  }
  while(!fits()&&page.length>2){limited=true;page.splice(Math.floor(page.length/2),Math.ceil(page.length/4))}
  if(!fits()){
    return {model:graph.id,revision,overview:true,static:true,limited:true,nodeCount:graph.nodes.length,
      childCount:children.length,module:{id:root.id},children:page.map(({id,offset})=>({id,offset})),
      warnings:['入口信息较长，请用 compact=true、不带 overview 查看所需页。']}
  }
  return {...result,limited:limited||!!hints.partialHints}
}

const concrete=dims=>Array.isArray(dims)&&dims.length>0&&dims.length<=16&&
  dims.every(n=>Number.isSafeInteger(n)&&n>=0&&n<=2**30)

// Resolve only one unambiguous call for a module, never the last call to
// a shared instance. No raw event, tensor identity or value leaves this map.
function observedPorts(record){
  const modules=new Map(record.modules.map(m=>[m.id,m])),ports=new Map()
  for(const event of record.events){
    const module=modules.get(event.moduleId)
    if(!module)continue
    const path=module.path
    if(event.kind==='enter')ports.set(path,ports.has(path)?null:{type:module.type,inputs:event.inputs,callId:event.callId})
    else if(event.kind==='exit'&&ports.get(path)?.callId===event.callId)ports.get(path).outputs=event.outputs
  }
  return ports
}

// A small receipt supplement keeps recovery deterministic after the original
// measurement expires. The expanded arguments are covered by the usual proof.
export function drawingFills(graph,args,record,reused){
  const {topics}=args
  if(!Array.isArray(topics)||!topics.length||topics.length>8)return []
  const nodes=new Map(graph.nodes.map(n=>[n.id,n]))
  const observed=record?observedPorts(record):null
  const flow=observed?null:studioShapeFlow(graph,args.shapes??[]).nodes
  const fills=[]
  for(const [i,topic] of topics.entries()){
    const steps=topic?.steps
    if(!Array.isArray(steps)||steps.length>32)continue
    for(const [j,step] of steps.entries()){
      const id=step?.moduleId,node=nodes.get(id)
      if(!node||node===graph.nodes[0]||node.functionalSite||reused.has(id)||node.derivedPorts?.callSites?.length>1||
          steps.some((s,k)=>k!==j&&s?.moduleId===id))continue
      const row=observed?observed.get(node.path):flow[id]
      if(!row?.outputs||!row.inputs)continue
      if(observed){
        if(!node.path||row.type?.split('.').at(-1)!==node.type?.split('.').at(-1))continue
      }else if(node.conditional||row.conditional||step.conditional)continue
      const one=ports=>{
        const p=ports.length===1&&ports[0]
        if(!p||!concrete(p.shape)||studioArgumentKind(p)||p.whenEnabled||p.isNone)return null
        if(!observed&&['unknown','recommended'].includes(p.evidence))return null
        return p.shape
      }
      const input=step.input===undefined&&step.from?.length<=1?one(row.inputs):null
      const output=step.output===undefined?one(row.outputs):null
      if(!input&&!output)continue
      const next=[i,j,input,output]
      if(JSON.stringify([...fills,next]).length>1200)return fills
      fills.push(next)
    }
  }
  return fills
}

export function withDrawingFills(args,fills){
  if(fills===undefined)return args
  const invalid='专题形状依据无效，请重新绘图。'
  check(args.overview===true&&Array.isArray(fills)&&Array.isArray(args.topics)&&args.topics.length<=8,invalid)
  const topics=structuredClone(args.topics)
  for(const row of fills){
    check(Array.isArray(row)&&row.length===4,invalid)
    const [i,j,input,output]=row
    check(Number.isSafeInteger(i)&&Number.isSafeInteger(j)&&Array.isArray(topics[i]?.steps),invalid)
    const step=topics[i].steps[j]
    check(step&&typeof step==='object'&&(input||output),invalid)
    for(const [name,shape] of [['input',input],['output',output]])if(shape!==null){
      check(!Object.hasOwn(step,name)&&concrete(shape),invalid)
      step[name]=shape
    }
  }
  return {...args,topics}
}
