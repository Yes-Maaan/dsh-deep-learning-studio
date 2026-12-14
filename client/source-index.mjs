// The shared views look up modules by path and locations by node ID. Keep the
// cyclic view index separate from the serializable, event-free source record.
export function studioSourceIndex(graph) {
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
    const location = {static:true,id,parent,m,source:site||conditionalSite||functionalSite||null,conditional,conditionalSite,functionalSite,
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
