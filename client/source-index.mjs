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
export function studioSourceLocations(m,call) {
  const definition=m?.source??null
  const sites=call?.callSites??studioDistinctSites(call?[call.source]:(m?.instances??[]).flatMap(c=>c.callSites??[c.source]))
  const location=sites.length>1?null:sites[0]??definition
  return {sites,definition,location}
}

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
