import { studioFlowTrace, studioDisplayFlow } from '../plugin/core/shape-flow.js'

// The diagram can show both arms of a guard even when a particular set of
// shapes selects only one. Keep these paths out of the shape/evidence trace.
// A child is evaluated at a single input; return only the outputs reached from
// it. The parent schedules different invocations of a shared child separately.
function studioPossiblePaths(ix,scopeId,inputIndex,trace,flow){
  const edgeIds=new Set(),nodeIds=new Set(),frames=new Map(),memo=new Map()
  let budget=250000
  function frame(call){
    if(frames.has(call.id))return frames.get(call.id)
    const outgoing=new Map(),pairs=new Set(),widths=new Map()
    const key=(id,n)=>`${id}/${n??0}`
    function add(e,exact){
      const {from,to,fromPort,toPort}=e
      if(from!==call.id&&ix.calls.get(from)?.parent!==call.id || to!==call.id&&ix.calls.get(to)?.parent!==call.id)return
      const pair=`${from}/${to}/${from===call.id?fromPort:''}/${to===call.id?toPort:''}`
      if(!exact&&pairs.has(pair))return
      pairs.add(pair)
      const k=key(from,e.fromCall)
      if(!outgoing.has(k))outgoing.set(k,[])
      outgoing.get(k).push(e)
      if(from!==call.id)widths.set(from,Math.max(widths.get(from)||0,(fromPort??0)+1))
    }
    for(const e of call.portEdges||[])add(e,true)
    // Older source graphs have only boundary and module-level references.
    // Never use those to jump across a more specific port or call index.
    for(const [fromPort,to] of call.inRefs||[])add({from:call.id,fromPort,to})
    for(const [toPort,from] of call.outRefs||[])add({from,to:call.id,toPort})
    for(const child of children.get(call.id)||[]){
      for(const to of child.down||[])add({from:child.id,to})
    }
    const result={outgoing,widths,key}
    frames.set(call.id,result)
    return result
  }
  const children=new Map()
  for(const c of ix.calls.values()){
    if(!children.has(c.parent))children.set(c.parent,[])
    children.get(c.parent).push(c)
  }
  function walk(owner,port,depth){
    const memoKey=`${owner.id}/${port}`
    if(memo.has(memoKey))return memo.get(memoKey)
    const returns=new Set()
    memo.set(memoKey,returns)
    if(depth>64)budget=-1
    if(--budget<0)return returns
    const {outgoing,widths,key}=frame(owner)
    const queue=[],seen=new Set()
    function enqueue(id,call,index){
      const k=key(id,call),slot=`${k}/${index}`
      if(seen.has(slot))return
      seen.add(slot);queue.push({k,index})
    }
    enqueue(owner.id,0,port)
    for(const {k,index} of queue){
      for(const e of outgoing.get(k)||[]){
        if(--budget<0)return returns
        const {from,to,fromPort,toPort}=e
        if(fromPort!=null&&fromPort!==index)continue
        const a=from===owner.id?`${from}:in:${fromPort}`:`${from}`
        const b=to===owner.id?`${to}:out:${toPort}`:`${to}`
        const left=from===owner.id||fromPort==null?a:`${a}:${fromPort}`
        const right=to===owner.id||toPort==null?b:`${b}:${toPort}`
        for(const id of [`${a}/${b}`,`${left}/${right}`])if(!trace.edgeIds.has(id))edgeIds.add(id)
        if(to===owner.id){returns.add(toPort);continue}
        const child=ix.calls.get(to)
        if(!trace.nodeIds.has(to))nodeIds.add(to)
        const input=toPort??((child.inputs?.length||0)<=1?0:null)
        const internal=child.portEdges?.length||child.inRefs?.length||child.outRefs?.length
        const arity=Math.max(child.outputs?.length||0,flow?.nodes[to]?.outputs?.length||0,widths.get(to)||0)
        if(internal&&input!=null){
          for(const out of walk(child,input,depth+1))enqueue(to,e.toCall,out)
        }
        if(arity<=1&&(!internal||!child.outRefs?.length&&!child.portEdges?.some(p=>p.to===to))){
          // The card has only one outgoing channel. This marks structural
          // reachability, never an inferred shape or a measured tensor.
          enqueue(to,e.toCall,0)
        }
      }
    }
    return returns
  }
  walk(ix.calls.get(scopeId),inputIndex,0)
  return {edgeIds,nodeIds,truncated:budget<0}
}

// Share the canvas's complete source pass when tracing one input. Replay
// always uses the original call tensors, even if a source view is still open.
export function traceStudioInput(record,ix,scopeId,inputIndex,shape,flow) {
  if(record.static && !flow && ix.graph?.nodes[0]?.signature)flow=studioDisplayFlow(ix.graph)
  const trace=studioFlowTrace(record,ix,scopeId,inputIndex,shape,record.static ? flow : null)
  if(record.static&&Number.isInteger(inputIndex)&&trace.inputs[inputIndex]){
    trace.possible=studioPossiblePaths(ix,scopeId,inputIndex,trace,flow)
    if(trace.possible.truncated)trace.gaps.push('结构路径较多，仅高亮已核对的部分。')
  }
  if(record.static && flow)for(const step of trace.steps){
    const port=flow.nodes[step.id]?.inputs[step.inputIndex]
    if(port?.control || port?.isNone)step.inputParameter=port
  }
  return trace
}
