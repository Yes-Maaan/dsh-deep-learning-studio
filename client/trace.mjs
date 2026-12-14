import { studioFlowTrace, studioShapeFlow } from '../plugin/core/shape-flow.js'

// Share the canvas's complete source pass when tracing one input. Replay
// always uses the original call tensors, even if a source view is still open.
export function traceStudioInput(record,ix,scopeId,inputIndex,shape,flow) {
  if(record.static && !flow && ix.graph?.nodes[0]?.signature)flow=studioShapeFlow(ix.graph)
  return studioFlowTrace(record,ix,scopeId,inputIndex,shape,record.static ? flow : null)
}
