import test from 'node:test'
import assert from 'node:assert/strict'
import {studioShapeFlow,studioDisplayFlow,studioTopicFlow} from '../plugin/core/shape-flow.js'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioOverviewView} from '../client/overview.mjs'
import {architectureLayout,architectureTopicRows} from '../client/architecture.mjs'
import {traceStudioInput} from '../client/trace.mjs'
import {renderStudioAtlas} from '../plugin/host/atlas.js'

const edge=(from,to,other={})=>({from,to,fromPort:0,toPort:0,...other})
const slot=(i,moduleId,input,output)=>({id:i+1,parent:1,path:`步骤${i}.模块${moduleId}`,type:`阶段${i}`,
  inputs:[input],outputs:[output]})
function fixture(){
  const topic={title:'条件编码',nodes:[
    {id:1,path:'',type:'对话复核',inputs:['[B,7]'],outputs:['[B,S,5]'],inRefs:[[0,2]],outRefs:[[0,3]]},
    {...slot(1,8,'[B,7]','[B,S,12]'),inputLabel:'观测值'},
    {...slot(2,12,'[B,S,12]','[B,S,5]'),outputLabel:'预报场'}
  ],edges:[{from:2,to:3}]}
  return {id:'local',revision:'rev',warnings:[],drawing:{id:'drawing',model:'local',revision:'rev',shapes:[],topics:[topic]},
    nodes:[{id:1,path:'',type:'Net',inputs:['values'],outputs:['forecast'],inRefs:[[0,8]],outRefs:[[0,12]],
      signature:{inputs:[{name:'values',kind:'tensor',shape:['B',7]}]},portEdges:[edge(1,8),edge(8,12),edge(12,1)]},
    {id:8,path:'extract',parent:1,type:'Custom',inputs:['x'],outputs:['tokens'],portEdges:[edge(8,8,{modified:true})]},
    {id:12,path:'stack',parent:1,type:'Sequential',inputs:['x'],outputs:['out'],inRefs:[[0,13]],outRefs:[[0,13]],portEdges:[edge(12,13),edge(13,12)]},
    {id:13,path:'stack.proj',parent:12,type:'Linear',operator:{kind:'Linear',inFeatures:12,outFeatures:5}}],
    edges:[{from:8,to:12}]}
}

test('会话专题的已知尺寸进入源码端口、局部和单路追踪，保留未执行来源',()=>{
  const graph=fixture(),before=structuredClone(graph),{record,ix}=studioSourceIndex(graph)
  const raw=studioShapeFlow(graph),flow=studioDisplayFlow(graph)
  assert.equal(raw.nodes[8].outputs[0].shape,null)
  assert.deepEqual(flow.nodes[8].outputs[0],{name:'tokens',shape:['B','S',12],evidence:'topic'})
  assert.equal(flow.nodes[8].inputs[0].evidence,'declared')
  assert.equal(flow.nodes[13].inputs[0].evidence,'topic')
  assert.deepEqual(flow.nodes[13].outputs[0].shape,['B','S',5])
  const view=studioOverviewView(graph,graph.drawing,0,null)
  assert.deepEqual(view.shapeFlow([]),flow)
  const scene=architectureLayout(record,ix,new Set([12]),undefined,1,{flow})
  assert.match(scene.positions.get(8).node.outputs[0],/专题 \[B,S,12\]/)
  assert.match(scene.positions.get(13).node.inputs[0],/专题 \[B,S,12\]/)
  assert.match(scene.nodes.at(-1).shape,/专题 \[B,S,5\]/)
  const traced=traceStudioInput(record,ix,1,0,undefined,flow)
  assert.deepEqual(traced.edgeIds,traceStudioInput(record,ix,1,0,undefined,raw).edgeIds)
  const step=traced.steps.find(s=>s.id===8)
  assert.equal(step.outputEvidence,'topic');assert.deepEqual(step.outputShape,['B','S',12])
  assert.deepEqual(graph,before)
})

test('专题步骤与原模块分别编号，重复模块按步骤保留，不把不同尺寸写成单一值',()=>{
  const graph=fixture(),topic=graph.drawing.topics[0]
  topic.nodes[2].path='步骤2.模块8'
  const steps=architectureTopicRows(topic)
  assert.deepEqual(steps.map(r=>[r.id,r.step,r.text]),[[8,2,'[B,7] → [B,S,12]'],[8,3,'[B,S,12] → [B,S,5]']])
  assert.equal(studioDisplayFlow(graph).nodes[8].outputs[0].shape,null)
  const ports=studioTopicFlow(topic).nodes
  assert.equal(ports[1].inputs[0].name,'观测值');assert.equal(ports[1].outputs[0].name,'预报场')
  assert.deepEqual(ports[2].outputs[0].shape,['B','S',12]);assert.deepEqual(ports[3].outputs[0].shape,['B','S',5])
})

test('手填、版本失效、重复调用、分支冲突和变形断点不能被静默覆盖',()=>{
  const graph=fixture()
  for(const change of [{model:'other'},{revision:'old'},{shapes:[[9,7]]}]){
    const invalid={...graph,drawing:{...graph.drawing,...change}}
    assert.equal(studioDisplayFlow(invalid).nodes[8].outputs[0].shape,null)
  }
  const hand=studioDisplayFlow(graph,[[3,7]])
  assert.deepEqual(hand.nodes[1].inputs[0].shape,[3,7]);assert.equal(hand.nodes[8].outputs[0].shape,null)
  const reused=fixture();reused.nodes[0].portEdges.push(edge(1,8,{toCall:1}))
  assert.equal(studioDisplayFlow(reused).nodes[8].outputs[0].shape,null)
  const other=structuredClone(graph.drawing.topics[0]);other.nodes[1].outputs=['[B,T,12]']
  graph.drawing.topics.push(other)
  assert.equal(studioDisplayFlow(graph).nodes[8].outputs[0].shape,null)
  const transformed=fixture();transformed.nodes[0].portEdges[1].modified=true
  transformed.drawing.topics[0].nodes.pop()
  assert.equal(studioDisplayFlow(transformed).nodes[12].inputs[0].shape,null)
  const conflict=fixture();conflict.drawing.topics[0].nodes[2].outputs=['[B,S,99]']
  // The valid input is still available. Applying the actual projection gives
  // a complete shape with the declared width 5, never the contradictory 99.
  const safe=studioDisplayFlow(conflict)
  assert.deepEqual(safe.nodes[12].outputs[0].shape,['B','S',5])
  assert.equal(safe.nodes[12].outputs[0].evidence,'topic')
})

test('未知返回只显示有依据的上游提示，可选 None 和开关不伪装成张量',()=>{
  const graph=fixture();delete graph.drawing
  graph.nodes[0].signature.inputs.push({name:'extra',optional:true,kind:'tensor',shape:['B',2]},{name:'enable',kind:'bool'})
  graph.nodes[0].portEdges[2].modified=true
  const flow=studioDisplayFlow(graph,[[3,7],null,null]),{record,ix}=studioSourceIndex(graph)
  const s=architectureLayout(record,ix,new Set(),undefined,1,{flow})
  assert.equal(flow.nodes[1].outputs[0].shape,null)
  assert.match(s.nodes.at(-1).shape,/上游 …×5/)
  assert.equal(flow.nodes[1].inputs[1].isNone,true)
  assert.equal(flow.nodes[1].inputs[2].control,'bool')
  assert.deepEqual(s.nodes.filter(n=>n.field==='inputs').map(n=>n.port),[0])
})

test('同一输入经过置换时，接收端按源码变换，不能直抄简图上一块的形状',()=>{
  const graph=fixture(),topic=graph.drawing.topics[0]
  topic.nodes[1].outputs=['[B,12,S]']
  topic.nodes[2].inputs=['[B,12,S]'];topic.nodes[2].inheritedInput=true
  const link=graph.nodes[0].portEdges[1]
  link.modified=true;link.transforms=[{kind:'Permute',dims:[0,2,1]}]
  const flow=studioDisplayFlow(graph)
  assert.deepEqual(flow.nodes[8].outputs[0].shape,['B',12,'S'])
  assert.deepEqual(flow.nodes[12].inputs[0].shape,['B','S',12])
  const html=renderStudioAtlas([graph,topic],{supplemental:true})
  const [main,extra]=JSON.parse(html.match(/const graphs=(.+);\n/)[1])
  assert.deepEqual(main.flow.nodes[12].inputs[0].shape,['B','S',12])
  assert.deepEqual(extra.flow.nodes[3].inputs[0].shape,['B',12,'S'])
  delete link.transforms
  assert.equal(studioDisplayFlow(graph).nodes[12].inputs[0].shape,null)
})

test('多路输入按源码端口匹配，专题前驱次序不覆盖实际顺序',()=>{
  const graph=fixture()
  graph.nodes[2].inputs=['key','query']
  graph.nodes[0].portEdges[1].toPort=1
  graph.drawing.topics[0].nodes[2].inputs=['[B,S,12]','[B,T,12]']
  const row=studioDisplayFlow(graph).nodes[12]
  assert.equal(row.inputs[0].shape,null)
  assert.deepEqual(row.inputs[1].shape,['B','S',12])
})

test('离线专题用真实形状数组，主图与平台来源一致，已知尺寸不再以未知后缀出现',()=>{
  const g=fixture(),topic=g.drawing.topics[0]
  const doc=renderStudioAtlas([g,topic],{supplemental:true})
  const [main,extra]=JSON.parse(doc.match(/const graphs=(.+);\n/)[1])
  for(const [id,ports] of Object.entries(studioDisplayFlow(g).nodes)){
    for(const field of ['inputs','outputs'])assert.deepEqual(main.flow.nodes[id][field].map(p=>p.shape),ports[field].map(p=>p.shape))
  }
  assert.deepEqual(extra.flow.nodes[2].inputs[0],{name:'观测值',shape:['B',7],evidence:'topic'})
  assert.equal(extra.flow.nodes[3].outputs[0].name,'预报场')
  assert.match(extra.pages[1].html,/专题 \[B,S,12\]/)
  assert.doesNotMatch(extra.pages[1].html,/未知/)
  assert.deepEqual(extra.calls,[])
})

test('展开注意力与外框使用同一份按批次绑定的形状，查询和键长度独立',()=>{
  const graph={warnings:[],edges:[],nodes:[{id:1,path:'',type:'Net',inputs:['q','kv'],outputs:['out'],
    signature:{inputs:[{name:'q',shape:['B','T',12]},{name:'kv',shape:['B','S',12]}]},
    portEdges:[edge(1,2),edge(1,2,{fromPort:1,toPort:1}),edge(1,2,{fromPort:1,toPort:2}),edge(2,1)]},
    {id:2,parent:1,path:'mixer',type:'MultiheadAttention',operator:{kind:'MultiheadAttention',numHeads:3,batchFirst:true,embedDim:12,kdim:12,vdim:12}}]}
  const {record,ix}=studioSourceIndex(graph),flow=studioDisplayFlow(graph,[[2,9,12],[2,23,12]])
  const scene=architectureLayout(record,ix,new Set([2,'dot:2']),undefined,1,{flow})
  const panel=scene.positions.get(2).node.inside.attention
  const dims=Object.fromEntries(panel.nodes.map(n=>[n.id,n.subtitle]))
  assert.deepEqual([dims.Q,dims.K,dims.V,dims.out],['2×9×12','2×23×12','2×23×12','2×9×12'])
  assert.match(dims.score,/9×23/);assert.doesNotMatch(panel.note,/形状未知/)
})
