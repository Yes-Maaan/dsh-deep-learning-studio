import test from 'node:test'
import assert from 'node:assert/strict'
import {architectureLayout,architectureShapeLabel,archParameters} from '../client/architecture.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {traceStudioInput} from '../client/trace.mjs'
import {studioDisplayFlow} from '../plugin/core/shape-flow.js'

test('修改入口尺寸后，静态尺寸表达式和两路返回形状一起更新',()=>{
  const padded=['mul',['ceil',['axis',0,1],8],8]
  const graph={warnings:[],edges:[],nodes:[
    {id:1,path:'',type:'Model',signature:{inputs:[{name:'x',shape:[1,'H']}]},inputs:['x']},
    {id:2,parent:1,path:'block',type:'Block',outputs:['out'],derivedPorts:{
      inputs:[{name:'height',index:0,value:padded}],
      outputs:[{name:'tokens',index:0,shape:[1,padded]},{name:'state',index:1,shape:[1,8]}]}}]}
  const {record,ix}=studioSourceIndex(graph)
  for(const [shapes,height] of [[[],'⌈H/8⌉·8'],[[[1,29]],32]]){
    const flow=studioDisplayFlow(graph,shapes)
    const card=architectureLayout(record,ix,new Set(),undefined,1,{flow}).positions.get(2).node
    assert.deepEqual(card.inputs,[`height · 参数 ${height} · 推导`])
    assert.deepEqual(card.outputs,[`tokens · 1×${height}`,'state · 1×8'])
    assert.equal(architectureShapeLabel(flow.nodes[2].inputs[0]),`参数 ${height} · 推导`)
  }
})

test('静态参数保留名称、零值、开关和表达式，流中新增的命名输出独立展示',()=>{
  const {record,ix}=studioSourceIndex({warnings:[],edges:[],nodes:[{id:1,path:'',type:'Block',outputs:['out']}]})
  const inputs=[{name:'height',control:'scalar',value:32,evidence:'inferred'},
    {name:'width',control:'scalar',value:'⌈H/8⌉·8',evidence:'inferred'},
    {name:'shift',control:'scalar',value:0,evidence:'declared'},
    {name:'use_mask',control:'bool',value:false,evidence:'declared'}]
  const outputs=[{name:'features',shape:['B',8],evidence:'ai'},{name:'state',shape:['B',4],evidence:'topic'}]
  const flow={nodes:{1:{inputs,outputs}}}
  const scene=architectureLayout(record,ix,new Set(),undefined,1,{flow})
  const card=scene.positions.get(1).node
  assert.deepEqual(card.inputs,['height · 参数 32 · 推导','width · 参数 ⌈H/8⌉·8 · 推导','shift · 参数 0 · 声明','use_mask · 参数 false · 声明'])
  assert.deepEqual(card.outputs,['features · AI 补充 B×8','state · 专题 [B,4]'])
  assert.deepEqual(scene.nodes.filter(n=>n.field==='outputs').map(n=>n.shape),card.outputs)
  assert.equal(scene.links.length,0)
  assert.equal(traceStudioInput(record,ix,1,3,undefined,flow).steps[0].inputParameter.value,false)
  assert.deepEqual(outputs.map(p=>architectureShapeLabel(p)),['B×8 AI 补充','B×4 专题'])
  const single=architectureLayout(record,ix,new Set(),undefined,1,{flow:{nodes:{1:{inputs:inputs.slice(0,1),outputs}}}})
  assert.equal(single.positions.get(1).node.inputs[0],'height · 参数 32 · 推导')
})

test('形状表区分未覆盖、参数、None、张量标量与未知',()=>{
  const ports=[{evidence:'uncovered'},{control:'scalar'},{control:'bool'},{isNone:true},
    {shape:[],evidence:'measured'},{shape:[2,3],evidence:'inferred'},{}]
  assert.deepEqual(ports.map(p=>architectureShapeLabel(p)),['未覆盖','参数','参数（布尔开关）','可选 None','标量 实测','2×3 推导','未知'])
})

test('实测参数单独占用卡片高度，不改变张量序号、边或回放追踪',()=>{
  const inputs=[{tensorId:7,shape:[2,3],path:'x'},{tensorId:8,shape:[2,4],path:'y'}]
  const outputs=[{tensorId:9,shape:[2,7],path:'out'}]
  const root={id:1,first:0,m:{type:'Net'},inputs,outputs}
  const call={id:2,first:1,parent:1,m:{type:'Block'},inputs:[inputs[1],inputs[0]],outputs}
  const record={edges:[]},ix={calls:new Map([[1,root],[2,call]])}
  const layout=()=>architectureLayout(record,ix,new Set(),new Map())
  const links=scene=>scene.links.map(e=>[e.tensorId,e.input,e.output])
  const before=layout(),trace=traceStudioInput(record,ix,1,1)
  assert.deepEqual(archParameters(call),[])
  call.parameters=[{name:'height',index:0,value:32},{name:'use_mask',index:2,value:false},{name:'mask',index:4,value:null}]
  const after=layout(),node=after.positions.get(2).node
  assert.deepEqual(node.inputs,['2×4','2×3'])
  assert.deepEqual(node.details,['实测参数 · height = 32','实测参数 · use_mask = false','实测参数 · mask = None'])
  assert.ok(node.height>=before.positions.get(2).node.height+3*18-4)
  assert.deepEqual(links(after),links(before))
  assert.deepEqual(links(after),[[8,0,0],[7,1,0],[9,0,0]])
  assert.deepEqual(traceStudioInput(record,ix,1,1),trace)
})
