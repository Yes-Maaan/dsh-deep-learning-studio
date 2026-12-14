import test from 'node:test'
import assert from 'node:assert/strict'
import {studioShapeFlow} from '../plugin/core/shape-flow.js'
import {studioSourceIndex} from '../client/source-index.mjs'
import {traceStudioInput} from '../client/trace.mjs'

const edge=(from,to,fromPort=0,toPort=0,extra)=>({from,to,fromPort,toPort,...extra})
const leaf=(id,operator,parent=1)=>({id,parent,operator,type:operator.kind,path:`layer${id}`})
function source(inputs,portEdges,children=[]) {
  const root={id:1,type:'Net',path:'',inputs:inputs.map(p=>p.name),signature:{inputs},portEdges}
  return {nodes:[root,...children],edges:[],warnings:[]}
}
const image={name:'pixels',shape:['B',3,'H','W'],example:[1,3,224,224]}
const convolution={kind:'Conv2d',inChannels:3,outChannels:8,kernelSize:3,stride:2,padding:1,dilation:1}
const identity={kind:'Identity'}

test('入口符号通过容器、卷积、池化和线性层，示例不覆盖声明，填写后重算',()=>{
  const graph=source([image],[edge(1,2),edge(2,5),edge(5,6),edge(6,1)],[
    {id:2,parent:1,path:'stem',type:'Sequential',portEdges:[edge(2,3),edge(3,4),edge(4,2)]},
    leaf(3,convolution,2),leaf(4,{kind:'AdaptiveAvgPool2d',outputSize:1},2),
    leaf(5,{kind:'Flatten',startDim:1,endDim:-1}),leaf(6,{kind:'Linear',inFeatures:8,outFeatures:9})])
  const before=structuredClone(graph)
  const {nodes,gaps}=studioShapeFlow(graph)
  assert.deepEqual(gaps,[])
  assert.deepEqual(nodes[1].inputs,[{name:'pixels',shape:image.shape,evidence:'declared'}])
  assert.deepEqual(nodes[3].outputs[0].shape,['B',8,'⌈H/2⌉','⌈W/2⌉'])
  assert.deepEqual(nodes[2].outputs[0].shape,['B',8,1,1])
  assert.deepEqual(nodes[1].outputs[0].shape,['B',9])
  const concrete=studioShapeFlow(graph,[[1,3,224,224]]).nodes
  assert.equal(concrete[1].inputs[0].evidence,'given')
  assert.equal(concrete[3].inputs[0].evidence,'given')
  assert.deepEqual(concrete[3].outputs[0].shape,[1,8,112,112])
  assert.deepEqual(concrete[1].outputs[0].shape,[1,9])
  assert.equal(concrete[1].outputs[0].evidence,'inferred')
  assert.deepEqual(graph,before)
})

test('序列以查询轴为准，键和值不替代目标长度，未填输入保留符号',()=>{
  const graph=source([{name:'target',shape:['T','B',8]},{name:'memory',shape:['S','B',8]}],
    [edge(1,2),edge(1,2,1,1),edge(1,2,1,2),edge(2,1)],
    [leaf(2,{kind:'MultiheadAttention',batchFirst:false,embedDim:8,kdim:8,vdim:8})])
  const {nodes}=studioShapeFlow(graph)
  assert.deepEqual(nodes[2].inputs.map(p=>p.name),['query','key','value'])
  assert.deepEqual(nodes[1].outputs[0].shape,['T','B',8])
  const filled=studioShapeFlow(graph,[[4,2,8],[10,2,8]]).nodes
  assert.deepEqual(filled[1].outputs[0].shape,[4,2,8])
  assert.deepEqual(filled[2].inputs[2].shape,[10,2,8])
})

test('未填写采用声明，表单中显式省略的可选参数不显示声明尺寸',()=>{
  const graph=source([image,{name:'mask',shape:['B','H','W'],optional:true}], [edge(1,1)])
  assert.deepEqual(studioShapeFlow(graph,[]).nodes[1].inputs[1].shape,['B','H','W'])
  assert.equal(studioShapeFlow(graph,[[1,3,16,16],null]).nodes[1].inputs[1].shape,null)
})

test('表达式中的维度变换由完整证据链决定，未知或畸形变换断开',()=>{
  const model=transforms=>source([image],[edge(1,2,0,0,{modified:true,transforms}),edge(2,1)],[leaf(2,identity)])
  const chain=[{kind:'Permute',dims:[0,2,3,1]},{kind:'Flatten',startDim:1,endDim:2},
    {kind:'Transpose',dims:[-1,1]},{kind:'Unsqueeze',dim:-1},{kind:'Squeeze',dim:3}]
  const graph=model(chain)
  assert.deepEqual(studioShapeFlow(graph).nodes[2].inputs[0].shape,['B',3,'H·W'])
  assert.deepEqual(studioShapeFlow(graph,[[1,3,7,9]]).nodes[1].outputs[0].shape,[1,3,63])
  assert.deepEqual(studioShapeFlow(model([{kind:'Reshape',dims:[-1,3]}])).nodes[1].outputs[0].shape,['B·H·W',3])
  for(const transforms of [undefined,[],[{kind:'Permute',dims:[0,0,1,2]}],[{kind:'Custom'},...chain],[{kind:'Reshape',dims:[-1,-1]}]]) {
    const {nodes,gaps}=studioShapeFlow(model(transforms))
    assert.equal(nodes[2].inputs[0].shape,null)
    assert.equal(nodes[1].outputs[0].evidence,'unknown')
    assert.ok(gaps.length)
  }
})

test('复用算子按调用点分别传递，单一模块卡片不任意挑选尺寸',()=>{
  const graph=source([{name:'a',shape:['A',8]},{name:'b',shape:['B',8]}],
    [edge(1,2),edge(1,2,1,0,{toCall:1}),edge(2,1),edge(2,1,0,1,{fromCall:1})],
    [leaf(2,{kind:'Linear',inFeatures:8,outFeatures:5})])
  const {nodes}=studioShapeFlow(graph)
  assert.deepEqual(nodes[1].outputs.map(p=>p.shape),[['A',5],['B',5]])
  assert.equal(nodes[2].outputs[0].shape,null)
})

test('仅识别有完整证据的双源广播，冲突维度不误取一侧',()=>{
  const extra={modified:true,transforms:[{kind:'Broadcast'}]}
  const graph=source([{name:'x',shape:['B','S',8]},{name:'delta',shape:[1,8]}],
    [edge(1,1,0,0,extra),edge(1,1,1,0,extra)])
  assert.deepEqual(studioShapeFlow(graph).nodes[1].outputs[0].shape,['B','S',8])
  const conflict=studioShapeFlow(graph,[[1,5,8],[6,8]])
  assert.equal(conflict.nodes[1].outputs[0].shape,null)
  assert.ok(conflict.gaps.some(s=>s.includes('广播')))
  graph.nodes[0].portEdges.pop()
  assert.equal(studioShapeFlow(graph).nodes[1].outputs[0].shape,null)
})

test('条件分支不推断走向，分歧、缺失与没有轴数的输入均为未知',()=>{
  for(const op of [{kind:'Mystery'},{kind:'Linear',inFeatures:8,outFeatures:5}]) {
    const graph=source([{name:'x',shape:['N',8]},{name:'option',optional:true,example:[1,2]}],
      [edge(1,2),edge(1,3,0,0,{conditional:true}),edge(3,1),edge(2,1)],
      [leaf(2,identity),leaf(3,op)])
    const {nodes}=studioShapeFlow(graph)
    assert.equal(nodes[1].inputs[1].shape,null)
    assert.equal(nodes[3].conditional,true)
    assert.equal(nodes[1].outputs[0].shape,null)
  }
})

test('无批次卷积保留秩，非法通道和未证实路径不传播',()=>{
  const graph=source([image],[edge(1,2),edge(2,1)],[leaf(2,convolution)])
  assert.deepEqual(studioShapeFlow(graph,[[3,17,22]]).nodes[2].outputs[0].shape,[8,9,11])
  const bad=studioShapeFlow(graph,[[2,5,16,32]])
  assert.equal(bad.nodes[2].outputs[0].shape,null)
  assert.ok(bad.gaps.some(g=>g.includes('通道')))
  graph.nodes[0].portEdges=[]
  assert.equal(studioShapeFlow(graph).nodes[1].outputs[0].shape,null)
})

test('可选采样网格按所属模块的输入判断，条件未定时不选择任一分支',()=>{
  const paths=[true,false].flatMap((isNone,i)=>{
    const guard={conditional:true,when:{port:1,isNone},modified:true}
    const transforms=[{kind:'Flatten',startDim:1,endDim:2}]
    if(!isNone)transforms.push({kind:'GridSample',gridPort:1})
    return [edge(2,3,0,0,{...guard,toCall:i,transforms}),
      edge(3,4,0,0,{...guard,fromCall:i,toCall:i,transforms:[{kind:'Movedim',dims:[1,-1]}]}),
      edge(4,2,0,0,{...guard,fromCall:i,transforms:[{kind:'Movedim',dims:[-1,1]}]})]
  })
  const graph=source([{name:'coords',optional:true,shape:['B','H','W',2]},{name:'values',shape:['B',3,'E','Hc','Wc']}],
    [edge(1,2,1,0),edge(1,2,0,1),edge(2,1)],[
      {id:2,parent:1,path:'project',inputs:['x','coords'],portEdges:paths},
      leaf(3,{...convolution,kernelSize:8,stride:8,padding:0,inChannels:210,outChannels:128},2),
      leaf(4,{kind:'LayerNorm',normalizedShape:[128]},2)])
  const coarse=[1,3,70,32,32], fine=[1,768,768,2]
  const {record,ix}=studioSourceIndex(graph)
  const flow=studioShapeFlow(graph,[fine,coarse])
  assert.deepEqual(flow.nodes[3].inputs[0].shape,[1,210,768,768])
  assert.deepEqual(flow.nodes[4].inputs[0].shape,[1,96,96,128])
  assert.deepEqual(flow.nodes[1].outputs[0].shape,[1,128,96,96])
  for(const port of [0,1]) {
    const trace=traceStudioInput(record,ix,1,port,undefined,flow)
    assert.deepEqual(trace.steps.filter(s=>s.id===3).map(s=>s.callIndex),[1])
    assert.deepEqual(trace.steps[0].outputShape,[1,128,96,96])
  }
  const direct=studioShapeFlow(graph,[null,[2,3,70,56,88]])
  assert.deepEqual(direct.nodes[1].outputs[0].shape,[2,128,7,11])
  assert.equal(studioShapeFlow(graph).nodes[3].outputs[0].shape,null)
  for(const invalid of [[1,768,768,3],[2,768,768,2],[1,768,2]]) {
    const result=studioShapeFlow(graph,[invalid,coarse])
    assert.ok(result.gaps.length)
    assert.notDeepEqual(result.nodes[3].outputs[0].shape,[1,128,4,4])
  }
})

test('经核实的窗口注意力、随机深度和 MLP 保留各轴，四块拼接对奇数尺寸向上取半',()=>{
  const graph=source([{name:'features',shape:['B','H','W',16]}],
    [edge(1,2),edge(2,3),edge(3,4),edge(4,5,0,0,{modified:true,transforms:[{kind:'PatchMergingPad'}]}),edge(5,1)],
    [{...leaf(2,{kind:'ShiftedWindowAttention',embedDim:16,numHeads:4,windowAttention:true}),portEdges:[]},
      {...leaf(3,{kind:'StochasticDepth'}),external:'ops.stochastic_depth.StochasticDepth'},
      {...leaf(4,{kind:'MLP',inFeatures:16,outFeatures:24}),external:'torchvision.ops.misc.MLP'},
      leaf(5,{kind:'Linear',inFeatures:96,outFeatures:48})])
  const {nodes,gaps}=studioShapeFlow(graph,[[2,5,7,16]])
  assert.deepEqual(gaps,[])
  assert.deepEqual(nodes[4].outputs[0].shape,[2,5,7,24])
  assert.deepEqual(nodes[5].inputs[0].shape,[2,3,4,96])
  assert.deepEqual(nodes[1].outputs[0].shape,[2,3,4,48])
  assert.deepEqual(studioShapeFlow(graph).nodes[1].outputs[0].shape,['B','⌈H/2⌉','⌈W/2⌉',48])
  for(const i of [1,2,3]) {
    const copy=structuredClone(graph), n=copy.nodes[i]
    delete n.operator.windowAttention
    delete n.external
    assert.equal(studioShapeFlow(copy).nodes[n.id].outputs[0].shape,null)
  }
})

test('连续三个残差操作数必须全部具备证据，不能仅用前两个',()=>{
  const extra={modified:true,transforms:[{kind:'Broadcast',count:3}]}
  const graph=source([{name:'a',shape:['B',1,4]},{name:'b',shape:[4]},{name:'c',shape:[1,7,4]}],
    [edge(1,1,0,0,extra),edge(1,1,1,0,extra),edge(1,1,2,0,extra)])
  assert.deepEqual(studioShapeFlow(graph).nodes[1].outputs[0].shape,['B',7,4])
  graph.nodes[0].portEdges.pop()
  assert.equal(studioShapeFlow(graph).nodes[1].outputs[0].shape,null)
})
