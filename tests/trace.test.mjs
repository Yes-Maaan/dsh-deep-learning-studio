import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {traceStudioInput} from '../client/trace.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioShapeFlow} from '../plugin/core/shape-flow.js'

function replay(record) {
  const calls=new Map(), modules=new Map(record.modules.map(m=>[m.id,m]))
  record.events.forEach((e,first)=>{
    const id=e.callId
    if (!calls.has(id)) calls.set(id,{id,first,m:modules.get(e.moduleId),parent:e.parentCallId,occurrence:e.occurrence})
    const c=calls.get(id)
    if (e.inputs) c.inputs=e.inputs
    if (e.outputs) c.outputs=e.outputs
  })
  return {calls}
}

for (const name of ['transformer','stacked']) test(`${name} 真实回放按调用、张量身份和端口进入解码器`,()=>{
  const record=JSON.parse(readFileSync(new URL(`../verification/${name}/demo.json`,import.meta.url)))
  const before=structuredClone(record), ix=replay(record)
  const id=path=>[...ix.calls.values()].find(c=>c.m.path===path).id
  const prefix=name==='stacked' ? 'decoder.layers.0.' : 'decoder.'
  const cross=id(prefix+'cross_attn'), self=id(prefix+'self_attn')
  const source=traceStudioInput(record,ix,1,0,[999])
  assert.deepEqual(source.gaps,[])
  assert.deepEqual(source.steps[0].inputShape,[1,5,8])
  assert.ok(source.nodeIds.has(id('encoder')))
  assert.ok(!source.nodeIds.has(self))
  assert.ok(!source.nodeIds.has(id(prefix+'norm1')))
  assert.deepEqual(source.steps.find(s=>s.id===id('decoder')).inputIndices,[1])
  const attention=source.steps.find(s=>s.id===cross)
  assert.deepEqual(attention.inputIndices,[1,2])
  assert.deepEqual(attention.inputShape,[1,5,8])
  assert.deepEqual(attention.outputShape,[1,3,8])
  assert.equal(attention.evidence,'measured')
  assert.equal(attention.merge,true)
  assert.ok(source.edgeIds.has(`${id('encoder')}:0/${id('decoder')}:1`))
  assert.ok(!source.edgeIds.has(`1:in:1/${id('decoder')}`))
  assert.deepEqual(source.steps.at(-1).outputShape,[1,3,12])
  if (name==='stacked') {
    // The second layer's query includes the first layer's fused result.
    assert.ok(source.nodeIds.has(id('decoder.layers.1.self_attn')))
    assert.deepEqual(source.steps.find(s=>s.id===id('decoder.layers.1.cross_attn')).inputIndices,[0,1,2])
  }
  const target=traceStudioInput(record,ix,1,1)
  assert.ok(!target.nodeIds.has(id('encoder')))
  assert.ok(target.nodeIds.has(self))
  assert.deepEqual(target.steps.find(s=>s.id===cross).inputIndices,[0])
  const sub=traceStudioInput(record,ix,id('decoder'),1)
  assert.ok(sub.nodeIds.has(cross) && !sub.nodeIds.has(self) && !sub.nodeIds.has(1))
  const leaf=traceStudioInput(record,ix,cross,2)
  assert.deepEqual([...leaf.nodeIds],[cross])
  assert.equal(leaf.inputs[2].name,'args[2]')
  assert.deepEqual(record,before)
})

const tensor=tensorId=>({shape:[2,8],tensorId})
test('同形、先后顺序、缺失身份、输入别名和粗粒度边均不能补足证据',()=>{
  for (const [a,b,x] of [[1,2,99],[1,2,2],[undefined,undefined,undefined],[1,1,1]]) {
    const calls=new Map([
      [1,{id:1,inputs:[tensor(a),tensor(b)],outputs:[tensor(4)]}],
      [2,{id:2,parent:1,inputs:[tensor(x)],outputs:[tensor(3)]}],
      [3,{id:3,parent:1,inputs:[tensor(3)],outputs:[tensor(4)]}]
    ])
    const trace=traceStudioInput({edges:[{from:1,to:2},{from:2,to:3}]},{calls},1,0)
    assert.deepEqual([...trace.nodeIds],[1])
    assert.equal(trace.edgeIds.size,0)
    assert.ok(trace.gaps.length)
  }
})

test('多输出不猜依赖，同一模块两次调用按调用 ID 隔离',()=>{
  const m={type:'Unknown',path:'reuse'}, calls=new Map([
    [1,{id:1,inputs:[tensor(1),tensor(2)],outputs:[tensor(8)]}],
    [2,{id:2,m,occurrence:1,parent:1,inputs:[tensor(1)],outputs:[tensor(3),tensor(4)]}],
    [3,{id:3,m,occurrence:2,parent:1,inputs:[tensor(2)],outputs:[tensor(8)]}],
    [4,{id:4,parent:1,inputs:[tensor(3)],outputs:[tensor(9)]}]
  ])
  const trace=traceStudioInput({},{calls},1,0)
  assert.deepEqual([...trace.nodeIds],[1,2])
  assert.ok(trace.gaps.some(g=>g.includes('多输出')))
  const other=traceStudioInput({},{calls},1,1)
  assert.deepEqual([...other.nodeIds],[1,3])
  assert.equal(other.steps.at(-1).callIndex,1)
})

const edge=(from,fromPort,to,toPort,extra)=>({from,fromPort,to,toPort,...extra})
const leaf=(id,operator,parent=1)=>({id,parent,path:`op${id}`,type:operator.kind,operator})
function source(nodes,edges,inputs=['x','y']) {
  return studioSourceIndex({id:'model',warnings:[],edges:[],nodes:[
    {id:1,parent:null,path:'',type:'Net',inputs,portEdges:edges},...nodes
  ]})
}
const linear={kind:'Linear',inFeatures:8,outFeatures:4}

test('静态调用上下文隔离，同一模块复用时只返回对应的输出',()=>{
  const {record,ix}=source([
    {id:2,parent:1,path:'block',inputs:['x'],portEdges:[edge(2,0,3,0),edge(3,0,2,0)]},
    leaf(3,linear,2),leaf(4,{kind:'ReLU'}),leaf(5,{kind:'Sigmoid'})
  ],[edge(1,0,2,0),edge(1,1,2,0,{toCall:1}),edge(2,0,4,0),edge(2,0,5,0,{fromCall:1}),edge(4,0,1,0),edge(5,0,1,1)])
  const trace=traceStudioInput(record,ix,1,1,[3,8])
  assert.deepEqual(trace.steps.map(s=>s.id),[1,2,3,5])
  assert.equal(trace.steps[1].callIndex,1)
  assert.deepEqual(trace.steps[0].outputIndices,[1])
  assert.deepEqual(trace.steps[0].outputShape,[3,4])
  assert.equal(trace.steps[0].inputEvidence,'declared')
  assert.equal(trace.steps[0].outputEvidence,'inferred')
  assert.deepEqual(traceStudioInput(record,ix,2,0).steps.map(s=>s.id),[2,3])
  assert.equal(traceStudioInput(record,ix,3,0).steps[0].outputEvidence,'declared')
  assert.equal(traceStudioInput(record,ix,1,null).steps.length,0)
  assert.equal(traceStudioInput(record,ix,1,5).nodeIds.size,0)
})

test('输入分支、条件路径与中间表达式，未知操作和缺失端口及时停止',()=>{
  const {record,ix}=source([leaf(2,linear),leaf(3,{kind:'ReLU'}),leaf(4,{kind:'Mystery'})],
    [edge(1,0,2,0),edge(1,0,3,0,{conditional:true,modified:true}),edge(1,1,4,0),edge(4,0,2,0),edge(3,0,1,0)])
  const trace=traceStudioInput(record,ix,1,0,[1,8])
  assert.equal(trace.steps[0].branch,true)
  const relu=trace.steps.find(s=>s.id===3)
  assert.equal(relu.conditional,true)
  assert.equal(relu.outputEvidence,'unknown')
  assert.equal(relu.outputShape,null)
  const other=traceStudioInput(record,ix,1,1)
  assert.deepEqual([...other.nodeIds],[1,4])
  assert.ok(other.gaps.length)
  const old=source([leaf(2,linear)],undefined)
  assert.deepEqual([...traceStudioInput(old.record,old.ix,1,0).nodeIds],[1])
})

test('静态 memory 输入只经过交叉注意力 K/V，序列长度不可照搬',()=>{
  const attention={kind:'MultiheadAttention',embedDim:8,kdim:8,vdim:8}
  const {record,ix}=source([leaf(2,attention),leaf(3,attention)],
    [edge(1,0,2,0),edge(2,0,3,0),edge(1,1,3,1),edge(1,1,3,2),edge(3,0,1,0)],['target','memory'])
  const trace=traceStudioInput(record,ix,1,1,[1,5,8])
  assert.deepEqual([...trace.nodeIds],[1,3])
  assert.deepEqual(trace.steps[1].inputIndices,[1,2])
  assert.deepEqual(trace.steps[1].outputIndices,[0])
  assert.deepEqual(trace.steps[1].outputShape,['…',8])
  assert.equal(trace.steps[1].outputEvidence,'declared')
  assert.deepEqual(traceStudioInput(record,ix,3,null).inputs.map(p=>p.name),['query','key','value'])
})

test('条件直通保留端口和标记，独立输出不会混在一起',()=>{
  const {record,ix}=source([], [edge(1,0,1,1,{conditional:true}),edge(1,1,1,0)])
  const trace=traceStudioInput(record,ix,1,0,[4,5])
  assert.deepEqual(trace.steps[0].outputShape,[4,5])
  assert.deepEqual(trace.steps[0].outputIndices,[1])
  assert.ok(trace.steps[0].conditional)
  assert.deepEqual([...trace.edgeIds],['1:in:0/1:out:1'])
})

test('从签名或全局填写自动取得形状，单输入追踪应用另一支的查询长度但不点亮该支',()=>{
  const attention={kind:'MultiheadAttention',embedDim:8,kdim:8,vdim:8}
  const {record,ix}=source([leaf(2,{kind:'Identity'}),leaf(3,attention)],
    [edge(1,0,2,0),edge(2,0,3,0),edge(1,1,3,1),edge(1,1,3,2),edge(3,0,1,0)],['target','memory'])
  ix.graph.nodes[0].signature={inputs:[{name:'target',shape:['B','T',8]},{name:'memory',shape:['B','S',8]}]}
  const symbolic=traceStudioInput(record,ix,1,1)
  assert.deepEqual(symbolic.steps[0].outputShape,['B','T',8])
  const flow=studioShapeFlow(ix.graph,[[2,4,8],[2,9,8]])
  const trace=traceStudioInput(record,ix,1,1,undefined,flow)
  assert.deepEqual([...trace.nodeIds],[1,3])
  assert.deepEqual(trace.steps[1].inputShape,[2,9,8])
  assert.deepEqual(trace.steps[1].outputShape,[2,4,8])
  assert.deepEqual(traceStudioInput(record,ix,3,2,undefined,flow).steps[0].outputShape,[2,4,8])
  const calls=new Map([[1,{id:1,inputs:[tensor(1)],outputs:[tensor(2)]}]])
  const replay=traceStudioInput({},{calls},1,0,[999],flow)
  assert.deepEqual(replay.steps[0].inputShape,[2,8])
  assert.equal(replay.steps[0].evidence,'measured')
})

test('无法按调用拆分的静态环停止在边界，不推断后继',()=>{
  const {record,ix}=source([leaf(2,linear),leaf(3,linear)],
    [edge(1,0,2,0),edge(2,0,3,0),edge(3,0,2,0),edge(3,0,1,0)])
  const trace=traceStudioInput(record,ix,1,0)
  assert.ok(trace.gaps.some(g=>g.includes('循环依赖')))
  assert.ok(!trace.nodeIds.has(3))
  assert.deepEqual(trace.steps[0].outputIndices,[])
})

test('静态卷积、池化、展平与线性层只传播有依据的维度',()=>{
  const conv={kind:'Conv2d',inChannels:3,outChannels:8,kernelSize:[3,5],stride:2,padding:[1,2],dilation:1}
  const {record,ix}=source([leaf(2,conv),leaf(3,{kind:'AdaptiveAvgPool2d',outputSize:1}),
    leaf(4,{kind:'Flatten',startDim:1,endDim:-1}),leaf(5,linear)],
    [edge(1,0,2,0),edge(2,0,3,0),edge(3,0,4,0),edge(4,0,5,0),edge(5,0,1,0)])
  const trace=traceStudioInput(record,ix,1,0,[2,3,17,20])
  assert.deepEqual(trace.steps.map(s=>s.outputShape),[[2,4],[2,8,9,10],[2,8,1,1],[2,8],[2,4]])
  assert.deepEqual(traceStudioInput(record,ix,2,0).steps[0].inputShape,['…',3,'?','?'])
  assert.equal(traceStudioInput(record,ix,2,0,[2,1,17,20]).steps[0].outputShape,null)
  const partial=source([leaf(2,{...conv,stride:undefined})],[])
  assert.deepEqual(traceStudioInput(partial.record,partial.ix,2,0,[2,3,17,20]).steps[0].outputShape,[2,8,'?','?'])
})
