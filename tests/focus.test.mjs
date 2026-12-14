import test from 'node:test'
import assert from 'node:assert/strict'
import {architectureLayout,architectureDestination,architectureReturn,architectureTraceLink,architectureSelection,studioShapeHint,studioInputRole} from '../client/architecture.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioShapeFlow} from '../plugin/core/shape-flow.js'
import {traceStudioInput} from '../client/trace.mjs'
import {studioTreeScope} from '../client/project.mjs'

function example() {
  return studioSourceIndex({warnings:[],edges:[],nodes:[
    {id:1,type:'Model',path:'',inputs:['x','y'],outputs:['out']},
    {id:2,parent:1,type:'Stack',layers:2,path:'stack',inputs:['x','y'],outputs:['out'],
      inRefs:[[0,3],[1,4]],outRefs:[[0,3]],conditionalInRefs:[[0,3]],portEdges:[
        {from:2,fromPort:0,to:3,toPort:0,conditional:true},
        {from:2,fromPort:1,to:4,toPort:0},
        {from:3,fromPort:0,to:2,toPort:0}]},
    {id:3,parent:2,type:'Linear',path:'stack.a',operator:{kind:'Linear',inFeatures:3,outFeatures:8}},
    {id:4,parent:2,type:'Block',path:'stack.b'},
    {id:5,parent:4,type:'Identity',path:'stack.b.id'},
    {id:6,parent:1,type:'Other',path:'other'}
  ]})
}

test('本地形状支持乘号、逗号和未知维，注意力按实际入端口区分 Q/K/V',()=>{
  assert.deepEqual(studioShapeHint('2 × 3, ?, 16'),[2,3,'?',16])
  assert.equal(studioShapeHint('  '),undefined)
  for(const invalid of ['2 ×','0xFFFF','1e4','1,-1,16','1,3,,4','1;2'])assert.equal(studioShapeHint(invalid),null)
  const call={m:{operator:{kind:'MultiheadAttention'}}}
  assert.equal(studioInputRole(call,{inputIndices:[1,2]}),'K / V')
  assert.equal(studioInputRole(call,{inputIndices:[0]}),'Q')
  assert.equal(studioInputRole({m:{type:'MultiheadAttention'}},{inputIndices:[1]}),'')
})

test('左侧树只含本次调用下的模块，共享调用按作用域区分',()=>{
  const {ix}=example()
  ix.calls.set(7,{id:7,parent:6,m:ix.calls.get(3).m})
  const scope=studioTreeScope(ix,2)
  assert.deepEqual([...scope.calls],[2,3,4,5])
  assert.equal(scope.members.size,4)
  assert.equal(scope.root.path,'stack')
  assert.ok(!scope.members.has(ix.calls.get(6).m))
  assert.equal(studioTreeScope(ix,null),null)
})

test('源码独立边界保留层组、条件边、未走分支及所有可展开子层',()=>{
  const {record,ix}=example()
  const scene=architectureLayout(record,ix,new Set([4]),undefined,2)
  assert.deepEqual([...scene.positions.keys()],[3,4,5])
  assert.equal(scene.boundary,ix.calls.get(2))
  assert.deepEqual(scene.nodes.filter(n=>n.field).map(n=>n.shape),['x','y','out'])
  const x=traceStudioInput(record,ix,2,0),y=traceStudioInput(record,ix,2,1)
  assert.equal(scene.links.length,3)
  assert.ok(scene.links[0].conditional)
  assert.deepEqual(scene.links.map(e=>architectureTraceLink(e,x)),[true,false,true])
  assert.deepEqual(scene.links.map(e=>architectureTraceLink(e,y)),[false,true,false])
  assert.equal(x.steps[1].outputEvidence,'declared')
})

test('无子层时保留自身和声明的边界，不补实测边',()=>{
  const {record,ix}=example()
  const leaf=architectureLayout(record,ix,new Set(),undefined,3)
  assert.deepEqual(leaf.nodes.map(n=>n.id),['inputs0',3,'outputs0'])
  assert.equal(leaf.boundary,ix.calls.get(3))
  assert.equal(leaf.nodes[0].shape,'…×3')
  assert.equal(leaf.nodes.at(-1).shape,'…×8')
  assert.equal(leaf.links.length,0)
  ix.calls.get(3).m.operator={kind:'MultiheadAttention'}
  const attention=architectureLayout(record,ix,new Set(),undefined,3)
  assert.deepEqual(attention.nodes.filter(n=>n.field==='inputs').map(n=>n.shape),['query','key','value'])
})

test('选中模块、单一输入或输出使用各自的同层相连框，条件和无关支路不串色',()=>{
  const {record,ix}=example()
  const scene=architectureLayout(record,ix,new Set(),undefined,2)
  const get=(selection,id)=>selection.colour(scene.nodes.find(n=>n.id===id))
  const module=architectureSelection(scene,3)
  assert.equal(get(module,3),'selected');assert.equal(get(module,4),undefined)
  assert.equal(get(module,'inputs0'),'linked');assert.equal(get(module,'outputs0'),'linked')
  assert.equal(module.lit.size,2);assert.ok([...module.lit].some(e=>e.conditional))
  const out=architectureSelection(scene,2,{scopeId:2,field:'outputs',index:0})
  assert.equal(out.lit.size,1);assert.equal(get(out,3),'linked');assert.equal(get(out,'outputs0'),'selected')
  assert.equal(get(out,'inputs0'),undefined)
  const trace=traceStudioInput(record,ix,2,1)
  const input=architectureSelection(scene,3,{scopeId:2,field:'inputs',index:1},trace,trace.nodeIds)
  assert.equal(input.lit.size,1);assert.equal(get(input,'inputs1'),'selected')
  assert.equal(get(input,4),'linked');assert.equal(get(input,3),undefined)
  const other=architectureSelection(scene,2,{scopeId:4,field:'inputs',index:1})
  assert.equal(other.lit.size,0);assert.equal(get(other,'inputs1'),undefined)
  const clear=architectureSelection(scene,2)
  assert.equal(clear.lit.size,0);assert.ok(scene.nodes.every(n=>!clear.colour(n)))
})

test('同形异源的实测输出按端口分别选中，仅改变直接相连节点',()=>{
  const m={id:7},a={id:8},b={id:9}
  const end=i=>({field:'outputs',id:`outputs${i}`,port:i,call:m,shape:'1×8'})
  const first=end(0),second=end(1)
  const scene={nodes:[a,b,first,second],links:[{a,b:first,tensorId:1},{a:b,b:second,tensorId:2}]}
  const state=architectureSelection(scene,7,{scopeId:7,field:'outputs',index:1})
  assert.deepEqual([...state.lit],[scene.links[1]])
  assert.deepEqual(scene.nodes.map(state.colour),[undefined,'linked',undefined,'selected'])
})

test('从输入追踪切到合并模块选择后，两路输入和输出箭头全部换色',()=>{
  const a={field:'inputs',id:'inputs0',call:{id:1},port:0},b={...a,id:'inputs1',port:1}
  const block={id:2},out={field:'outputs',id:'outputs0',call:{id:1},port:0}
  const frame={nodes:[a,b,block,out],links:[{a,b:block},{a:b,b:block},{a:block,b:out}]}
  const trace={edgeIds:new Set(['1:in:0/2','2/1:out:0']),nodeIds:new Set([2])}
  const state=architectureSelection(frame,2,{scopeId:1,field:'inputs',index:0},trace,trace.nodeIds)
  assert.deepEqual(frame.nodes.map(state.colour),['selected',undefined,'linked','linked'])
  assert.equal(state.lit.size,2)
  const pick=architectureSelection(frame,2,null,null)
  assert.deepEqual(frame.nodes.map(pick.colour),['linked','linked','selected','linked'])
  assert.equal(pick.lit.size,3)
})

test('步骤定位只展开当前层以内的祖先，越界与失效调用无目标',()=>{
  const {ix}=example()
  assert.deepEqual(architectureDestination(ix,2,5),{id:5,opened:new Set([4])})
  assert.deepEqual([...architectureDestination(ix,2,2).opened],[])
  assert.equal(architectureDestination(ix,2,6),null)
  assert.equal(architectureDestination(ix,null,99),null)
  assert.equal(architectureDestination(ix,99,2),null)
})

test('逐级返回与直接返回全图恢复各自的缩放、平移、输入和展开快照',()=>{
  const full={scopeId:null,view:{x:17,y:-300,z:.77},opened:new Set([2]),input:{scopeId:1,index:0}}
  const branch={scopeId:2,view:{x:-25,y:4,z:1.25},opened:new Set([4]),input:null}
  const stack=[full,branch]
  assert.deepEqual(architectureReturn(stack,1),{...branch,history:[full]})
  assert.deepEqual(architectureReturn(stack,0),{...full,history:[]})
  assert.equal(architectureReturn(stack,-1),null)
  assert.equal(stack.length,2)
})

test('已知张量端口的平行边不能用调用级键误亮',()=>{
  const trace={edgeIds:new Set(['2/3','2:0/3:1'])}
  const edge={a:{id:2},b:{id:3},input:1,output:0,tensorId:0}
  assert.ok(architectureTraceLink(edge,trace))
  assert.ok(!architectureTraceLink({...edge,input:0},trace))
})

test('全图和聚焦共享入口声明或给定尺寸，形状文字不改变端口连线',()=>{
  const graph={warnings:[],edges:[],nodes:[
    {id:1,type:'Head',path:'',inputs:['tokens'],outputs:['scores'],inRefs:[[0,2]],outRefs:[[0,2]],signature:{inputs:[{name:'tokens',shape:['S','B',8]}]},portEdges:[
      {from:1,fromPort:0,to:2,toPort:0},{from:2,fromPort:0,to:1,toPort:0}]},
    {id:2,parent:1,type:'Linear',path:'projection',operator:{kind:'Linear',inFeatures:8,outFeatures:12}}]}
  const {record,ix}=studioSourceIndex(graph)
  for(const shapes of [[],[[7,2,8]]]) {
    const flow=studioShapeFlow(graph,shapes), prefix=shapes.length ? '7×2' : 'S×B'
    const scene=architectureLayout(record,ix,new Set(),undefined,null,{flow})
    assert.deepEqual(scene.nodes.filter(n=>n.field).map(n=>n.shape),[`tokens · ${prefix}×8`,`scores · ${prefix}×12`])
    assert.deepEqual(scene.positions.get(2).node.outputs,[`${prefix}×12`])
    assert.equal(scene.links.length,2)
    const focused=architectureLayout(record,ix,new Set(),undefined,2,{flow})
    assert.equal(focused.boundary,ix.calls.get(2))
    assert.equal(focused.nodes[0].shape,`输入 1 · ${prefix}×8`)
    assert.equal(focused.nodes[2].shape,`输出 1 · ${prefix}×12`)
    assert.equal(focused.links.length,0)
  }
})

test('源码输入线连接到准确的接收端口，交叉注意力的 K/V 不合并到中点',()=>{
  const {record,ix}=studioSourceIndex({warnings:[],edges:[{from:2,to:3}],nodes:[
    {id:1,type:'Pair',path:'',inputs:['a','b'],outputs:['r'],inRefs:[[0,2],[1,3]],outRefs:[[0,3]],portEdges:[
      {from:1,fromPort:0,to:2,toPort:0},{from:1,fromPort:1,to:3,toPort:0},
      {from:2,fromPort:0,to:3,toPort:1},{from:2,fromPort:0,to:3,toPort:2},
      {from:3,fromPort:0,to:1,toPort:0}]},
    {id:2,type:'Identity',operator:{kind:'Identity'},parent:1,path:'source'},
    {id:3,type:'MultiheadAttention',operator:{kind:'MultiheadAttention'},parent:1,path:'target'}]})
  const scene=architectureLayout(record,ix)
  const toAttention=scene.links.filter(e=>e.b.id===3)
  assert.deepEqual(toAttention.map(e=>e.input),[1,2,0])
  assert.equal(new Set(toAttention.map(e=>e.x2)).size,3)
  const trace=traceStudioInput(record,ix,1,0)
  assert.deepEqual(toAttention.map(e=>architectureTraceLink(e,trace)),[true,true,false])
})
