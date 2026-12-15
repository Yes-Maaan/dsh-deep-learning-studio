import test from 'node:test'
import assert from 'node:assert/strict'
import { studioSourceIndex } from '../client/source-index.mjs'
import { traceStudioInput } from '../client/trace.mjs'
import { architectureLayout, architectureSelection } from '../client/architecture.mjs'

const edge=(from,to,fromPort=0,toPort=0,extra={})=>({from,to,fromPort,toPort,...extra})
const stage=(id,extra={})=>({id,parent:1,path:`lane${id}`,type:'Opaque',inputs:['input'],outputs:['result'],...extra})
function source(root,stages,edges){
  const graph={warnings:[],edges,nodes:[{id:1,path:'',type:'Net',inputs:['x','side'],outputs:['out'],...root},...stages]}
  const {record,ix}=studioSourceIndex(graph)
  const layout=opened=>architectureLayout(record,ix,new Set(opened))
  const select=(scene,port,flow)=>{
    const trace=traceStudioInput(record,ix,1,port,undefined,flow)
    const result=architectureSelection(scene,1,{scopeId:1,field:'inputs',index:port},trace,trace.nodeIds)
    return {...result,trace,links:[...result.lit].map(e=>`${e.a.id}/${e.b.id}`).sort()}
  }
  return {layout,select}
}

test('当前关闭的虚线支路仍显示后续结构，实线分支、合并和输出连续高亮，不增加形状证据',()=>{
  const conditional={conditional:true,when:{port:1,isNone:false}}
  const {layout,select}=source({inRefs:[[0,2],[0,3],[1,4]],conditionalInRefs:[[0,2]],outRefs:[[0,6]],
    portEdges:[edge(1,2,0,0,conditional),edge(1,3),edge(1,4,1),edge(2,5),edge(3,5,0,1),edge(4,5,0,2),edge(5,6),edge(6,1)]},
    [stage(2),stage(3),stage(4),stage(5,{inputs:['conditional','main','other']}),stage(6)],
    [edge(2,5),edge(3,5),edge(4,5),edge(5,6)])
  const scene=layout(),flow={nodes:{1:{inputs:[{shape:[2,8]},{isNone:true}]}}}
  const a=select(scene,0,flow)
  assert.equal(a.trace.edgeIds.has('1:in:0/2:0'),false)
  assert.equal(a.trace.nodeIds.has(2),false)
  assert.equal(a.trace.possible.edgeIds.has('1:in:0/2:0'),true)
  assert.deepEqual(a.links,['2/5','3/5','5/6','6/outputs0','inputs0/2','inputs0/3'])
  assert.ok([...a.lit].some(e=>e.conditional))
  assert.equal(a.colour(scene.positions.get(2).node),'linked')
  assert.equal(a.colour(scene.positions.get(4).node),undefined)
  assert.deepEqual(select(scene,1,flow).links,['4/5','5/6','6/outputs0','inputs1/4'])
  assert.equal(architectureSelection(scene,1).lit.size,0)
})

test('嵌套模块的两路独立输出只按原始端口延伸，折叠和展开不混入另一支',()=>{
  const nested=stage(2,{inputs:['left','right'],outputs:['first','second'],inRefs:[[0,5],[1,6]],outRefs:[[0,5],[1,6]],
    portEdges:[edge(2,5),edge(2,6,1),edge(5,2),edge(6,2,0,1)]})
  const {layout,select}=source({inRefs:[[0,2],[1,2]],conditionalInRefs:[[1,2]],outputs:['left','right'],outRefs:[[0,3],[1,4]],
    portEdges:[edge(1,2),edge(1,2,1,1,{conditional:true}),edge(2,3),edge(2,4,1),edge(3,1),edge(4,1,0,1)]},
    [nested,stage(3),stage(4),stage(5,{parent:2}),stage(6,{parent:2})],[edge(2,3),edge(2,4)])
  for(const opened of [[],[2]]){
    const scene=layout(opened),result=select(scene,1)
    assert.deepEqual(result.links,['2/4','4/outputs1','inputs1/2'])
    if(opened.length)assert.deepEqual(select(scene.positions.get(2).node.inside,1).links,['6/outputs1','inputs1/6'])
  }
})

test('复用模块按调用位置继续高亮，旧版仅有模块连接时可穿过单输出但不猜多输出',()=>{
  const fixture=source({inRefs:[[0,2],[1,2]],portEdges:[edge(1,2),edge(1,2,1,0,{toCall:1}),
    edge(2,3),edge(2,4,0,0,{fromCall:1})]},[stage(2),stage(3),stage(4)],[edge(2,3),edge(2,4)])
  assert.deepEqual(fixture.select(fixture.layout(),1).links,['2/4','inputs1/2'])
  const legacy=source({inRefs:[[0,2]],conditionalInRefs:[[0,2]]},[stage(2),stage(3,{outputs:['a','b']}),stage(4)],
    [{from:2,to:3},{from:3,to:4}])
  assert.deepEqual(legacy.select(legacy.layout(),0).links,['2/3','inputs0/2'])
})

test('内部最后一步缺少形状时，已有的单输出连接仍高亮为可能路径',()=>{
  const {layout,select}=source({inRefs:[[0,2]],outRefs:[[0,3]],conditionalInRefs:[[0,2]],
    portEdges:[edge(1,2,0,0,{conditional:true}),edge(2,3),edge(3,1)]},
    [stage(2,{inRefs:[[0,4]],portEdges:[edge(2,4)]}),stage(3),stage(4,{parent:2})],[edge(2,3)])
  const scene=layout([2]), s=select(scene,0)
  assert.deepEqual(s.links,['2/3','3/outputs0','inputs0/2'])
  assert.equal(s.possible.size,2)
  assert.equal(s.trace.nodeIds.has(3),false)
  const flow={nodes:{2:{inputs:[],outputs:[{},{}]}}}
  assert.deepEqual(select(scene,0,flow).links,['inputs0/2'])
})

test('实测追踪只依据本次的张量身份，不引入静态可能路径',()=>{
  const tensor=id=>({tensorId:id,shape:[2,8]})
  const calls=new Map([[1,{id:1,m:{},inputs:[tensor(1)],outputs:[tensor(2)]}],
    [2,{id:2,parent:1,m:{},inputs:[tensor(3)],outputs:[tensor(2)]}]])
  const trace=traceStudioInput({static:false},{calls},1,0)
  assert.equal(trace.possible,undefined)
  assert.equal(trace.nodeIds.has(2),false)
  assert.equal(trace.edgeIds.size,0)
})
