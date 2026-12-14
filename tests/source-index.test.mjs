import test from 'node:test'
import assert from 'node:assert/strict'
import {studioSourceIndex} from '../client/source-index.mjs'
import {architectureLayout} from '../client/architecture.mjs'
import {formulaFor} from '../client/formulas.mjs'
import {attentionStructure} from '../client/attention.mjs'

const source = {file:'model.py',line:4}, site = {file:'model.py',line:18}
function fixture() {
  return {
    id:'model.py:4:Model',name:'Model',...source,files:{'model.py':'a'.repeat(64)},warnings:['动态分支未知'],
    nodes:[
      {id:1,parent:null,path:'',type:'Model',source,site:null,inputs:['tokens','mask'],outputs:['logits']},
      {id:2,parent:1,path:'head',type:'Linear',source,site,operator:{kind:'Linear',bias:false},outputs:['logits']},
      {id:3,parent:1,path:'blocks',type:'ModuleList',source,site:null,layers:2},
      {id:4,parent:3,path:'blocks.0',type:'MultiheadAttention',source,site,layerNumber:'1/2',operator:{kind:'MultiheadAttention',numHeads:4}},
      {id:5,parent:3,path:'blocks.1',type:'MultiheadAttention',source,site,layerNumber:'2/2',operator:{kind:'MultiheadAttention'}},
      {id:6,parent:1,path:'extra',type:'Linear',source,site:null,inputs:['logits']}
    ],edges:[{from:3,to:2},{from:4,to:5}]
  }
}

test('源码位置可索引，记录可序列化，无事件、次数或运行时数据',()=>{
  const graph=fixture(), before=structuredClone(graph)
  const {record,ix}=studioSourceIndex(graph)
  assert.equal(record.static,true)
  assert.equal(record.runId,graph.id)
  assert.deepEqual(record.source.files,graph.files)
  assert.deepEqual(record.warnings,graph.warnings)
  assert.deepEqual(JSON.parse(JSON.stringify(record)).events,[])
  assert.deepEqual(ix.actual,[])
  assert.deepEqual(ix.markers,[])
  assert.deepEqual([...ix.branches],['','blocks'])
  const head=ix.calls.get(2)
  assert.equal(head.m,ix.paths.get('head'))
  assert.equal(head.m.instances[0],head)
  assert.equal(head.m.source,source)
  assert.equal(head.source,site)
  assert.deepEqual(head.up,[3])
  assert.deepEqual(ix.calls.get(3).down,[2])
  for (const c of ix.calls.values()) {
    assert.equal('calls' in c.m,false)
    for (const key of ['occurrence','first','end','stats','shape']) assert.equal(key in c,false)
  }
  assert.deepEqual(graph,before)
})

test('源码图按依赖布局，保留边界符号，不按符号匹配补线',()=>{
  const {record,ix}=studioSourceIndex(fixture())
  const scene=architectureLayout(record,ix)
  assert.deepEqual(scene.nodes.filter(n=>n.field).map(n=>n.shape),['tokens','mask','logits'])
  assert.deepEqual(scene.links.map(e=>[e.from,e.to]),[[3,2]])
  assert.ok(scene.links[0].a.y>scene.links[0].b.y)
  assert.deepEqual(scene.positions.get(3).node.badges,[[2,'层']])
  assert.deepEqual(scene.positions.get(3).node.inputs,['未知'])
  for (const {node} of scene.positions.values()) assert.doesNotMatch(node.caption,/#|调用|第 .* 次/)
  assert.equal(formulaFor(ix.calls.get(6).m),null)
  const linear=formulaFor(ix.calls.get(2).m)
  assert.equal(linear.verified,false)
  assert.deepEqual(linear.equations,['Y = X W^T'])
})

test('层号、注意力头和基础公式来自静态算子，数学示意不进入结构索引',()=>{
  const {record,ix}=studioSourceIndex(fixture())
  const scene=architectureLayout(record,ix,new Set([3,4,'dot:4']))
  const first=scene.positions.get(4).node
  assert.deepEqual(first.badges,[[4,'头']])
  assert.deepEqual(scene.positions.get(5).node.badges,[[null,'头数未知']])
  assert.equal(first.layerNumber,'1/2')
  assert.equal(scene.positions.get(3).node.inside.links.length,1)
  const {attention}=first.inside
  assert.equal(attention.verified,false)
  assert.equal(attention.count,4)
  for (const {module,subtitle} of attention.nodes) {
    assert.doesNotMatch(subtitle,/未采集|实测|调用/)
    if (!module) continue
    const def=formulaFor(module,{concept:true})
    assert.equal(def.verified,false)
    assert.doesNotMatch(def.note,/调用|实测/)
  }
  assert.equal(ix.calls.size,6)
  assert.deepEqual(record.events,[])
})

test('循环依赖保留双向连线，不按复用次数复制节点',()=>{
  const graph=fixture()
  graph.edges.push({from:2,to:3})
  const {record,ix}=studioSourceIndex(graph)
  const scene=architectureLayout(record,ix)
  assert.equal(scene.links.length,2)
  assert.equal(scene.positions.size,3)
  const feedback=scene.links.find(e=>e.feedback)
  assert.ok(feedback.lane>Math.max(...scene.nodes.map(n=>n.x+n.width)))
  assert.doesNotMatch(feedback.path,/NaN|undefined/)
})

test('边界连线仅依据语法树引用，未绑定的 mask 和无关节点保持空白',()=>{
  const graph=fixture()
  graph.nodes[0].inRefs=[[0,3]]
  graph.nodes[0].outRefs=[[0,2]]
  const {record,ix}=studioSourceIndex(graph)
  const scene=architectureLayout(record,ix)
  assert.deepEqual(scene.links.filter(e=>e.slot).map(e=>[e.a.id,e.b.id]),[['inputs0',3],[2,'outputs0']])
  assert.equal(record.events.length,0)
})

test('静态线性层只显示声明末维，不推测批次和序列长度',()=>{
  const graph=fixture()
  const projection=graph.nodes[1]
  delete projection.outputs
  Object.assign(projection.operator,{inFeatures:8,outFeatures:12})
  const {record,ix}=studioSourceIndex(graph)
  const n=architectureLayout(record,ix).positions.get(2).node
  assert.deepEqual(n.inputs,['…×8']);assert.deepEqual(n.outputs,['…×12'])
})

test('子层依赖只投影至最近公共容器，合并平行证据，不从注册顺序补线',()=>{
  const graph=fixture()
  graph.nodes.push({id:7,parent:2,path:'head.inner',type:'Readout',source})
  graph.nodes[0].inRefs=[[0,4],[0,5]]
  graph.nodes[0].outRefs=[[0,7]]
  graph.edges=[{from:4,to:7},{from:5,to:7},{from:3,to:4},{from:4,to:4},{from:6,to:99}]
  const {record,ix}=studioSourceIndex(graph)
  for(const opened of [new Set(),new Set([2,3])]) {
    const scene=architectureLayout(record,ix,opened)
    assert.deepEqual(scene.links.map(e=>[e.a.id,e.b.id]),[[3,2],['inputs0',3],[2,'outputs0']])
    assert.deepEqual(scene.links[0].evidence,[{from:4,to:7},{from:5,to:7}])
    assert.ok(scene.links[0].a.y>scene.links[0].b.y)
    if(opened.size)for(const id of opened)assert.deepEqual(scene.positions.get(id).node.inside.links,[])
  }
  assert.deepEqual(record.edges,graph.edges)
})

test('窗口注意力按算子证据标配置位移和外部父类，未绑定参数保持未知',()=>{
  const graph=fixture()
  const external='library.layers.ExternalBlock'
  Object.assign(graph.nodes[3],{type:'CustomAttention',external,
    operator:{kind:'ShiftedWindowAttentionV2',numHeads:5,windowSize:[8,4],shiftSize:[0,2]}})
  Object.assign(graph.nodes[4],{type:'ShiftedWindowAttention',operator:{kind:'ShiftedWindowAttention',numHeads:-1,windowSize:[0,4]}})
  const {record,ix}=studioSourceIndex(graph)
  const scene=architectureLayout(record,ix,new Set([3,4,5]))
  const first=scene.positions.get(4).node, second=scene.positions.get(5).node
  assert.deepEqual(first.badges,[[5,'头']])
  assert.deepEqual(first.details,['窗口 8×4 · 配置位移 0、2','外部父类 · ExternalBlock'])
  assert.equal(first.call.m.external,external)
  assert.deepEqual(second.badges,[[null,'头数未知']])
  assert.deepEqual(second.details,['窗口 未知 · 配置位移 未知'])
  for(const node of [first,second]) {
    assert.equal(node.inside,null)
    assert.equal(attentionStructure(node.call),null)
    assert.equal(formulaFor(node.call.m),null)
  }
})

test('条件端口与数据依赖保留来源和条件性，参数引用不冒充直接调用',()=>{
  const graph=fixture()
  Object.assign(graph.nodes[0],{inRefs:[[0,4],[0,5]],conditionalInRefs:[[0,4]],outRefs:[[0,2]],conditionalOutRefs:[[0,2]]})
  Object.assign(graph.nodes[1],{conditional:true,site:null,conditionalSite:site})
  Object.assign(graph.nodes[5],{functionalSite:site})
  graph.edges=[{from:5,to:2,conditional:true},{from:4,to:5}]
  const {record,ix}=studioSourceIndex(graph)
  const scene=architectureLayout(record,ix,new Set([3]))
  assert.deepEqual(scene.links.map(e=>e.conditional),[true,false,true])
  assert.deepEqual(scene.links[1].evidence.map(e=>[e.to,!!e.conditional]),[[4,true],[5,false]])
  assert.equal(scene.positions.get(3).node.inside.links[0].conditional,false)
  assert.deepEqual(scene.positions.get(2).node.details,['条件调用'])
  assert.deepEqual(scene.positions.get(6).node.details,['参数引用'])
  assert.equal(ix.calls.get(2).source,site)
  assert.equal(ix.calls.get(6).functionalSite,site)
  assert.deepEqual(record.events,[])
})

test('只有顶层输入输出名时不伪造穿过模块的传递',()=>{
  const graph=fixture()
  graph.nodes.length=1
  graph.edges=[]
  const {record,ix}=studioSourceIndex(graph)
  assert.deepEqual(architectureLayout(record,ix).links,[])
})

test('窗口算子独立作为模型时，仍能看到窗口配置及其内部参数引用',()=>{
  const graph=fixture()
  graph.nodes.length=2
  graph.edges=[]
  Object.assign(graph.nodes[0],{type:'WindowAttention',operator:{kind:'WindowAttention',numHeads:2,windowSize:[3,5]}})
  const {record,ix}=studioSourceIndex(graph)
  const scene=architectureLayout(record,ix,new Set([1]))
  assert.deepEqual(scene.positions.get(1).node.details,['窗口 3×5 · 配置位移 未知'])
  assert.ok(scene.positions.has(2))
})

test('循环容器仅使用显式层数和端口，重复依赖回绕，动态列表保持未知',()=>{
  const graph=fixture()
  Object.assign(graph.nodes[2],{inputs:['z','context'],outputs:['result'],inRefs:[[0,4],[1,4],[1,5]],outRefs:[[0,5]]})
  graph.nodes.push({id:7,parent:1,path:'pending',type:'ModuleList',source})
  graph.edges.push({from:5,to:4})
  const {record,ix}=studioSourceIndex(graph)
  const scene=architectureLayout(record,ix,new Set([3]))
  const inner=scene.positions.get(3).node.inside
  assert.equal(inner.links.filter(e=>e.feedback).length,1)
  assert.deepEqual(inner.links.filter(e=>e.slot).map(e=>[e.a.id,e.b.id]),[['inputs0',4],['inputs1',4],['inputs1',5],[5,'outputs0']])
  assert.deepEqual(scene.positions.get(7).node.badges,[[null,'层数未知']])
  assert.ok(inner.links.every(e=>!/NaN|undefined/.test(e.path)))
})
