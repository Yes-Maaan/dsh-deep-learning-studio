import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioShapeFlow,studioDisplayFlow} from '../plugin/core/shape-flow.js'
import {studioOverview} from '../plugin/core/overview.js'
import {architectureLayout,architectureTraceOutputs} from '../client/architecture.mjs'
import {traceStudioInput} from '../client/trace.mjs'
import {graphSection} from '../plugin/host/graph-skill.js'
import {renderStudioAtlas} from '../plugin/host/atlas.js'

// Use the analyzer on a local, deliberately non-importable Python fixture. The
// same IR goes through the browser layout and offline exporter without a model.
function fixture(source){
  const root=fileURLToPath(new URL('..',import.meta.url))
  const program=`import runpy,json
f=runpy.run_path('tests/test_derived_ports.py')
print(json.dumps(f['graph'](${source===undefined?"f['SOURCE']":JSON.stringify(source)}),ensure_ascii=True))`
  return JSON.parse(execFileSync('python',['-I','-B','-S','-c',program],{cwd:root,encoding:'utf8',timeout:15000}))
}

test('不同项目自定义实参名和调用顺序，静态扫描、技能、平台、离线图按证据区分张量与参数',()=>{
  for(const [type,fields,args,indices,types,shapes] of [
    ['SignalJoin','sequence, radix, fast, lookup, noise, *, trace_mode=True, map_ref=None',
      'data, 7134917, emit, reference, 0.125',[0,3], [null,'scalar','bool',null,'scalar','bool','none'],[[2,8,5],[2,4],null]],
    ['TableRank','gate, patch_size, extra, height, limit, *, flag=False',
      'emit, data, None, reference, 7134917',[1,3], ['bool',null,'none',null,'scalar','bool'],[[4,16],[4,1],null]]
  ]){
    const graph=fixture(`from torch import nn
raise RuntimeError('never import')
class ${type}(nn.Module):
    def forward(self, ${fields}):
        return ${fields.split(', ')[indices[0]]}
class Net(nn.Module):
    def __init__(self): self.mix = ${type}()
    def forward(self, data, reference, emit: bool=False):
        return self.mix(${args})
`)
    const {ix,record}=studioSourceIndex(graph),id=graph.nodes.find(n=>n.path==='mix').id
    const compact=graphSection(graph,'test',undefined,0,shapes,true),normal=graphSection(graph,'test',undefined,0,shapes)
    const ports=compact.children[0].inputs
    assert.deepEqual(ports.map(p=>p[3]?.argument??null),types)
    assert.deepEqual(normal.children[0].shapeFlow.inputs.map(p=>p.isNone?'none':p.control??null),types)
    assert.deepEqual(ports.filter((_,i)=>indices.includes(i)).map(p=>p[1]),shapes.slice(0,2))
    assert.equal(compact.module.inputs[2][3].argument,'bool')
    assert.equal(compact.missingPorts.some(p=>p.moduleId===id&&p.field==='inputs'&&types[p.index]),false)
    const flow=studioDisplayFlow(graph,shapes),scene=architectureLayout(record,ix,new Set(),undefined,null,{flow})
    const card=scene.positions.get(id).node
    assert.deepEqual(card.slots.inputs.data,indices)
    assert.deepEqual(card.slots.inputs.pins,[types.indexOf('bool')])
    assert.deepEqual(scene.links.filter(e=>e.a.field==='inputs').map(e=>[e.a.port,e.input]).sort(),
      [[0,indices[0]],[1,indices[1]],[2,types.indexOf('bool')]])
    const html=renderStudioAtlas([graph],{shapes})
    const [atlas]=JSON.parse(html.match(/const graphs=(.+);\n/)[1])
    const page=atlas.pages[graph.nodes[0].id].html
    for(const e of scene.links)assert.ok(page.includes(`d="${e.path}"`))
    assert.doesNotMatch(JSON.stringify([graph,compact,normal,atlas]),/7134917|0\.125/)
    assert.equal((page.match(/<text class="port"/g)||[]).length,3)
  }
})

test('不同批量、非方网格和可选上下文随输入独立重算，折叠双输出不丢失端口',()=>{
  const g=fixture(),before=structuredClone(g),{ix,record}=studioSourceIndex(g)
  const id=path=>g.nodes.find(v=>v.path===path).id
  const block=id('layers'),tail=id('tail'),last=id('layers.2')
  for(const [batch,h,w,extra] of [[1,13,11,0],[2,7,17,3],[3,9,12,null]]){
    const y=Math.ceil(h/3),x=Math.ceil(w/3),l=y*x
    const shapes=[[batch,7],[batch,h,w,2],extra===null?null:[batch,2,h+extra,w]]
    const flow=studioDisplayFlow(g,shapes),row=flow.nodes[block]
    const result=[[batch,l,7],[batch,(y+(extra||0)/3)*x,7]]
    assert.deepEqual(row.inputs.map(p=>p.name),['left','right','hint'])
    assert.deepEqual(row.inputs[2].shape,[batch,1,7])
    assert.deepEqual(row.outputs.map(p=>p.name),['left','right'])
    assert.deepEqual(row.outputs.map(p=>p.shape),result)
    assert.equal(row.outputs[1].evidence,'recommended')
    assert.deepEqual(flow.nodes[tail].inputs[1].shape,[batch*l,7])
    assert.deepEqual(flow.nodes[tail].inputs.slice(2,5).map(p=>p.value),[3*y,3*x,3])
    assert.deepEqual(flow.nodes[id('emb')].inputs.slice(1).map(p=>p.value),[3*y,3*x,3])
    const detail=architectureLayout(record,ix,new Set(),undefined,block,{flow})
    const links=detail.links.filter(e=>e.b.field==='outputs')
    assert.deepEqual(links.map(e=>[e.a.id,e.output,e.b.port]),[[last,0,0],[last,1,1]])
    const overview=studioOverview(g,block,flow)
    assert.deepEqual(overview.nodes.filter(n=>n.output&&n.kind==='output').map(n=>n.label),['left','right'])
    const section=graphSection(g,'rev',block,0,shapes)
    assert.deepEqual(section.module.outputs,['left','right'])
    assert.deepEqual(section.module.shapeFlow.outputs.map(p=>p.shape),result)
    const original=studioShapeFlow(g,shapes)
    assert.equal(original.nodes[tail].inputs[2].evidence,'inferred')
  }
  assert.deepEqual(g,before)
})

test('计算表达式有限求值，缺失和冲突不覆写，非张量参数不能借用专题形状',()=>{
  let large=3
  for(let i=0;i<32;i++)large=['mul',large,2]
  const g={nodes:[{id:1,inputs:['u'],outputs:['x'],portEdges:[],signature:{inputs:[{name:'u',shape:['B',3]}]}},
    {id:2,parent:1,type:'Custom',derivedPorts:{inputs:[
      {name:'a',index:0,value:['ceil',['axis',0,0],0]},
      {name:'b',index:1,value:['code','unexpected',1]},
      {name:'c',index:2,value:large},
      {name:'d',index:3,value:['axis',0,7]},
      {name:'e',index:4,value:['mod',['axis',0,1],3]},
      {name:'f',index:5,value:['floor',['axis',0,0],2]}],
      outputs:[{index:0,name:'sample',shape:[['axis',0,0],3]}]}}]}
  const rows=studioDisplayFlow(g,[[4,3]],[],[
    {moduleId:2,field:'inputs',index:5,name:'f',shape:[99]},
    {moduleId:2,field:'outputs',index:0,name:'sample',shape:[19]}]).nodes[2]
  assert.deepEqual(rows.inputs.map(p=>p.value),[undefined,undefined,undefined,undefined,0,2])
  assert.ok(rows.inputs.every(p=>p.shape===null))
  assert.deepEqual(rows.outputs[0].shape,[4,3])
})

test('源码中实际使用的第一路输出与激活形变有边，第二路只保留局部返回',()=>{
  const g=fixture(),{record,ix}=studioSourceIndex(g),flow=studioDisplayFlow(g,[[1,7],[1,9,9,2],null])
  const group=g.nodes.find(n=>n.path==='layers'),tail=g.nodes.find(n=>n.path==='tail')
  const connections=g.nodes[0].derivedPorts.edges.filter(e=>e.from===group.id&&e.to===tail.id)
  assert.deepEqual(connections.map(e=>[e.fromPort,e.toPort]),[[0,1]])
  const traced=traceStudioInput(record,ix,1,0,undefined,flow)
  assert.equal(traced.nodeIds.has(tail.id),true)
  assert.ok(traced.steps.some(s=>s.id===group.id&&s.inputIndices.includes(2)))
  const label=flow.nodes[tail.id].inputs[1]
  assert.deepEqual(label.shape,[9,7])
})

test('导出沿用同版的参数、AI 精确补充和实测明细，禁止将两者混合',()=>{
  const graph=fixture(),shapes=[[1,7],[1,9,9,2],null]
  const group=graph.nodes.find(n=>n.path==='layers'),node=graph.nodes.find(n=>n.path==='tail')
  const unknown={id:graph.nodes.length+1,parent:1,type:'Mixer',path:'mixer',inputs:['x','weights'],outputs:['data','scores']}
  graph.nodes.push(unknown)
  const portShapes=[{moduleId:unknown.id,field:'outputs',index:1,name:'scores',shape:[1,9,9]}]
  const params=[{name:'img_height',index:1,value:9},{name:'mask',index:4,value:null}]
  const measured=[{callId:12,modulePath:'emb',inputs:[[1,2,9,9]],outputs:[[9,9,2]],parameters:params}]
  const atlas=renderStudioAtlas([graph],{shapes,drawingShapes:shapes,portShapes,measured})
  const parse=html=>JSON.parse(html.match(/const graphs=(.+);\n/)[1])[0]
  const main=parse(atlas)
  assert.equal(main.flow.nodes[group.id].outputs.length,2)
  assert.deepEqual(main.flow.nodes[node.id].inputs.slice(2,5).map(p=>p.value),[9,9,3])
  assert.equal(main.flow.nodes[unknown.id].outputs[1].evidence,'ai')
  assert.deepEqual(main.calls[0].parameters,params)
  assert.equal(main.calls.length,1)
  assert.match(atlas,/img_height = 9/)
  assert.match(atlas,/AI 补充/)
  const changed=parse(renderStudioAtlas([graph],{shapes,drawingShapes:[],portShapes}))
  assert.equal(changed.flow.nodes[unknown.id].outputs[1].shape,null)
})

test('单路追踪列出实际命中的每个命名输出，不能用第一项替代另一项',()=>{
  const g={warnings:[],edges:[],nodes:[{id:1,path:'',type:'Split',inputs:['x','y'],outputs:['a','b','c'],
    signature:{inputs:[{name:'x',shape:[1,8]},{name:'y',shape:[4,8]}]},portEdges:[
      {from:1,fromPort:0,to:1,toPort:0},{from:1,fromPort:0,to:1,toPort:2,modified:true,transforms:[{kind:'Transpose',dims:[0,1]}]},
      {from:1,fromPort:1,to:1,toPort:1}]}]}
  const {record,ix}=studioSourceIndex(g),flow=studioDisplayFlow(g)
  const labels=i=>architectureTraceOutputs(traceStudioInput(record,ix,1,i,undefined,flow).steps[0],ix.calls.get(1))
  assert.deepEqual(labels(0),['a · 1×8 声明','c · 8×1 推导'])
  assert.deepEqual(labels(1),['b · 4×8 声明'])
})
