import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {studioDisplayFlow, studioShapeFlow} from '../plugin/core/shape-flow.js'
import {studioSourceIndex} from '../client/source-index.mjs'
import {architectureLayout} from '../client/architecture.mjs'
import {traceStudioInput} from '../client/trace.mjs'
import {studioOverview} from '../plugin/core/overview.js'
import {renderStudioAtlas} from '../plugin/host/atlas.js'
import {graphSection,registerGraphSkill,studioRevision,prepareDrawing} from '../plugin/host/graph-skill.js'
import {drawingFor} from '../plugin/host/canvas.js'
import {hash} from '../plugin/host/storage.js'

const g=JSON.parse(execFileSync('python',['-I','-B','-S','-c',`import runpy,json
f=runpy.run_path('tests/test_fusion_ops.py')
from test_derived_ports import graph
print(json.dumps(graph(f['SOURCE']),ensure_ascii=True))`],{cwd:fileURLToPath(new URL('..',import.meta.url)),timeout:15000,encoding:'utf8'}))
const id=path=>g.nodes.find(n=>n.path===path).id
const stage=id('stage'), pass=id('stage.0'), next=id('stage.1'),shared=id('stage.0.shared')
const sources=['patch','other','third'].map(id)
const sizes=(b,h,w)=>[[b,4,2,h,w],[b,1,h,w],[b,1,h,w],[b,5]]
const inputs=sizes(2,16,28)

test('三路相加后换轴，折叠和展开均只有一个特征输入和一个条件输入',()=>{
  const {record,ix}=studioSourceIndex(g),before=structuredClone(g)
  for(const [b,h,w] of [[1,32,32],[2,16,28]]){
    const shapes=sizes(b,h,w),flow=studioShapeFlow(g,shapes),expected=[b,h/4,w/4,12]
    assert.deepEqual(flow.nodes[stage].inputs.map(p=>p.shape),[expected,[b,5]])
    assert.deepEqual(flow.nodes[shared].inputs[0].shape,expected)
    assert.deepEqual(flow.nodes[shared].outputs[0].shape,expected)
    const scene=architectureLayout(record,ix,new Set(),undefined,1,{flow})
    const card=scene.positions.get(stage).node
    assert.equal(card.inputs.length,2);assert.doesNotMatch(card.inputs.join(' '),/未知/)
    assert.ok(card.details.some(text=>text.includes('3 路相加后换轴')))
    assert.deepEqual(scene.links.filter(e=>e.b.id===stage&&e.input===0).map(e=>e.a.id).sort(),sources.slice().sort())
    const local=architectureLayout(record,ix,new Set(),undefined,stage,{flow})
    assert.equal(local.nodes.filter(n=>n.field==='inputs').length,2)
    const overview=studioOverview(g,stage,flow)
    assert.equal(overview.nodes.filter(n=>n.kind==='input').length,2)
    const labels=graphSection(g,'rev',stage,0,shapes).module.inputs
    assert.equal(labels.length,2)
    for(const [i,key] of sources.entries()){
      const trace=traceStudioInput(record,ix,1,i,undefined,flow)
      assert.ok(trace.nodeIds.has(key)&&trace.nodeIds.has(stage)&&trace.nodeIds.has(pass))
      assert.ok(sources.every(k=>k===key||!trace.nodeIds.has(k)))
      assert.deepEqual(trace.steps.find(s=>s.id===stage).inputShape,expected)
    }
    assert.ok(traceStudioInput(record,ix,1,3,undefined,flow).nodeIds.has(next))
    const atlas=JSON.parse(renderStudioAtlas([g],{shapes}).match(/const graphs=(.+);\n/)[1])[0]
    assert.deepEqual(atlas.flow.nodes[stage],flow.nodes[stage])
    assert.match(atlas.pages[1].html,/3 路相加后换轴/)
    assert.equal(atlas.nodes.find(n=>n.id===stage).inputs.length,2)
  }
  assert.deepEqual(g,before)
})

test('缺失来源、冲突、顺序错误时不能传播融合后的形状，补充第三路可重新计算',()=>{
  const transforms=[{kind:'Broadcast',count:3},{kind:'Permute',dims:[0,2,3,1]}]
  const graph={warnings:[],edges:[],nodes:[{id:1,path:'',type:'Example',inputs:['a','b','c'],portEdges:[0,1,2].map(fromPort=>({from:1,fromPort,to:2,toPort:0,modified:true,transforms}))},
    {id:2,parent:1,path:'body',type:'Identity',inputs:['combined'],operator:{kind:'Identity'}}]}
  const shape=(g,dims)=>studioShapeFlow(g,dims).nodes[2].inputs[0].shape
  const dims=[[2,3,4,5],[1,3,1,1],[4,5]]
  assert.deepEqual(shape(graph,dims),[2,4,5,3])
  const {record,ix}=studioSourceIndex(graph)
  const trace=traceStudioInput(record,ix,1,0,[2,3,9,5],studioShapeFlow(graph,dims))
  assert.equal(trace.steps.find(s=>s.id===2).inputShape,null)
  assert.equal(shape(graph,[...dims.slice(0,2),[4,6]]),null)
  const incomplete=structuredClone(graph);incomplete.nodes[0].portEdges.pop()
  assert.equal(shape(incomplete,dims),null)
  const conflict=structuredClone(graph);conflict.nodes[0].portEdges[1].transforms=[{kind:'Broadcast',count:3}]
  assert.equal(shape(conflict,dims),null)
  const ai=studioDisplayFlow(graph,dims.slice(0,2),[],[{moduleId:1,field:'inputs',name:'c',index:2,shape:[4,5]}])
  assert.deepEqual(ai.nodes[2].inputs[0].shape,[2,4,5,3]);assert.equal(ai.nodes[2].inputs[0].evidence,'ai')
})

test('简查保留实际连线和必填参数，缺口排除重名、开关、复用或有形状的端口',async()=>{
  let tool
  const binding={guard(){},state:{},scope:'test'}
  registerGraphSkill({skills:{register(){}},tools:{register:t=>tool=t}},()=>binding,async()=>g)
  const call=args=>tool.execute({action:'inspect',model:g.id,shapes:inputs,...args},{})
  const full=await call({}),short=await call({compact:true})
  assert.ok(short.length<full.length)
  const summary=JSON.parse(short),normal=JSON.parse(full)
  assert.equal(summary.revision,normal.revision);assert.ok(summary.reusedModules.includes(shared))
  assert.equal(summary.missingPorts.some(p=>[shared,stage].includes(p.moduleId)),false)
  assert.deepEqual(summary.signature.entry,normal.signature.entry)
  assert.equal(summary.portEdges.filter(e=>e[2]===stage&&e[3]===0).length,3)
  assert.match(await call({compact:'true'}),/先检查/)
})

test('旧提交可按原始签名恢复，保留已有图解，禁止按旧序号写到另一个输入',async()=>{
  const binding={guard(){},state:{},scope:'test'}
  const model='a'.repeat(16),raw={id:model,files:{},edges:[],nodes:[{id:1,inputs:[],outputs:['result']},
    {id:2,parent:1,inputs:['z','z','z','time'],outputs:['result']},
    {id:3,parent:1,operator:{kind:'Linear',outFeatures:12,inFeatures:5}}]}
  const args={action:'display',model,revision:studioRevision(binding,raw),portShapes:[
    {moduleId:2,field:'inputs',index:3,name:'time',shape:[2,5]},
    {moduleId:3,field:'outputs',index:0,name:'输出 1',shape:[2,12]}]}
  const proof=await prepareDrawing(binding,raw,args)
  const evolved=structuredClone(raw)
  evolved.nodes[1].derivedPorts={routing:{inputs:['z','time'],oldInputs:[0,0,0,1]}}
  evolved.nodes[2].derivedPorts={outputs:[{index:0,shape:[2,12]}]}
  assert.equal(studioRevision(binding,evolved),args.revision)
  await assert.rejects(prepareDrawing(binding,evolved,args),/端口/)
  binding.state.recovery={model,id:'b'.repeat(32),args,checksum:proof.checksum}
  const result=await drawingFor(binding,evolved)
  assert.deepEqual(result.portShapes.map(p=>[p.index,p.name]),[[1,'time'],[0,'output']])
  const invalid={...binding,state:{recovery:{...binding.state.recovery,checksum:hash('tampered')}}}
  await assert.rejects(drawingFor(invalid,evolved),/变化/)
})

test('常见技术标题一次提交成功，路径、标记与敏感字段仍然拒绝',async()=>{
  const graph={id:'c'.repeat(16),files:{},edges:[],nodes:[{id:1,path:'',type:'Net',source:{file:'examples/stacked/model.py',line:1}}]}
  const binding={scope:'s',root:fileURLToPath(new URL('..',import.meta.url)).replace(/[\\/]$/,''),guard(){},state:{}}
  const revision=studioRevision(binding,graph)
  const prepare=title=>prepareDrawing(binding,graph,{revision,topics:[{title,steps:[{moduleId:1,from:[],title,inputName:'Q/K/V'}]}]})
  const title='Q/K/V，输入 B=1, H=8'
  const ready=await prepare(title)
  assert.equal(ready.payload.topics[0].title,title)
  assert.match(renderStudioAtlas([graph,...ready.payload.topics],{supplemental:true}),/Q\/K\/V/)
  for(const bad of ['<img src=x>','C:/private','/tmp/private','../../private','secret_data','A://invalid'])await assert.rejects(prepare(bad))
})
