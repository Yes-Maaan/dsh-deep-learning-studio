import test from 'node:test'
import assert from 'node:assert/strict'
import {architectureLayout,architectureShapeLabel,archParameters,archPort,architectureLivePorts,architecturePausePoint,architectureTraceLink} from '../client/architecture.mjs'
import {studioArrangeScene} from '../client/arrangement.mjs'
import {renderStudioAtlas} from '../plugin/host/atlas.js'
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
    assert.deepEqual(card.slots.inputs.data,[])
    assert.deepEqual(card.parameters,card.inputs)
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
  assert.deepEqual(card.slots.inputs.data,[])
  assert.deepEqual(card.parameters,card.inputs)
  assert.equal(scene.nodes.some(n=>n.field==='inputs'),false)
  assert.ok(Number.isFinite(card.width))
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

test('实测参数保留在详情，不增加卡片宽高、不改变张量序号、边或回放追踪',()=>{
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
  assert.deepEqual(node.parameters,['实测参数 · height = 32','实测参数 · use_mask = false','实测参数 · mask = None'])
  assert.deepEqual(node.details,[])
  assert.equal(node.height,before.positions.get(2).node.height)
  assert.equal(node.width,before.positions.get(2).node.width)
  assert.deepEqual(links(after),links(before))
  assert.deepEqual(links(after),[[8,0,0],[7,1,0],[9,0,0]])
  assert.deepEqual(traceStudioInput(record,ix,1,1),trace)
})

test('尺寸、块大小和空掩码不撑宽嵌入层或层组，悬停保留每个原参数',t=>{
  const arg=(name,value)=>({name,value,control:'scalar',evidence:name==='patch_size'?'declared':'inferred'})
  for(const [type,path,data,args,before] of [
    ['PixelTokenEmbedder','pixel_embedder',[{name:'inputs',shape:[1,79,32,32]}],
      [arg('img_height',32),arg('img_width',32),arg('patch_size',8)],1042],
    ['ModuleList','pixel_blocks',[{name:'x',shape:[16,64,128]},{name:'s_cond',shape:[16,768]}],
      [arg('image_height',32),arg('image_width',32),arg('patch_size',8),{name:'mask',isNone:true}],1656]
  ]){
    const inputs=[...data,...args]
    const {record,ix}=studioSourceIndex({warnings:[],edges:[],nodes:[{id:1,path:'',type:'Net'},
      {id:2,parent:1,path,type,inputs:inputs.map(p=>p.name),outputs:['x']}]})
    const card=list=>architectureLayout(record,ix,new Set(),undefined,1,{flow:{nodes:{2:{inputs:list,
      outputs:[{name:'x',shape:[16,64,128],evidence:type==='ModuleList'?'recommended':'inferred'}],conditional:true}}}}).positions.get(2).node
    const n=card(inputs),reference=card(data)
    assert.deepEqual(n.slots.inputs.data,data.map((_,i)=>i))
    assert.deepEqual(n.slots.inputs.pins,[])
    assert.equal(n.parameters.length,args.length)
    assert.deepEqual(n.parameters,n.inputs.slice(data.length))
    assert.equal(n.width,reference.width);assert.equal(n.height,reference.height)
    assert.ok(n.width<before*.3)
    t.diagnostic(`${type} ${before} → ${n.width}，可见输入列 ${n.slots.inputs.data.length}`)
  }
})

test('夹在张量之间的控制值和 None 不压缩原编号，布线、追踪、现场输入与拖动仍对应',()=>{
  const root={id:1,path:'',type:'Model',inputs:['height','data','enabled','context'],outputs:['out'],
    inRefs:[[1,2],[3,2]],outRefs:[[0,2]],portEdges:[
      {from:1,fromPort:1,to:2,toPort:0},{from:1,fromPort:3,to:2,toPort:3,conditional:true},
      {from:2,fromPort:1,to:1,toPort:0}]}
  const layer={id:2,path:'emb',parent:1,type:'Embed',inputs:['x','height','mask','context'],outputs:['length','output']}
  const {record,ix}=studioSourceIndex({warnings:[],edges:[],nodes:[root,layer]})
  const x={name:'x',shape:[]},height={name:'height',control:'scalar',value:32},context={name:'context',shape:null}
  const flow={nodes:{1:{inputs:[height,x,{name:'enabled',control:'bool'},context],outputs:[x]},
    2:{inputs:[x,height,{name:'mask',isNone:true},context],outputs:[height,x]}}}
  const scene=architectureLayout(record,ix,new Set(),undefined,1,{flow}),card=scene.positions.get(2).node
  assert.deepEqual(card.slots.inputs.data,[0,3]);assert.deepEqual(card.slots.outputs.data,[1])
  assert.equal(architecturePausePoint(scene,1,'enter').node.port,1)
  assert.deepEqual(scene.nodes.filter(n=>n.field==='inputs').map(n=>[n.id,n.port,!!n.firstBoundary]),[['inputs1',1,true],['inputs3',3,false]])
  const live=architectureLivePorts(card.call,'inputs',{hit:{path:'emb',kind:'enter'},enter:{tensors:[
    {path:'args[0]',shape:[]},{path:'args[3]',shape:[2,8]}]}},flow)
  assert.deepEqual(card.slots.inputs.data.map(i=>live[i].value),['标量','2×8'])
  for(const view of [scene,studioArrangeScene(scene,new Map([['call:2',[220,0]]]),archPort)]){
    const node=view.positions.get(2).node
    const e=view.links.find(l=>l.a.id==='inputs3')
    assert.equal(e.input,3);assert.equal(e.conditional,true)
    assert.equal(e.x2,node.x+15+(node.width-30)*.75)
    assert.ok(architectureTraceLink(e,{edgeIds:new Set(['1:in:3/2:3'])}))
    assert.equal(view.links.find(l=>l.output===1).x1,node.x+node.width/2)
  }
})

test('有依赖的控制参数只留小接点，图册和工作台共用位置，完整值在提示和详情保留',()=>{
  const graph={name:'Test',warnings:[],edges:[],nodes:[
    {id:1,path:'',type:'Model',inputs:['enabled','x'],outputs:['out'],signature:{inputs:[
      {name:'enabled',kind:'bool'},{name:'x',kind:'tensor',shape:[1,3]}]},inRefs:[[0,2],[1,2]],outRefs:[[0,2]],
      portEdges:[{from:1,fromPort:0,to:2,toPort:1},{from:1,fromPort:1,to:2,toPort:2},{from:2,fromPort:0,to:1,toPort:0}]},
    {id:2,parent:1,path:'emb',type:'Embed',inputs:['patch_size','enabled','x'],outputs:['output'],derivedPorts:{inputs:[
      {name:'patch_size',index:0,value:8},{name:'enabled',index:1,value:false},{name:'x',index:2,shape:[1,3]}]}}]}
  const {record,ix}=studioSourceIndex(graph),flow=studioDisplayFlow(graph)
  const scene=architectureLayout(record,ix,new Set(),undefined,1,{flow}),n=scene.positions.get(2).node
  assert.deepEqual(n.slots.inputs,{data:[2],args:[0,1],pins:[1]})
  assert.equal(scene.links.length,3)
  assert.equal(scene.links.find(e=>e.input===1).x2,n.x+n.width-12)
  assert.ok(archPort(n,false,2)<archPort(n,false,1))
  assert.equal(scene.nodes.find(e=>e.id==='inputs0').argument,'bool')
  assert.equal(architecturePausePoint(scene,1,'enter').node.port,1)
  const [atlas]=JSON.parse(renderStudioAtlas([graph]).match(/const graphs=(.+);\n/)[1])
  const svg=atlas.pages[1].html
  for(const e of scene.links)assert.ok(svg.includes(`d="${e.path}"`))
  assert.ok(svg.includes(`class="port" x="${archPort(n,false,2)-n.x}"`))
  assert.doesNotMatch(svg.replace(/<title>[^<]*<\/title>/g,''),/patch_size|参数 false/)
  assert.match(svg,/<title>emb\npatch_size · 参数 8 · 声明\nenabled · 参数 false · 声明<\/title>/)
  assert.equal(atlas.flow.nodes[2].inputs[1].value,false)
})
