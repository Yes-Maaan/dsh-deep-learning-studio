import test from 'node:test'
import assert from 'node:assert/strict'
import {hash} from '../plugin/host/storage.js'
import {drawingFor} from '../plugin/host/canvas.js'
import {measuredCalls,prepareDrawing,registerGraphSkill,studioRevision} from '../plugin/host/graph-skill.js'
import {studioGraphPrompt} from '../client/conversation.mjs'
import {studioDisplayFlow} from '../plugin/core/shape-flow.js'

function fixture(){
  const graph={id:'1234567890abcdef',files:{},edges:[],nodes:[
    {id:1,inputs:['x','flag','mask'],outputs:['scores','weights'],signature:{inputs:[
      {name:'x',kind:'tensor',shape:['B',8]},{name:'flag',kind:'bool'},{name:'mask',kind:'tensor',optional:true}]},portEdges:[]},
    {id:2,parent:1,inputs:['query','key'],outputs:['result','scores']},
    {id:3,parent:1,inputs:['x'],operator:{kind:'Linear',inFeatures:8,outFeatures:4}}
  ]}
  const binding={scope:hash('session'),guard(){},state:{}}
  const args={action:'display',model:graph.id,revision:studioRevision(binding,graph),shapes:[[2,8],null,null],requestId:'a'.repeat(32)}
  const row={moduleId:2,field:'outputs',index:1,name:'scores',shape:[2,8]}
  return {graph,binding,args,row}
}

test('inspect 逐端口给出名称和零基索引，display 验签后恢复不同方向、不同模块的同名端口',async()=>{
  const {graph,binding,args,row}=fixture()
  let tool
  registerGraphSkill({skills:{register:s=>assert.match(s.content,/portShapes/)},tools:{register:t=>{tool=t}}},()=>binding,async()=>graph)
  assert.match(studioGraphPrompt(graph,args.requestId),/portShapes/)
  assert.ok(tool.parameters.properties.portShapes)
  const inspect={action:'inspect',model:graph.id,shapes:args.shapes}
  const report=JSON.parse(await tool.execute(inspect,{}))
  assert.equal(report.children[0].shapeFlow.outputs[1].name,'scores')
  assert.equal(report.children[0].shapeFlow.outputs[1].index,1)
  const portShapes=[row,{...row,field:'inputs',name:'key',shape:['B',8]},{...row,moduleId:1,index:0}]
  assert.match(await tool.execute({...inspect,portShapes},{}),/先检查/)
  const receipt=JSON.parse(await tool.execute({...args,portShapes},{}))
  assert.equal(receipt.portShapes,3)
  assert.deepEqual(binding.state.drawing.payload.portShapes,portShapes)
  const restore=rows=>drawingFor({...binding,state:{recovery:{...receipt,args:{...args,portShapes:rows}}}},graph)
  const drawing=await restore(portShapes)
  assert.deepEqual(drawing.portShapes,portShapes)
  const display=shapes=>studioDisplayFlow({...graph,drawing,revision:args.revision},shapes).nodes[2].outputs[1]
  assert.deepEqual(display(args.shapes).shape,row.shape)
  assert.equal(display(args.shapes).evidence,'ai')
  assert.equal(display([[1,8],null,null]).shape,null)
  await assert.rejects(restore([{...row,shape:[1]}]),/已变化/)
  await assert.rejects(restore([]),/已变化/)
  const changed=await prepareDrawing(binding,graph,{...args,shapes:[[3,8],null,null],portShapes})
  assert.notEqual(changed.checksum,receipt.checksum)
  assert.equal(JSON.parse(await tool.execute(inspect,{})).children[0].shapeFlow.outputs[1].shape,null)
})

test('历史图的版本和校验和逐字保留，只排除节点自身的 derivedPorts',async()=>{
  const {binding,graph,args}=fixture()
  const revision=hash(JSON.stringify([binding.scope,graph.id,graph.files,graph.nodes,graph.edges]))
  graph.nodes[1].derivedPorts={edges:[{from:1,to:2}]}
  assert.equal(studioRevision(binding,graph),revision)
  for(const requestId of [undefined,args.requestId]){
    const proof=[binding.scope,revision,[],[],args.shapes,{}]
    if(requestId)proof.push(requestId)
    const checksum=hash(JSON.stringify(proof))
    for(const portShapes of [undefined,[]]){
      binding.state={recovery:{id:'b'.repeat(32),model:graph.id,checksum,args:{...args,requestId,portShapes}}}
      const restored=await drawingFor(binding,graph)
      assert.equal('portShapes' in restored,false)
      assert.equal(binding.state.drawing.checksum,checksum)
    }
  }
  graph.nodes[0].signature.derivedPorts={}
  assert.notEqual(studioRevision(binding,graph),revision)
})

test('拒绝错名、越界、重名、重复、复用、控制参数、缺省端口和形状冲突',async()=>{
  const {graph,binding,args,row}=fixture()
  const draw=portShapes=>prepareDrawing(binding,graph,{...args,revision:studioRevision(binding,graph),portShapes})
  const input={moduleId:1,field:'inputs',index:0,name:'x',shape:[2,8]}
  const linear={...input,moduleId:3}
  await draw([input,linear])
  for(const rows of [null,{},Array(257).fill(row),[row,row],[{...input,shape:[1,8]}],[{...linear,shape:[1,9]}],
    [{...input,index:1,name:'flag'}],[{...input,index:2,name:'mask'}],
    ...[{moduleId:99},{index:2},{index:-1},{index:'1'},{field:'output'},{name:'Scores'},{measured:true}].map(x=>[{...row,...x}]),
    ...[null,[],[-1],[2**30+1],[1.5],['?'],['1'],['A'.repeat(25)],['<a>'],Array(17).fill(1)].map(shape=>[{...row,shape}])]){
    await assert.rejects(draw(rows),/端口|形状/)
  }
  graph.nodes[1].outputs=['scores','scores']
  await assert.rejects(draw([row]),/重名/)
  graph.nodes[1].outputs=['result','scores']
  graph.nodes[0].portEdges.push({from:2,fromPort:1,to:3,toPort:0})
  await assert.rejects(draw([{...row,shape:[2,9]}]),/冲突/)
  graph.nodes[0].portEdges.push({from:1,fromPort:0,to:2,toPort:0,toCall:1})
  await assert.rejects(draw([row]),/多次调用/)
})

test('图册只转发已验证的参数三元组和张量形状',()=>{
  const parameters=[{name:'width',index:1,value:8},{name:'use_mask',index:2,value:false},{name:'mask',index:3,value:null}]
  const tensor={shape:[2,8],get slice(){throw Error('不应读取张量值')}}
  const calls=measuredCalls({modules:[{id:1,path:'head'}],events:[
    {kind:'enter',moduleId:1,callId:4,inputs:[tensor],parameters:parameters.map(p=>({...p,extra:'drop'}))},
    {kind:'exit',callId:4,outputs:[tensor]}]})
  assert.deepEqual(calls,[{modulePath:'head',callId:4,inputs:[[2,8]],outputs:[[2,8]],parameters}])
  const invalid=measuredCalls({modules:[],events:[{kind:'enter',callId:1,parameters:[{name:'width',index:1,value:[123]}]}]})
  assert.equal('parameters' in invalid[0],false)
})
