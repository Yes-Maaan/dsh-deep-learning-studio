import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {archPort,architectureLayout,architectureLivePorts,architectureTraceLink} from '../client/architecture.mjs'
import {studioArrangeScene,studioLayoutConflicts} from '../client/arrangement.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioShapeFlow} from '../plugin/core/shape-flow.js'
import {traceStudioInput} from '../client/trace.mjs'
import {renderStudioAtlas} from '../plugin/host/atlas.js'

// Match the decoder's real port topology, including residuals to the first
// port of each sum. The identifiers deliberately differ from the demo model.
function block(){
  const nodes=[{id:1,parent:null,path:'',type:'Block',inputs:['x','memory'],outputs:['result'],
    signature:{inputs:[{name:'x',shape:['B','T',8]},{name:'memory',shape:['B','S',8]}]},
    inRefs:[[0,2],[0,3],[1,5]],outRefs:[[0,10]],portEdges:[]}]
  const edges=[]
  for(const [i,name] of ['self_attn','add1','norm1','cross_attn','add2','norm2','ffn','add3','norm3'].entries()){
    const type=name.includes('attn')?'MultiheadAttention':name.startsWith('add')?'ResidualAdd':name==='ffn'?'Sequential':'LayerNorm'
    const inputs=type==='MultiheadAttention'?['query','key','value']:type==='ResidualAdd'?['features','update']:['input']
    nodes.push({id:i+2,parent:1,type,path:`decoder.layers.0.${name}`,inputs,outputs:['output'],
      operator:type==='MultiheadAttention'?{kind:type,numHeads:4,embedDim:8,batchFirst:true}:{kind:type}})
  }
  for(const [from,to,toPort,fromPort=0] of [[1,2,0],[1,2,1],[1,2,2],[1,3,0],[2,3,1],[3,4,0],
    [4,5,0],[1,5,1,1],[1,5,2,1],[4,6,0],[5,6,1],[6,7,0],[7,8,0],[7,9,0],[8,9,1],[9,10,0],[10,1,0]]){
    nodes[0].portEdges.push({from,to,fromPort,toPort,fromCall:0,toCall:0})
    if(from!==1&&to!==1)edges.push({from,to})
  }
  return {nodes,edges,warnings:[]}
}

// Count each distinct transverse crossing once. A shared fan-out stem from
// the same source port is a junction. Turns and common endpoints do not count.
function inspectRoutes(scene){
  const vertical=[],horizontal=[],crossings=new Set()
  const {left=0,top=0}=scene,right=left+scene.width,bottom=top+scene.height
  let ink=0
  for(const n of scene.nodes){
    assert.ok(n.x>=left&&n.y>=top&&n.x+n.width<=right+.001&&n.y+n.height<=bottom+.001)
    for(const m of scene.nodes)if(n!==m)assert.ok(n.x+n.width<=m.x||m.x+m.width<=n.x||n.y+n.height<=m.y||m.y+m.height<=n.y,
      `${n.name} overlaps ${m.name}`)
  }
  for(const e of scene.links){
    let x=e.x1,y=e.a.y
    for(const [,axis,v] of e.path.matchAll(/([HV])(-?[\d.]+)/g)){
      const nx=axis==='H'?+v:x,ny=axis==='V'?+v:y
      assert.ok(nx>=left&&ny>=top&&nx<=right&&ny<=bottom,`outside ${e.path}`)
      if(x===nx&&y===ny)continue
      const x0=Math.min(x,nx),x1=Math.max(x,nx),y0=Math.min(y,ny),y1=Math.max(y,ny)
      for(const n of scene.nodes)assert.ok(x1<=n.x||x0>=n.x+n.width||y1<=n.y||y0>=n.y+n.height,`${e.path} crosses ${n.name}`)
      const list=axis==='H'?horizontal:vertical
      list.push({e,x0,x1,y0,y1});ink+=x1-x0+y1-y0;x=nx;y=ny
    }
    assert.equal(x,e.x2);assert.equal(y,e.b.y+e.b.height+3)
  }
  for(const h of horizontal)for(const v of vertical){
    if(h.e.a===v.e.a && h.e.output===v.e.output)continue
    if(v.x0>h.x0&&v.x0<h.x1&&h.y0>v.y0&&h.y0<v.y1)crossings.add(`${v.x0}/${h.y0}`)
  }
  return {crossings:crossings.size,ink:Math.round(ink),edges:scene.links.length,width:scene.width,height:scene.height}
}

// Synthetic branches use deliberately different declaration, execution and
// port orders. Tuples address a specific output slot of a multi-output stage.
function branching(inputs,stages,results){
  const root={id:1,path:'',type:'Model',inputs,outputs:results.map((_,i)=>`result${i}`),inRefs:[],outRefs:[],portEdges:[]}
  const graph={nodes:[root],edges:[],warnings:[]},expected=[]
  const ids=new Map(stages.map(([name],i)=>[name,i+2]))
  function connect(value,to,toPort){
    const [name,port=0]=Array.isArray(value)?value:[value]
    const from=ids.get(name)??1,fromPort=from===1?inputs.indexOf(name):port
    assert.ok(fromPort>=0)
    root.portEdges.push({from,fromPort,to,toPort})
    if(from===1)root.inRefs.push([fromPort,to])
    else if(to===1)root.outRefs.push([toPort,from])
    else graph.edges.push({from,to})
    expected.push([from===1?`inputs${fromPort}`:from,from===1?0:fromPort,to===1?`outputs${toPort}`:to,to===1?0:toPort])
  }
  for(const [name,sources,outputs=['features']] of stages){
    const id=ids.get(name)
    graph.nodes.push({id,parent:1,path:name,type:'Stage',inputs:sources.map((_,i)=>`input${i}`),outputs})
    sources.forEach((value,i)=>connect(value,id,i))
  }
  results.forEach((value,i)=>connect(value,1,i))
  const {record,ix}=studioSourceIndex(graph),scene=architectureLayout(record,ix)
  assert.deepEqual(scene.links.map(e=>[e.a.id,e.output,e.b.id,e.input]).sort(),expected.sort())
  for(const e of scene.links)for(const f of scene.links){
    if(e.lane==null||e.lane!==f.lane||e.b.rank<f.a.rank||f.b.rank<e.a.rank)continue
    assert.equal(e.a,f.a)
    assert.equal(e.output,f.output)
    assert.equal(e.conditional,f.conditional)
  }
  assert.deepEqual(architectureLayout(record,ix).links.map(e=>e.path),scene.links.map(e=>e.path))
  return inspectRoutes(scene)
}

function checkImprovement(t,routes,before){
  t.diagnostic(`${routes.edges} 条边，交叉 ${before.crossings} → ${routes.crossings}，总线长 ${before.ink} → ${routes.ink}`)
  assert.ok(routes.crossings<=before.crossings/2)
  assert.ok(routes.ink<before.ink*.75)
}

function visualPorts(edges){
  const last=Math.max(...edges.map(e=>e[2]))
  const root={id:1,path:'',type:'Model',inputs:['x'],outputs:['y'],inRefs:[[0,2]],outRefs:[[0,last]],
    portEdges:edges.map(([from,fromPort,to,toPort])=>({from,fromPort,to,toPort}))}
  const nodes=[root],flow={nodes:{}}
  for(let id=2;id<=last;id++){
    const inputs=['scalarTensor','enabled','tokens'],outputs=['alpha','unused','beta']
    nodes.push({id,path:`layer${id}`,type:'Stage',parent:1,inputs,outputs})
    flow.nodes[id]={inputs:[{name:inputs[0],shape:[]},{name:inputs[1],control:'bool'},{name:inputs[2],shape:[2,8]}],
      outputs:[{name:outputs[0],shape:[2,8]},{name:outputs[1],isNone:true},{name:outputs[2],shape:[]}]}
  }
  const pairs=new Map(root.portEdges.map(({from,to})=>[`${from}/${to}`,{from,to}]))
  const {record,ix}=studioSourceIndex({nodes,warnings:[],edges:[...pairs.values()]})
  const layout=()=>architectureLayout(record,ix,new Set(),undefined,1,{flow})
  const scene=layout()
  assert.deepEqual(scene.links.map(e=>e.path),layout().links.map(e=>e.path))
  assert.deepEqual(scene.links.filter(e=>!e.slot).map(e=>[e.a.id,e.output,e.b.id,e.input]),edges)
  return {scene,flow}
}

test('单列反序双边消除一次逆序，控制值、零维张量、追踪和实测均按原编号',()=>{
  const {scene,flow}=visualPorts([[2,0,3,2],[2,2,3,0]])
  const [a,b]=scene.links
  assert.ok((a.output-b.output)*(a.input-b.input)<0)
  assert.ok((a.x1-b.x1)*(a.x2-b.x2)>0)
  assert.equal(inspectRoutes(scene).crossings,0)
  const card=a.b,indices=card.slots.inputs.data
  assert.deepEqual(indices,[2,0]);assert.deepEqual(card.slots.inputs.args,[1])
  assert.deepEqual(indices.map(i=>card.call.inputs[i]),['tokens','scalarTensor'])
  const live=architectureLivePorts(card.call,'inputs',{hit:{path:card.call.m.path,kind:'enter'},enter:{tensors:[
    {path:'args[0]',shape:[]},{path:'args[2]',shape:[2,8]}]}},flow)
  assert.deepEqual(indices.map(i=>[live[i].name,live[i].value,live[i].state]),[['tokens','2×8','current'],['scalarTensor','标量','current']])
  assert.deepEqual(indices.map(i=>card.inputs[i]),['tokens · 2×8','scalarTensor · 标量'])
  assert.equal(a.x2,archPort(card,false,2))
  assert.deepEqual(a.evidence.map(e=>[e.output,e.input]),[[0,2]])
  assert.deepEqual(scene.links.filter(e=>architectureTraceLink(e,{edgeIds:new Set(['2:0/3:2'])})),[a])
})

test('回放同形张量按身份逆序接入，视觉列与精确追踪保持一致',()=>{
  const tensors=ids=>ids.map(tensorId=>({tensorId,shape:[2,4]}))
  const calls=new Map([[1,[1],[4]],[2,[1],[2,3]],[3,[3,2],[4]]].map(([id,inputs,outputs])=>[id,{
    id,parent:id===1?null:1,first:id,m:{type:'Layer',path:`stage${id}`},inputs:tensors(inputs),outputs:tensors(outputs)
  }]))
  const scene=architectureLayout({edges:[]},{calls},new Set(),new Map())
  const pair=scene.links.filter(e=>e.b.id===3).sort((a,b)=>a.x2-b.x2)
  assert.equal(inspectRoutes(scene).crossings,0)
  assert.deepEqual(pair.map(e=>[e.tensorId,e.output,e.input]),[[2,0,1],[3,1,0]])
  assert.deepEqual(pair.map(e=>architectureTraceLink(e,{edgeIds:new Set(['2:1/3:0'])})),[false,true])
})

test('跨行旁路按实际通道进入接收端，保持原输出索引',()=>{
  const {scene}=visualPorts([[2,0,3,0],[2,2,4,0],[3,0,4,2]])
  const [direct,skip,tail]=scene.links
  assert.equal(inspectRoutes(scene).crossings,0)
  assert.ok(skip.lane<direct.x2&&skip.x1<direct.x1&&skip.x2<tail.x2)
  assert.deepEqual(skip.a.slots.outputs.data,[2,0])
  assert.equal(skip.a.call.outputs[skip.output],'beta')
})

test('多支路拖过相邻卡片后重排两端视觉列，静止支路重新接线且自动场景不变',()=>{
  const {scene}=visualPorts([[2,0,3,0],[2,2,4,0],[3,0,5,2],[4,0,5,0]])
  const original=structuredClone(scene.nodes.map(n=>n.slots))
  const [left,right]=[3,4].map(id=>scene.positions.get(id).node).sort((a,b)=>a.x-b.x)
  const moved=studioArrangeScene(scene,new Map([[`call:${left.id}`,[right.x+right.width+36-left.x,0]]]),archPort)
  assert.equal(moved.collision,false)
  for(const view of [scene,moved]){
    assert.equal(inspectRoutes(view).crossings,0)
    for(const [i,e] of view.links.entries()){
      assert.equal(e.x1,archPort(e.a,true,e.output));assert.equal(e.x2,archPort(e.b,false,e.input))
      assert.equal(e.evidence,scene.links[i].evidence)
    }
  }
  for(const [id,field] of [[2,'outputs'],[5,'inputs']])assert.deepEqual(moved.positions.get(id).node.slots[field].data,
    [...scene.positions.get(id).node.slots[field].data].reverse())
  assert.deepEqual(scene.nodes.map(n=>n.slots),original)
})

test('六路入口与三路相加，同一行的两路外部输入就近接入双端口嵌入层',t=>{
  const root={id:1,path:'',type:'Forecast',inputs:['history','environment','land','grid','clock','auxiliary'],
    outputs:['product','class'],inRefs:[[0,2],[1,5],[2,3],[3,5],[4,4]],outRefs:[[0,9],[1,10]],portEdges:[]}
  const graph={nodes:[root],edges:[],warnings:[]}
  for(const [path,type,inputs] of [
    ['local','Conv2d'],['static','Conv2d'],['time','Sequential'],['env','CubeEmbed',['coarse','grid']],
    ['blocks','ModuleList',['x','condition']],['norm','RMSNorm'],['decode','Sequential'],['predict','Conv2d'],['classify','Conv2d']
  ])graph.nodes.push({id:graph.nodes.length+1,parent:1,path,type,inputs:inputs||['input'],outputs:['output']})
  graph.nodes[5].layers=2
  graph.nodes[5].derivedPorts={routing:{merges:[{index:0,count:3,operation:'add'}]}}
  for(const [from,to,fromPort=0,toPort=0] of [[1,2],[1,5,1],[1,3,2],[1,5,3,1],[1,4,4],
    [2,6],[3,6],[4,6,0,1],[5,6],[6,7],[7,8],[8,9],[8,10],[9,1],[10,1,0,1]]){
    root.portEdges.push({from,to,fromPort,toPort})
    if(from!==1&&to!==1)graph.edges.push({from,to})
  }
  const shapes=[[1,3,3,32,32],[1,3,70,8,8],[1,32,32],[1,32,32,2],[1,4]]
  const features=[1,32,32,32],inputs=[shapes,[[1,9,32,32]],[[1,1,32,32]],[[1,4]],[shapes[1],shapes[3]],[features,[1,32]]]
  const flow={nodes:Object.fromEntries(graph.nodes.map(n=>[n.id,{
    inputs:n.inputs.map((name,i)=>n===root&&i===5?{name,control:'bool'}:{name,shape:inputs[n.id-1]?.[i]||features}),
    outputs:n.outputs.map(name=>({name,shape:n.id===4?[1,32]:features}))
  }]))}
  const {record,ix}=studioSourceIndex(graph)
  // Baselines from 0.12.0 for specific dimensions, names only and inferred ports.
  for(const [variant,crossings,ink,width] of [[flow,3,2995,1311.5],[undefined,1,2574,1066.5],[studioShapeFlow(graph),1,2606,1176.5]]){
    const s=architectureLayout(record,ix,new Set(),undefined,null,{flow:variant})
    const routes=inspectRoutes(s)
    t.diagnostic(`${routes.edges} 条边，交叉 ${crossings} → ${routes.crossings}，总线长 ${ink} → ${routes.ink}，宽度 ${width} → ${routes.width}`)
    assert.equal(routes.edges,15)
    assert.equal(routes.crossings,0)
    assert.ok(routes.ink<ink && routes.width<=width)
    assert.equal(s.links.some(e=>e.a.id==='inputs5'),false)
    assert.deepEqual(s.links.filter(e=>e.b.id===5).map(e=>[e.a.port,e.input]),[[1,0],[3,1]])
    assert.ok(s.positions.get(6).node.details.some(text=>text.includes('3 路相加')))
    assert.deepEqual(s.links.filter(e=>e.b.id===6&&e.input===0).map(e=>e.a.id).sort(),[2,3,5])
    assert.deepEqual(s.links.filter(e=>e.b.id===6&&e.input===1).map(e=>e.a.id),[4])
  }
})

test('共享入口的五个独立分支并排，宽卡汇合和控制旁路不交叉',()=>{
  for(const order of ['AEBCDFGH','DCBEAHGF'])for(const joined of [true,false])for(const shared of [true,false]){
    const id=name=>order.indexOf(name)+2
    const root={id:1,path:'',type:'Net',inputs:['x','step','site','aux','enabled'],outputs:['result'],inRefs:[],outRefs:[[0,id('H')]],portEdges:[]}
    const graph={nodes:[root],edges:[],warnings:[]},flow={nodes:{}}
    for(const name of order)graph.nodes.push({id:id(name),parent:1,path:order[0]==='A'?name:`module_${id(name)}_renamed`,type:'Stage',
      inputs:name==='F'?['main','features','time_embedding','site','extra']:name==='G'?['value','skip','time','enabled']:['x'],
      outputs:name==='F'?['value','state']:['output']})
    for(const n of graph.nodes)flow.nodes[n.id]={inputs:n.inputs.map(name=>name==='enabled'?{name,control:'bool'}:{name,shape:[2,32,64,64]})}
    for(const [port,name,toPort=0] of [[0,'A'],[0,'B'],[1,'C'],[2,'D'],[3,'E'],[4,'G',3]]){
      root.inRefs.push([port,id(name)])
      root.portEdges.push({from:1,fromPort:port,to:id(name),toPort})
    }
    for(const [src,dst,toPort] of [['A','F',0],['E','F',1],['C','F',2],['D','F',shared?2:3],['C','G',2],['B','G',1],['G','H',0]]){
      const from=id(src),to=id(dst)
      graph.edges.push({from,to});root.portEdges.push({from,to,fromPort:0,toPort})
    }
    if(joined){
      graph.edges.push({from:id('F'),to:id('G')})
      root.portEdges.push({from:id('F'),fromPort:1,to:id('G'),toPort:0})
    }
    root.portEdges.push({from:id('H'),fromPort:0,to:1,toPort:0})
    const {record,ix}=studioSourceIndex(graph)
    const expected=root.portEdges.map(e=>[e.from===1?`inputs${e.fromPort}`:e.from,e.from===1?0:e.fromPort,
      e.to===1?'outputs0':e.to,e.toPort]).sort()
    for(const variant of [flow,undefined]){
      const scene=architectureLayout(record,ix,new Set(),undefined,null,{flow:variant})
      const label=`${order}, joined=${joined}, shared=${shared}, shapes=${!!variant}`
      assert.equal(inspectRoutes(scene).crossings,0,label)
      assert.deepEqual(studioLayoutConflicts(scene),{crossings:0,contacts:0},label)
      assert.deepEqual([...'ABCDE'].map(k=>scene.positions.get(id(k)).node.rank),[1,1,1,1,1],label)
      assert.ok(scene.links.every(e=>e.a.y>e.b.y+e.b.height),label)
      assert.deepEqual(scene.links.map(e=>[e.a.id,e.output,e.b.id,e.input]).sort(),expected)
      assert.deepEqual(scene.positions.get(id('F')).node.details,[])
      if(variant)assert.deepEqual(scene.positions.get(id('G')).node.slots.inputs.pins,[3])
    }
  }
})

test('三对三全连接的非平面图保留所有依赖和不可避免的交叉',()=>{
  const routes=branching(['x','y','z'],[
    ['a',['x']],['b',['y']],['c',['z']],
    ['p',['a','b','c']],['q',['a','b','c']],['r',['a','b','c']]
  ],['p','q','r'])
  assert.equal(routes.edges,15)
  assert.ok(routes.crossings>0)
})

test('图像主干、时间和条件嵌入逐层注入，保留双输出端口及长分支',t=>{
  const routes=branching(['image','step','mask','context'],[
    ['time_embed',['step']],['context_embed',['context']],['patch_embed',['image']],
    ['condition',['context_embed','time_embed'],['scale','shift']],['stem',['patch_embed','mask']],
    ['first',['stem',['condition',1]]],['second',['first',['condition',0],'context_embed']],
    ['third',['second',['condition',1]]],['head',['third','stem',['condition',0]]]
  ],['head'])
  checkImprovement(t,routes,{crossings:13,ink:7147})
})

test('多尺度双流编码、瓶颈和反向跳连的线长与交叉数量',t=>{
  const routes=branching(['signal','context','position_input'],[
    ['right',['context']],['left',['signal']],['position',['position_input']],
    ['left_down',['left']],['right_down',['right']],['fusion',['left_down','position','right_down']],
    ['latent',['fusion']],['right_up',['latent','right_down']],['left_up',['left_down','latent']],
    ['project_right',['right_up','right']],['project_left',['left','left_up']],
    ['merge',['project_left','project_right']]
  ],['merge','latent'])
  checkImprovement(t,routes,{crossings:8,ink:7142})
})

test('超出精排范围的多分支帧仍保留全部节点和跳连',t=>{
  const root={id:1,type:'Net',path:'',inputs:['a','b','c'],outputs:['out'],inRefs:[[0,2],[1,3],[2,4]],outRefs:[[0,601]]}
  const graph={nodes:[root],edges:[],warnings:[]}
  for(let id=2;id<=601;id++){
    graph.nodes.push({id,parent:1,type:'Layer',path:`branch${id%3}.block${id}`})
    if(id>=5)graph.edges.push({from:id-3,to:id})
    if(id>12&&id%4===0)graph.edges.push({from:id-11,to:id})
  }
  const {record,ix}=studioSourceIndex(graph),start=performance.now()
  const scene=architectureLayout(record,ix)
  t.diagnostic(`600 张卡片，${scene.links.length} 条边，布局 ${(performance.now()-start).toFixed(1)} 毫秒`)
  assert.equal(scene.positions.size,600)
  assert.equal(scene.links.length,graph.edges.length+4)
  for(const e of scene.links)assert.doesNotMatch(e.path,/NaN|undefined|Infinity/)
})

function recorded(){
  const record=JSON.parse(readFileSync(new URL('../verification/stacked/demo.json',import.meta.url),'utf8'))
  const calls=new Map(), modules=new Map(record.modules.map(m=>[m.id,{...m,instances:[]}]))
  record.events.forEach((e,first)=>{
    if(!calls.has(e.callId)){
      const m=modules.get(e.moduleId),c={id:e.callId,m,parent:e.parentCallId,first}
      calls.set(e.callId,c);m.instances.push(c)
    }
    Object.assign(calls.get(e.callId),e)
  })
  const id=[...calls.values()].find(c=>c.m.path==='decoder.layers.0').id
  return {record,ix:{calls,modules},id}
}

test('解码层的两路输入、残差与逐槽 Q/K/V 连线',()=>{
  const graph=block(),{record,ix}=studioSourceIndex(graph),flow=studioShapeFlow(graph)
  for(const opened of [new Set(),new Set([2,5])]){
    const s=architectureLayout(record,ix,opened,undefined,1,{flow})
    const routes=inspectRoutes(s)
    assert.equal(routes.edges,17)
    assert.equal(routes.crossings,0)
    assert.ok(routes.ink<(opened.size?8032:5316)*.75)
    const first=s.nodes.find(n=>n.id==='inputs0'),second=s.nodes.find(n=>n.id==='inputs1')
    assert.equal(second.rank,s.positions.get(5).node.rank-1)
    assert.ok(second.y<first.y&&second.x>s.positions.get(4).node.x+s.positions.get(4).node.width)
    const fan=s.links.filter(e=>e.a===first&&e.b.id===2)
    assert.equal(new Set(fan.map(e=>e.path.split('H')[0])).size,1)
    assert.equal(new Set(fan.map(e=>e.x2)).size,3)
    assert.equal(fan.flatMap(e=>e.forks||[]).length,2)
    const residuals=s.links.filter(e=>e.lane!=null)
    assert.equal(residuals.length,3);assert.equal(new Set(residuals.map(e=>e.lane)).size,1)
    assert.ok(residuals.every(e=>e.lane<e.b.x))
    const memory=traceStudioInput(record,ix,1,1,undefined,flow)
    const pair=s.links.filter(e=>e.b.id===5&&architectureTraceLink(e,memory))
    assert.deepEqual(pair.map(e=>e.input),[1,2])
    assert.equal(new Set(pair.map(e=>e.x2)).size,2)
  }
})

test('既有真实调用按张量身份保留解码器输入与输出',()=>{
  const {record,ix,id}=recorded()
  const s=architectureLayout(record,ix,new Set(),undefined,id)
  const routes=inspectRoutes(s)
  assert.equal(routes.edges,17);assert.equal(routes.crossings,0);assert.ok(routes.ink<5263*.75)
  assert.equal(s.links.filter(e=>e.a.id==='inputs1').length,2)
  for(const ids of [[],[2],[2,33]]){
    const frame=architectureLayout(record,ix,new Set(ids))
    assert.equal(inspectRoutes(frame).crossings,0)
  }
})

test('导出图册和平台使用相同的端口位置、分叉与连接',()=>{
  const graph=block(),{record,ix}=studioSourceIndex(graph),flow=studioShapeFlow(graph)
  const layout=architectureLayout(record,ix,new Set(),undefined,1,{flow})
  const html=renderStudioAtlas([graph])
  const [model]=JSON.parse(html.match(/const graphs=(.+);\n/)[1])
  const page=model.pages[1].html
  for(const e of layout.links)assert.ok(page.includes(`d="${e.path}"`),e.path)
  assert.equal((page.match(/<circle /g)||[]).length,layout.links.flatMap(e=>e.forks||[]).length)
})

test('逆序的多输入按接收端口就位，保留参数顺序、编号和条件',()=>{
  const root={id:1,path:'',type:'Net',inputs:['a','b','c','d'],outputs:['out'],
    inRefs:[[0,2],[1,2],[2,2],[3,2]],conditionalInRefs:[[2,2]],outRefs:[[0,2]],
    portEdges:[3,1,2,0].map((toPort,fromPort)=>({from:1,to:2,fromPort,toPort}))}
  const graph={nodes:[root,{id:2,parent:1,path:'merge',type:'Merge',inputs:['d','b','c','a'],outputs:['out']}],edges:[],warnings:[]}
  const {record,ix}=studioSourceIndex(graph),s=architectureLayout(record,ix)
  assert.equal(inspectRoutes(s).crossings,0)
  assert.deepEqual(s.nodes.slice(0,4).map(n=>n.port),[0,1,2,3])
  assert.deepEqual(s.nodes.slice(0,4).sort((a,b)=>a.x-b.x).map(n=>n.port),[3,1,2,0])
  assert.equal(s.links.filter(e=>e.conditional).length,1)
})

test('缺少多输出来源端口时不画同源分叉点',()=>{
  const graph={nodes:[{id:1,path:'',type:'Net',inputs:['x'],inRefs:[[0,2]]},
    {id:2,parent:1,path:'split',type:'Split',outputs:['a','b']},
    {id:3,parent:1,path:'left',type:'Branch'},{id:4,parent:1,path:'right',type:'Branch'}],
    edges:[{from:2,to:3},{from:2,to:4}],warnings:[]}
  const {record,ix}=studioSourceIndex(graph),s=architectureLayout(record,ix)
  const split=s.links.filter(e=>e.a.id===2)
  assert.equal(split.length,2);assert.ok(split.every(e=>!e.forks))
  assert.equal(new Set(split.map(e=>e.track)).size,2)
})

test('交错跳连、同位输出和循环不穿过卡片或越出画布',()=>{
  for(let seed=0;seed<40;seed++){
    const root={id:1,parent:null,path:'',type:'Mixed',inputs:['x','s','w','mask','t'],outputs:['a','b','c'],inRefs:[],outRefs:[[0,17],[1,13],[2,9]],portEdges:[]}
    const graph={nodes:[root],edges:[],warnings:[]}
    for(let i=2;i<=17;i++){
      graph.nodes.push({id:i,parent:1,path:`layer${i}`,type:'Stage',inputs:['x','condition','extra'],outputs:['out']})
      if(i>2&&i%5!==seed%5)graph.edges.push({from:i-1,to:i})
      if(i>4)graph.edges.push({from:i-3,to:i})
      if(i>7&&i%2===0)graph.edges.push({from:i-6,to:i})
    }
    for(let i=0;i<5;i++){
      const to=i===0?2:2+(seed*7+i*3)%13
      root.inRefs.push([i,to]);root.portEdges.push({from:1,fromPort:i,to,toPort:i%3})
    }
    if(seed%2)graph.edges.push({from:17,to:2})
    const {record,ix}=studioSourceIndex(graph),s=architectureLayout(record,ix)
    inspectRoutes(s)
    assert.equal(s.links.length,graph.edges.length+8)
  }
})
