import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {architectureLayout,architectureTraceLink} from '../client/architecture.mjs'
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
  let ink=0
  for(const n of scene.nodes){
    assert.ok(n.x>=0&&n.y>=0&&n.x+n.width<=scene.width+.001&&n.y+n.height<=scene.height+.001)
    for(const m of scene.nodes)if(n!==m)assert.ok(n.x+n.width<=m.x||m.x+m.width<=n.x||n.y+n.height<=m.y||m.y+m.height<=n.y,
      `${n.name} overlaps ${m.name}`)
  }
  for(const e of scene.links){
    let x=e.x1,y=e.a.y
    for(const [,axis,v] of e.path.matchAll(/([HV])(-?[\d.]+)/g)){
      const nx=axis==='H'?+v:x,ny=axis==='V'?+v:y
      assert.ok(nx>=0&&ny>=0&&nx<=scene.width&&ny<=scene.height,`outside ${e.path}`)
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
