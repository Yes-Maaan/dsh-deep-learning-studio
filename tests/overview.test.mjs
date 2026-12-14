import test from 'node:test'
import assert from 'node:assert/strict'
import {studioOverview as overview,studioOverviewSvg as render} from '../plugin/core/overview.js'

function model(){
  const nodes=[
    {id:1,type:'Model',parent:null,inputs:['data','clock'],outputs:['prediction'],
      signature:{inputs:[{name:'data',shape:['B',8]},{name:'clock',recommendedShape:['B',4],optional:true}]},
      inRefs:[[0,3],[1,2]],conditionalInRefs:[[1,2]],outRefs:[[0,6]],
      portEdges:[{from:1,fromPort:0,to:3},{from:4,to:5},{from:6,to:1}]},
    {id:2,type:'Linear',path:'clock_projection',parent:1},
    {id:3,type:'Conv',path:'input_projection',parent:1},
    {id:4,type:'ModuleList',path:'encoder_blocks',parent:1},
    {id:5,type:'ModuleList',path:'decoder_blocks',parent:1},
    {id:6,type:'Linear',path:'head',parent:1}
  ]
  const edges=[{from:3,to:4},{from:2,to:4},{from:2,to:5,conditional:true},{from:4,to:5},{from:5,to:6}]
  for(const [parent,size] of [[4,12],[5,8]])for(let i=0;i<size;i++){
    const id=nodes.length+1,path=nodes[parent-1].path+'.'+i
    nodes.push({id,parent,path,type:'Block',inputs:['x','cond'],inRefs:[[0,id+1],[1,id+2]],outRefs:[[0,id+2]]},
      {id:id+1,parent:id,path:path+'.norm',type:'Norm'},{id:id+2,parent:id,path:path+'.attn',type:'Attention'})
    edges.push({from:id+1,to:id+2})
    if(i)edges.push({from:id-3,to:id})
  }
  return {name:'Demo',nodes,edges}
}

test('direct evidence only, one edge per pair and one indexed group per layer stack',()=>{
  const g=model(), before=structuredClone(g), scene=overview(g,1)
  assert.deepEqual(g,before)
  assert.equal(scene.nodes.length,8)
  assert.deepEqual(scene.nodes.map(n=>n.count).filter(n=>n>1),[12,8])
  assert.deepEqual(scene.edges.map(e=>[e.from,e.to]),[[3,4],[2,4],[2,5],[4,5],[5,6],['input-0',3],['input-1',2],[6,'output-0']])
  assert.ok(scene.nodes.find(n=>n.id===6).output)
  assert.ok(scene.edges.find(e=>e.from==='input-1').conditional)
  assert.ok(scene.edges.find(e=>e.from===2&&e.to===5).hidden)
  const selected=overview(g,1,undefined,{selectedId:2})
  assert.ok(selected.edges.find(e=>e.from===2&&e.to===5).points)
  assert.match(render(scene),/推荐 \[B,4\]/)
  assert.match(render(scene),/data-port="0"/)
  const group=overview(g,4,undefined,{selectedId:10})
  assert.equal(group.nodes.length,3)
  assert.equal(group.nodes[1].members.length,12)
  assert.equal(group.nodes[1].id,10)
  assert.match(render(group),/data-id="10"/)
  const block=overview(g,10)
  assert.deepEqual(block.nodes.map(n=>n.id),['input-0','input-1',11,12,'output-0'])
  assert.deepEqual(block.edges.map(e=>[e.from,e.to]),[[11,12],['input-0',11],['input-1',12],[12,'output-0']])
  assert.equal(overview(g,11).nodes[1].id,11)
})

test('two indexed wrappers with different internals remain separate groups',()=>{
  const g=model()
  g.nodes.find(n=>n.id===11).type='Projection'
  const s=overview(g,4)
  assert.deepEqual(s.nodes.filter(n=>n.kind==='module').map(n=>n.members.length),[1,1,10])
  assert.deepEqual(s.edges.map(e=>[e.from,e.to]),[[7,10],[10,13]])
})

test('unknown, parallel and cyclic dependencies do not create a linear chain',()=>{
  const g=model(); g.nodes[0]={id:1,type:'Root'};g.edges=[]
  assert.equal(overview(g,1).edges.length,0)
  g.edges=[{from:2,to:3},{from:3,to:2},{from:3,to:4}]
  const s=overview(g,1)
  assert.equal(s.edges.length,3)
  assert.ok(s.edges.every(e=>e.hidden))
  assert.match(render(s),/另接/)
  const multi=overview({nodes:[{id:4,type:'A'},{id:5,type:'B',parent:0}]},0)
  assert.deepEqual(multi.nodes.map(n=>n.id),[4,5])
})

test('topic preserves local ids, Chinese titles and supplied axes, even for repeated steps',()=>{
  const g=model();g.nodes[1].type='条件融合 (A + B) × 2';g.nodes[1].inputs=['[B,H,W,79]'];g.nodes[1].outputs=['未知']
  const html=render(overview(g,1,undefined,{topic:true}))
  assert.ok(html.includes('条件融合 (A + B) × 2'))
  assert.ok(html.includes('[B,H,W,79]'))
  assert.match(html,/对话补充 · 非实测/)
  assert.doesNotMatch(html,/未知/)
  assert.match(html,/data-port=/);assert.match(html,/data-output=/)
  assert.equal(overview(g,4,undefined,{topic:true}).nodes.filter(n=>n.kind==='module').length,12)
})

test('measured calls keep individual identities and never inherit suggested dimensions',()=>{
  const g=model(),options={measured:true},flow={nodes:{1:{inputs:[{shape:[1,8],evidence:'measured'}]}}}
  const s=overview(g,1,flow,options)
  assert.equal(s.nodes[0].detail,'[1,8]')
  assert.equal(s.nodes[1].detail,'未采集形状')
  assert.ok(!render(s).includes('非实测'))
  assert.equal(overview(g,4,flow,options).nodes.filter(n=>n.kind==='module').length,12)
  const recommended=overview(g,1,{nodes:{1:{inputs:[{shape:[1,8],evidence:'given'},{shape:['N',4],evidence:'recommended'}]}}})
  assert.deepEqual(recommended.nodes.slice(0,2).map(n=>n.detail),['[1,8]','推荐 [N,4]'])
  g.nodes[0].signature.inputs[1].recommendedDtype='float32'
  assert.equal(overview(g,1).nodes[1].detail,'推荐 [B,4] · float32')
  assert.equal(overview(g,1,{nodes:{1:{inputs:[{}, {isNone:true}]}}}).nodes[1].detail,'None')
})

test('standalone functions encode HTML and SVG context, including untrusted attributes',()=>{
  const g=model(),bad='\"><script>x()</script><image href="bad"/>'
  g.nodes[0].type=bad;g.nodes[1].path=bad;g.nodes[2].id=bad
  const standalone=Function(`return [${overview},${render}]`)()
  const svg=standalone[1](standalone[0](g,1))
  assert.doesNotMatch(svg,/<script|<image|<\/script|NaN|Infinity/)
  assert.match(svg,/&lt;script&gt;/)
  assert.match(svg,/tabindex="0"/)
})

test('独立输入和输出块保留多个分支、条件和有证据的形状',()=>{
  const g=model(),root=g.nodes[0]
  root.outputs=['regression','class_logits'];root.outRefs=[[0,6],[1,5]];root.conditionalOutRefs=[[1,5]]
  const f={nodes:{1:{outputs:[{shape:['B',3,'H','W']},{shape:['B',11,'H','W']}]}}}
  const s=overview(g,1,f,{selectedOutput:1})
  const outputs=s.nodes.filter(n=>n.kind==='output')
  assert.deepEqual(outputs.map(n=>n.label),['regression','class_logits'])
  assert.deepEqual(outputs.map(n=>n.detail),['[B,3,H,W]','[B,11,H,W]'])
  assert.ok(outputs[1].conditional && outputs[1].selected)
  assert.ok(s.edges.some(e=>e.to==='output-1'&&e.from===5&&e.conditional&&e.active))
  assert.ok(s.edges.some(e=>e.to==='output-0'&&e.from===6))
  for(const key of ['输入数据','输出数据','data-output="1"','data-port="0"'])assert.ok(render(s).includes(key))
})

test('专题的独立数据块采用名称和明确的输入尺寸，不用首算子的输出冒充输入',()=>{
  const root={id:1,type:'Topic',parent:null}
  const g={nodes:[root,{id:2,type:'分块',parent:1,inputs:['[B,3,H,W]'],outputs:['[B,L,8]'],inputLabel:'图像'},
    {id:3,type:'预测',parent:1,inputs:['[B,L,8]'],outputs:['[B,10]'],outputLabel:'分类分数'}],edges:[{from:2,to:3}]}
  const s=overview(g,1,null,{topic:true})
  assert.deepEqual(s.nodes.map(n=>n.kind),['input','module','module','output'])
  assert.equal(s.nodes[0].detail,'[B,3,H,W]');assert.equal(s.nodes.at(-1).detail,'[B,10]')
  assert.match(render(s),/图像/);assert.match(render(s),/分类分数/)
  g.nodes[1].inputs=['未知'];assert.equal(overview(g,1,null,{topic:true}).nodes[0].detail,'维度待核对')
})

test('desktop and compact bands contain every card and route without overlap',()=>{
  const graph=model()
  for(const width of [320,450,680,1120,1440])for(const id of [1,4,7]){
    const s=overview(graph,id,null,{width,selectedId:2})
    assert.ok(s.width<=width)
    for(const a of s.nodes){
      assert.ok(a.x>=0&&a.y>=0&&a.x+a.width<=s.width&&a.y+a.height<=s.height)
      for(const b of s.nodes)if(a!==b)assert.ok(Math.abs(a.x-b.x)>=a.width||Math.abs(a.y-b.y)>=a.height)
    }
    for(const e of s.edges)for(const [x,y] of e.points||[])assert.ok(x>=0&&x<=s.width&&y>=0&&y<=s.height)
  }
})
