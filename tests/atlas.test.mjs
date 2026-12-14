import test from 'node:test'
import assert from 'node:assert/strict'
import {Script} from 'node:vm'
import {buildAtlas} from '../scripts/build-atlas.mjs'
import {renderStudioAtlas} from '../plugin/host/atlas.js'
import {studioOverview,studioOverviewSvg} from '../plugin/core/overview.js'
import {studioShapeFlow} from '../plugin/core/shape-flow.js'

function decode(html){
  assert.match(html,/^<!doctype html>/)
  assert.match(html,/default-src 'none'/)
  assert.doesNotMatch(html,/\s(?:src|href)=|\bfetch\(/)
  const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/gi)]
  assert.equal(scripts.length,1)
  const js=scripts[0][1]
  new Script(js)
  return JSON.parse(/^const graphs=(.*);\n/.exec(js)[1])
}

function reachable({nodes,rootId,pages}){
  const found=new Set(), opened=new Set([rootId])
  if(rootId)found.add(rootId)
  for(const id of opened){
    const {width,height,html}=pages[id]
    assert.ok(width>0&&height>0)
    assert.doesNotMatch(html,/NaN|Infinity|undefined/)
    for(const [,key] of html.matchAll(/data-id="(\d+)"/g)){
      found.add(+key)
      if(pages[key])opened.add(+key)
    }
  }
  assert.deepEqual(found,new Set(nodes.map(n=>n.id)))
  assert.deepEqual(opened,new Set(Object.keys(pages).map(Number)))
  for(const n of nodes)assert.ok(pages[n.id]||pages[n.parent??rootId])
}

function checkOverviews(model){
  assert.deepEqual(Object.keys(model.overviews),Object.keys(model.pages))
  for(const {width,height,html} of Object.values(model.overviews)){
    assert.ok(Number.isFinite(width+height)&&width>0&&height>0)
    assert.ok(html.includes(`width="${width}"`)&&html.includes(`height="${height}"`))
    assert.match(html,/^<svg [^>]*xmlns="http:\/\/www.w3.org\/2000\/svg"[^>]*>/)
    assert.match(html,/viewBox="[^"]+"/)
    assert.doesNotMatch(html,/NaN|Infinity|undefined|<script|<foreignObject|<image|\s(?:on\w+|src|href)=/i)
    for(const [,id] of html.matchAll(/data-id="(\d+)"/g))assert.ok(model.nodes.some(n=>n.id===Number(id)))
  }
}

function branch(){
  return {name:'Net [tiny]',file:'src/net.py',line:8,nodes:[
    {id:1,path:'',type:'Net',parent:null,inputs:['x','mask'],outputs:['result'],inRefs:[[0,2],[1,3]],outRefs:[[0,4]]},
    {id:2,path:'encoder',type:'Encoder',parent:1,inRefs:[[0,5]],outRefs:[[0,6]]},
    {id:3,path:'skip',type:'Identity',parent:1,conditional:true},
    {id:4,path:'merge',type:'Linear',parent:1,source:{file:'src/model.py',line:12}},
    {id:5,path:'encoder.0',type:'MultiheadAttention',operator:{kind:'MultiheadAttention',numHeads:4},parent:2},
    {id:6,path:'encoder.1',type:'ReLU',parent:2}
  ],edges:[{from:5,to:6},{from:6,to:4},{from:3,to:4,conditional:true}]}
}

test('图册与客户端共享同版布局，构建检查不改文件',async()=>{
  await buildAtlas({check:true})
})

test('双输入分支、嵌套模块和条件依赖均能从入口到达，导出无副作用',()=>{
  const graph=branch(), before=structuredClone(graph)
  const html=renderStudioAtlas([graph])
  assert.deepEqual(graph,before)
  assert.equal(renderStudioAtlas([graph]),html)
  const [model]=decode(html)
  reachable(model)
  checkOverviews(model)
  const flow=studioShapeFlow(graph,[])
  for(const id of [1,2])assert.equal(model.overviews[id].html,studioOverviewSvg(studioOverview(graph,id,flow)))
  assert.equal(model.name,graph.name)
  assert.deepEqual(model.entry,{file:graph.file,line:graph.line})
  assert.equal(model.rootId,1)
  assert.deepEqual(model.nodes[3].source,graph.nodes[3].source)
  assert.deepEqual(model.warnings,[])
  assert.equal(model.pages[1].html.match(/class="wire/g).length,5)
  assert.match(model.pages[1].html,/wire conditional/)
  assert.match(model.pages[1].html,/data-from="inputs0" data-to="2"/)
  assert.match(model.pages[1].html,/data-from="4" data-to="outputs0"/)
  assert.match(model.pages[1].html,/data-output="0" data-key="outputs0"/)
  assert.match(model.pages[1].html,/id="arrow-lit"/)
  assert.match(html,/selectDetail\(port!=null/)
  assert.match(model.pages[2].html,/4 头/)
  assert.equal(model.pages[2].html.match(/class="wire/g).length,3)
})

test('多入口保留未知边界、顶层单算子和顶层层组，无证据时不补线',()=>{
  const grouped=branch()
  grouped.nodes[0].layers=3
  grouped.name='Net [large] (cfg · src/net.py)'
  const models=decode(renderStudioAtlas([
    {nodes:[{id:9,path:'',type:'Unknown'}]},
    {nodes:[{id:1,path:'',type:'Linear',operator:{kind:'Linear',inFeatures:8,outFeatures:3}}]},grouped
  ]))
  models.forEach(reachable)
  models.forEach(checkOverviews)
  assert.equal(models[0].rootId,9)
  assert.match(models[0].pages[9].html,/未知/)
  assert.doesNotMatch(models[0].pages[9].html,/class="wire/)
  assert.match(models[1].pages[1].html,/…×8/)
  assert.match(models[1].pages[1].html,/…×3/)
  assert.equal(models[2].rootId,0)
  assert.equal(models[2].name,grouped.name)
  assert.match(models[2].pages[0].html,/3 层/)
})

test('离线重绘只依赖内嵌布局及受限端口证据，选择次要依赖与平台一致',()=>{
  const graph=branch()
  graph.nodes[0].portEdges=[{from:1,fromPort:1,to:4,toPort:0,conditional:true,debug:'PRIVATE_EDGE'}]
  const html=renderStudioAtlas([graph]),[model]=decode(html)
  assert.doesNotMatch(html,/PRIVATE_EDGE/)
  const source=html.match(/<script>[\s\S]*?\n(function studioOverview\([\s\S]*?)\nconst el=id=>/)[1]
  // Only the two trusted pure functions, without the document or the event handlers.
  const render=new Script(`${source}\n(g,flow,options)=>studioOverviewSvg(studioOverview(g,1,flow,options))`).runInNewContext()
  const offline={name:model.name,signature:model.signature,edges:model.edges,nodes:model.nodes.map(n=>({...n,...model.boundaries[n.id]}))}
  for(const options of [{selectedId:4},{selectedPort:1}]){
    const actual=render(offline,model.flow,options)
    assert.equal(actual,studioOverviewSvg(studioOverview(graph,1,studioShapeFlow(graph),options)))
    assert.notEqual(actual,model.overviews[1].html)
  }
})

test('顶层多头注意力补齐声明端口，保留已有输入名且不虚构证据',()=>{
  const models=decode(renderStudioAtlas([[],['tokens']].map(inputs=>({nodes:[{
    id:1,type:'MultiheadAttention',path:'',operator:{kind:'MultiheadAttention',numHeads:4},inputs
  }]}))))
  for(const [i,model] of models.entries()){
    reachable(model)
    const svg=model.pages[1].html
    assert.match(svg,i?/>tokens</:/>query</)
    assert.match(svg,/>key</)
    assert.match(svg,/>value</)
    assert.equal(model.nodes[0].inputs.length,i)
    assert.doesNotMatch(svg,/class="wire/)
  }
})

test('仅嵌入结构字段，隔离脚本闭合符、文件正文、凭据和绝对路径',()=>{
  const g=branch(), payload='</script><script>alert("injected")</script>&\u2028\u2029'
  const raw='def private_model(x): return x'
  g.name=payload
  g.file='/unsafe_data/net.py'
  g.files={'src/model.py':raw}
  g.warnings=[payload,raw]
  g.edges[0].secret='unsafe_data'
  g.nodes[0].inputs=[payload,'sk-unsafe_data']
  g.nodes[0].outputs=[raw]
  Object.assign(g.nodes[1],{type:payload,path:payload,external:payload,layers:payload,layerNumber:payload})
  Object.assign(g.nodes[2],{source:{file:'C:\\unsafe_data\\file.py',line:3},site:{file:'../unsafe_data.py',line:3},code:raw})
  Object.assign(g.nodes[3].source,{text:raw,key:'unsafe_data'})
  Object.assign(g.nodes[4].operator,{bias:raw,numHeads:payload,apiKey:'unsafe_data'})
  const html=renderStudioAtlas([g])
  assert.doesNotMatch(html,/injected|private_model|unsafe_data|\u2028|\u2029/)
  const [model]=decode(html)
  reachable(model)
  checkOverviews(model)
  assert.deepEqual(model.nodes[3].source,{file:'src/model.py',line:12})
  assert.ok(model.warnings.length)
})

test('大量重复层保留每个模块入口，跨容器依赖不丢失',()=>{
  const nodes=[{id:1,type:'Stack',path:'',parent:null}]
  const edges=[]
  for(let i=0;i<128;i++){
    const id=2+i*2
    nodes.push({id,type:'Block',path:`layers.${i}`,parent:1})
    nodes.push({id:id+1,type:'Linear',path:`layers.${i}.proj`,parent:id})
    if(i)edges.push({from:id-1,to:id+1})
  }
  const [model]=decode(renderStudioAtlas([{name:'Stack',nodes,edges}]))
  reachable(model)
  checkOverviews(model)
  assert.equal(Object.keys(model.pages).length,129)
  assert.equal(model.pages[1].html.match(/class="wire/g).length,127)
  assert.deepEqual(model.warnings,[])
})

test('拒绝重复或恶意 ID、无效边与循环父级，允许模型数据流回路',()=>{
  assert.throws(()=>renderStudioAtlas([]),/模型/)
  assert.throws(()=>renderStudioAtlas([{nodes:[]}]),/节点/)
  for(const id of [1,'2" onclick="alert(1)',0]){
    const g=branch();g.nodes[1].id=id
    assert.throws(()=>renderStudioAtlas([g]),/编号/)
  }
  const g=branch();g.nodes[0].parent=2
  assert.throws(()=>renderStudioAtlas([g]),/循环/)
  g.nodes[0].parent=null
  g.edges.push({from:4,to:2})
  reachable(decode(renderStudioAtlas([g]))[0])
  g.edges.push({from:4,to:99})
  assert.throws(()=>renderStudioAtlas([g]),/未知节点/)
})
