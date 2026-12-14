import test from 'node:test'
import assert from 'node:assert/strict'
import {studioOverviewView} from '../client/overview.mjs'
import {studioOverviewSvg} from '../plugin/core/overview.js'

const graph={id:'net',revision:'r1',nodes:[
  {id:1,parent:null,type:'Net',path:'',inputs:['x'],signature:{inputs:[{name:'x',shape:['B',8]}]}},
  {id:2,parent:1,type:'Head',path:'head'},
  {id:3,parent:1,type:'Stage',path:'stage'},
  {id:4,parent:3,type:'Block',path:'stage.block'},
  {id:5,parent:4,type:'Linear',path:'stage.block.fc'}
],edges:[{from:3,to:2}]}
const overview={title:'全网',nodes:[{id:1,type:'专题'},
  {id:2,parent:1,type:'特征',path:'步骤1.模块5'},
  {id:3,parent:1,type:'复用',path:'步骤2.模块5'}],edges:[{from:2,to:3}]}
const display={model:graph.id,id:'session-a',revision:graph.revision,legacy:true,
  topics:[overview,{...overview,title:'条件路径'}],notes:[{moduleId:5,title:'来源',text:'说明'}]}

test('默认进入会话首图，步骤和模块独立编号，选中复用步骤不会高亮其他步骤',()=>{
  const v=studioOverviewView(graph,display,undefined,4)
  assert.equal(v.scope.id,1)
  assert.equal(v.diagram,overview)
  assert.equal(v.steps.get(2).id,5)
  assert.equal(v.steps.get(3).id,5)
  assert.equal(v.shapeFlow([[1,8]]),null)
  const scene=v.layout(null,360,3)
  assert.equal(scene.topic,true)
  assert.deepEqual(scene.nodes.filter(n=>n.selected).map(n=>n.id),[3])
  assert.equal(studioOverviewView(graph,display,2).diagram.title,'条件路径')
})

test('进入原模块时叶节点定位到父组，逐层返回全网，局部图没有外部连线',()=>{
  const v=studioOverviewView(graph,display,0,4)
  assert.deepEqual(v.location(5),{id:5,scopeId:4})
  assert.deepEqual(v.location(4),{id:4,scopeId:4})
  assert.deepEqual(v.location(v.scope.parent),{id:3,scopeId:3})
  assert.deepEqual(v.location(1),{id:1,scopeId:null})
  assert.equal(v.location(77),null)
  const scene=v.layout(v.shapeFlow([[2,8]]),720,5)
  assert.deepEqual(scene.nodes.map(n=>n.id),['input-0',5,'output-0'])
  assert.deepEqual(scene.edges,[])
  assert.equal(v.current.notes.length,1)
  const root=studioOverviewView(graph,null,0,null)
  assert.deepEqual(root.shapeFlow([[2,8]]).nodes[1].inputs[0].shape,[2,8])
})

test('会话、重绘和专题切换重置页面，失效版本不参与布局或说明',()=>{
  const current=studioOverviewView(graph,display,1)
  for(const v of [studioOverviewView(graph,{...display,id:'session-b'},1),studioOverviewView(graph,display,2),
    studioOverviewView(graph,display,0),studioOverviewView(graph,null)])assert.notEqual(v.key,current.key)
  for(const invalid of [{...display,model:'other'},{...display,revision:'r0'},null]){
    const v=studioOverviewView(graph,invalid,1)
    assert.equal(v.current,null)
    assert.equal(v.diagram,undefined)
    assert.equal(v.steps.size,0)
  }
})

test('实测调用只取传入的记录形状，不能带入专题及声明轴',()=>{
  const flow={nodes:{1:{inputs:[{name:'x',shape:[7,8],evidence:'measured'}]}},gaps:[]}
  const view=studioOverviewView(graph,display,1,null,flow)
  assert.equal(view.current,null)
  assert.equal(view.shapeFlow([[3,8]]),flow)
  const scene=view.layout(flow,480,1)
  assert.equal(scene.measured,true)
  assert.equal(scene.nodes.find(n=>n.kind==='input').detail,'[7,8]')
})

test('旧图只从结构化专题生成 SVG，不信任旧 HTML、脚本或未绑定模块',()=>{
  const nodes=[overview.nodes[0],{id:2,parent:1,type:'<script>',path:'步骤1.模块999'},
    {id:3,parent:1,path:'步骤2.模块5.extra',type:'未知'}]
  const v=studioOverviewView(graph,{...display,html:'legacy payload',topics:[{title:'<img>',nodes,edges:[]}]})
  assert.equal(v.steps.size,0)
  const svg=studioOverviewSvg(v.layout(null,640))
  assert.doesNotMatch(svg,/<script>|<img>|legacy payload/)
  assert.match(svg,/&lt;img&gt;/)
})
