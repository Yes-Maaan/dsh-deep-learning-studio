import test from 'node:test'
import assert from 'node:assert/strict'
import { archPort, architectureLayout, architecturePausePoint } from '../client/architecture.mjs'
import { studioSourceIndex } from '../client/source-index.mjs'
import { studioLayoutKey, readStudioLayout, saveStudioLayout, studioArrangeScene, shiftStudioNodes, alignStudioNodes, studioLayoutConflicts, studioPreferManual } from '../client/arrangement.mjs'
import { studioLayoutChange, studioLayoutSelection } from '../client/diagram-editor.mjs'

function fixture(){
  const graph={id:'model',projectId:'project',files:{'model.py':'sha'},edges:[{from:2,to:4}],warnings:[],nodes:[
    {id:1,path:'',type:'Module',inputs:['x'],outputs:['out'],inRefs:[[0,2]],outRefs:[[0,4]],
      portEdges:[{from:1,to:2,fromPort:0,toPort:0},{from:2,to:4,fromPort:0,toPort:0},{from:4,to:1,fromPort:0,toPort:0}]},
    {id:2,parent:1,path:'encoder',type:'Sequential',inputs:['source'],outputs:['output'],inRefs:[[0,3]],outRefs:[[0,3]]},
    {id:3,parent:2,path:'encoder.layer',type:'Linear',inputs:['source'],outputs:['out']},
    {id:4,parent:1,path:'head',type:'Linear',inputs:['x'],outputs:['out']}]}
  const {record,ix}=studioSourceIndex(graph)
  const base=architectureLayout(record,ix,new Set([2]))
  return {record,graph,base,render:points=>studioArrangeScene(base,points,archPort)}
}

test('展开组整体移动，子层同步，端口身份、断点位置与自动布局互不污染',()=>{
  const {base,render}=fixture(),initial=render(new Map())
  const prior=initial.positions.get(3),original=base.links.map(e=>e.path)
  const {points}=shiftStudioNodes(initial,new Map(),['call:2'],-520,0,.77,false)
  const moved=render(points)
  assert.equal(moved.collision,false)
  assert.ok(moved.left<0)
  assert.equal(moved.positions.get(3).x,prior.x-520)
  assert.equal(moved.positions.get(3).y,prior.y)
  assert.equal(architecturePausePoint(moved,2,'enter').x,architecturePausePoint(base,2,'enter').x-520)
  assert.equal(moved.links.length,base.links.length)
  assert.deepEqual(base.links.map(e=>e.path),original)
  for(const [i,e] of moved.links.entries()){
    assert.equal(e.x1,archPort(e.a,true,e.output));assert.equal(e.x2,archPort(e.b,false,e.input))
    assert.equal(e.evidence,base.links[i].evidence)
    assert.ok(e.path.startsWith(`M${e.x1} ${e.a.y}`))
    assert.ok(e.path.endsWith(`V${e.b.y+e.b.height+3}`))
  }
})

test('嵌套节点拖出旧边界时容器增宽，其余节点绝对位置与定位点保持一致',()=>{
  const {render}=fixture(),before=render(new Map())
  const after=render(new Map([['call:3',[-400,0]]]))
  assert.equal(after.collision,false)
  assert.equal(after.positions.get(3).x,before.positions.get(3).x-400)
  assert.ok(after.positions.get(2).node.width>before.positions.get(2).node.width)
  for(const name of ['call:4','inputs:1:0','inputs:2:0','outputs:2:0']){
    const a=before.entries.get(name),b=after.entries.get(name)
    assert.equal(a.node.x+a.x,b.node.x+b.x)
  }
  assert.equal(architecturePausePoint(after,2,'enter').x,architecturePausePoint(before,2,'enter').x)
  const input=render(new Map([['inputs:2:0',[-550,0]]]))
  assert.equal(architecturePausePoint(input,2,'enter').x,architecturePausePoint(before,2,'enter').x-550)
  assert.equal(input.positions.get(3).x,before.positions.get(3).x)
})

test('模块与边界输入可同组选中、取消与整体移动，跨层自动分开，重叠落位无效',()=>{
  const {render}=fixture(),scene=render(new Map())
  const keys=studioLayoutSelection(scene,['call:2'],'inputs:1:0',true)
  assert.deepEqual(keys,['call:2','inputs:1:0'])
  assert.deepEqual(studioLayoutSelection(scene,keys,'call:2',true),['inputs:1:0'])
  assert.deepEqual(studioLayoutSelection(scene,keys,'inputs:2:0',true),['inputs:2:0'])
  assert.equal(shiftStudioNodes(scene,new Map(),['call:2','call:3'],1,1,1),null)
  assert.equal(alignStudioNodes(scene,new Map(),['call:2','call:3'],'top'),null)
  const moved=shiftStudioNodes(scene,new Map(),keys,180,150,1,false)
  for(const key of keys)assert.deepEqual(moved.points.get(key),[180,150])
  const a=scene.positions.get(2).node,b=scene.positions.get(4).node
  assert.equal(render(new Map([['call:4',[a.x-b.x,a.y-b.y]]])).collision,true)
})

function sample(){
  return studioArrangeScene({nodes:[{id:1,x:0,y:0,width:140,height:72},{id:2,x:205,y:190,width:180,height:94},
    {id:3,x:545,y:410,width:110,height:60}],links:[],width:655,height:470},new Map(),archPort)
}

test('缩放下吸附距离按屏幕像素计算，Alt 可关闭，参考线与实际目标匹配',()=>{
  const scene=sample()
  function shift(z,snap){return shiftStudioNodes(scene,new Map(),['call:2'],-201,0,z,snap)}
  assert.deepEqual(shift(1,true).guides,[{axis:'x',value:0}])
  assert.deepEqual(shift(1,true).points.get('call:2'),[-205,0])
  assert.deepEqual(shift(2,true).points.get('call:2'),[-201,0])
  assert.deepEqual(shift(.5,false).points.get('call:2'),[-201,0])
  assert.deepEqual(shift(.5,false).guides,[])
})

test('六种对齐及横纵等距按真实卡片边界计算，不交换调用顺序',()=>{
  const scene=sample(),keys=['call:2','call:3','call:1']
  for(const [mode,axis,size,k] of [['left','x','width',0],['centerX','x','width',.5],['right','x','width',1],
    ['top','y','height',0],['centerY','y','height',.5],['bottom','y','height',1],['spaceX','x','width'],['spaceY','y','height']]){
    const points=alignStudioNodes(scene,new Map(),keys,mode)
    const next=studioArrangeScene(scene,points,archPort)
    assert.equal(next.collision,false)
    const [a,b,c]=next.nodes
    assert.deepEqual(next.nodes.map(n=>n.id),[1,2,3])
    if(k===undefined)assert.equal(b[axis]-a[axis]-a[size],c[axis]-b[axis]-b[size])
    else assert.equal(new Set(next.nodes.map(n=>n[axis]+k*n[size])).size,1)
  }
  assert.equal(alignStudioNodes(scene,new Map(),keys.slice(0,2),'spaceX'),null)
})

test('整理按最终线段保护交叉更少的手动布局，忽略同源分叉和合法汇合',()=>{
  const wire=(x,path)=>({a:{y:100},b:{},x1:x,x2:x,output:0,input:0,path:`M${x} 100${path}`})
  const v=wire(50,'V50H50V10'),h=wire(10,'V50H90V10')
  h.x2=90
  const crossed={nodes:[],links:[v,h]},clear={nodes:[],links:[wire(10,'V10'),wire(90,'V10')]}
  assert.deepEqual(studioLayoutConflicts(crossed),{crossings:1,contacts:0})
  assert.equal(studioPreferManual(clear,crossed),true)
  assert.equal(studioPreferManual(crossed,clear),false)
  assert.equal(studioPreferManual(clear,clear),false)
  assert.equal(studioPreferManual({...clear,collision:true},crossed),false)
  const nest=inside=>({nodes:[{inside}],links:[]})
  assert.equal(studioPreferManual(nest(clear),nest(crossed)),true)
  const fork={...wire(50,'V50H90V10'),a:v.a,x2:90}
  assert.deepEqual(studioLayoutConflicts({nodes:[],links:[v,fork]}),{crossings:0,contacts:0})
  const join={...wire(10,'V50H50V10'),b:v.b,x2:50}
  assert.deepEqual(studioLayoutConflicts({nodes:[],links:[v,join]}),{crossings:0,contacts:0})
  assert.ok(studioLayoutConflicts({nodes:[],links:[v,{...join,input:1}]}).contacts>0)
})

test('整理可撤销重做，重复操作不占历史，最多保留 20 步',()=>{
  let state={points:new Map(),past:[],future:[]}
  for(let i=1;i<=25;i++)state=studioLayoutChange(state,new Map([['call:1',[i,0]]]))
  assert.equal(state.past.length,20)
  const tidy=studioLayoutChange(state,new Map(),'tidy')
  assert.equal(studioLayoutChange(tidy,new Map(),'tidy'),tidy)
  const undone=studioLayoutChange(tidy,null,'undo')
  assert.deepEqual(undone.points,state.points)
  assert.equal(studioLayoutChange(undone,null,'redo').points.size,0)
  assert.equal(studioLayoutChange(undone,new Map([['call:1',[30,15]]])).future.length,0)
})

test('本机仅记忆当前项目模型版本和视图的偏移，无效数据回退，清除不影响其他视图',()=>{
  const {record,graph}=fixture(),opened=new Set([2,3]),key=studioLayoutKey(record,graph,null,opened)
  const points=new Map([['inputs:2:0',[-320,1]],['call:2',[360,100]]])
  let saved
  const storage={setItem:(_,value)=>{saved=value},getItem:()=>saved,removeItem:()=>{saved=null}}
  assert.ok(saveStudioLayout(storage,key,points));assert.doesNotMatch(saved,/model\.py|project|sha/)
  assert.deepEqual(readStudioLayout(storage,studioLayoutKey(record,{...graph,revision:'different-session'},null,new Set([3,2]))),points)
  for(const other of [studioLayoutKey(record,graph,2,opened),studioLayoutKey(record,graph,null,new Set()),
    studioLayoutKey({...record,projectId:'another'},graph,null,opened),studioLayoutKey({...record,runId:'another'},graph,null,opened),
    studioLayoutKey({...record,source:{files:{'model.py':'different'}}},graph,null,opened)]){
    assert.equal(readStudioLayout(storage,other).size,0)
  }
  saveStudioLayout(storage,'other',points);saveStudioLayout(storage,key,new Map())
  assert.equal(readStudioLayout(storage,key).size,0);assert.deepEqual(readStudioLayout(storage,'other'),points)
  for(const raw of ['{',JSON.stringify([[key,[['call:1',[1e9,0]]]]]),JSON.stringify([[key,[['bogus',[1,1]]]]])]){
    saved=raw;assert.equal(readStudioLayout(storage,key).size,0)
  }
  assert.equal(saveStudioLayout({setItem(){throw Error('full')}},key,points),false)
})
