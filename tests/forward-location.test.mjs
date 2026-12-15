import test from 'node:test'
import assert from 'node:assert/strict'
import {studioSourceIndex,studioSourceLocations} from '../client/source-index.mjs'
import {studioStaticReference} from '../client/project.mjs'
import {createCodeViewer} from '../client/code.mjs'

const at=(line,file='net.py')=>({file,line})
const source=at(3), loop=at(18), body=at(19), other=at(19,'layers.py')
function index(nodes,entry={}){
  return studioSourceIndex({id:'network',name:'Net',files:{'net.py':'a'.repeat(64),'layers.py':'b'.repeat(64)},
    warnings:[],edges:[],nodes:[{id:1,parent:null,path:'',type:'Net',source,...entry},
      ...nodes.map(n=>({parent:1,path:`layer${n.id}`,type:'Block',source,...n}))]})
}

test('新图优先使用前向入口、容器循环体和跨文件候选，歧义位置不自动引用',()=>{
  const {record,ix}=index([
    {id:2,type:'ModuleList',site:loop,derivedPorts:{callSites:[body]}},
    {id:3,parent:2,site:body,derivedPorts:{callSites:[body,other,body,at(-1),at(2,'unknown.py')]}}
  ],{derivedPorts:{callSites:[at(15)]}})
  const target=id=>studioSourceLocations(ix.modules.get(id),ix.calls.get(id))
  assert.deepEqual(target(1).location,at(15))
  assert.deepEqual(target(2),{sites:[body],location:body,definition:source})
  assert.deepEqual(studioStaticReference(record,ix.calls.get(2)).location,body)
  assert.deepEqual(target(3),{sites:[body,other],location:null,definition:source})
  assert.equal(studioStaticReference(record,ix.calls.get(3)),null)
})

test('旧图只从直接子层提取循环体，兼容其他框架及条件、参数引用和普通模块',()=>{
  for(const type of ['ModuleList','ModuleDict','LayerList','CellList']){
    const {ix}=index([{id:2,type,site:loop},{id:3,parent:2,site:body},{id:4,parent:2,conditionalSite:body},
      {id:5,parent:4,site:other},{id:6,functionalSite:other},{id:7,site:body,conditionalSite:other}])
    const target=id=>studioSourceLocations(ix.modules.get(id),ix.calls.get(id))
    assert.deepEqual(target(1).location,source)
    assert.deepEqual(target(2).sites,[body])
    assert.deepEqual(target(4).location,body)
    assert.deepEqual(target(6).location,other)
    assert.deepEqual(target(7).sites,[body,other])
  }
})

test('实测定位尊重具体调用，无定位时不借用另一次调用',()=>{
  const a={id:1,source:body},b={id:2,source:other},c={id:3}
  const m={source,instances:[a,b,c]}
  assert.deepEqual(studioSourceLocations(m,b).location,other)
  assert.equal(studioSourceLocations(m,c).location,source)
  assert.equal(studioSourceLocations(m).location,null)
  assert.deepEqual(studioSourceLocations({source,instances:[a]}).location,body)
  assert.equal(studioSourceLocations({instances:[]}).location,null)
})

// Render the SourceView shell only, without invoking file reads or mounting the editor.
function sourcePanel(record,ix,actions){
  const states=[]
  let cursor=0
  const Source=createCodeViewer({
    createElement:(type,props,...children)=>({type,props,children}),
    useMemo:fn=>fn(),useRef:current=>({current}),useLayoutEffect:()=>{},
    useState:initial=>{
      const i=cursor++
      if(!(i in states))states[i]=initial
      return [states[i],next=>{states[i]=typeof next==='function'?next(states[i]):next}]
    }
  },{})
  return function render(id){
    cursor=0
    const panel=Source({record,ix,m:ix.modules.get(id),call:ix.static?ix.calls.get(id):undefined,...actions})
    const buttons=panel.children[0].children.flat().filter(x=>x?.type==='button')
    return {loc:panel.children[1]?.children?.[0]?.props.loc,click:text=>buttons.find(b=>b.children[0].includes(text)).props.onClick()}
  }
}

test('源码面板显式选择候选并同步行号，切换模块后恢复调用位置',()=>{
  const {record,ix}=index([{id:2,site:body,conditionalSite:other},{id:3,site:body},{id:4}])
  const locations=[],render=sourcePanel(record,ix,{onLocation:loc=>locations.push(loc)})
  assert.equal(render(2).loc,undefined)
  render(2).click('layers.py')
  assert.deepEqual(render(2).loc,other)
  render(2).click('定义行')
  assert.deepEqual(render(2).loc,source)
  assert.deepEqual(locations,[other,source])
  assert.deepEqual(render(3).loc,body)
  assert.deepEqual(render(4).loc,source)
})

test('同一源码行可能对应多次实测，仅当位置唯一确定调用时才切换实测事件',()=>{
  const instances=[{id:4,source:body,first:7},{id:5,source:body,first:9},{id:6,source:other,first:11}]
  const ix={modules:new Map([[2,{id:2,instances,source}]]),calls:new Map(instances.map(c=>[c.id,c]))}
  const jumps=[],render=sourcePanel({},ix,{go:i=>jumps.push(i)})
  render(2).click('net.py')
  assert.deepEqual(render(2).loc,body)
  assert.deepEqual(jumps,[])
  render(2).click('layers.py')
  assert.deepEqual(jumps,[11])
})
