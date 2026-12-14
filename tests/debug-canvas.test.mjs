import test from 'node:test'
import assert from 'node:assert/strict'
import {architectureBreakpoint,architectureBreakpointLimit,architectureObservation,architectureMeasuredLabel,
  architectureLayout,architecturePausePoint,architectureDestination} from '../client/architecture.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'

test('注册容器与纯参数引用无停点，Sequential 及兼有直接或条件调用的模块仍可设置',()=>{
  const ref={file:'model.py',line:12}
  for(const type of ['ModuleList','ModuleDict','ParameterList','ParameterDict','nn.ModuleList'])
    assert.match(architectureBreakpointLimit({type,site:ref}),/子模块/)
  assert.match(architectureBreakpointLimit({type:'Linear',functionalSite:ref}),/只引用参数/)
  assert.equal(architectureBreakpointLimit({type:'Sequential'}),null)
  for(const field of ['site','conditionalSite'])
    assert.equal(architectureBreakpointLimit({type:'Linear',functionalSite:ref,[field]:ref}),null)
})

test('根路径可用，输入和输出独立修改次数、移除，不修改原数组',()=>{
  const debug={breakpoints:[]}
  const added=architectureBreakpoint(debug,'','enter',0)
  assert.deepEqual(debug.breakpoints,[])
  debug.breakpoints=architectureBreakpoint({breakpoints:added},'','exit',10000)
  debug.breakpoints=architectureBreakpoint(debug,'','enter',2)
  assert.deepEqual(debug.breakpoints,[{path:'',kind:'enter',occurrence:2},{path:'',kind:'exit',occurrence:10000}])
  assert.deepEqual(architectureBreakpoint(debug,'','exit',null),[{path:'',kind:'enter',occurrence:2}])
  assert.deepEqual(added,[{path:'',kind:'enter',occurrence:0}])
})

test('满 32 个保留修改和删除，锁定及非法操作均无改动',()=>{
  const breakpoints=Array.from({length:32},(_,i)=>({path:String(i),kind:'enter',occurrence:0}))
  const debug={breakpoints}
  assert.equal(architectureBreakpoint(debug,'0','exit',0),breakpoints)
  assert.equal(architectureBreakpoint(debug,'0','enter',1)[0].occurrence,1)
  assert.equal(architectureBreakpoint(debug,'0','enter',null).length,31)
  for(const invalid of [-1,1.2,'2',10001,NaN,undefined])assert.equal(architectureBreakpoint(debug,'0','enter',invalid),breakpoints)
  for(const value of [null,2])assert.equal(architectureBreakpoint({...debug,locked:true},'0','enter',value),breakpoints)
})

const tensor={path:'args[0]',shape:[1,2,3],dtype:'float32',device:'cpu'}
const enter={path:'shared',callId:4,occurrence:2,kind:'enter',paused:true,seq:8,tensors:[tensor]}
const exit={...enter,kind:'exit',seq:9,tensors:[{...tensor,path:'result',shape:[1,3]}]}

test('第二次输入暂停屏蔽上次输出，迟到的同次输出也不能提前展示',()=>{
  const pair={enter,exit:{...exit,callId:2,occurrence:1}}
  const debug={current:enter,status:'paused',byPath:new Map([['shared',pair]])}
  assert.equal(architectureObservation(debug,'shared').exit,null)
  debug.status='running'
  assert.equal(architectureObservation(debug,'shared').exit,null)
  assert.equal(architectureObservation(debug,'shared').hit,null)
  debug.status='paused'
  pair.exit=exit
  assert.equal(architectureObservation(debug,'shared').exit,null)
  debug.current=exit
  assert.deepEqual(architectureObservation(debug,'shared'),{call:exit,hit:exit,enter,exit})
  pair.enter={...enter,callId:3}
  assert.equal(architectureObservation(debug,'shared').enter,null)
  assert.equal(architectureObservation(debug,''),null)
  assert.equal(architectureObservation(null,'shared'),null)
})

test('已完成只保留执行证据，未确认暂停不高亮，未采集与零张量及标量有别',()=>{
  const debug={current:exit,status:'completed',byPath:new Map([['shared',{enter,exit}]])}
  assert.equal(architectureObservation(debug,'shared').hit,null)
  assert.equal(architectureObservation(debug,'shared').exit,exit)
  debug.status='paused';debug.current={...exit,paused:false}
  assert.equal(architectureObservation(debug,'shared').hit,null)
  assert.equal(architectureMeasuredLabel(null,160),'未采集')
  assert.equal(architectureMeasuredLabel({tensors:[]},160),'实测 无张量')
  const event={tensors:[tensor,{shape:[]},{shape:[2,3,4]}]}
  assert.equal(architectureMeasuredLabel(event,300),'实测 1×2×3 / 标量 / 2×3×4')
  assert.equal(architectureMeasuredLabel(event,130),'实测 1×2×3 +2')
})

test('根模块定位实际入出边界，嵌套模块按路径展开，保持静态端口',()=>{
  const {record,ix}=studioSourceIndex({warnings:[],edges:[],nodes:[
    {id:1,path:'',type:'Model',inputs:['a','b'],outputs:['out']},
    {id:2,parent:1,path:'layers',type:'ModuleList'},
    {id:3,parent:2,path:'layers.0',type:'Linear',inputs:['static-x']}
  ]})
  const scene=architectureLayout(record,ix)
  assert.equal(architecturePausePoint(scene,1,'enter').node.field,'inputs')
  assert.equal(architecturePausePoint(scene,1,'exit').node.field,'outputs')
  const target=ix.paths.get('layers.0').id
  assert.equal(architecturePausePoint(scene,target,'enter'),null)
  const expanded=architectureLayout(record,ix,architectureDestination(ix,null,target).opened)
  const point=architecturePausePoint(expanded,target,'enter')
  assert.equal(point.node.id,target)
  assert.deepEqual(point.node.inputs,['static-x'])
})
