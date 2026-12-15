import test from 'node:test'
import assert from 'node:assert/strict'
import {architectureBreakpoint,architectureBreakpointLimit,architectureObservation,architectureMeasuredLabel,
  architectureLivePorts,architectureLiveLabel,architectureLiveAttention,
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

const observedAt=(current,pair)=>architectureObservation({current,status:'paused',byPath:new Map([[current.path,pair]])},current.path)
const shared={id:2,m:{path:'shared'},inputs:['feature'],outputs:['scores']}
const returned={...exit,tensors:[{...tensor,path:'outputs',shape:[1,4]}]}

test('暂停卡片分别保留入出端口名，入口待计算，出口只配对本次更早的输入',()=>{
  const pair={enter,exit:returned}
  const before=observedAt(enter,pair),after=observedAt(returned,pair)
  const input=architectureLivePorts(shared,'inputs',before)[0]
  assert.equal(architectureLiveLabel(input,300),'feature · 实测 1×2×3')
  assert.equal(architectureLiveLabel(input,82),'f… 1×2×3')
  assert.equal(architectureLiveLabel({...input,name:'x'},65),'x 1×2×3')
  assert.match(input.title,/feature · 实测 · 1×2×3 · args\[0\]/)
  assert.equal(input.state,'current')
  const pending=architectureLivePorts(shared,'outputs',before)[0]
  assert.equal(architectureLiveLabel(pending,300),'scores · 待计算')
  assert.doesNotMatch(pending.title,/1×4/)
  assert.equal(architectureLivePorts(shared,'inputs',after)[0].state,'paired')
  assert.equal(architectureLiveLabel(architectureLivePorts(shared,'outputs',after)[0],300),'scores · 实测 1×4')
  for(const delta of [{occurrence:1},{path:'other'},{callId:3},{seq:10},{seq:9},{kind:'exit'}]){
    const stale=observedAt(returned,{enter:{...enter,...delta},exit:returned})
    assert.equal(architectureLivePorts(shared,'inputs',stale)[0].value,'未采集')
  }
  assert.equal(architectureLivePorts(shared,'inputs',{...after,hit:null}),null)
  assert.equal(architectureLivePorts({...shared,m:{path:'other'}},'outputs',after),null)
})

test('根端口和展开组保留实际路径的空位，关键字按名称定位，输入标量不丢失',()=>{
  const {ix,record}=studioSourceIndex({warnings:[],edges:[],nodes:[
    {id:1,path:'',type:'Net',inputs:['x','mask','target','bias'],outputs:['prediction']},
    {id:2,path:'group',type:'Block',parent:1,inputs:['x','mask','target','bias'],outputs:['prediction']},
    {id:3,path:'group.child',type:'Linear',parent:2}
  ]})
  const scene=architectureLayout(record,ix,new Set([2]))
  const groupPoint=scene.positions.get(2)
  const activeEnd=architecturePausePoint(scene,2,'enter')
  assert.equal(activeEnd.node.field,'inputs')
  assert.ok(activeEnd.y>groupPoint.y+groupPoint.node.header/2)
  assert.equal(architecturePausePoint(scene,2,'exit').node.field,'outputs')
  for(const group of [scene,scene.positions.get(2).node.inside]){
    const ends=group.nodes.filter(n=>n.field==='inputs')
    const call=ends[0].call
    const event={...enter,path:call.m.path,tensors:[tensor,{...tensor,path:'args[2]',shape:[1,4]},
      {...tensor,path:"kwargs['bias']",shape:[]}]}
    const ports=architectureLivePorts(call,'inputs',observedAt(event,{enter:event}))
    assert.deepEqual(ends.map(n=>[ports[n.port].name,ports[n.port].value]),
      [['x','1×2×3'],['mask','未对应'],['target','1×4'],['bias','标量']])
    assert.deepEqual(call.inputs,['x','mask','target','bias'])
  }
})

test('嵌套、重复、未知路径和控制参数不猜测映射，多个输出按实际下标对应',()=>{
  const node={...shared,inputs:['x','mask','length'],outputs:['a','b','c']}
  const flow={nodes:{2:{inputs:[{name:'x'},{name:'mask'},{name:'length',control:'scalar'}]}}}
  for(const paths of [['args[0][0]',"kwargs['unknown']",'args[2]'],['args[0]',"kwargs['x']"],['args[1][0]','args[1][1]']]){
    const event={...enter,tensors:paths.map(path=>({...tensor,path}))}
    const rows=architectureLivePorts(node,'inputs',observedAt(event,{enter:event}),flow)
    assert.ok(rows.every(row=>row.state==='missing'&&row.value==='未对应'))
  }
  const event={...exit,tensors:[{...tensor,path:'outputs[2]',shape:[6]},{...tensor,path:'outputs[0]'}]}
  const rows=architectureLivePorts(node,'outputs',observedAt(event,{enter,exit:event}))
  assert.deepEqual(rows.map(row=>row.value),['1×2×3','未对应','6'])
  const empty=observedAt({...exit,tensors:[]},{enter})
  assert.equal(architectureLivePorts(node,'outputs',empty)[0].value,'无张量')
  assert.equal(architectureLivePorts(shared,'outputs',observedAt(event,{enter}))[0].value,'未对应')
  const extra={...enter,tensors:[tensor,{...tensor,path:'args[1]'}]}
  assert.equal(architectureLivePorts(shared,'inputs',observedAt(extra,{}))[0].value,'未对应')
})

test('展开注意力只替换边界的观测，保留内部示意，静态模型对象不变',()=>{
  const call={...shared,m:{path:'shared',operator:{kind:'MultiheadAttention'}},inputs:[]}
  const model={call,nodes:['Q','K','V','out','softmax'].map(id=>({id,title:id,subtitle:'静态'}))}
  const args={...enter,tensors:[tensor,{...tensor,path:"kwargs['key']",shape:[2]},{...tensor,path:'args[2]',shape:[3]}]}
  const result={...exit,tensors:[{...tensor,path:'outputs[0]',shape:[4]}]}
  const pair={enter:args,exit:result}
  const before=architectureLiveAttention(model,observedAt(args,pair))
  assert.deepEqual(before.nodes.map(n=>n.subtitle),['1×2×3','2','3','待计算','静态'])
  const after=architectureLiveAttention(model,observedAt(result,pair))
  assert.deepEqual(after.nodes.map(n=>n.subtitle),['1×2×3','2','3','4','静态'])
  assert.equal(after.nodes[4],model.nodes[4])
  assert.equal(architectureLiveAttention(model,null),model)
  assert.ok(model.nodes.every(n=>n.subtitle==='静态'))
})
