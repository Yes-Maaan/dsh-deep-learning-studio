import test from 'node:test'
import assert from 'node:assert/strict'
import { studioBridge } from '../client/bridge.mjs'
import { studioRecoverFields } from '../client/recovery.mjs'
import { studioForwardRows, studioSmallRows } from '../client/forward.mjs'
import { resolveStudioDraft } from '../plugin/core/input-spec.js'

const python='scanner'
const signature={entry:{file:'net.py',name:'Net',line:1,kind:'preset',preset:{file:'config.py',name:'Tiny',param:'cfg'},required:['depth']},
  inputs:[{name:'x',kind:'tensor',shape:['B',4],dtype:'float32'},{name:'train',kind:'bool',default:true},{name:'scale',kind:'scalar',default:1}]}
async function setup(){
  const binding={sessionId:'session',workspace:'/toy'},controller=new AbortController()
  const item={id:'new',file:'net.py',name:'Net [Tiny]',line:2}
  const graph={...item,projectId:'project',revision:'v2',nodes:[{signature:structuredClone(signature)}],files:{}}
  const f={calls:[],valid:true,active:true,live:{sessionId:'session',session:{getSnapshot:()=>({sessionId:'session',openState:'open'})}},
    catalog:{projectId:'project',models:[{...item}]},graph,controller}
  const remote={workspaceFiles:{readBytes(){assert.fail()}},commands:{async execute(session,line){
    const request=JSON.parse(line.slice('/dlstudio '.length)),{model}=request
    assert.equal(session,binding.sessionId)
    assert.deepEqual(request,{action:'inspectProject',root:binding.workspace,python,model})
    f.calls.push(model)
    f.hook?.(model)
    const result=model==='old'?{...graph,id:'old',revision:'v1',line:1}:model?graph:f.catalog
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(result)}}}
  }}}
  const api=studioBridge({get:()=>remote,sessions:{binding:()=>f.live}},binding,controller.signal,String,{current:()=>f.active})
  api.getSourceIndex=()=>({record:{},ix:{}})
  const {graph:old}=await api.structure('old',python)
  graph.nodes[0].signature.entry.line=2
  f.calls.length=0
  return Object.assign(f,{api,old,recover:()=>api.recoverForward(old,python,()=>f.valid)})
}

test('同一入口行号、编号和版本变化时只扫描和读图，返回完整目录和新绑定',async()=>{
  const f=await setup()
  f.catalog.models.unshift({...f.catalog.models[0],file:'else.py',id:'other'})
  assert.equal(f.api.forwardCurrent({...f.old}),true)
  const {view,catalog}=await f.recover()
  assert.deepEqual(catalog,f.catalog)
  assert.deepEqual(view.graph,f.graph)
  assert.equal(f.api.forwardCurrent(view.graph),true)
  assert.deepEqual(f.calls,['','new'])
})

test('拒绝不可信来源、解释器变化和失效请求，检查扫描与读图两个异步边界',async()=>{
  for(const invalidate of [f=>f.active=false,f=>f.live={...f.live},f=>f.controller.abort(),f=>f.old.name='changed',
    f=>f.old.nodes[0].signature.entry.preset.file='other.py',f=>f.old.nodes=structuredClone(f.old.nodes),f=>f.valid=false]){
    for(const step of [null,'','new']){
      const f=await setup()
      if(step===null)invalidate(f)
      else f.hook=model=>{if(model===step)invalidate(f)}
      await assert.rejects(f.recover())
      assert.deepEqual(f.calls,step===null?[]:step?['','new']:[''])
      if(f.valid)assert.equal(f.api.forwardCurrent(f.old),false)
    }
  }
  const f=await setup()
  await assert.rejects(f.api.recoverForward(f.old,'other',()=>true),/解释器/)
  await assert.rejects(f.api.recoverForward(f.old,python,async()=>true),/请求/)
  assert.deepEqual(f.calls,[])
})

test('缺失、同名多候选、跨项目或实际入口与预设不一致均拒绝',async()=>{
  for(const change of [c=>c.models=[],c=>c.models.push({...c.models[0],id:'old'}),c=>c.projectId='other']){
    const f=await setup();change(f.catalog)
    await assert.rejects(f.recover(),/入口|项目/)
    assert.deepEqual(f.calls,[''])
  }
  for(const change of [g=>g.projectId='other',g=>g.file='other.py',g=>g.name='Other',g=>g.revision='',g=>g.nodes=[{}],
    (_,e)=>e.file='other.py',(_,e)=>e.name='Other',(_,e)=>{e.kind='class';delete e.preset},
    ...['name','file','param'].map(key=>(_,e)=>e.preset[key]='other')]){
    const f=await setup();change(f.graph,f.graph.nodes[0].signature.entry)
    await assert.rejects(f.recover())
    assert.deepEqual(f.calls,['','new'])
  }
})

function form(){
  const rows=studioForwardRows(signature.inputs)
  Object.assign(rows[0],{shape:'[2, 4]',dtype:'float64',fill:'ones',ticket:'old',supplied:true})
  rows[1].value=false
  rows[2].value='0.5'
  return {rows,params:{depth:'2'},bindings:'B=2',path:'run-python',small:true,ticket:'old',trust:true}
}
test('按名称恢复实际展示值，重新排序和小尺寸模式不覆盖输入，丢弃旧授权',()=>{
  const previous=form(),before=structuredClone(previous)
  const next={...signature,inputs:[...signature.inputs].reverse()}
  const result=studioRecoverFields(previous,next)
  assert.equal(result.needsReview,false)
  assert.equal(result.path,previous.path)
  assert.equal(result.small,true)
  assert.doesNotMatch(JSON.stringify(result),/ticket|trust|supplied/)
  const rows=studioSmallRows(next.inputs,result.rows,result.bindings)
  const resolved=resolveStudioDraft(next,rows,result.bindings,result.params)
  assert.deepEqual(resolved.inputs,resolveStudioDraft(signature,previous.rows,previous.bindings,previous.params).inputs.reverse())
  assert.deepEqual(resolved.params,{depth:2})
  assert.deepEqual(previous,before)
})

test('新增、移除、类型冲突、必填构造参数变化逐项提示',()=>{
  const next=structuredClone(signature)
  next.inputs.splice(1,2,{name:'train',kind:'scalar',default:7},{name:'mask',kind:'tensor',optional:true})
  next.entry.required=['width']
  const result=studioRecoverFields(form(),next)
  assert.equal(result.needsReview,true)
  assert.deepEqual(result.params,{width:''})
  assert.equal(result.rows[1].value,'7')
  assert.equal(result.rows[2].kind,'none')
  for(const key of ['train','mask','scale','width','depth'])assert.ok(result.notice.includes(key))
})

test('可选 None 与未知类型沿用用户选择，变成必填项后重新核对',()=>{
  const next=structuredClone(signature),previous=form()
  next.inputs[1].kind='unknown'
  next.inputs.push({name:'mask',kind:'tensor',optional:true,shape:['B',4],dtype:'bool'})
  previous.rows.push({name:'mask',kind:'none',value:''})
  const result=studioRecoverFields(previous,next)
  assert.equal(result.needsReview,false)
  assert.equal(result.rows[1].kind,'bool')
  assert.equal(result.rows[3].kind,'none')
  next.inputs[3].optional=false
  const changed=studioRecoverFields(previous,next)
  assert.match(changed.notice,/mask/)
  assert.equal(changed.rows[3].kind,'tensor')
})

test('新形状、类型、共享维度、未确认建议和静态约束冲突均需核对',()=>{
  for(const [patch,pattern] of [[{shape:['B',8]},/x/],[{dtype:'int64'},/数据类型/],[{shape:['N',4]},/维度 B/],[{minimum:{1:8}},/至少/]]){
    const next=structuredClone(signature)
    Object.assign(next.inputs[0],patch)
    const result=studioRecoverFields(form(),next)
    assert.equal(result.needsReview,true)
    assert.match(result.notice,pattern)
  }
  const previous=form()
  previous.rows[0].suggestedShape=previous.rows[0].shape
  assert.match(studioRecoverFields(previous,signature).notice,/确认或修改/)
  assert.equal(studioRecoverFields(form(),{...signature,warnings:['静态维度约束冲突']}).needsReview,true)
})
