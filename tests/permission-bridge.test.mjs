import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioBridge} from '../client/bridge.mjs'
import {studioReviewPreflight,studioForwardStatus} from '../client/forward-review.mjs'

const python='static-python',binding={sessionId:'project-session',workspace:'/example'}
const ready={allowed:true,mode:'workspace-write',partial:true,blockedReason:null,ticket:'new',expires:Date.now()+300000}
const denied={allowed:false,mode:'read-only',partial:true,blockedReason:'read-only',ticket:null,expires:null}
async function setup(){
  const controller=new AbortController(),{signal}=controller
  const snapshot={sessionId:binding.sessionId,openState:'open'}
  const f={controller,calls:[],snapshot,active:{...binding},preview:denied,
    live:{sessionId:binding.sessionId,session:{getSnapshot:()=>snapshot}},
    model:{id:'model',projectId:'project',revision:'original',nodes:[{}],files:{}}}
  const remote={get permissionPresets(){assert.fail('工作台不得访问权限预设')},workspaceFiles:{readBytes(){}},commands:{async execute(id,line,args,s){
    assert.equal(id,binding.sessionId);assert.equal(s,signal)
    const payload=JSON.parse(line.slice('/dlstudio '.length))
    f.calls.push(payload)
    assert.equal(payload.root,binding.workspace)
    if(payload.action==='inspectProject')assert.deepEqual(payload,{root:binding.workspace,action:'inspectProject',model:'model',python})
    else assert.equal(payload.action,'quickPreview')
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(payload.action==='inspectProject'?f.model:f.preview)}}}
  }}}
  const ctx={get:name=>name==='remote'?remote:null,sessions:{binding:id=>id===binding.sessionId?f.live:null}}
  const api=studioBridge(ctx,{...binding},signal,String,{current:(id,workspace)=>id===f.active.sessionId&&workspace===f.active.workspace})
  api.getSourceIndex=graph=>({ix:{graph},record:{}})
  const {graph}=await api.structure('model',python)
  f.calls.length=0
  return Object.assign(f,{api,graph})
}

test('客户端不注册或调用权限预设，手动调整前后只核实入口与本次预检',async()=>{
  const f=await setup(),graph={...f.graph,drawing:{}}
  assert.equal('changeForwardPermission' in f.api,false)
  for(const name of ['entry.js','bridge.mjs','forward.mjs','forward-review.mjs']){
    const source=readFileSync(new URL(`../client/${name}`,import.meta.url),'utf8')
    assert.doesNotMatch(source,/permissionPresets|changeForwardPermission|切换本会话为完全访问|无法读取 DSH 权限预设|选择“完全访问”|完全访问会影响后续操作/)
  }
  const inputs=[{name:'signal',kind:'tensor',shape:[1,8]}],params={depth:4}
  const check=()=>studioReviewPreflight(f.api,{graph,python,path:'run-python',inputs,params,valid:()=>true})
  assert.equal(studioForwardStatus({preview:await check()}).manual,true)
  f.preview=ready
  assert.equal(studioForwardStatus({preview:await check()}).kind,'ready')
  assert.deepEqual(f.calls.map(c=>c.action),['inspectProject','quickPreview','inspectProject','quickPreview'])
  assert.deepEqual(f.calls[1],f.calls[3])
  assert.deepEqual(f.calls[3],{root:binding.workspace,model:'model',revision:graph.revision,python:'run-python',inputs,params,action:'quickPreview'})
})

test('手动调整后重检拒绝工作区、会话、原始模型或绑定变化',async()=>{
  for(const invalidate of [f=>f.controller.abort(),f=>f.active.sessionId='other',f=>f.active.workspace='/other',
    f=>f.live={...f.live},f=>f.snapshot.removed=true,f=>f.snapshot.openState='closed',f=>f.graph.revision='changed']){
    const f=await setup();invalidate(f)
    await assert.rejects(f.api.recheckForward(f.graph,python),/变化/)
    assert.deepEqual(f.calls,[])
  }
  const f=await setup(),other=await setup()
  await assert.rejects(f.api.recheckForward(other.graph,python),/变化/)
  assert.deepEqual(f.calls,[])
})

test('重检拒绝不同解释器、模型、项目、版本和读取期间的会话切换',async()=>{
  const f=await setup()
  await assert.rejects(f.api.recheckForward(f.graph,'new-python'),/解释器/)
  assert.deepEqual(f.calls,[])
  for(const key of ['id','projectId','revision']){
    const x=await setup();x.model[key]='changed'
    await assert.rejects(x.api.recheckForward(x.graph,python),/重新分析/)
    assert.equal(x.calls.length,1)
  }
  const pending=f.api.recheckForward(f.graph,python)
  f.active.sessionId='other'
  await assert.rejects(pending,/会话/)
})
