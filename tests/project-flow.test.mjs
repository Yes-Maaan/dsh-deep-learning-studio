import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {studioBridge,observeStudioDrawing} from '../client/bridge.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {studioStaticReference,studioDrawingTarget,studioReplayOverview} from '../client/project.mjs'

test('当前会话回执通知刷新，普通命令不会触发递归重载，换会话即停',async()=>{
  let subscriber,snapshot,count=0
  const ctrl=new AbortController(),binding={eventSource:{getSnapshot:()=>snapshot,subscribe(fn){subscriber=fn;return ()=>{subscriber=null}}}}
  let current=binding
  observeStudioDrawing({sessions:{binding:()=>current}},'s',ctrl.signal,()=>count++)
  for(const [i,type] of ['tool/result','command/done','tool/result'].entries()){
    snapshot={revision:i+1,change:{kind:'append',entries:[{type:'event',event:{type,data:{message:{content:[{type:'text',text:i?'{}':'{"canvas":"dlstudio/v1"}'}]}}}}]}}
    subscriber()
  }
  await new Promise(resolve=>setTimeout(resolve,80));assert.equal(count,1)
  snapshot={revision:4,change:{kind:'append',entries:[{type:'event',event:{seq:4,type:'tool/result',data:{message:{content:[{type:'text',text:'实测绘图未通过。已取消。'}]}}}}]}}
  subscriber()
  await new Promise(resolve=>setTimeout(resolve,80));assert.equal(count,2)
  current={};subscriber();ctrl.abort();assert.equal(subscriber,null)
  const list={models:[{id:'program'},{id:'target'}],drawing:{model:'target'}}
  assert.equal(studioDrawingTarget(list,'program',true),'target')
  assert.equal(studioDrawingTarget(list,'program',false),'program')
})

test('实测简图不按同形或调用顺序连线，复用时以调用编号区分',()=>{
  const tensor=i=>({path:'x',shape:[2,3],tensorId:i})
  const calls=new Map([[1,{id:1,inputs:[tensor(1)],outputs:[tensor(4)]}],[2,{id:2,parent:1,inputs:[tensor(1)],outputs:[tensor(2)]}],
    [3,{id:3,parent:1,inputs:[tensor(3)],outputs:[tensor(4)]}]])
  const {graph,flow}=studioReplayOverview({runId:'test',edges:[]},{calls})
  assert.deepEqual(graph.nodes[0].inRefs,[[0,2]]);assert.deepEqual(graph.nodes[0].outRefs,[[0,3]])
  assert.deepEqual(graph.edges,[]);assert.equal(flow.nodes[2].outputs[0].evidence,'measured')
})

test('静态模型选区由源码版本验证，旧文件、伪造记录和实测绑定均不可用',async()=>{
  const calls=[]
  let data=Buffer.from('class Model:\n    pass\n')
  const digest=createHash('sha256').update(data).digest('hex')
  const id='abc123abc123abc1',file='model.py'
  const model={id,file,line:1,projectId:'project',name:'Model',files:{[file]:digest},nodes:[{id:1,parent:null,path:'',type:'Model',source:{file,line:1}}],edges:[],warnings:[]}
  const remote={commands:{execute:async(session,text)=>{
    const body=JSON.parse(text.slice('/dlstudio '.length))
    assert.equal(session,'model-session');assert.equal(body.root,'/project')
    calls.push(body.action)
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(body.action==='inspectProject'?model:{path:file,sha256:digest})}}}
  }},workspaceFiles:{readBytes:async()=>({ok:true,value:{data,version:'a',bytes:data.length,eof:true}})}}
  const api=studioBridge({get:()=>remote},{workspace:'/project',sessionId:'model-session'},AbortSignal.timeout(5000),String)
  api.getSourceIndex=studioSourceIndex
  const {record,ix}=await api.structure(id)
  const reference=studioStaticReference(record,ix.calls.get(1))
  assert.match(reference.text,/静态源码/)
  assert.doesNotMatch(reference.text,/class Model/)
  await api.verifyReference(record,reference)
  await assert.rejects(api.share(record,1),/本地导入/)
  await assert.rejects(api.source({...record},file,1),/本地导入/)
  data=Buffer.from('changed')
  await assert.rejects(api.verifyReference(record,reference),/版本不符/)
  assert.deepEqual(calls,['inspectProject','inspectFile','inspectFile'])
})
