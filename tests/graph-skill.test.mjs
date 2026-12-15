import test from 'node:test'
import assert from 'node:assert/strict'
import {readFile,realpath,writeFile,mkdtemp,rm,readdir,symlink,mkdir} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {registerGraphSkill,graphSkill,graphSection,studioRevision,exportGraph,graphShapes,graphAdditions,measuredCalls} from '../plugin/host/graph-skill.js'
import {hash} from '../plugin/host/storage.js'
import {apply} from '../plugin/host/index.js'
import {lastDisplayRequest,drawingHint,drawingFor} from '../plugin/host/canvas.js'

async function project(t) {
  const temp=await realpath(tmpdir())
  const root=await mkdtemp(path.join(temp,'studio-skill-'))
  t.after(async()=>{
    assert.equal(path.dirname(await realpath(root)),temp)
    assert.match(path.basename(root),/^studio-skill-\w{6}$/)
    await rm(root,{recursive:true})
  })
  const py='raise RuntimeError("DO_NOT_RUN_THIS_SOURCE")\n'
  await writeFile(path.join(root,'network.py'),py)
  const source={file:'network.py',line:1}
  const graph={id:'1234567890abcdef',name:'Dual',...source,files:{'network.py':hash(py)},warnings:[],
    nodes:[{id:1,path:'',parent:null,type:'Dual',source,inputs:['image','label'],outputs:['prediction'],inRefs:[[0,2],[1,3]],outRefs:[[0,4]]},
      ...['left','right','merge'].map((name,i)=>({id:i+2,path:name,parent:1,type:'Linear',source,operator:{kind:'Linear',inFeatures:4,outFeatures:2}}))],
    edges:[{from:2,to:4},{from:3,to:4,conditional:true}]}
  const state={},binding={root,scope:hash('session'),mode:'workspace-write',guard(){},state}
  return {root,binding,graph}
}

test('随包技能提供完整可移植的步骤，不需要独立用户安装或模型服务',async()=>{
  assert.equal(graphSkill.name,'dlstudio-model-graph')
  assert.ok(graphSkill.invocation.modelInvocable && graphSkill.invocation.userInvocable)
  assert.ok((await readFile(graphSkill.path,'utf8')).includes(graphSkill.content))
  assert.equal(path.dirname(graphSkill.path),path.resolve(graphSkill.resourceBase.path))
  for(const text of ['dlstudio_project','dlstudio_graph','moduleId','nextOffset','revision','display','形状','动态调试'])assert.ok(graphSkill.content.includes(text))
  assert.doesNotMatch(graphSkill.content,/"action"\s*:\s*"export"/)
  const ref='references/model-patterns.md'
  assert.ok(graphSkill.content.includes(ref))
  const patterns=await readFile(path.join(graphSkill.resourceBase.path,ref),'utf8')
  for(const field of ['projectId','inputName','outputName','recommendedShape','exported=false','详细数据流','同源','分叉'])
    assert.ok(graphSkill.content.includes(field),field)
  for(const word of ['一维信号','图网络','交叉','多任务输出','portEdges'])assert.ok(patterns.includes(word),word)
  for(const word of ['argument','零维张量','原始索引','自动整理','同一调用'])assert.ok(graphSkill.content.includes(word),word)
  for(const word of ['argument=scalar','argument=none','argument=bool','原始位置 3'])assert.ok(patterns.includes(word),word)
  assert.doesNotMatch(graphSkill.content+patterns,/[A-Z]:[\\/]|houly_prcp|swin_t|Nowcast|StackedTransformer|PixDiT|\b[a-f0-9]{16,}\b/i)
})

test('新图不按中文步骤标题猜测入口，局部同名数据和模块输出不冒充原始输入',async t=>{
  const {graph,binding}=await project(t)
  graph.nodes[0].signature={inputs:[{name:'features',shape:['N',17]},{name:'mask',recommendedShape:['N','K']}]}
  const {extra}=await graphAdditions(binding,graph,[],[
    {title:'输入与返回',steps:[{moduleId:2,title:'掩码特征',from:[],output:['N',5]},
      {moduleId:3,title:'副支路',inputName:'mask',from:[],output:['N',5]},
      {moduleId:4,title:'合并',from:[1,2],output:['N',5]}]},
    {title:'局部投影',steps:[{moduleId:2,title:'投影特征',inputName:'features',from:[],output:['N',5]}]},
    {title:'显式局部尺寸',steps:[{moduleId:2,title:'投影特征',inputName:'features',input:['N',3],from:[],output:['N',5]}]}
  ])
  assert.equal(extra[0].nodes[1].inputHint,'[N,17]')
  assert.equal(extra[0].nodes[2].inputHint,'推荐 [N,K]')
  assert.equal(extra[1].nodes[1].inputHint,undefined)
  assert.deepEqual(extra[2].nodes[1].inputs,['[N,3]'])
  graph.nodes[0].portEdges=[{from:1,fromPort:0,to:2,toPort:0,modified:true}]
  const changed=await graphAdditions(binding,graph,[],[{title:'变换后',steps:[{moduleId:2,title:'裁剪特征',from:[],output:['N',5]}]}])
  assert.equal(changed.extra[0].nodes[1].inputHint,undefined)
})

test('检查不落盘，子图和分页只展示有界信息，过期证据和无授权导出被拒绝',async t=>{
  const {root,graph,binding}=await project(t)
  let tool
  registerGraphSkill({skills:{register:s=>assert.equal(s.name,graphSkill.name)},tools:{register:row=>{tool=row}}},()=>binding,async()=>graph)
  const request=(extra={})=>tool.execute({action:'inspect',model:graph.id,...extra},{agent:{},signal:AbortSignal.timeout(2000)})
  const report=JSON.parse(await request())
  assert.equal(report.static,true);assert.equal(report.children.length,3)
  assert.equal(report.edges.length,2);assert.equal(report.edges[1].conditional,true)
  assert.equal(JSON.parse(await request({moduleId:2,revision:report.revision})).module.path,'left')
  assert.match(await request({revision:'f'.repeat(64)}),/变化/)
  assert.match(await request({moduleId:123}),/未找到模块/)
  assert.match(await request({action:'display'}),/先检查/)
  assert.match(await request({action:'display',revision:report.revision,root:'any'}),/先检查/)
  assert.match(await request({action:'aiStart'}),/编号/)
  binding.mode='read-only'
  assert.match(await request({action:'export',revision:report.revision}),/display/)
  const displayed=JSON.parse(await request({action:'display',revision:report.revision}))
  assert.ok(displayed.displayed&&!displayed.exported&&!displayed.path)
  await assert.rejects(exportGraph(binding,graph,report.revision),/只读/)
  assert.deepEqual(await readdir(root),['network.py'])
  binding.mode='workspace-write'
  const save=await exportGraph(binding,graph,report.revision)
  assert.match(save.path,/^\.dlstudio\/[0-9a-f]{64}\/diagrams\/[0-9a-f]{32}\/model.html$/)
  const doc=await readFile(path.join(root,save.path),'utf8')
  assert.equal(hash(doc),save.sha256);assert.match(doc,/Dual/);assert.doesNotMatch(doc,/DO_NOT_RUN_THIS_SOURCE/)
  assert.ok(!doc.includes(root))
  const next=await exportGraph(binding,graph,report.revision)
  assert.notEqual(next.path,save.path)
  await writeFile(path.join(root,'network.py'),'changed')
  assert.match(await request({action:'display',revision:report.revision}),/变化/)
  await assert.rejects(exportGraph(binding,graph,report.revision),/变化/)
  assert.equal(await readFile(path.join(root,save.path),'utf8'),doc)
})

test('总览首查保留首末、条件和原索引，缺口按原分页定向查找',async t=>{
  const {graph,binding}=await project(t)
  const root={...graph.nodes[0],outRefs:[[0,43]],conditionalOutRefs:[[0,43]],
    portEdges:[{from:1,fromPort:1,to:3,toPort:0},{from:43,fromPort:0,to:1,toPort:0,conditional:true}]}
  const many={...graph,nodes:[root,...Array.from({length:42},(_,i)=>({...graph.nodes[1],id:i+2,path:`f${i}`}))]}
  const revision=studioRevision(binding,many)
  const overview=graphSection(many,revision,undefined,0,[],true,true)
  assert.equal(overview.limited,true)
  assert.equal(overview.childCount,42)
  assert.deepEqual(overview.inRefs,root.inRefs)
  assert.deepEqual(overview.conditionalOutRefs,root.conditionalOutRefs)
  assert.deepEqual(overview.portEdges.at(-1),[43,0,1,0,null,true])
  assert.equal(overview.children[0].id,2)
  assert.equal(overview.children.at(-1).id,43)
  assert.equal(graphSection(many,revision,1,overview.children.at(-1).offset).children[0].id,43)
  assert.ok(Buffer.byteLength(JSON.stringify(overview))<15*1024)
  let tool
  registerGraphSkill({skills:{register(){}},tools:{register:t=>tool=t}},()=>binding,async()=>many)
  const call=extra=>tool.execute({action:'inspect',model:many.id,overview:true,...extra},{})
  assert.deepEqual(JSON.parse(await call({})),JSON.parse(JSON.stringify(overview)))
  for(const options of [{overview:1},{offset:0},{moduleId:1},{measurementOffset:0}])assert.doesNotMatch(await call(options),/^\{/)
})

test('快速交图只复用确定尺寸，保留手写形状，重开时核对补齐后的图解',async t=>{
  const {binding,graph}=await project(t)
  graph.nodes[0].signature={inputs:[{name:'image',kind:'tensor',shape:['B',4]},{name:'label',kind:'tensor',shape:['B',4]}]}
  graph.nodes[0].portEdges=[{from:1,fromPort:0,to:2,toPort:0},{from:1,fromPort:1,to:3,toPort:0}]
  graph.nodes[2].conditional=true
  const entries=[],session={get seq(){return entries.length},readEvents:async(a,b)=>entries.slice(a,b),inheritedEventCount:0}
  let tool
  registerGraphSkill({skills:{register(){}},tools:{register:t=>tool=t}},()=>binding,async()=>graph)
  const args={action:'display',model:graph.id,revision:studioRevision(binding,graph),overview:true,shapes:[[2,4],[2,4]],
    topics:[{title:'投影',steps:[{moduleId:2,title:'左路',from:[],input:[2,4]},{moduleId:3,title:'条件支路',from:[],conditional:true}]}]}
  const text=await tool.execute(args,{signal:t.signal})
  const receipt=JSON.parse(text)
  assert.deepEqual(receipt.fills,[[0,0,null,[2,2]]])
  assert.ok(text.length<2048)
  assert.equal(args.topics[0].steps[0].output,undefined)
  const shown=await drawingFor(binding,graph)
  assert.deepEqual(shown.topics[0].nodes[1].inputs,['[2,4]'])
  assert.deepEqual(shown.topics[0].nodes[1].outputs,['[2,2]'])
  entries.push({type:'tool/call',data:{callId:'s',name:'dlstudio_graph',arguments:JSON.stringify(args)}},
    {type:'tool/result',data:{message:{role:'tool',toolCallId:'s',content:[{type:'text',text}]}}})
  async function reopen(){const fresh={...binding,session,state:{}};await drawingHint(fresh);return drawingFor(fresh,graph)}
  assert.deepEqual(await reopen(),shown)
  receipt.fills[0][3][0]=77
  entries[1].data.message.content[0].text=JSON.stringify(receipt)
  await assert.rejects(reopen(),/变化/)
  const legacy=JSON.parse(await tool.execute({...args,overview:false},{signal:t.signal}))
  assert.equal(legacy.fills,undefined)
  assert.deepEqual((await drawingFor(binding,graph)).topics[0].nodes[1].outputs,['未知'])
})

test('缺少复用边但存在多个调用点时不自动填形状，静态交图错误只影响对应请求',async t=>{
  const {binding,graph}=await project(t)
  graph.nodes[0].signature={inputs:[{name:'image',kind:'tensor',shape:[2,4]},{name:'label',kind:'tensor',shape:[2,4]}]}
  graph.nodes[0].portEdges=[{from:1,fromPort:0,to:2,toPort:0}]
  graph.nodes[1].derivedPorts={callSites:[graph.nodes[0].source,{file:'network.py',line:2}]}
  let tool
  registerGraphSkill({skills:{register(){}},tools:{register:t=>tool=t}},()=>binding,async()=>graph)
  const requestId='c'.repeat(32)
  const args={action:'display',model:graph.id,revision:studioRevision(binding,graph),overview:true,requestId,shapes:[[2,4],[2,4]],
    topics:[{title:'重复',steps:[{moduleId:2,title:'共享层',from:[]}]}]}
  const failure=await tool.execute({...args,revision:'2'.repeat(64)},{signal:t.signal})
  assert.match(failure,/静态绘图未通过。.*版本/)
  assert.equal(binding.state.drawingIssue.requestId,requestId)
  assert.equal(binding.state.drawing,undefined)
  const ok=JSON.parse(await tool.execute(args,{signal:t.signal}))
  assert.equal(ok.fills,undefined)
  assert.equal(binding.state.drawingIssue,undefined)
  assert.deepEqual((await drawingFor(binding,graph)).topics[0].nodes[1].outputs,['未知'])
})

test('跨会话、工作区链接和分页边界均受限',async t=>{
  const {root,graph,binding}=await project(t)
  const many={...graph,nodes:[graph.nodes[0],...Array.from({length:42},(_,i)=>({...graph.nodes[1],id:i+2,path:`f${i}`}))]}
  const page=graphSection(many,'rev',1)
  assert.equal(page.children.length,16);assert.equal(page.nextOffset,16)
  assert.equal(graphSection(many,'rev',1,16).children[0].id,18)
  assert.throws(()=>graphSection(many,'rev',1,900),/分页/)
  const rev=studioRevision(binding,graph)
  await assert.rejects(exportGraph({...binding,scope:hash('other')},graph,rev),/版本/)
  const redirected=path.join(root,'unused')
  await mkdir(redirected);await symlink(redirected,path.join(root,'.dlstudio'),'junction')
  await assert.rejects(exportGraph(binding,graph,rev),/链接/)
  assert.deepEqual(await readdir(redirected),[])
})

test('平台与技能共用宿主扫描器，独立 AI 命令全部撤销，技能不能触发前向',async t=>{
  const {root,graph}=await project(t)
  const session={id:'fixture',inheritedEventCount:0},agent={id:session.id,session}
  const tools=new Map(),commands=new Map(),skills=new Map(),callbacks=[],events=new Map()
  let requests=0
  const {execFileSync}=await import('node:child_process')
  const executable=await realpath(process.platform==='win32'?execFileSync('where.exe',['python'],{encoding:'utf8'}).split(/\r?\n/)[0]:execFileSync('python3',['-I','-B','-S','-c','import sys;print(sys.executable)'],{encoding:'utf8'}).trim())
  const ctx={
    sessions:new Map([[session.id,session]]),workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:()=>({workspaceRoot:root,mode:'workspace-write',sessionId:session.id})},
    sandbox:{confine:async argv=>({argv:['test',...argv],enforcement:'partial'})},
    subprocess:{resolveExecutable:async()=>executable,spawn:spec=>{
      const content=spec.argv.includes('--model')?graph:{models:[{id:graph.id,name:graph.name,file:graph.file,line:graph.line}],warnings:[],scanned:1}
      return {done:Promise.resolve({exitCode:0,signal:null}),terminate(){},waitForExit:async()=>true,
        collected:{stdout:{readFrom:()=>({text:'DLSTUDIO_STATIC_V1 '+JSON.stringify(content)})}}}
    }},
    commands:{register:c=>commands.set(c.name,c)},skills:{register:s=>skills.set(s.name,s)},tools:{register:v=>tools.set(v.name,v)},
    on:(name,fn)=>events.set(name,fn),effect:f=>callbacks.push(f()),
    get:key=>key==='modelController'?{catalog:async()=>({groups:[{id:'demo',name:'Demo',models:[{id:'text'}]}],routableProviders:['demo']})}:
      key==='llm'?{stream:async function*(){requests++;yield {type:'text-delta',text:'demo'};yield {type:'finish',reason:{kind:'stop'}}}}:undefined,
  }
  apply(ctx)
  const signal=AbortSignal.timeout(4000)
  const run=async body=>{
    const r=await commands.get('dlstudio').handler({agent,signal,rawInput:JSON.stringify({root,...body})})
    return r.kind==='success'?JSON.parse(r.text):{error:r.text}
  }
  assert.equal(skills.get(graphSkill.name).content,graphSkill.content)
  assert.deepEqual([...tools.keys()].sort(),['dlstudio_context','dlstudio_graph','dlstudio_project'])
  const inspected=await run({action:'inspectProject',model:graph.id,python:''})
  assert.equal(inspected.id,graph.id,inspected.error)
  for(const action of ['aiCatalog','aiPreview','aiStart','aiStatus','aiCancel']){
    const payload=action==='aiCatalog'?{}:action==='aiPreview'?{provider:'demo',model:'text',graphId:graph.id,revision:inspected.revision}:{previewId:'test'}
    assert.match((await run({action,...payload})).error,/有效的单行诊断请求/)
  }
  const skim=JSON.parse(await tools.get('dlstudio_graph').execute({action:'inspect',model:graph.id},{agent,signal}))
  assert.equal(skim.revision,inspected.revision)
  assert.match(await tools.get('dlstudio_graph').execute({action:'quickRun',model:graph.id},{agent,signal}),/编号/)
  assert.equal(requests,0)
  const output=await run({action:'exportGraph',model:graph.id,revision:inspected.revision})
  assert.equal(output.revision,skim.revision,output.error)
  const paint=()=>tools.get('dlstudio_graph').execute({action:'display',model:graph.id,revision:skim.revision,
    notes:[{moduleId:1,kind:'overview',title:'路径复核',text:'关注两条输入的汇合位置'}],
    topics:[{title:'左右支路',steps:[{moduleId:2,title:'输入投影 × 2',from:[],output:['B',2]},
      {moduleId:3,title:'辅助输入',from:[],output:['B',2]},{moduleId:4,title:'融合',from:[1,2]}]}]}, {agent,signal})
  const filesBefore=await readdir(path.join(root,'.dlstudio',output.path.split('/')[1],'diagrams'))
  const d=JSON.parse(await paint())
  assert.equal(d.canvas,'dlstudio/v1');assert.equal(d.topics,1);assert.equal(d.annotations,1)
  assert.deepEqual(await readdir(path.join(root,'.dlstudio',output.path.split('/')[1],'diagrams')),filesBefore)
  assert.equal((await run({action:'canvasHint'})).drawing.id,d.id)
  const updated=await run({action:'inspectProject',model:graph.id,python:''})
  assert.equal(updated.drawing.topics[0].title,'左右支路');assert.equal(updated.drawing.notes[0].title,'路径复核')
  const spec={action:'exportCanvas',model:graph.id,revision:skim.revision,initialTopic:1,displayId:d.id,shapes:[]}
  const result=await run(spec);assert.equal(result.displayId,d.id,result.error)
  const html=await readFile(path.join(root,result.path),'utf8')
  assert.match(html,/const initialTopic=1;/);assert.match(html,/输入投影 × 2/);assert.match(html,/路径复核/)
  assert.ok((await run({...spec,initialTopic:2})).error)
  const newer=JSON.parse(await paint())
  assert.notEqual(d.id,newer.id);assert.ok((await run(spec)).error)
  events.get('session/disposed')(session)
  assert.ok((await run({action:'exportGraph',model:graph.id,revision:inspected.revision})).error)
  assert.equal(requests,0)
  for(const fn of callbacks.reverse())await fn?.()
})

test('仅以同会话成功的图解工具回执恢复，继承历史、失败和过期证据均不接纳',async t=>{
  const {binding,graph}=await project(t)
  const entries=[],session={get seq(){return entries.length},readEvents:async(a,b)=>entries.slice(a,b),inheritedEventCount:0}
  let tool
  const args={action:'display',model:graph.id,revision:studioRevision(binding,graph),notes:[{kind:'module',title:'复查',text:'查看模块输入',moduleId:2}]}
  registerGraphSkill({skills:{register(){}},tools:{register:value=>{tool=value}}},()=>binding,async()=>graph)
  const response=await tool.execute(args,{agent:{},signal:AbortSignal.timeout(3000)})
  const restarted={...binding,session,state:{}}
  entries.push({type:'tool/call',data:{callId:'a',name:'dlstudio_graph',arguments:JSON.stringify(args)}})
  assert.equal(await lastDisplayRequest(restarted),null)
  entries.push({type:'tool/result',data:{message:{role:'tool',toolCallId:'a',content:[{type:'text',text:response}]}}})
  assert.equal((await drawingHint(restarted)).id,JSON.parse(response).id)
  assert.equal((await drawingFor(restarted,graph)).notes[0].text,'查看模块输入')
  session.inheritedEventCount=1;assert.equal(await lastDisplayRequest(restarted),null)
  session.inheritedEventCount=0;entries[1].data.message.isError=true;assert.equal(await lastDisplayRequest(restarted),null)
  entries[1].data.message.isError=false
  const changed={...restarted,state:{},scope:hash('other workspace')}
  await drawingHint(changed);await assert.rejects(drawingFor(changed,graph),/版本/)
  entries[0].data.arguments=JSON.stringify({...args,notes:[]})
  const altered={...restarted,state:{}}
  await drawingHint(altered);await assert.rejects(drawingFor(altered,graph),/变化/)
  entries.push({type:'working-directory/change',data:{}});assert.equal(await lastDisplayRequest(restarted),null)
})

test('手填维度只用于静态计算，专题说明有版本和来源限制，不嵌入脚本或伪造实测',async t=>{
  const {graph,binding}=await project(t)
  graph.nodes[0].signature={entry:{name:'Dual',file:'network.py',line:1,kind:'class'},inputs:[
    {name:'image',kind:'tensor',shape:['B',3,'H','W'],divisible:{2:4}},
    {name:'label',kind:'tensor',shape:['B',2]}]}
  const shapes=[[1,3,224,224],[1,2]]
  assert.deepEqual(graphShapes(graph,shapes),shapes)
  for(const bad of [[[1,4,224,224],[1,2]],[[1,3,225,224],[1,2]],[[1,3,224,224],[2,2]],[[1,3,224,224]]])assert.throws(()=>graphShapes(graph,bad))
  const note={moduleId:2,kind:'shape',text:'这是按入口给定的尺寸。',title:'输入尺寸'}
  const topic={title:'支路汇合',steps:[{moduleId:2,title:'支路一',from:[]},{moduleId:3,title:'支路二',from:[]},{moduleId:4,title:'汇合',from:[1,2]}]}
  const {revisions,extra}=await graphAdditions(binding,graph,[note],[topic])
  assert.equal(revisions[0].source.file,'network.py');assert.equal(extra[0].edges.length,2)
  for(const bad of [{moduleId:99},{kind:'runtime'},{kind:'training'},{text:'<script>'},{source:{file:'network.py',line:999}}])await assert.rejects(graphAdditions(binding,graph,[{...note,...bad}]))
  await assert.rejects(graphAdditions(binding,graph,[],[{...topic,steps:[{...topic.steps[0],from:[1]}]}]))
  assert.equal(graph.nodes.length,4)
  const entries=measuredCalls({modules:[{id:4,path:'f'}],events:[{kind:'enter',moduleId:4,callId:9,inputs:[{shape:[1,2],slice:{values:[12345]}}]},{kind:'exit',callId:9,outputs:[{shape:[1,4]}]}]})
  assert.deepEqual(entries,[{modulePath:'f',callId:9,inputs:[[1,2]],outputs:[[1,4]]}])
})
