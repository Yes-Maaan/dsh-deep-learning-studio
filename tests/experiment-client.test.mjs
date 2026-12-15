import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioApplyExperiment,studioExperimentContext,studioExperimentCost,studioExperimentHold,studioExperimentLabel,studioExperimentPrompt,studioExperimentRequest,studioExperimentRoute,studioExperimentSettings,studioLoadExperiment} from '../client/experiment-client.mjs'
import {studioForwardEdit,studioAutoPreflight,studioForwardTransition} from '../client/forward.mjs'
import {studioReviewPreflight} from '../client/forward-review.mjs'
import {studioDraftOptions,studioAnalysisRound,studioMeasuredRound,studioResumeMeasurement,studioRetryForward,studioReuseRequest} from '../client/analysis.mjs'
import {studioGraphPrompt} from '../client/conversation.mjs'
import {resolveStudioDraft,studioInputBytes} from '../plugin/core/input-spec.js'

const selection={file:'configs/private/project.yaml',head:'a'.repeat(40),mode:'original'}
const experiment={...selection,digest:'b'.repeat(64)}
const signature={entry:{name:'Toy',kind:'class',file:'toy.py',line:1,required:['steps','enabled']},inputs:[
  {name:'x',kind:'tensor',shape:['B',3,'H','W'],example:[1,3,32,32]},
  {name:'mask',kind:'tensor',shape:['B','H','W'],optional:true,default:null,dtype:'bool'},
  {name:'rate',kind:'scalar'},{name:'flag',kind:'bool'},{name:'extra',kind:'tensor',optional:true,default:null}
]}
const graph={id:'c'.repeat(16),projectId:'p',revision:'d'.repeat(64),nodes:[{signature}]}
const plan={model:graph.id,experiment,params:{steps:0,enabled:false},summary:'internal',effective:'{"private":true}',inputs:[
  {name:'x',kind:'tensor',shape:[4,3,256,128],dtype:'float16',fill:'randn'},
  {name:'mask',kind:'tensor',shape:[4,256,128],dtype:'bool',fill:'ones'},
  {name:'rate',kind:'scalar',value:0},{name:'flag',kind:'bool',value:false},{name:'extra',kind:'none',value:null}
]}
const resolve=form=>resolveStudioDraft(signature,form.rows,form.bindings,form.params)

test('可用配置优先，缺少 Git 或全部不可用时保留已有入口与预约',()=>{
  const blocked={file:'bad',reason:'已修改'}
  for(const files of [[],[blocked]]){
    assert.equal(studioExperimentRoute({files},null),'forward')
    assert.equal(studioExperimentRoute({files},{}),'reuse')
  }
  assert.equal(studioExperimentRoute({files:[blocked,{file:'ok'}]},{}),'experiment')
  const round=studioAnalysisRound('experiment','ai')
  assert.equal(studioAutoPreflight(round,{field:'preview'},{visible:true,modelPane:true,scope:'a'}),false)
  const permit={requestId:round.requestId,scope:'a',expires:100}
  assert.equal(studioForwardTransition(permit,round,true,'a',1).action,'revoke')
  assert.equal(studioForwardTransition(permit,{...round,phase:'forward'},true,'a',1).action,'consume')
})

test('重定向只检查指定入口，二次解析必须保持相同文件、版本、规模与摘要',async()=>{
  const from={graph:{id:'old',projectId:'p'}},to={graph},catalog={models:[{id:graph.id}]}
  const calls=[]
  let second=plan
  const api={async experimentPlan(body){calls.push(body.model);return body.model==='old'?{model:graph.id,experiment,inputs:[]}:second},
    async structure(id){calls.push('structure:'+id);return to}}
  const load=(valid=()=>true)=>studioLoadExperiment(api,from,catalog,selection,'',valid)
  assert.deepEqual(await load(),{target:to,plan})
  assert.deepEqual(calls,['old','structure:'+graph.id,graph.id])
  for(const patch of [{digest:'changed'},{mode:'light'},{head:'changed'},{file:'else'}]){
    second={...plan,experiment:{...experiment,...patch}}
    await assert.rejects(load(),/变化/)
  }
  calls.length=0
  assert.equal(await load(()=>false),null)
  assert.deepEqual(calls,['old'])
  catalog.models=[]
  await assert.rejects(load(),/扫描/)
})

test('入口歧义时仅返回候选，主动选择后两次核对均带所选 ID，引用不含额外字段',async()=>{
  const view={graph:{id:'A',projectId:'p'}},choices=[view.graph,graph],calls=[]
  const api={async experimentPlan(body){
    calls.push(body)
    if(!body.selected)return {choices,model:'A',experiment,inputs:[]}
    return body.model==='A'?{model:graph.id,experiment}:plan
  },async structure(){return {graph}}}
  const state={view,catalog:{models:choices},selection,valid:()=>true,owned:()=>true}
  assert.deepEqual(await studioApplyExperiment(api,state,()=>assert.fail('禁止默选入口')),choices)
  assert.deepEqual(calls,[{...selection,model:'A'}])
  const chosen={...selection,selected:graph.id}
  assert.equal((await studioLoadExperiment(api,view,state.catalog,chosen,'',state.valid)).plan,plan)
  assert.deepEqual(calls.slice(1),[{...chosen,model:'A'},{...chosen,model:graph.id}])
  assert.equal(Object.hasOwn(plan.experiment,'selected'),false)
})

test('重定向后解析或填表失败、切换面板均重检原入口与版本，成功才发布新入口',async()=>{
  const view={graph:{id:'A',projectId:'p',revision:'original'}},catalog={models:[{id:graph.id}]}
  for(const stage of ['parse','form','away','history','revision','success']){
    let here=true,current='A',published=false
    const api={
      async structure(id){current=id;return {graph}},
      async experimentPlan({model}){
        if(model==='A')return {model:graph.id,experiment}
        if(stage==='parse')throw Error('解析失败')
        if(stage==='form'||stage==='revision')return {...plan,inputs:[]}
        if(stage==='away')here=false
        return plan
      },
      async measurementList(){if(stage==='history')here=false;return {rows:[]}},
      async recheckForward(original,python){
        assert.equal(original,view.graph);assert.equal(original.revision,'original');assert.equal(python,'runtime')
        current=original.id
        if(stage==='revision')throw Error('版本已变化，请重新分析。')
      }
    }
    const run=studioApplyExperiment(api,{view,catalog,python:'runtime',selection,valid:()=>here,owned:()=>true},(target,next)=>{
      published=true;assert.equal(target.graph,graph);assert.equal(next.settings.small,false)
    })
    if(['parse','form','revision'].includes(stage))await assert.rejects(run,stage==='revision'?/版本已变化/:/解析失败|签名/)
    else await run
    assert.equal(current,stage==='success'?graph.id:'A');assert.equal(published,stage==='success')
  }
})

test('真实表单保留原尺寸、布尔值、数值零及可选分支，按实际 dtype 计算字节，不启动小尺寸重算',()=>{
  const form=studioExperimentSettings(signature,plan,'python')
  assert.equal(form.small,false)
  const resolved=resolve(form)
  assert.deepEqual(resolved.inputs,plan.inputs)
  assert.deepEqual(resolved.params,plan.params)
  assert.equal(studioExperimentCost(form.rows),4*256*128*7)
  assert.equal(studioExperimentCost(form.rows),studioInputBytes(resolved.inputs))
  const large={...form,rows:studioForwardEdit(signature.inputs,form.rows,0,{shape:'[400,3,256,128]'})}
  assert.ok(studioExperimentCost(large.rows)>64*1024*1024)
  assert.throws(()=>resolve(large),/冲突|64 MiB/)
  assert.equal(form.rows[0].shape,'[4, 3, 256, 128]')
  assert.match(studioExperimentLabel(experiment),/a{10} · configs\/private\/project.yaml · 实验原始尺寸/)
})

test('未解析轴留下缺口，不取示例。补填尺寸和参数后按最终表单匹配，不能携带解释器或票据',()=>{
  const incomplete={...plan,inputs:[{name:'x',kind:'tensor'},null,...plan.inputs.slice(2)],axes:[[4,3,null,128],null],params:{enabled:false}}
  const form=studioExperimentSettings(signature,incomplete,'private')
  assert.equal(form.rows[0].shape,'[4, 3, ?, 128]')
  assert.equal(studioExperimentCost(form.rows),null)
  assert.throws(()=>resolve(form),/补全/)
  form.rows=studioForwardEdit(signature.inputs,form.rows,0,{shape:'[4,3,56,128]'})
  assert.throws(()=>resolve(form),/steps/)
  form.params.steps='5'
  const resolved=resolve(form)
  assert.equal(resolved.inputs[1].kind,'none')
  const body=studioExperimentRequest(graph,resolved,experiment)
  assert.deepEqual(body,{model:graph.id,revision:graph.revision,inputs:resolved.inputs,params:resolved.params,experiment})
  assert.equal(studioExperimentRequest(graph,{error:'missing'},experiment),null)
  assert.throws(()=>studioExperimentSettings(signature,{...plan,inputs:[...plan.inputs].reverse()}),/顺序/)
})

test('待核验、命中和异常均阻止预检。精确复用强制携带配置引用和表单，拒绝其他规模和旧记录',()=>{
  for(const result of [{pending:true},{row:{}},{error:'stale'}])assert.equal(studioExperimentHold(result),true)
  for(const result of [null,{row:null},{notice:'retry'}])assert.equal(studioExperimentHold(result),false)
  const row={runId:'e'.repeat(32),experiment},snapshot=resolve(studioExperimentSettings(signature,plan))
  const request=studioReuseRequest(row,snapshot,'request',experiment)
  assert.deepEqual(request,{runId:row.runId,legacy:false,requestId:'request',experiment,inputs:snapshot.inputs,params:snapshot.params})
  assert.throws(()=>studioReuseRequest(row,{},'request',experiment),/核对/)
  assert.throws(()=>studioReuseRequest(row,snapshot,'request',{...experiment,mode:'light'}),/不符/)
  assert.throws(()=>studioReuseRequest({...row,legacy:true},snapshot,'request',experiment),/不符/)
})

test('权限重检与失败重试保留实验配置，不继承上次请求号',async()=>{
  const calls=[],api={async recheckForward(){calls.push('recheck')},async quickPreview(body){calls.push(body);return {ticket:'fresh'}}}
  const {inputs,params}=resolve(studioExperimentSettings(signature,plan))
  await studioReviewPreflight(api,{graph,experiment,inputs,params,path:'python',valid:()=>true})
  assert.deepEqual(calls,['recheck',{model:graph.id,revision:graph.revision,inputs,params,python:'python',experiment}])
  const round={...studioAnalysisRound('forward','ai'),plan},retry=studioRetryForward(round,round.requestId)
  assert.equal(retry.plan,plan);assert.notEqual(retry.requestId,round.requestId)
})

test('实验失败转调试时预检仍按配置，仅回到 AI 前向时查询匹配',()=>{
  const ai={mode:'ai',phase:'forward',plan}
  const debug={mode:'program',phase:'ready',returnToAI:true,plan}
  assert.deepEqual(studioExperimentContext(debug),{plan,experiment,match:null})
  assert.deepEqual(studioExperimentContext(ai),{plan,experiment,match:experiment})
  for(const phase of ['choice','experiment','reuse','waiting']){
    assert.deepEqual(studioExperimentContext({...ai,phase}),{plan:null,experiment:undefined,match:null})
  }
})

test('恢复只等待，草稿仅带短摘要、提交和规模，拒绝错配回执和路径注入',()=>{
  const record=JSON.parse(readFileSync(new URL('../verification/transformer/demo.json',import.meta.url),'utf8'))
  const shapes=record.events.find(e=>e.kind==='enter').inputs.map(t=>t.shape)
  const first={...studioAnalysisRound('forward','ai'),plan}
  const active={runId:record.runId,persistent:true,measurementId:first.requestId,measurementExpires:1,reused:true,shapes,experiment,head:experiment.head}
  const round=studioMeasuredRound(first,{...active,record},shapes)
  assert.equal(round.plan,undefined)
  const restored=studioResumeMeasurement(graph,active,record).round
  assert.equal(restored.phase,'waiting')
  const opts=studioDraftOptions(restored,graph,record,false,()=>true)
  assert.equal(opts.experiment.file,undefined)
  const prompt=studioGraphPrompt(graph,opts.requestId,opts.measured,opts.statsGap,opts.reused,opts.experiment)
  assert.match(prompt,/复用.*未重新运行/);assert.match(prompt,/b{10}.*a{10}.*实验原始尺寸.*优先.*实测/)
  assert.doesNotMatch(prompt,/private|internal|a{40}|b{64}|yaml/)
  assert.equal(studioExperimentPrompt({...experiment,digest:'private\n/new'}),'')
  assert.match(studioExperimentPrompt({...experiment,mode:'light'}),/轻量验证/)
  assert.throws(()=>studioMeasuredRound(first,{...active,record,experiment:null},shapes),/不一致/)
})
