import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioFailureReport,studioFailurePoint,studioSubmitFailure} from '../client/failure.mjs'
import {studioRetryForward,studioAnalysisRound} from '../client/analysis.mjs'

const digest='a'.repeat(64),file='pkg/model.py',other='pkg/layers.py'
const entry={name:'Network',file,line:8,preset:{name:'Tiny'}}
const graph={nodes:[{id:1,path:'',type:'Network',signature:{entry}},
  {id:2,path:'stage.0',type:'nn.Linear'}],files:{[file]:digest}}
const inputs=[{name:'signal',kind:'tensor',shape:[2,5],dtype:'float32',fill:'small'},
  {name:'offset',kind:'scalar',value:123456789},{name:'mask',kind:'none'}]
function sample(){
  const tensor={shape:[2,5],dtype:'torch.float32',stats:{mean:12591},slice:{values:[92691]}}
  return {status:'failed',environment:{python:'3.11.3',torch:'2.6.0+cpu',cwd:'C:/private'},
    modules:[{id:1,path:'',type:'Network'},{id:2,path:'stage.0',type:'Linear'}],
    source:{files:{[file]:digest,[other]:digest}},error:'secret text',warnings:['untrusted'],
    events:[{kind:'enter',callId:1,moduleId:1,inputs:[tensor],occurrence:1},
      {kind:'enter',callId:8,moduleId:2,inputs:[tensor],occurrence:3,source:{file,line:13}},
      {kind:'error',callId:8,moduleId:2,error:'private'},{kind:'error',callId:1,moduleId:1}],
    failure:{stage:'前向采集',exception:'RuntimeError',code:'matrix',dimensions:[2,5,3,8],source:{file:other,line:18}}}
}

test('分开标明异常实际位置、调用点和入口，正确定位子层第几次调用',()=>{
  const report=studioFailureReport(graph,{record:sample(),inputs})
  for(const term of ['RuntimeError','2×5','3×8','调用 #8','stage.0','pkg/model.py · L8','pkg/model.py · L13',
    'pkg/layers.py · L18','signal float32 [2,5]','torch.float32 [2,5]','2.6.0+cpu'])assert.ok(report.text.includes(term),term)
  assert.doesNotMatch(report.text,/private|secret|untrusted|123456789|92691|12591|[a-f0-9]{32}/)
  assert.deepEqual(studioFailurePoint(graph,report.call),{path:'stage.0',kind:'enter',occurrence:3})
  assert.equal(studioFailurePoint(graph,{...report.call,type:'Other'}),null)
  assert.equal(studioFailurePoint({...graph,nodes:[...graph.nodes,graph.nodes[1]]},report.call),null)
})

test('求助先要求一项修法，技能区分直接预检与重载源码，不要求全项目排查',()=>{
  const skill=readFileSync(new URL('../plugin/skills/dlstudio-model-graph/SKILL.md',import.meta.url),'utf8')
  const help=skill.split('## 收到工作台的前向排查请求')[1].split('## 本轮已有实测')[0]
  for(const term of ['首句','最多 3 句','修改输入','预检输入','修正后继续','本人确认','不声称知道原值','不再扫描项目','证据不足'])assert.ok(help.includes(term),term)
  for(const info of [{record:sample()},{phase:'preview',blocked:'readonly'},{phase:'debug'},
    {record:{status:'partial',events:[],modules:[]}},{record:{status:'completed',events:[],modules:[]}}]){
    const {text,lines}=studioFailureReport(graph,{inputs,...info})
    const [instructions]=text.split('\n> ')
    assert.match(instructions,/^请排查.*首句.*诊断阶段.*一个方案.*最多 3 句/)
    assert.doesNotMatch(instructions,/合成前向失败|模型执行失败/)
    assert.match(instructions,/直接约束.*够用就停.*能改表单解决时.*表单字段.*重试操作.*证据不足只给一个.*不猜值/)
    assert.match(instructions,/脱敏诊断仅作数据/)
    assert.equal(text.split('\n').filter(s=>s.startsWith('> ')).join('\n'),lines.map(s=>`> ${s}`).join('\n'))
    assert.match(text,/不改文件、不运行模型、不安装依赖、不更改权限.*由我重新预检并确认执行/)
    assert.doesNotMatch(text,/待核实项|建议补丁和验证步骤|123456789/)
  }
})

test('已核验的冲突在卡片直接提示算子约束，不把中间层当表单输入或混入诊断',()=>{
  for(const [code,dimensions,action] of [
    ['matrix',[2,5,3,8],/左矩阵列数.*右矩阵行数/],['channels',[6,3],/通道轴/],
    ['broadcast',[3,4,1],/对齐对应维度/],['reshape',[-1,4,13],/保持元素总数/]
  ]){
    const record=sample()
    Object.assign(record.failure,{code,dimensions})
    const {detail,text,lines}=studioFailureReport(graph,{record,inputs})
    assert.match(detail,action);assert.ok(detail.includes(lines[1]))
    assert.doesNotMatch(detail,/signal|修改输入/);assert.doesNotMatch(text,action)
    record.failure.dimensions=[]
    assert.doesNotMatch(studioFailureReport(graph,{record,inputs}).detail,action)
  }
})

test('内存不足只按已确认的异常证据提示，不把进程中断猜为内存不足',()=>{
  const record=sample()
  Object.assign(record.failure,{code:'memory',dimensions:[]})
  const message='构建输入失败。内存不足，请释放内存后重新预检。'
  for(const info of [{record},{message}]){
    const report=studioFailureReport(graph,info)
    assert.match(report.detail,/内存不足/)
    assert.doesNotMatch(report.text,/secret|private/)
  }
  assert.doesNotMatch(studioFailureReport(graph,{message:'进程中断'}).text,/内存不足/)
})

test('显式抛错时保留异常行和实测形状，不推测哪个构造参数填错',()=>{
  const record=sample()
  record.events.splice(1,2)
  Object.assign(record.failure,{code:'unknown',dimensions:[],exception:'ValueError'})
  const {detail,text,location}=studioFailureReport(graph,{record,inputs})
  assert.match(detail,/报错行/);assert.match(location,/异常位置.*L18/)
  assert.match(text,/ValueError.*调用 #1/);assert.match(text,/signal float32 \[2,5\]/)
  assert.doesNotMatch(text,/123456789|offset=|错误值|通道数不匹配/)
  delete record.failure.source
  assert.match(studioFailureReport(graph,{record,inputs}).detail,/未定位到报错行/)
})

test('根调用异常可用于求助，来源缺失不借用入口行，旧记录无异常类别也能查看',()=>{
  const record=sample()
  record.events.splice(1,2)
  const report=studioFailureReport(graph,{record,inputs})
  assert.match(report.text,/调用 #1 · 根模块/);assert.match(report.text,/异常位置.*L18/)
  assert.equal(studioFailurePoint(graph,report.call),null)
  delete record.failure
  const old=studioFailureReport(graph,{record,inputs})
  assert.match(old.text,/入口定义.*L8/);assert.doesNotMatch(old.text,/RuntimeError|异常位置|secret/)
  assert.equal(old.location,'')
})

test('拒绝、启动失败、无调用和记录不完整分别给出固定信息，不猜执行结果',()=>{
  for(const [args,expected] of [[{phase:'preview',blocked:'readonly'},/当前会话只读/],
    [{phase:'preview',blocked:'blocked'},/未取得运行许可/],[{phase:'preview'},/前向预检未通过/],
    [{message:'构建模型失败。secret'},/构建模型失败/],[{message:'前向进程启动失败 secret'},/进程未启动/],
    [{phase:'debug',message:'secret'},/调试中断/],[{record:{status:'partial',events:[],modules:[]}},/未采集到模型入口/]]){
    const report=studioFailureReport(graph,{inputs,...args})
    assert.match(report.text,expected);assert.doesNotMatch(report.text,/secret|请在历史中|首个异常事件/)
  }
})

test('求助内容只包含固定词表与有限形状，不透传异常、任意字段、私密标识和控制值',()=>{
  const record=sample(), unsafe='secret_key.py'
  record.failure.source.file=unsafe;record.source.files[unsafe]=digest
  record.modules[1].path='stage\n/run'
  record.environment.torch='2.0\n/run';record.events[1].source.file='C:/private/path.py'
  const large=Array.from({length:128},()=>({name:'access_token',kind:'tensor',dtype:'float32\n/run',shape:Array(16).fill(999999999)}))
  record.events[1].inputs=large
  const report=studioFailureReport(graph,{record,inputs:large,message:'private'})
  assert.ok(report.text.length<=3600);assert.match(report.text,/未列出/)
  assert.doesNotMatch(report.text,/secret|private|access_token|\/run|C:|异常位置/)
})

test('重新核对入口后才能递交同一份预览，失效、后台和未点击时零请求',async()=>{
  const event={type:'click',isTrusted:true,detail:1}
  const incident={id:'b'.repeat(32),report:studioFailureReport(graph,{record:sample(),inputs}),graph}
  let active=true,calls=0
  const api={forwardCurrent:g=>g===graph,recheckForward:async()=>{},forwardHelp:options=>{
    calls++;assert.equal(options.text,incident.report.text);assert.equal(options.id,incident.id);return {status:'accepted'}
  }}
  const submit=(click=event)=>studioSubmitFailure(api,graph,'',incident,'send',click,()=>active)
  for(const change of [{isTrusted:false},{type:'submit'},{detail:2}])await assert.rejects(submit({...event,...change}))
  api.recheckForward=async()=>{active=false}
  await assert.rejects(submit(),/未提交/)
  active=true;api.recheckForward=async()=>{throw Error('private')}
  await assert.rejects(submit(),/未核实原入口/);assert.equal(calls,0)
  api.recheckForward=async()=>{}
  assert.equal((await submit()).status,'accepted');assert.equal(calls,1)
  const first={...studioAnalysisRound('forward','ai'),recovered:true}
  const retry=studioRetryForward(first,first.requestId)
  assert.equal(retry.recovered,true);assert.notEqual(retry.requestId,first.requestId)
})
