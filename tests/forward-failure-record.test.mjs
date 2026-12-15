import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {realpath} from 'node:fs/promises'
import {redactRecord, studioFailureEvidence, studioMeasurementIssue, validateRecord} from '../plugin/core/records.js'
import {launchSynthetic} from '../plugin/host/process.js'
import {Notice} from '../plugin/host/storage.js'

const source = {file:'模型/helper.py', line:18}
const digest = 'a'.repeat(64)
const synthetic = {synthetic:true}
function fixture(changes = {}) {
  return {schemaVersion:1, projectId:'p', runId:'r', status:'failed', error:'private', warnings:[], edges:[],
    source:{files:{[source.file]:digest}}, modules:[{id:1,path:'',type:'Net',source:{file:source.file,line:2}}],
    events:[{seq:1,kind:'enter',moduleId:1,callId:1,inputs:[]},
      {seq:2,kind:'error',moduleId:1,callId:1,error:'private',source:{file:source.file,line:7}}],
    failure:{stage:'前向采集', exception:'RuntimeError', code:'matrix', dimensions:[2,3,4,5],
      reason:'private', source:{...source, text:'private'}, ...changes},
    graph:{status:'skipped',nodes:[],edges:[]}}
}

test('root failure survives synthetic redaction and is reconstructed from codes only', () => {
  const record = validateRecord(redactRecord(fixture(), synthetic))
  assert.ok(!JSON.stringify(record).includes('private'))
  assert.deepEqual(studioFailureEvidence(JSON.parse(JSON.stringify(record))), {
    stage:'前向采集', exception:'RuntimeError', reason:'矩阵乘法维度不匹配，左矩阵为 2×3，右矩阵为 4×5。', source})
  assert.equal(studioFailureEvidence(redactRecord({...fixture(), synthetic:true})), null)
  const old = fixture()
  delete old.failure
  assert.equal(studioFailureEvidence(old), null)
  assert.deepEqual(redactRecord(old, synthetic), redactRecord(old))
  for (const [code, dimensions, expected] of [['channels',[3,2],/预期 3，实际 2/],
    ['reshape',[-1,2,7],/7 个元素.*\[-1, 2\]/], ['broadcast',[2,5,0],/维度 0.*2 和 5/], ['unknown',[],/未识别/]]) {
    assert.match(studioFailureEvidence(redactRecord(fixture({code,dimensions}), synthetic)).reason, expected)
  }
})

test('内存分配失败保留固定说明，输出校验失败与模型失败分开',()=>{
  for(const exception of ['MemoryError','OutOfMemoryError','RuntimeError']){
    const clean=redactRecord(fixture({code:'memory',exception,dimensions:[]}),synthetic)
    assert.match(studioFailureEvidence(clean).reason,/内存不足/)
    assert.match(studioMeasurementIssue(clean),/内存不足/)
    assert.equal(clean.error,studioMeasurementIssue(clean))
    assert.doesNotMatch(JSON.stringify(clean),/private/)
  }
  const warning='前向已返回，校验输出时内存不足。'
  const record={...fixture(),status:'partial',error:null,warnings:[warning,'private'],events:[]}
  assert.equal(studioMeasurementIssue(redactRecord(record,synthetic)),warning)
  assert.doesNotMatch(JSON.stringify(redactRecord(record,synthetic)),/private/)
})

test('reject invalid failure fields and recheck after serialization', () => {
  for (const changes of [{stage:'private'}, {code:'__proto__'}, {exception:'private'}, {exception:'TypeError'},
    {code:'memory',dimensions:[1]}, {code:'memory',dimensions:[],exception:'TypeError'},
    {dimensions:[2,3,4,'private']}, {dimensions:[2,3,4,5,6]}, {dimensions:[2,3,4,-1]}, {dimensions:[2,3,4,1e9]},
    {dimensions:[2,3,4,1.5]}, {code:'reshape',dimensions:[-1,-1,5]}, {code:'unknown',dimensions:[1]}]) {
    const record = fixture(changes)
    assert.equal(redactRecord(record,synthetic).failure, undefined)
    assert.equal(studioFailureEvidence(record), null)
  }
  assert.equal(studioFailureEvidence({...fixture(),events:[]}), null)
  assert.equal(studioFailureEvidence({...fixture(),status:'completed'}), null)
})

test('never fall back to module definition or call site when source is unverified', () => {
  for (const file of ['../private.py','C:/private.py','/private.py','a\\b.py','x\n.py','.dlstudio/private.py','foo.md','a\u202e.py']) {
    const record = fixture({source:{file,line:1}})
    record.source.files[file] = digest
    assert.equal(studioFailureEvidence(record).source, undefined)
  }
  for (const location of [null, {...source,line:0}, {...source,line:'1'}, {file:'other.py',line:1}]) {
    const clean = redactRecord(fixture({source:location}),synthetic)
    assert.equal(clean.failure.source, undefined)
    assert.equal(studioFailureEvidence(clean).source, undefined)
  }
  const record = fixture()
  record.source.files[source.file] = 'invalid'
  assert.equal(redactRecord(record, synthetic).failure.source, undefined)
})

test('synthetic launch and construction failures with no events give fixed notices', async () => {
  const python = await realpath(execFileSync('python',['-I','-B','-S','-c','import sys; print(sys.executable)'],{encoding:'utf8'}).trim())
  const binding = {root:process.cwd(), mode:'workspace-write', projectId:'p', session:{id:'test'}, guard(){}}
  const spec = {entry:{file:'model.py',name:'Net',line:1}, inputs:[], seed:17}
  const preview = {schemaVersion:1,projectId:'p',launchDigest:digest,status:'ready'}
  let value = preview
  const ctx = {sandbox:{confine:argv=>({argv:['wrapped',...argv],enforcement:'full'})},
    subprocess:{resolveExecutable:()=>python, spawn(){
      if (!value) throw new Error('private')
      return {done:Promise.resolve({signal:null,exitCode:value===preview?0:1}), terminate(){}, waitForExit:()=>true,
        collected:{stdout:{readFrom:()=>({text:`DLSTUDIO_V1 ${JSON.stringify(value)}\n`})}}}
    }}}
  const run = prior=>launchSynthetic(ctx,binding,python,spec,new AbortController().signal,prior)
  const prior = {...await run(),expires:Date.now()+60000}
  for (const stage of ['构建模型','构建输入','加载 PyTorch 与采集模块','前向采集']) {
    value = {...preview,status:'failed',events:[],error:`${stage}失败 · private`}
    await assert.rejects(run(prior), e=>e instanceof Notice && e.message.startsWith(stage) && !e.message.includes('private'))
    value.error=`${stage}失败 · 内存不足`
    await assert.rejects(run(prior), e=>e instanceof Notice && e.message.startsWith(stage) && e.message.includes('内存不足'))
  }
  value = null
  await assert.rejects(run(prior), e=>e instanceof Notice && e.message.startsWith('前向进程启动失败') && !e.message.includes('private'))
})
