// 对工作区自带样例走完整的静态预检、冻结校验、独立前向与记录回读。
import { spawnSync } from 'node:child_process'
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import assert from 'node:assert/strict'
import { compare, redactRecord, validateRecord } from '../plugin/core/records.js'

const python = process.argv[2]
const name = process.argv[3] || new Date().toISOString().replace(/[^\d]/g,'')
if (!python || !path.isAbsolute(python) || !/^[\w-]{1,80}$/.test(name)) {
  throw new Error('请指定可信 Python 解释器的绝对路径。可选的第二个参数为新批次名称。')
}
const root = fileURLToPath(new URL('../',import.meta.url))
const out = path.join(root,'verification',name)
mkdirSync(path.dirname(out),{recursive:true})
mkdirSync(out) // 每次测试必须有自己的空目录。
const runs = new Map(), results=[]
const load = file => JSON.parse(readFileSync(file,'utf8'))

function run(dir,config,args,output) {
  const project=path.join(root,'examples',dir)
  const target=path.join(out,output)
  const child=spawnSync(python,['-I','-B',...args.includes('--preflight')?['-S']:[],
    path.join(root,'plugin','python','studio_runner.py'),'--project',project,'--config',config+'.json',...args,'--output',target],
    {cwd:root,stdio:'ignore',timeout:120000,windowsHide:true,env:{...process.env,CUDA_VISIBLE_DEVICES:'',OMP_NUM_THREADS:'1',MKL_NUM_THREADS:'1'}})
  if(child.error) throw child.error
  if(child.status!==0) throw new Error(`${dir} / ${config} 执行失败，请核对解释器与配置，退出码 ${child.status}`)
  return load(target)
}

for (const [dir,configs] of Object.entries({weather:['fault','studio'],branches:['fault','studio','negative'],sequence:['studio','long'],resnet18:['studio']})) {
  for (const config of configs) {
    const key=`${dir}-${config}`
    const pre=run(dir,config,['--preflight'],key+'.preview.json')
    assert.equal(pre.status,'ready')
    const record=validateRecord(run(dir,config,['--run','--expect-digest',pre.launchDigest],key+'.json'))
    assert.equal(record.launchDigest,pre.launchDigest)
    validateRecord(redactRecord(record))
    const issue = record.events.find(e=>[...(e.inputs||[]),...(e.outputs||[])].some(t=>t.stats.nan+t.stats.posInf+t.stats.negInf>0))
    const first = issue && record.modules.find(m=>m.id===issue.moduleId)
    assert.equal(!!issue,config==='fault')
    if(issue){assert.equal(first.path,dir==='weather'?'check':'scale');assert.equal(issue.occurrence,dir==='weather'?2:1)}
    if(dir==='branches') {assert.equal(record.graph.status,'failed');assert.equal(record.status,'partial')}
    else assert.equal(record.status,'completed')
    const row={name:key,runId:record.runId,status:record.status,modules:record.modules.length,events:record.events.length,edges:record.edges.length,
      fx:record.graph.status,firstAnomaly:issue?{module:first.path,callId:issue.callId,occurrence:issue.occurrence,seq:issue.seq}:null,
      input:record.inputDigest,output:record.outputDigest,parameters:record.source.stateDigest,elapsedMs:record.elapsedMs}
    console.log(`${key} · ${row.status} · ${row.events} 个事件 · ${issue ? `${first.path} 第 ${issue.occurrence} 次调用出现异常` : '未见非有限值'}`)
    results.push(row); runs.set(key,record)
  }
}
for (const prefix of ['weather','branches']) {
  const before=runs.get(`${prefix}-fault`),after=runs.get(`${prefix}-studio`)
  assert.ok(before.inputDigest && before.source.stateDigest)
  assert.equal(before.inputDigest,after.inputDigest)
  assert.equal(before.source.stateDigest,after.source.stateDigest)
  assert.notEqual(before.outputDigest,after.outputDigest)
  console.log(prefix,compare(before,after))
}
writeFileSync(path.join(out,'index.json'),JSON.stringify(results,null,2)+'\n',{flag:'wx'})
console.log(`运行记录已写入 verification/${name}`)
