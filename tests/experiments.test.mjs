import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, mkdir, writeFile, symlink, link, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { experimentIndex } from '../plugin/host/experiments.js'
import { hash, readLocal } from '../plugin/host/storage.js'
import { dlsExperimentExcerpts } from '../client/experiments.mjs'

async function fixture(t) {
  const root = await realpath(await mkdtemp(path.join(tmpdir(), 'dls-exp-')))
  t.after(async () => {
    assert.equal(path.dirname(root), await realpath(tmpdir()))
    assert.match(path.basename(root), /^dls-exp-[\w-]+$/)
    await rm(root,{recursive:true,force:true})
  })
  async function add(file,text) {
    const absolute = path.join(root,file)
    await mkdir(path.dirname(absolute),{recursive:true})
    await writeFile(absolute,text)
    return absolute
  }
  const signal = new AbortController().signal
  const scan = (guard=()=>{}) => experimentIndex({root,guard,mode:'read-only'},signal)
  const read = async row => {
    const bytes = await readLocal(root,row.path,256*1024)
    assert.equal(hash(bytes),row.sha256)
    return new TextDecoder().decode(bytes)
  }
  return {root,add,scan,read,signal}
}

test('only bounded relative metadata enters receipts, with matching topic and precise source lines',async t=>{
  const {add,scan,read,signal} = await fixture(t)
  await add('实验资料/位置/计划.md','# 实验设计\n## 预期结论\n模型可能改善')
  await add('实验资料/位置/消融计划.md','对照计划\n===\n指标待定')
  await add('实验资料/位置/运行索引.md','# 忽略')
  await add('报告/实验/位置/合成对照.md','\uFEFF# 区域验证\r\n引言\r\n```py\r\n## 结论\r\n误报\r\n```\r\n## 1　实验问题与结论\r\n未达目标。[见计划](../../计划.md)')
  await add('报告/工程/复核.md','---\nname: example\n---\n# 工程记录\n状态：待执行')
  await add('specs/001/plan.md','# 补充计划\n内容')
  await add('specs/001/spec.md','# 排除')
  const index = await scan()
  assert.equal(index.partial,false)
  assert.doesNotMatch(JSON.stringify(index),/可能改善|引言|误报|未达目标|待执行|指标待定|运行索引/)
  const {items} = await dlsExperimentExcerpts(index,read,signal)
  assert.deepEqual(items.map(r=>r.kind),['plan','plan','experiment','engineering','spec'])
  assert.equal(items[0].topic,items[2].topic)
  assert.equal(items[2].line,8)
  assert.equal(items[2].section,'conclusion')
  assert.equal(items[2].excerpt,'未达目标。')
  assert.equal(items[2].clipped,true)
  assert.equal(items[3].section,'progress')
  assert.equal(items[3].titleLine,4)
  assert.ok(items.some(r=>r.title==='对照计划'))
})

test('引用链接之后的限定语没有被摘录时，必须提示内容不完整',async t=>{
  const {add,scan,read,signal}=await fixture(t)
  await add('报告/实验/方案/测量.md','# 验证\n## 结论\n效果提升[见表](#表)仅出现在训练集。')
  const {items}=await dlsExperimentExcerpts(await scan(),read,signal)
  assert.equal(items[0].line,3)
  assert.equal(items[0].clipped,true)
})

test('fenced headings, comments and anticipated outcomes are not evidence',async t=>{
  const {add,scan,read,signal} = await fixture(t)
  await add('报告/实验/试验/报告.md','# 试验\n~~~~\n## 结论\n假结论\n~~~~\n<!--\n## 结论\n假结论\n-->\n## 预期结论\n需要更多样本。')
  await add('报告/工程/测试.md','# 进展\n前言\n**结论：** 未通过。')
  const index = await scan()
  const {items} = await dlsExperimentExcerpts(index,read,signal)
  assert.equal(items[0].section,'summary')
  assert.equal(items[0].excerpt,'需要更多样本。')
  assert.equal(items[1].section,'conclusion')
  assert.equal(items[1].line,3)
  await add(items[1].path,'# 文件已变更')
  const stale = (await dlsExperimentExcerpts(index,read,signal)).items[1]
  assert.ok(stale.stale && !stale.excerpt)
})

test('a conclusion written within a heading stays out of the command result', async t=>{
  const {add,scan,read,signal} = await fixture(t)
  await add('报告/实验/主题/复核.md','# 结论：收益未通过复核\n内容')
  const index = await scan()
  assert.doesNotMatch(JSON.stringify(index),/收益/)
  const {items} = await dlsExperimentExcerpts(index,read,signal)
  assert.equal(items[0].section,'conclusion')
  assert.equal(items[0].line,1)
  assert.equal(items[0].excerpt,'# 结论：收益未通过复核')
})

test('templates, raw data, credentials, hard links, junctions and oversized files stay out',async t=>{
  const {root,add,scan,read,signal} = await fixture(t)
  for (const file of ['实验/模板/报告.md','实验/凭据/报告.md','实验/raw/报告.md','工程/.env.md','工程/secret.md','工程/模板.md','实验/data/报告.md']) await add('报告/'+file,'# 隐藏')
  const privateFile = await add('excluded/hidden.md','# 隐藏')
  await symlink(path.dirname(privateFile),path.join(root,'报告/实验/引用'),'junction')
  await link(privateFile,path.join(root,'报告/工程/链接.md'))
  await add('报告/工程/超限.md','x'.repeat(256*1024+1))
  await add('报告/工程/验证.md','# API_KEY=abcd\npassword=abcd\nC:\\private\\work\n可见文字')
  const index = await scan()
  assert.equal(index.partial,true)
  assert.equal(index.items.length,1)
  assert.doesNotMatch(JSON.stringify(index),/隐藏|abcd|private/)
  assert.equal((await dlsExperimentExcerpts(index,read,signal)).items[0].excerpt,'可见文字')
  await assert.rejects(dlsExperimentExcerpts({items:[{kind:'plan',path:'实验资料/../x.md'}]},read,signal))
})

test('bounded index, cancellation and loss of session binding',async t=>{
  const {root,add,scan,signal} = await fixture(t)
  for (let i=0;i<65;i++) await add(`报告/工程/${i}.md`,'# 报告\n正文')
  const index = await scan()
  assert.equal(index.items.length,64)
  assert.equal(index.partial,true)
  await assert.rejects(scan(()=>{throw new Error('expired')}),/expired/)
  await assert.rejects(experimentIndex({root,guard(){}},AbortSignal.abort()),{name:'AbortError'})
  assert.equal(signal.aborted,false)
})
