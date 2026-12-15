import test from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import path from 'node:path'
import {algorithmSkill} from '../plugin/host/bundled-skills.js'

test('普通会话直接加载初始化技能，日常任务只沿用项目规定',async()=>{
  const {name,description,content,resourceBase,invocation}=algorithmSkill
  assert.equal(name,'algorithm-development')
  assert.deepEqual(invocation,{modelInvocable:true,userInvocable:true})
  assert.match(description,/仅用于初始化.*已有项目/)
  assert.doesNotMatch(description,/训练|总结|比较结果|提交|晋升/)
  assert.match(content,/普通会话.*无需进入平台/)
  assert.match(content,/日常训练、实验总结.*无需再次初始化/)
  assert.match(content,/当前实验版本的计划、评价协议和本地模板/)
  assert.match(content,/已有模板就沿用，不覆盖/)
  assert.match(content,/只有明确采用 v1 并要求核对时/)
  for(const phrase of ['是否批准将以上分工规则写入该项目的项目指令？','完全权限','不写入','重新展示','不授予上传','轻量结构化记录','明确批准晋升']){
    assert.ok(content.includes(phrase),phrase)
  }
  assert.equal(resourceBase.kind,'directory')
  for(const [,ref] of content.matchAll(/\]\(([^)]+)\)/g)){
    const file=path.resolve(resourceBase.path,ref)
    assert.ok(!path.relative(resourceBase.path,file).startsWith('..'))
    assert.ok((await readFile(file,'utf8')).trim())
  }
})

test('图表优先的起稿可以脱离插件使用，不指定领域评分或强制验证曲线',async()=>{
  const file=path.join(algorithmSkill.resourceBase.path,'templates/实验总结模板.md')
  const template=await readFile(file,'utf8')
  for(const part of ['实验目的与配置','实际生效配置','数据与样本','划分','训练损失曲线','平滑窗口','未记录验证损失','仅做评估','指标图','对照','少量小表','底表或附录','证据','自由修改']){
    assert.ok(template.includes(part),part)
  }
  assert.doesNotMatch(template,/降水|雷达|ERA5|\b(?:TS|BIAS|RMSE)\b|^\||[A-Z]:[\\/]|algorithm-development|!\[.*?\]\(/m)
})
