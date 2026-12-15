import test from 'node:test'
import assert from 'node:assert/strict'
import {studioBridge} from '../client/bridge.mjs'
import {prepareStudioSkill,studioAuditPrompt,studioReviewPrompt,studioSkillPrompt,studioSkillRetry} from '../client/conversation.mjs'

const name='algorithm-development',path='D:/package/skills/algorithm-development/SKILL.md'
function fixture(){
  const commands=[],writes=[],sessionId='A',workspace='/project'
  const state={draft:'',draftRev:1,phase:'plain',attachmentIds:[]}
  const binding={sessionId,ctx:{},session:{getSnapshot:()=>({sessionId,openState:'open'})}}
  const ref={sessionId,binding}
  const catalog={skills:[{name,path}],bundle:{version:1,path}}
  const remote={workspaceFiles:{readBytes(){}},commands:{async execute(id,line){
    commands.push([id,line])
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(catalog.bundle)}}}
  }},skills:{async list({sessionId}){
    assert.equal(sessionId,'A')
    return {ok:true,value:{skills:catalog.skills}}
  }}}
  const ctx={get:()=>remote,sessions:{binding:()=>binding,list:{getSnapshot:()=>({byId:{A:{id:sessionId,cwd:workspace}}})}},
    conversation:{input:{for:()=>({state:{getSnapshot:()=>state},canInsertReferences:()=>true}),
      requestDraftInitialization(target,options){assert.equal(target,binding);writes.push(options);state.draft=options.prompt;return 'applied'}}}}
  const api=studioBridge(ctx,{sessionId,workspace},new AbortController().signal,x=>x)
  return {catalog,remote,state,ref,commands,writes,prepare:kind=>prepareStudioSkill(ctx,api,ref,()=>true,kind)}
}

test('三种草稿均使用同一随包短命令，重复准备不追加，不提交',async()=>{
  for(const [kind,prompt] of [['create',studioSkillPrompt],['audit',studioAuditPrompt],['review',studioReviewPrompt]]){
    const f=fixture()
    f.catalog.skills[0].path=path.replaceAll('/','\\').toLowerCase()
    await f.prepare(kind)
    await f.prepare(kind)
    assert.deepEqual(f.commands,Array(2).fill(['A','/dlstudio {"action":"algorithmSkill"}']))
    assert.deepEqual(f.writes,[{prompt,whenDraftExists:'keep'}])
    assert.match(prompt,/^\/algorithm-development /)
    assert.equal(prompt.split('/algorithm-development').length,2)
    assert.ok(prompt.length<180)
  }
  for(const text of ['当前项目','只读','纯数据目录','改造建议','实验版本','总结模板','不写文件','不运行项目','不读样本或权重'])assert.ok(studioAuditPrompt.includes(text),text)
})

test('同名覆盖、来源缺失、旧宿主或查询异常时所有快捷入口均保留草稿，不透出路径',async()=>{
  for(const kind of ['create','audit','review'])for(const [patch,error] of [
    [f=>{f.catalog.skills=[{name,path:'/private/project/SKILL.md'}]},/同名/],
    [f=>{f.catalog.skills=[{name}]},/技能预览/],
    [f=>{f.catalog.bundle={version:1}},/技能预览/],
    [f=>{f.catalog.bundle={version:2,path}},/技能预览/],
    [f=>{f.catalog.skills.push({name,path})},/技能预览/],
    [f=>{f.remote.commands.execute=async()=>{throw Error('/private/local')}},/技能预览/],
  ]){
    const f=fixture();patch(f)
    await assert.rejects(f.prepare(kind),e=>error.test(e.message)&&!/private|SKILL.md|package/.test(e.message))
    assert.deepEqual(f.writes,[])
  }
  const f=fixture();f.catalog.skills=[]
  await assert.rejects(f.prepare('audit'),/没有可用/)
  f.remote.skills.list=async()=>{throw Error('/private/project')}
  await assert.rejects(f.prepare('audit'),/技能预览/)
  assert.deepEqual(f.writes,[])
})

test('同名技能未解析到随包文件时不回退到其他命令，恢复来源后正常重试',async()=>{
  for(const kind of ['create','audit','review']){
    const f=fixture()
    f.catalog.skills=[{name,path:'/user/old'},{name:'other',path}]
    await assert.rejects(f.prepare(kind),/同名/)
    assert.equal(f.writes.length,0)
    f.catalog.skills[0].path=path
    assert.equal(await f.prepare(kind),true)
    assert.match(f.state.draft,/^\/algorithm-development /)
    assert.equal(f.writes.length,1)
  }
})

test('等待核验时变更草稿、附件、绑定或会话一律保留现场',async()=>{
  for(const change of [f=>f.state.draftRev++,f=>f.state.draft='user',f=>f.state.attachmentIds.push('user'),
    f=>f.state.phase='sending',f=>f.ref.binding={...f.ref.binding},f=>f.ref.sessionId='B']){
    const f=fixture(),pending=f.prepare('audit')
    change(f)
    await assert.rejects(pending,/已变化|已保留|不可编辑|已改变/)
    assert.deepEqual(f.writes,[])
  }
})

test('占用解除后按提示重试原来的草稿类型',async()=>{
  for(const [kind,label,prompt] of [['create','重试初始化',studioSkillPrompt],['audit','重试规范检查',studioAuditPrompt],['review','重试分工检查',studioReviewPrompt]]){
    const f=fixture()
    f.state.draft='保留'
    const error=await f.prepare(kind).catch(e=>e)
    const retry=studioSkillRetry(kind,error.message)
    assert.equal(retry.label,label)
    assert.match(retry.text,/已有草稿/)
    assert.equal(f.state.draft,'保留')
    f.state.draft=''
    await f.prepare(retry.retry)
    assert.deepEqual(f.writes,[{prompt,whenDraftExists:'keep'}])
  }
})
