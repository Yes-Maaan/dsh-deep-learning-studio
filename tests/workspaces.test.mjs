import test from 'node:test'
import assert from 'node:assert/strict'
import { studioWorkspaceChoices, studioWorkspaceKey, studioWorkspaceSession, studioWorkspaceTarget } from '../client/workspaces.mjs'

const registry = {
  items:[{workspaceId:'one',path:'D:\\项目',title:'项目',sessionIds:['moved','member']},
    {workspaceId:'two',path:'D:\\分支',title:'分支',sessionIds:[]}],
  archivedSessionIds:['archived']
}
const summary = (id,extra={}) => ({id,cwd:'d:/项目/',displayTitle:id,...extra})
const snapshot = (...rows) => ({ids:rows.map(row=>row.id),byId:Object.fromEntries(rows.map(row=>[row.id,row]))})

test('本地路径匹配支持盘符、分隔符、根目录与 POSIX 大小写',()=>{
  assert.equal(studioWorkspaceKey('D:\\Repo\\'),studioWorkspaceKey('d:/repo'))
  assert.notEqual(studioWorkspaceKey('/repo'),studioWorkspaceKey('/Repo'))
  assert.equal(studioWorkspaceKey('/'),'/')
  for (const path of ['D:','repo','ssh://host/repo','//host/share','\\\\host\\repo','/repo/../other','',null])
    assert.equal(studioWorkspaceKey(path),'')
})

test('工作树切换优先读会话投影，按实际路径提供当前项目和会话选项',()=>{
  const moved = summary('moved',{projectionValues:{workingDirectory:{path:'D:\\分支'}}})
  const list = snapshot(summary('extra'),moved,summary('member'),summary('archived'),summary('child',{parentId:'member'}))
  const {choices,current} = studioWorkspaceChoices(registry,list,'moved')
  assert.equal(current.workspaceId,'two')
  assert.deepEqual(choices.map(ws=>ws.sessions.map(s=>s.id)),[['member','extra'],['moved']])
  assert.equal(studioWorkspaceChoices(registry,list,'extra').current.sessions[0].id,'extra')
  assert.deepEqual(list.ids,['extra','moved','member','archived','child'])
})

test('无投影时使用 cwd，尚未登记的当前工作树允许登记后进入',()=>{
  const list = snapshot(summary('new',{cwd:'/home/repo'}))
  const {current} = studioWorkspaceChoices(registry,list,'new')
  assert.equal(current.path,'/home/repo')
  assert.equal(current.workspaceId,undefined)
  assert.equal(studioWorkspaceChoices(registry,list,'unknown').current,null)
})

test('归档、远端、子会话及投影中的非法路径不能用于绑定',()=>{
  const list = snapshot(summary('archived'),summary('child',{parentId:'member'}),summary('remote',{projectionValues:{workingDirectory:{host:'gpu',path:'D:/项目'}}}),
    summary('invalid',{projectionValues:{workingDirectory:{path:''}}}),summary('mirror'))
  list.projectionsBySession = {mirror:{values:{workingDirectory:{host:'ssh',path:'/home/repo'}}}}
  for (const id of list.ids) assert.equal(studioWorkspaceSession(list,registry,id),null)
  assert.equal(studioWorkspaceChoices(registry,list,'remote').current,null)
})

test('创建预览只接受单级、非设备名且不超过 80 字符的项目名称',()=>{
  assert.equal(studioWorkspaceTarget('C:\\','算法 1.0-a_b'),'C:\\算法 1.0-a_b')
  assert.equal(studioWorkspaceTarget('/','repo'),'/repo')
  assert.equal(studioWorkspaceTarget('/mnt/test','A'.repeat(80)),'/mnt/test/'+'A'.repeat(80))
  for (const name of ['',null,'./folder','../foo','foo\\bar','foo/bar','x.',' a','a ','nul','COM1.txt','lpt²','con .txt','-bad','_bad','a?','x'.repeat(81)])
    assert.equal(studioWorkspaceTarget('C:\\Projects',name),'')
  assert.equal(studioWorkspaceTarget('relative','repo'),'')
})
