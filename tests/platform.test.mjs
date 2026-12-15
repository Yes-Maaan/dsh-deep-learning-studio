import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioNativeStyles,studioPaneWidths,studioPlatformModes} from '../client/platform.mjs'
import {studioChatBinding} from '../client/conversation.mjs'

function modeFixture(){
  const modes=studioPlatformModes(),registry={archivedSessionIds:[]}
  const row=(id,cwd)=>({id,cwd})
  const list={phase:'ready',state:'idle',byId:{a:row('a','D:\\Lab'),b:row('b','/other'),c:row('c','d:/lab/')}}
  const enter=(id,prior,extra)=>modes.enter({sessionId:id,workspace:list.byId[id].cwd,...extra},prior)
  const show=(id,panel=null)=>{modes.sync(id,list,registry,panel);return modes.current()}
  return {modes,registry,list,enter,show}
}

test('A 平台切到 B 普通对话再回 A，复原偏好但不复用创建信息、工作台实例、历史或运行授权',()=>{
  const {enter,show}=modeFixture()
  assert.equal(show('a'),null)
  enter('a','',{created:{path:'D:\\Lab'},mode:'history',runId:'id',ticket:'token'})
  const original=show('a')
  assert.equal(original.active,true);assert.ok(original.created)
  assert.equal(show('a'),original)
  assert.equal(show('b'),null);assert.equal(show('c'),null)
  const restored=show('a')
  assert.equal(restored.active,true);assert.notEqual(restored.serial,original.serial)
  assert.deepEqual(Object.keys(restored).sort(),['active','serial','sessionId','title','workspace'])
  assert.equal(restored.workspace,'D:\\Lab')
})

test('双平台和同目录不同会话各自独立，手动退出只清除当前选择，销毁后无记忆',()=>{
  const {modes,enter,show}=modeFixture()
  enter('a');show('a');enter('b','a');show('b')
  assert.equal(show('a').sessionId,'a');assert.equal(show('b').sessionId,'b')
  assert.equal(show('c'),null);enter('c');show('c')
  modes.leave();assert.equal(show('c'),null);assert.equal(show('a').sessionId,'a')
  modes.leave();assert.equal(show('b').sessionId,'b');assert.equal(show('a'),null)
  modes.dispose();assert.equal(show('b'),null)
})

test('短暂空挂载、选择器和慢连接不串用项目，意外切到第三个会话取消待进入的项目',()=>{
  const {modes,enter,show}=modeFixture()
  enter('a');show('a');assert.equal(show(''),null);assert.equal(show('a').active,true)
  modes.suspend();assert.equal(show('a','deep-learning-studio'),null)
  enter('b','a',{created:{name:'new'}})
  for(const value of [show('a','deep-learning-studio'),show('a'),show('')]){
    assert.equal(value.pending,true);assert.equal(value.active,undefined)
  }
  assert.equal(show('b').created.name,'new')
  assert.equal(show('b','settings'),null)
  assert.equal(show('b').created,undefined)
  enter('c','b',{created:{name:'discard'}})
  assert.equal(show('a').sessionId,'a');assert.equal(show('c'),null)
})

test('未就绪时不消费新建意图，旧会话重新挂载后取消未完成的跳转',()=>{
  const {show,enter,list,registry}=modeFixture()
  enter('a');show('a');show('c')
  registry.phase='loading';assert.equal(show('a'),null)
  registry.phase='ready';assert.equal(show('a').active,true)
  enter('b','a',{created:{}});show('');assert.equal(show('a').active,true)
  assert.equal(show('b'),null)
  enter('b','a',{created:{name:'new'}});registry.phase='pending'
  assert.equal(show('b').pending,true)
  registry.phase='ready';registry.archivedSessionIds=['b'];assert.equal(show('b'),null)
  registry.archivedSessionIds=[];assert.equal(show('b'),null)
  list.ids=['b','c'];assert.equal(show('a'),null)
  list.ids.push('a');assert.equal(show('a'),null)
})

test('改工作树、归档、删除、远端或子会话不会复用原偏好，加载中的空清单不误删',()=>{
  for(const change of [({list})=>{delete list.byId.a},({list})=>{list.byId.a.remote=true},
    ({list})=>{list.byId.a.parentId='parent'},({registry})=>registry.archivedSessionIds.push('a'),
    ({list})=>{list.projectionsBySession={a:{values:{workingDirectory:{path:'D:/new'}}}}}]){
    const f=modeFixture();f.enter('a');f.show('a');f.show('b')
    change(f);assert.equal(f.show('b'),null)
    f.list.byId.a={id:'a',cwd:'D:/Lab'};f.registry.archivedSessionIds=[];delete f.list.projectionsBySession
    assert.equal(f.show('a'),null)
  }
  const {list,show,enter}=modeFixture()
  enter('a');show('a');list.phase='pending';const before=list.byId.a;delete list.byId.a
  assert.equal(show('a'),null)
  list.phase='ready';list.byId.a={...before,cwd:'d:/lab/'}
  assert.equal(show('a').sessionId,'a')
  list.byId.a.cwd='D:/Elsewhere';assert.equal(show('a'),null)
  enter('a');assert.equal(show('a').workspace,'D:/Elsewhere')
})

test('窄屏只在平台内换页，宽屏没有负宽或超出一列的情况',()=>{
  for(let n=0;n<3200;n+=7.25)for(const want of [100,390,800,5000]){
    const d=studioPaneWidths(n,want)
    assert.equal(d.compact,n<800)
    if(d.compact){assert.equal(d.model,n);assert.equal(d.chat,n);continue}
    assert.ok(d.model>=464 && d.chat>=330 && d.chat<=900)
    assert.equal(d.model+d.chat+6,n)
  }
})

test('平台只锚定原生中心区域，避免继承无网格的插槽容器，原生手柄仍可拖动',()=>{
  const css=readFileSync(new URL('../client/platform.css',import.meta.url),'utf8')
  assert.match(css,/anchor-name:--dls-push-panel/)
  assert.match(css,/right:anchor\(--dls-push-panel left,anchor\(--dls-right-track left,/)
  assert.match(css,/left:var\(--dsh-windows-sidebar-width/)
  assert.doesNotMatch(css,/--dsh-sidebar-right-panel-width|dockkit|sidebar-probe|grid-template-columns|data-side=/)
})

test('只定位当前会话，空占位不隐藏原生开关或浮窗',()=>{
  const rect={x:2000,y:50,width:560,height:1300}
  const css=studioNativeStyles('session.1',rect)
  assert.match(css,/data-conversation-variant="main"/)
  assert.match(css,/data-conversation-session="session\\2e 1"/)
  assert.match(css,/left:2000px/)
  assert.match(css,/z-index:7!important/)
  assert.doesNotMatch(css,/visibility:hidden|display:none|pointer-events:none|sidebar|dockkit|data-conversation-header-leading|fullscreen/)
  for (const seat of [null,{...rect,width:0},{...rect,height:NaN}]) {
    assert.equal(studioNativeStyles('s',seat),'')
  }
  assert.equal(studioNativeStyles('',rect),'')
  assert.doesNotMatch(studioNativeStyles('"}]body{',rect),/\}body\{/)
})

test('实际桌面两种可用宽度下对话不侵占原生侧栏，模型始终有足够空间',()=>{
  const open=studioPaneWidths(1511-280,854)
  assert.deepEqual(open,{compact:false,model:683,chat:542})
  const closed=studioPaneWidths(2560-280,854)
  assert.deepEqual(closed,{compact:false,model:1420,chat:854})
  const small=studioPaneWidths(912)
  assert.equal(small.chat,401)
  assert.equal(studioPaneWidths(912,small.chat-20).chat,381)
  assert.equal(studioPaneWidths(750).compact,true)
  const js=readFileSync(new URL('../client/platform.mjs',import.meta.url),'utf8')
  assert.doesNotMatch(js,/openRightbar|closeRightbar|toggleSidebar|querySelector|sidebar-right/)
  assert.match(js,/ro.observe\(chat.current\);ro.observe\(holder.current\)/)
  assert.match(js,/!mini\s*\|\|\s*mobile==='chat'/)
  assert.match(js,/!mini\s*\|\|\s*mobile==='model'/)
})

test('只借用当前会话的输入接口，退出或换会话时不写草稿',async()=>{
  let mounted='a',writes=0,releases=0
  const binding={sessionId:'a',ctx:{},session:{getSnapshot:()=>({sessionId:'a',openState:'open'})}}
  const reference={sessionId:'a',binding,ready:Promise.resolve(binding),release:()=>releases++}
  const ctx={sessions:{retain:()=>reference,binding:()=>binding},conversation:{input:{for:()=>({state:{getSnapshot:()=>({phase:'plain'})},canInsertReferences:()=>true}),requestDraftInitialization(){writes++;return 'applied'}}}}
  const api={context:()=>({sessionId:'a'}),t:s=>s}
  const handle=studioChatBinding(ctx,api,{mounted:()=>mounted})
  const release=handle.attach();await reference.ready
  assert.equal(writes,0);api.appendDraft('selected');assert.equal(writes,1)
  mounted='b';assert.throws(()=>api.appendDraft('other'));release();mounted='a';assert.throws(()=>api.appendDraft('after'))
  assert.equal(writes,1);assert.equal(releases,1)
})
