import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioNativeStyles,studioPaneWidths} from '../client/platform.mjs'
import {studioChatBinding} from '../client/conversation.mjs'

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
