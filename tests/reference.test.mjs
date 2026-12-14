import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {dlsSourceIndex,dlsLineSelection} from '../client/code.mjs'
import {appendStudioReference,studioCodeReference,studioModuleReference,sameCodeSelection} from '../client/reference.mjs'
import {summary,redactRecord,validateRecord} from '../plugin/core/records.js'
const read=file=>readFileSync(new URL('../'+file,import.meta.url),'utf8')
const r=JSON.parse(read('verification/transformer/demo.json'))
const file='examples/transformer/model.py',text=read(file)
const doc=dlsSourceIndex({fullText:text},file,r.source.files[file])

test('脱敏和历史重开保留真实算子与输入身份，不放行未批准元数据',()=>{
  const original=structuredClone(r)
  const module=original.modules.find(m=>m.type==='Softmax')
  module.operator.secret='not-in-quote'
  const copy=validateRecord(redactRecord(original))
  assert.deepEqual(copy.modules.find(m=>m.type==='Softmax').operator,{kind:'Softmax',dim:-1})
  assert.equal(copy.events[0].inputs[1].tensorId,original.events[0].inputs[1].tensorId)
  module.operator.kind='GELU';assert.throws(()=>validateRecord(original),/算子身份/)
  const event=copy.events.find(e=>e.kind==='enter' && e.moduleId===module.id)
  const ref=studioModuleReference(copy,{m:module,occurrence:1,id:event.callId},summary)
  assert.doesNotMatch(ref.text,/not-in-quote|model\.py/)
})

test('源文件中的连续三行按版本引用，校验不匹配、越界或已替换的段落均拒绝',async()=>{
  const snippet=dlsLineSelection(doc,26,28)
  assert.ok(sameCodeSelection(text,snippet))
  assert.ok(!sameCodeSelection(text,{...snippet,text:snippet.text+'x'}))
  assert.ok(!sameCodeSelection(text,{...snippet,endColumn:1000}))
  assert.equal(studioCodeReference(r,{...snippet,sha256:'changed'}),null)
  const ref=studioCodeReference(r,snippet)
  assert.ok(ref.text.includes(snippet.text));assert.doesNotMatch(ref.text,/class Decoder|def forward/)
  const sent=[];let id='local',selected=ref
  const api={context:()=>({sessionId:id}),verifyReference:async()=>{},appendDraft:value=>{sent.push(value);return true}}
  const add=()=>appendStudioReference(api,r,ref,()=>selected)
  const pending=add();selected=null;await assert.rejects(pending,/变化/)
  selected=ref;const another=add();id='different';await assert.rejects(another,/变化/)
  assert.equal(sent.length,0)
  id='local';await add();assert.deepEqual(sent,[ref.text])
})

test('代码围栏不会被选区中的反引号提前截断，过长选区不写草稿',async()=>{
  const snippet=dlsLineSelection(doc,26,26)
  const reference=studioCodeReference(r,{...snippet,text:'```\n注释'})
  assert.match(reference.text,/````python/)
  const long=studioCodeReference(r,{...snippet,text:'a'.repeat(20000)})
  await assert.rejects(appendStudioReference({},r,long,()=>long),/更短/)
})
