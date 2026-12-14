import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { validateRecord, redactRecord, summary, compare } from '../plugin/core/records.js'
import { createExtensionRegistry } from '../plugin/core/extensions.js'
import { selectedSession,studioBridge } from '../client/bridge.mjs'

const read = name => JSON.parse(readFileSync(new URL('../'+name,import.meta.url),'utf8'))
const sample = name => read('verification/release/'+name+'.json')

test('实际记录进入工作台，保持依赖、共享模块和追踪失败的区别',()=>{
  for(const key of ['weather-fault','weather-studio','branches-fault','branches-studio','resnet18-studio','sequence-studio']) {
    const r=validateRecord(sample(key)), clean=validateRecord(redactRecord(r))
    assert.deepEqual(clean.edges.map(x=>[x.from,x.to]), r.edges.map(x=>[x.from,x.to]))
    assert.equal(clean.graph.status,r.graph.status)
    assert.equal(clean.events.length,r.events.length)
  }
  const r=sample('branches-studio')
  assert.equal(r.graph.status,'failed')
  assert.equal(r.modules.find(x=>x.aliases.includes('right')).calls,2)
})

test('无效记录拒绝显示，避免畸形对象进入属性和源码区域',()=>{
  for (const mutate of [r=>r.schemaVersion++, r=>r.events[1].parentCallId=999,
    r=>r.edges.push({from:100000000,to:2}),r=>r.modules[1].source={file:'../file.py',line:1},
    r=>r.environment.python={},r=>r.events[0].inputs[0].stats.finite++,r=>r.events[0].moduleId='invalid',
    r=>r.graph.reason={},r=>r.events.pop(),r=>r.inputDigest={}]) {
    const r=sample('weather-studio');mutate(r)
    assert.throws(()=>validateRecord(r),/记录无效/)
  }
})

test('摘要不回显原值、路径、堆栈、额外字段或命名参数',()=>{
  const r=sample('weather-fault'), e=r.events.find(x=>x.seq===25), t=e.outputs[0]
  t.slice={start:0,values:[619234.5]}; t.path='sensitive'; r.error='sensitive'
  r.annotations='sensitive';r.modules[0].type='sensitive';r.environment.token='sensitive'
  const text=summary(r,e.callId)
  assert.match(text,/NaN 1/);assert.match(text,/事件 #25/)
  assert.doesNotMatch(text,/619234|sensitive|model\.py/)
  const cleaned=redactRecord(r)
  assert.ok(!cleaned.events.find(x=>x.seq===25).outputs[0].slice)
  assert.ok(!cleaned.annotations && !cleaned.environment.token)
  assert.throws(()=>summary(r,9999))
})

test('同一输入的首次异常、缺失输出和不可比权重均明确标出',()=>{
  const a=sample('weather-fault'), b=sample('weather-studio')
  assert.equal(a.inputDigest,b.inputDigest)
  assert.ok(compare(a,b).changes.some(c=>c.includes('首次可见异常') && c.includes('check')))
  assert.ok(a.source.stateDigest && a.source.stateDigest===b.source.stateDigest)
  assert.equal(compare(a,b).comparable,true)
  b.outputDigest=null;assert.equal(compare(a,b).comparable,false)
  b.outputDigest=a.outputDigest; b.source.stateDigest='b'.repeat(64); assert.equal(compare(a,b).comparable,false)
})

test('扩展版本和冲突校验，项目启停独立，卸载后仍可读基础记录',()=>{
  const reg=createExtensionRegistry(),w=sample('weather-studio'), s=sample('sequence-studio')
  const pack=read('examples/weather/domain.json')
  assert.deepEqual(reg.describe(w),[])
  assert.throws(()=>reg.register({...pack,apiVersion:2}))
  reg.register(pack);assert.throws(()=>reg.register(pack))
  reg.register({...pack,id:'second'})
  reg.toggle(w.projectId,pack.id,true)
  assert.throws(()=>reg.toggle(w.projectId,'second',true),/相同张量/)
  assert.equal(reg.describe(w).length,2)
  assert.equal(reg.describe(w)[1].axes[1].labels[1],'+12 小时')
  assert.deepEqual(reg.describe(s),[])
  reg.toggle(s.projectId,'second',true)
  assert.ok(reg.describe(s).every(x=>!x.available))
  reg.remove(pack.id);assert.deepEqual(reg.describe(w),[])
  assert.equal(validateRecord(w).events.length,26)
})

test('不推测当前会话，导入的文件无法触发宿主授权与源码读取',async()=>{
  const row={id:'alice',cwd:'test',retainedBy:{mainView:1}}
  assert.equal(selectedSession({byId:{alice:row}}).sessionId,'alice')
  assert.equal(selectedSession({byId:{alice:row,bob:{...row,id:'bob'}}}),null)
  const api=studioBridge({get:()=>null},null,AbortSignal.timeout(2000),String)
  const record=await api.loadFile(new Blob([JSON.stringify(sample('weather-fault'))]))
  await assert.rejects(api.share(record,1),/本地导入/)
  await assert.rejects(api.source(record,'model.py',1),/本地导入/)
  const original=readFileSync(new URL('../examples/weather/model.py',import.meta.url))
  const local=await api.localSource(record,{file:'model.py',line:28},new Blob([original]))
  assert.equal(local.startLine,20);assert.match(local.text,/self.fault/)
  await assert.rejects(api.localSource(record,{file:'model.py',line:28},new Blob([original,'#'])),/不一致/)
  assert.equal(api.context().connected,false)
})

test('宿主命名空间不可访问时保留独立回放，启动期间不调用会话命令',async()=>{
  const blocked={get(){return {get commands(){throw new Error('without inject')}}}}
  const offline=studioBridge(blocked,{sessionId:'local'},AbortSignal.timeout(3000),String)
  assert.equal(offline.context().connected,false)
  assert.match(offline.context().connectionError,/本地导入/)
  assert.equal((await offline.loadFile(new Blob([JSON.stringify(sample('weather-studio'))]))).events.length,26)
  const entry=readFileSync(new URL('../client/entry.js',import.meta.url),'utf8')
  const deps=entry.match(/inject:\[([^\]]+)\]/)[1].split(',').map(x=>x.trim().replaceAll("'",''))
  for(const key of ['remote','remote.commands','remote.workspaceFiles','layout','uiWorkspace']) assert.ok(deps.includes(key),key)
  const source=readFileSync(new URL('../client/workbench.js',import.meta.url),'utf8')
  assert.doesNotMatch(source,/effect\(\(\)=>\{[^}]*api\.selection\(/)
})

test('分页读取时核对回执、版本与完整文件内容，拒绝被篡改的记录',async()=>{
  const r=sample('resnet18-studio'), bytes=Buffer.from(JSON.stringify(r))
  const path=`.dlstudio/${'a'.repeat(64)}/${r.runId}/record.json`
  const receipt={path,sha256:createHash('sha256').update(bytes).digest('hex')}
  let changed=false,count=0
  const remote={commands:{execute:async (session,line)=>{
    assert.equal(session,'session');assert.ok(line.startsWith('/dlstudio '))
    return {ok:true,value:{result:{kind:'success',text:JSON.stringify(receipt)}}}
  }},workspaceFiles:{readBytes:async (_s,p,{range})=>{
    count++; assert.equal(path,p)
    const end=range.offset+range.length
    return {ok:true,value:{data:bytes.subarray(range.offset,end),version:changed&&range.offset?'new':'old',eof:end>=bytes.length}}
  }}}
  const api=studioBridge({get:key=>key==='remote'?remote:null},{sessionId:'session'},AbortSignal.timeout(3000),String)
  assert.equal((await api.open(r.runId)).runId,r.runId);assert.ok(count>=2)
  changed=true;await assert.rejects(api.open(r.runId),/变动/)
  changed=false;bytes[100]^=1;await assert.rejects(api.open(r.runId),/版本不符/)
  receipt.path='../private.json';await assert.rejects(api.open(r.runId),/不属于/)
})
