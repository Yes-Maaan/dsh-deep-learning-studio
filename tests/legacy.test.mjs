import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdir,mkdtemp,realpath,rm,symlink,writeFile} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {graphAdditions} from '../plugin/host/graph-skill.js'
import {findLegacyDiagram,restoreLegacyDiagram} from '../plugin/host/legacy.js'
import {hash} from '../plugin/host/storage.js'

const entry={file:'model.py',line:1},model={...entry,id:'factory',name:'build'}
const scope='a'.repeat(64),id='1'.repeat(32),catalog={models:[{...model,id:'other',file:'other.py'},model]}
const graph={...model,files:{'model.py':hash('# model\n')},nodes:[
  {id:1,parent:null,path:'',type:'Model',source:entry},
  {id:2,parent:1,path:'blocks',type:'ModuleList',source:entry,layers:2},
  {id:3,parent:1,path:'out',type:'Linear',source:entry,site:entry},
],edges:[{from:2,to:3,conditional:true}]}

// Frozen legacy wire format, independent of changes to the current exporter.
function atlas(change=()=>{}){
  const diagrams=structuredClone([
    {entry,name:model.name,rootId:1,supplemental:false,nodes:graph.nodes,edges:graph.edges,given:[[2,4]],
      pages:{1:{html:'discarded markup'}},calls:[{outputs:[[9999]]}]},
    {entry,name:'总览',rootId:1,supplemental:true,nodes:[
      {id:1,parent:null,path:'',type:'对话复核',source:entry},
      {id:2,parent:1,path:'步骤1.模块2',type:'输入',source:entry,inputs:['未知'],outputs:['[B,H/2,4]']},
      {id:3,parent:1,path:'步骤2.模块1',type:'支路',source:entry,inputs:['[B,4]'],outputs:['未知']},
      {id:4,parent:1,path:'步骤3.模块3',type:'融合',source:entry,conditional:true,inputs:['[B,H/2,4]','未知'],outputs:['[B,4]']},
    ],edges:[{from:2,to:4,conditional:true},{from:3,to:4,conditional:true}]},
  ])
  change(...diagrams)
  const js=`const graphs=${JSON.stringify(diagrams)};\nglobalThis.legacyExecuted=true;`
  const digest=createHash('sha256').update(js).digest('base64')
  return `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="script-src 'sha256-${digest}'"><title>模型结构与形状流 · 源码核查</title>
<div id="book0" hidden><section class="chapter" id="c0-input"><div class="note"><b>范围</b> · <button class="jump" data-jump="1">Model</button><p>A &amp; B</p><small>对话补充 · 非实测 · model.py · L1</small></div></section></div><div id="book1" hidden></div><script>${js}</script></html>`
}

async function fixture(t){
  const root=await realpath(await mkdtemp(path.join(tmpdir(),'studio-legacy-')))
  t.after(()=>rm(root,{recursive:true,force:true}))
  const dir=path.join(root,'.dlstudio',scope,'diagrams',id),file=path.join(dir,'model.html')
  await mkdir(dir,{recursive:true})
  await writeFile(path.join(root,entry.file),'# model\n')
  await writeFile(file,atlas())
  return {binding:{root,scope,guard(){}},file,dir}
}

test('legacy extracts only notes, topics and given shapes, preserving symbolic branches',async t=>{
  const {binding}=await fixture(t)
  const candidate=await findLegacyDiagram(binding,catalog)
  assert.equal(candidate.model,model.id)
  assert.match(candidate.key,/^[a-f0-9]{64}$/)
  const scanned=structuredClone(graph)
  scanned.nodes[0].site=null
  const result=await restoreLegacyDiagram(binding,scanned,candidate)
  assert.deepEqual(Object.keys(result),['notes','topics','shapes'])
  assert.deepEqual(result.shapes,[[2,4]])
  assert.deepEqual(result.notes,[{kind:'overview',title:'范围',moduleId:1,text:'A & B',source:entry}])
  assert.deepEqual(result.topics[0].steps[0].output,['B','H/2',4])
  assert.deepEqual(result.topics[0].steps[2],{moduleId:3,title:'融合',conditional:true,source:entry,from:[1,2],output:['B',4]})
  const {extra}=await graphAdditions(binding,graph,result.notes,result.topics)
  assert.deepEqual(extra[0].nodes[3].inputs,['[B,H/2,4]','未知'])
  assert.equal(globalThis.legacyExecuted,undefined)
  assert.doesNotMatch(JSON.stringify([result,candidate]),/9999|discarded|legacyExecuted/)
})

test('legacy refuses other scopes, linked directories, wrong lines and ambiguous catalog matches',async t=>{
  const {binding,dir}=await fixture(t)
  const other={...binding,scope:'b'.repeat(64)}
  await symlink(path.dirname(path.dirname(dir)),path.join(binding.root,'.dlstudio',other.scope),'junction')
  assert.equal(await findLegacyDiagram(other,catalog),null)
  assert.equal(await findLegacyDiagram({...binding,scope:'../'+scope},catalog),null)
  assert.equal(await findLegacyDiagram(binding,{models:[{...model,line:2}]}),null)
  assert.equal(await findLegacyDiagram(binding,{models:[model,model]}),null)
  await assert.rejects(restoreLegacyDiagram(binding,graph,{id:'../'+id}))
})

test('legacy rechecks candidate bytes, source locations, layers, nodes and conditional edges',async t=>{
  const {binding,file}=await fixture(t),candidate=await findLegacyDiagram(binding,catalog)
  for(const mutate of [g=>g.id='other',g=>g.line++,g=>g.nodes[1].layers++,g=>g.nodes[2].site={...entry,line:2},
    g=>g.nodes[2].id++,g=>g.nodes[1].path='new',g=>g.nodes[1].type='Linear',g=>g.edges[0].conditional=false,g=>g.edges=[]]){
    const changed=structuredClone(graph)
    mutate(changed)
    await assert.rejects(restoreLegacyDiagram(binding,changed,candidate),/重新绘制/)
  }
  await writeFile(file,atlas().replace('A &amp; B','changed'))
  await assert.rejects(restoreLegacyDiagram(binding,graph,candidate),/重新绘制/)
})

test('newer atlas exports do not shadow a legacy diagram',async t=>{
  const {binding,dir}=await fixture(t)
  const sibling=path.join(path.dirname(dir),'2'.repeat(32))
  await mkdir(sibling)
  await writeFile(path.join(sibling,'model.html'),atlas(main=>main.overviews={}))
  assert.equal((await findLegacyDiagram(binding,catalog)).id,id)
})

test('legacy ignores malformed JSON, tampering, markup, unsafe citations and forward references',async t=>{
  const {binding,file}=await fixture(t)
  for(const text of ['<script>const graphs=[];</script>',atlas(main=>main.overviews={}),atlas().replace('graphs=','graphs=bad'),atlas().replace('A &amp; B','<img>'),
    atlas().replace('model.py · L1','../file.py · L1'),atlas((_,d)=>d.nodes[1].source={file:'../file.py',line:1}),
    atlas((_,d)=>d.edges[0].from=4),atlas((_,d)=>d.nodes[1].path='步骤1.模块999'),atlas((_,d)=>d.nodes[1].outputs=['[<tag>]'])]){
    await writeFile(file,text)
    assert.equal(await findLegacyDiagram(binding,catalog),null)
  }
})
