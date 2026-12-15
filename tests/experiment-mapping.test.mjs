import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdir,mkdtemp,realpath,rm,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {tmpdir} from 'node:os'
import {hash,Notice} from '../plugin/host/storage.js'
import {mappedCatalog,localProfiles,mappedSource} from '../plugin/host/experiment-mapping.js'
import {experimentSettings} from '../plugin/host/experiment-settings.js'
import {checkExperimentForm} from '../plugin/host/experiment-forward.js'

const identity={experiment_id:'images',arm_id:'cpu',profile:'tiny'}
const training={...identity,crop:[11,22,96],batch_size:2,workers:0,steps:3,accum:1,seed:42,device:'cpu',diagnose_every:1,save_every:2}
const text=JSON.stringify(training),source={file:'configs/cpu.json',text,digest:hash(text)}
const row={...identity,file:source.file,digest:source.digest,model:{file:'src/image.py',class:'Image',preset:'TINY'},
  presetFields:{in_channels:6},params:{dim:4},crop:'row-column-size',inputs:{frame:{shape:['B',6,'H','W'],dtype:'float32',fill:'small'}}}
const catalog={models:[{file:row.model.file,name:'Image [TINY]',id:'9'.repeat(16),line:13}]}

async function fixture(t){
  const base=await realpath(tmpdir()),root=await mkdtemp(path.join(base,'studio-profile-'))
  t.after(async()=>{
    assert.equal(await realpath(root),root)
    assert.equal(path.dirname(root),base)
    assert.match(path.basename(root),/^studio-profile-\w{6}$/)
    await rm(root,{recursive:true})
  })
  const local=path.join(root,'.local','诊断')
  await mkdir(local,{recursive:true})
  return {binding:{root,guard(){}},write:(...profiles)=>writeFile(path.join(local,'工作台前向.json'),JSON.stringify({version:1,profiles}))}
}

test('本机声明仅补齐选定实验臂，保留原始模型，裁片与轻量尺寸不改变通道',async t=>{
  const {binding,write}=await fixture(t)
  assert.equal(await mappedSource(binding,source),source)
  await write(row,{...row,file:'configs/other.json',arm_id:'other'})
  const profiles=await localProfiles(binding)
  const list=mappedCatalog(catalog,profiles)
  assert.equal(list.models.length,2)
  assert.equal(catalog.models.length,1)
  assert.equal(list.models[1].mapped,true)
  const mapped=await mappedSource(binding,source)
  assert.equal(mapped.selected.id,list.models[1].id)
  assert.notEqual(mapped.digest,source.digest)
  assert.equal(mapped.doc.image_size,96)
  assert.equal(mapped.doc.crop,undefined)
  const entry={file:row.model.file,name:'Image',kind:'preset',required:['dim'],preset:{name:'TINY',param:'cfg'}}
  const graph={nodes:[{signature:{entry,inputs:[{name:'frame',kind:'tensor',shape:['B',6,'H','W'],dtype:'float32'}]}}]}
  for(const [mode,expected] of [['original',[2,6,96,96]],['light',[1,6,32,32]]]){
    const plan=experimentSettings(mapped.doc,graph,mode)
    assert.deepEqual(plan.inputs[0].shape,expected)
    assert.doesNotMatch(plan.notices.join(' '),/补填|未声明|未识别/)
    assert.throws(()=>checkExperimentForm({...plan,mapped:true},{params:{dim:5},inputs:[]}),/重新载入配置/)
  }
  const other={...source,file:'configs/new.json'}
  assert.equal(await mappedSource(binding,other),other)
})

test('不接受重复映射、危险字段、错误来源或变化的实验标识',async t=>{
  const {binding,write}=await fixture(t)
  await write(row,row)
  await assert.rejects(localProfiles(binding),/重复/)
  for(const patch of [{params:{secret:1}},{presetFields:{file_channels:1}},{presetFields:{width:0}},
    {file:'../file.json'},{crop:'unknown'},{model:{...row.model,file:'C:/entry.py'}},{command:'ignored'},
    {inputs:{frame:{file:'data.bin'}}},{digest:hash('different')},{arm_id:'different'},{profile:'other'}]){
    await write({...row,...patch})
    await assert.rejects(mappedSource(binding,source),Notice)
  }
  const bad=JSON.stringify({...training,crop:[1,-2,96]})
  await write({...row,digest:hash(bad)})
  await assert.rejects(mappedSource(binding,{...source,digest:hash(bad),text:bad}),/裁片/)
})
