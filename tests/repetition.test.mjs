import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {studioCounts} from '../client/repetition.mjs'

function sample(path) {
  return JSON.parse(readFileSync(new URL(`../verification/${path}.json`,import.meta.url),'utf8'))
}

function inspect(record) {
  const modules = new Map(record.modules.map(m=>[m.id,m])), calls = new Map()
  for (const e of record.events) {
    if (!calls.has(e.callId)) calls.set(e.callId,{id:e.callId,parent:e.parentCallId,m:modules.get(e.moduleId)})
  }
  const counts = studioCounts(record,{modules,calls})
  assert.deepEqual([...counts.keys()],[...calls.keys()])
  const ids = path => [...calls.values()].filter(c=>c.m.path===path).map(c=>c.id)
  return {counts,ids,at:path=>counts.get(ids(path)[0])}
}

const empty = {layers:0,calls:0,heads:0,layerIds:[]}

test('uncalled ModuleLists resolve to the encoder and decoder with real layer IDs',()=>{
  const {counts,ids,at} = inspect(sample('stacked/demo'))
  for (const [path,layers] of [['encoder',3],['decoder',2]]) {
    assert.deepEqual(ids(`${path}.layers`),[])
    const layerIds = []
    for (let i=0; i<layers; i++) {
      const prefix = `${path}.layers.${i}`
      layerIds.push(...ids(prefix))
      assert.deepEqual(at(prefix),empty)
      assert.deepEqual(at(`${prefix}.self_attn`),{...empty,heads:4})
      if (path==='decoder') assert.deepEqual(at(`${prefix}.cross_attn`),{...empty,heads:4})
    }
    assert.equal(layerIds.length,layers)
    assert.deepEqual(at(path),{...empty,layers,layerIds})
  }
  assert.equal([...counts.values()].filter(item=>item.layers).length,2)
  assert.equal([...counts.values()].filter(item=>item.heads).length,7)
})

test('single encoder and decoder, heterogeneous Sequential and distinct MHA instances',()=>{
  const record = sample('transformer/demo')
  const {counts,at} = inspect(record)
  for (const item of counts.values()) assert.deepEqual(item,{...empty,heads:item.heads})
  assert.deepEqual(at('encoder.ffn'),empty)
  for (const path of ['encoder.self_attn','decoder.self_attn','decoder.cross_attn']) {
    assert.deepEqual(at(path),{...empty,heads:2})
  }
  const attention = record.modules.find(m=>m.path==='encoder.self_attn')
  for (const operator of [undefined,{kind:'Linear',numHeads:2},{kind:'MultiheadAttention'},
    ...[0,-2,1.5,'4'].map(numHeads=>({kind:'MultiheadAttention',numHeads}))]) {
    attention.operator = operator
    assert.deepEqual(inspect(record).at(attention.path),empty)
  }
})

test('weather instance counts follow enters, preserving each call even with stale metadata',()=>{
  const record = sample('samples/weather-studio')
  for (const module of record.modules) module.calls = 99
  const {counts,ids,at} = inspect(record)
  assert.deepEqual(at(''),empty)
  for (const [path,n] of [['cell',4],['cell.gates',4],['readout',2],['check',2]]) {
    assert.equal(ids(path).length,n)
    for (const id of ids(path)) assert.deepEqual(counts.get(id),{...empty,calls:n})
  }
})

function sequential() {
  const modules = [['','Sequential'],['0','Block'],['1','Block'],['0.proj','Linear'],['1.proj','Linear']]
    .map(([path,type],id)=>({path,type,id,aliases:[path]}))
  const events = [[10,0,null],[13,2,10],[16,1,10],[20,0,null],[21,1,20]]
    .map(([callId,moduleId,parentCallId])=>({kind:'enter',callId,moduleId,parentCallId}))
  return {modules,events}
}

test('layer order follows registered indices and matches only a complete parent invocation',()=>{
  const {counts} = inspect(sequential())
  assert.deepEqual(counts.get(10),{...empty,calls:2,layers:2,layerIds:[16,13]})
  assert.deepEqual(counts.get(20),{...empty,calls:2})
  assert.deepEqual(counts.get(16),{...empty,calls:2})
  assert.deepEqual(counts.get(13),empty)
})

test('reject gaps, aliases, repeated slots and structural differences below same-named blocks',()=>{
  for (const change of [
    r=>r.modules.push({id:5,path:'3',type:'Block'}),
    r=>r.modules[1].aliases.push('shared'),
    r=>r.events.push({...r.events[1],callId:22}),
    r=>r.modules[4].type='GELU',
    r=>r.modules[4].operator={kind:'Linear',inFeatures:4},
    r=>r.modules[4].directParams=10,
    r=>r.modules.pop(),
  ]) {
    const record = sequential()
    change(record)
    assert.equal(inspect(record).at('').layers,0)
  }
})
