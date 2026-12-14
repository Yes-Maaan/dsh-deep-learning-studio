import test from 'node:test'
import assert from 'node:assert/strict'
import {attentionStructure} from '../client/attention.mjs'

const type='MultiheadAttention'
const operator={kind:type,batchFirst:false,embedDim:32,kdim:16,vdim:8,numHeads:4}
const port=(name,shape,evidence='declared')=>({name,shape,evidence})
function flow(q,k,v,out=q){
  return {inputs:[port('query',q,'given'),port('key',k,'recommended'),port('value',v)],
    outputs:[port('output',out,'topic')]}
}
function diagram(ports,changes={},count=4,detail=true){
  const call={static:true,m:{type,operator:{...operator,...changes}}}
  return attentionStructure(call,detail,count,ports).attention
}
const captions=model=>Object.fromEntries(model.nodes.map(n=>[n.id,n.subtitle]))
const symbolic=flow(['T','B',32],['S','B',16],['S','B',8])

test('交叉注意力保留边界证据，按查询长度和记忆长度展开每头矩阵',()=>{
  const model=diagram(symbolic), labels=captions(model)
  assert.deepEqual([labels.Q,labels.K,labels.V,labels.out],['T×B×32','S×B×16','S×B×8','T×B×32'])
  assert.match(model.note,/非实测/)
  assert.match(model.note,/会话补充/)
  assert.equal(model.nodes.find(n=>n.id==='out').origin,'会话补充')
  for(const id of ['proj-Q','value'])assert.match(labels[id],/T×8$/)
  for(const id of ['proj-K','proj-V'])assert.match(labels[id],/S×8$/)
  for(const id of ['score','scale','mask','softmax'])assert.match(labels[id],/T×S$/)
  assert.match(labels.concat,/T×32$/)
  assert.match(labels['output-projection'],/T×32$/)
  assert.match(labels.mask,/掩码后得分/)
  const folded=captions(diagram(symbolic,{},4,false))
  assert.equal(folded.Q,labels.Q)
  assert.equal(folded['proj-K'],labels['proj-K'])
  assert.equal(folded.score,undefined)
})

test('显式批次优先和无批次输入使用正确的序列轴',()=>{
  const batch=diagram(flow([2,5,32],[2,11,16],[2,11,8]),{batchFirst:true})
  const single=diagram(flow([5,32],[11,16],[11,8]),{batchFirst:undefined})
  for(const model of [batch,single])assert.match(captions(model).score,/5×11$/)
})

test('缺少布局、头数、完整轴或出现冲突时只显示已有端口证据',()=>{
  for(const model of [diagram(symbolic,{batchFirst:undefined}),diagram(symbolic,{},0),
    diagram(symbolic,{numHeads:3},3),diagram(symbolic,{numHeads:8}),
    diagram(flow(['…',32],['…',16],['…',8])),diagram(flow([5,32],null,[9,8])),
    diagram(flow([5,32],[8,16],[9,8])),diagram(flow([5,32],[8,16],[8,8],[7,32]))]){
    const labels=captions(model)
    assert.match(labels.Q,/×32$/)
    assert.doesNotMatch(labels.score,/×/)
    assert.equal(labels['proj-Q'],'Q 投影')
  }
  const missing=captions(diagram(flow(null,[9,16],[9,8],[5,32])))
  assert.equal(missing.Q,'未知')
  assert.equal(missing.out,'5×32')
  assert.equal(captions(diagram()).out,'未知')
})

test('实测回放只读取绑定记录，未核实算子不采用静态补充',()=>{
  const call={m:{type,operator},inputs:[{path:'args[0]',shape:[1,7,32]}],outputs:[{path:'outputs[0]',shape:[1,7,32]}]}
  const model=attentionStructure(call,true,4,symbolic).attention
  assert.equal(captions(model).Q,'1×7×32')
  assert.equal(captions(model).K,'未采集')
  assert.equal(captions(model).out,'1×7×32')
  assert.doesNotMatch(captions(model).score,/×/)
  assert.equal(captions(attentionStructure({...call,m:{type}},true,4,symbolic).attention).Q,'未核实')
})
