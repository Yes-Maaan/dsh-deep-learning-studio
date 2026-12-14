import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {architectureLayout,architectureAncestors,createArchitecture} from '../client/architecture.mjs'
import {studioSourceIndex} from '../client/source-index.mjs'
import {attentionStructure} from '../client/attention.mjs'
import {formulaFor} from '../client/formulas.mjs'

function sample(path) {
  const record = JSON.parse(readFileSync(new URL(`../verification/${path}.json`,import.meta.url),'utf8'))
  const calls = new Map(), modules = new Map(record.modules.map(m=>[m.id,{...m,instances:[]}]))
  record.events.forEach((e,first)=>{
    if (!calls.has(e.callId)) {
      const m = modules.get(e.moduleId)
      const c = {id:e.callId,m,first,parent:e.parentCallId,occurrence:e.occurrence}
      calls.set(c.id,c)
      m.instances.push(c)
    }
    Object.assign(calls.get(e.callId),e)
  })
  const ix = {calls,modules}
  const id = path => [...calls.values()].find(c=>c.m.path===path)?.id
  return {record,ix,id,layout:(...paths)=>architectureLayout(record,ix,new Set(paths.map(id)))}
}

function checkBounds(scene) {
  for (const n of scene.nodes) {
    assert.ok(n.x>=0 && n.y>=0 && n.x+n.width<=scene.width && n.y+n.height<=scene.height)
    for (const m of scene.nodes) if (m!==n) {
      assert.ok(n.x+n.width<=m.x || m.x+m.width<=n.x || n.y+n.height<=m.y || m.y+m.height<=n.y)
    }
    if (n.inside) checkBounds(n.inside)
  }
  for (const e of scene.links) {
    assert.ok(e.cross || e.a.y>e.b.y+e.b.height)
    assert.doesNotMatch(e.path,/NaN|undefined/)
    let x=e.x1, y=e.a.y
    for (const [,dir,value] of e.path.matchAll(/([VH])([\d.]+)/g)) {
      const nx=dir==='H'?Number(value):x, ny=dir==='V'?Number(value):y
      for (const n of scene.nodes) {
        assert.ok(Math.max(x,nx)<=n.x || Math.min(x,nx)>=n.x+n.width || Math.max(y,ny)<=n.y || Math.min(y,ny)>=n.y+n.height, `wire ${e.path} intersects ${n.name}`)
      }
      x=nx
      y=ny
    }
  }
}

test('定位按父节点展开，保留容器本身折叠，收起一级先处理最深的祖先',()=>{
  const nodes=['','pile','pile.0','pile.0.unit','pile.0.unit.extra','other','other.extra'].map((path,i)=>({
    path,id:i+1,parent:[null,1,2,3,4,1,6][i],type:'Custom'
  }))
  const {record,ix}=studioSourceIndex({nodes,edges:[],warnings:[]})
  const {root}=architectureLayout(record,ix)
  const ancestors=architectureAncestors(ix,4,root)
  assert.deepEqual([...ancestors],[2,3])
  const scene=architectureLayout(record,ix,ancestors)
  assert.ok(scene.positions.has(4))
  assert.ok(!scene.positions.has(5) && !scene.positions.has(7))
  assert.deepEqual([...architectureAncestors(ix,1,root)],[])
  assert.deepEqual([...architectureAncestors(ix,99,root)],[])
  checkBounds(scene)
})

test('two independent input streams, distinct nested attention and residual routing',()=>{
  const {layout,id} = sample('transformer/demo')
  const base=layout()
  assert.deepEqual(base.nodes.map(n=>n.name),['输入 1','输入 2','encoder','decoder','projection','softmax','输出'])
  assert.ok(base.positions.get(id('encoder')).x<base.positions.get(id('decoder')).x)
  assert.equal(base.links.length,6)
  assert.deepEqual(base.nodes.filter(n=>n.field).map(n=>n.shape),['1×5×8','1×3×8','1×3×12'])
  const one=layout('encoder')
  assert.ok(one.positions.has(id('encoder.self_attn')))
  assert.ok(!one.positions.has(id('decoder.self_attn')))
  assert.ok(!one.positions.has(id('encoder.ffn.0')))
  const both=layout('encoder','decoder','encoder.ffn')
  assert.equal(both.links.filter(e=>e.cross).length,1)
  const enc=both.positions.get(id('encoder')).node, dec=both.positions.get(id('decoder')).node
  assert.equal(enc.y+enc.height,dec.y+dec.height)
  assert.ok(both.positions.has(id('encoder.ffn.0')))
  assert.equal(both.positions.get(id('decoder.self_attn')).node.inputs.length,4)
  assert.ok(both.positions.get(id('decoder')).node.inside.links.some(e=>e.lane))
  assert.ok(!layout('decoder').positions.has(id('encoder.self_attn')))
  for (const scene of [base,one,both,layout('decoder')]) checkBounds(scene)
})

test('old weather sample keeps four separate calls and only observed edges',()=>{
  const {layout,record} = sample('samples/weather-studio')
  const closed = layout()
  assert.equal(closed.links.length,record.edges.length)
  assert.equal(closed.nodes.filter(n=>n.children).length,4)
  assert.equal(closed.nodes.filter(n=>n.name.includes('gates')).length,0)
  assert.equal(closed.nodes.find(n=>n.children).inputs.length,3)
  const open=layout('cell')
  assert.equal([...open.positions.values()].filter(p=>p.node.name.includes('gates')).length,1)
  assert.ok(open.links.every(e=>!e.a.field&&!e.b.field))
  checkBounds(open)
})

test('unknown, duplicated and zero tensor identifiers never use shapes as evidence',()=>{
  const {layout,ix,record}=sample('samples/sequence-studio')
  assert.equal(layout().links.length,0)
  record.edges=[]
  const [root,a,b]=ix.calls.values()
  root.inputs=[{tensorId:0,shape:[]}]
  a.inputs=root.inputs
  a.outputs=[{tensorId:1},{tensorId:1}]
  b.inputs=[{tensorId:1}]
  b.outputs=undefined
  root.outputs=undefined
  const scene=layout()
  assert.deepEqual(scene.links.map(e=>e.tensorId),[0])
  assert.equal(scene.nodes[0].shape,'标量')
  assert.equal(scene.nodes.at(-1).shape,'未采集')
  checkBounds(scene)
})

test('single leaf exposes the actual boundary even without tensor identifiers',()=>{
  const {layout,ix}=sample('samples/sequence-studio')
  ix.calls=new Map([[1,ix.calls.get(1)]])
  const scene=layout()
  assert.deepEqual(scene.nodes.filter(n=>n.field==='inputs').map(n=>n.shape),['1×5','1×5'])
  assert.ok(scene.links.length>=2 && scene.links.every(e=>e.slot))
  checkBounds(scene)
})

test('old ResNet projects nested edges at the closest shared frame',()=>{
  const {layout} = sample('samples/resnet18-studio')
  const scene=layout('layer1','layer1.0')
  assert.equal(scene.links.filter(e=>e.a.name==='maxpool'&&e.b.name==='layer1').length,1)
  checkBounds(scene)
})

test('all recorded calls are reachable without creating fake operator calls',()=>{
  assert.equal(typeof createArchitecture,'function')
  for (const key of ['stacked/demo','transformer/demo','live/fault','release/resnet18-studio']) {
    const {record,ix}=sample(key)
    const full=architectureLayout(record,ix,new Set(ix.calls.keys()))
    assert.equal(full.positions.size,ix.calls.size-1)
    checkBounds(full)
  }
})

test('多层图逐级展开，数学节点不污染事件、选择编号和实测边',()=>{
  const {record,ix,id,layout}=sample('stacked/demo')
  const before=JSON.stringify(record),layer='encoder.layers.1',mha=layer+'.self_attn'
  const first=layout()
  assert.deepEqual(first.positions.get(id('encoder')).node.badges,[[3,'层']])
  assert.deepEqual(first.positions.get(id('decoder')).node.badges,[[2,'层']])
  assert.ok(!first.positions.has(id(layer)))
  const second=layout('encoder')
  assert.equal(second.positions.get(id(layer)).node.layerNumber,'2/3')
  assert.ok(!second.positions.has(id(mha)))
  const third=layout('encoder',layer)
  assert.deepEqual(third.positions.get(id(mha)).node.badges,[[4,'头']])
  assert.equal(third.positions.get(id(mha)).node.inside,null)
  const fourth=layout('encoder',layer,mha)
  const group=fourth.positions.get(id(mha)).node.inside.attention
  assert.ok(!group.detail)
  assert.equal(group.count,4)
  assert.equal(group.nodes.filter(n=>n.module?.type==='Linear').length,4)
  assert.equal(group.nodes.filter(n=>n.module?.type==='Concat').length,1)
  assert.ok(!group.nodes.some(n=>n.module?.type==='Softmax'))
  assert.equal(formulaFor(group.call.m),null)
  const fifth=architectureLayout(record,ix,new Set([id('encoder'),id(layer),id(mha),`dot:${id(mha)}`]))
  const inner=fifth.positions.get(id(mha)).node.inside.attention
  assert.ok(inner.detail)
  assert.equal(inner.call.id,id(mha))
  assert.deepEqual([...third.positions.keys()],[...fifth.positions.keys()])
  assert.deepEqual(inner.nodes.filter(n=>n.module).slice(-5).reverse().map(n=>n.module.type),
    ['ScoreMatMul','Scale','Mask','Softmax','ValueMatMul'])
  for(const node of inner.nodes) if(node.module)assert.ok(formulaFor(node.module,{concept:true}))
  for(const [a,b] of [['head-Q','score'],['head-K','score'],['score','scale'],['scale','mask'],['mask','softmax'],['softmax','value'],['head-V','value']]) {
    assert.ok(inner.wires.some(e=>e.from===a && e.to===b),`${a} → ${b}`)
  }
  assert.equal(inner.wires.filter(e=>e.from==='head-V').length,1)
  assert.ok(!inner.mask)
  for (const scene of [first,second,third,fourth,fifth])checkBounds(scene)
  assert.equal(JSON.stringify(record),before)
})

test('交叉注意力区分 Q 和 K/V，只有记录明确包含掩码参数才标成有输入',()=>{
  const {ix,id}=sample('stacked/demo')
  const cross=ix.calls.get(id('decoder.layers.0.cross_attn'))
  const masked=ix.calls.get(id('decoder.layers.0.self_attn'))
  const diagram=attentionStructure(cross,true,4).attention
  const slots=diagram.nodes.filter(n=>['Q','K','V'].includes(n.id))
  assert.deepEqual(slots.map(n=>n.subtitle),['1×3×8','1×5×8','1×5×8'])
  assert.equal(diagram.mask,false)
  assert.equal(attentionStructure(masked,true,4).attention.mask,true)
  const legacy=attentionStructure({...masked,m:{...masked.m,operator:undefined}},true,4).attention
  assert.equal(legacy.count,null);assert.equal(legacy.verified,false);assert.equal(legacy.mask,false)
  assert.equal(attentionStructure({m:{type:'CustomAttention'}}),null)
})

test('原单层记录不增加层倍数，复用实例逐次可选并单独标注调用计数',()=>{
  const single=sample('transformer/demo'),weather=sample('live/fault')
  assert.deepEqual(single.layout().positions.get(single.id('encoder')).node.badges,[])
  assert.deepEqual(single.layout('encoder').positions.get(single.id('encoder.self_attn')).node.badges,[[2,'头']])
  const cells=weather.layout().nodes.filter(n=>n.call.m.path==='cell')
  assert.equal(new Set(cells.map(n=>n.id)).size,4)
  for(const n of cells) assert.deepEqual(n.badges,[[4,'调用']])
})

test('回放独立画布只含本次 cell 调用，子调用仍指向原始事件',()=>{
  const {record,ix,layout}=sample('live/fault')
  const cells=layout().nodes.filter(n=>n.call.m.path==='cell')
  const opened=new Set(ix.calls.keys()),seen=new Set()
  for(const {call} of cells) {
    const scene=architectureLayout(record,ix,opened,undefined,call.id)
    assert.equal(scene.root,call)
    assert.equal(scene.nodes.filter(n=>n.field==='inputs').length,call.inputs.length)
    assert.ok(scene.positions.size>0)
    for(const [id,{node}] of scene.positions) {
      assert.ok(!seen.has(id));seen.add(id)
      assert.equal(record.events[node.call.first].callId,id)
      assert.ok(architectureAncestors(ix,id,null).has(call.id))
    }
    checkBounds(scene)
  }
})

test('同一注意力实例的内部控件名称包含各自的真实调用编号',()=>{
  const {ix,id}=sample('transformer/demo')
  const call=ix.calls.get(id('encoder.self_attn'))
  const again={...call,id:call.id+20,occurrence:2}
  call.m.instances.push(again)
  assert.equal(attentionStructure(call,true,2).attention.owner,`encoder.self_attn · #${call.id}`)
  assert.equal(attentionStructure(again,true,2).attention.owner,`encoder.self_attn · #${again.id}`)
})
