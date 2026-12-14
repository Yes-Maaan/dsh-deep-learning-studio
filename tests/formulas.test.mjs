import test from 'node:test'
import assert from 'node:assert/strict'
import { formulaFor } from '../client/formulas.mjs'

const standard = (kind, props = {}) => ({ type: kind, operator: { kind, ...props } })
function text(root) {
  return typeof root === 'string' ? root : (Array.isArray(root)?root:root?.args ?? []).map(text).join(' ')
}

test('只认精确类名，旧记录注明身份未核实，不猜测模块路径或读取旧参数', () => {
  for (const module of [null, {}, { type: 'MySoftmax', path: 'encoder.softmax' }, { type: 'constructor' },
    { type: 'Softmax', operator: { kind: 'Custom' } }, { type: 'Linear', operator: {} }]) {
    assert.equal(formulaFor(module), null)
  }
  const module = { type: 'Softmax', dim: -1 }
  assert.equal(formulaFor(module).verified, false)
  assert.deepEqual(formulaFor(module).params, [])
  assert.match(formulaFor(module).note, /轴未核实/)
})

test('Softmax 稳定分式使用同一最大值，区分负轴、零轴和未采集', () => {
  for (const dim of [-2, -1, 0, 1]) {
    const module = standard('Softmax', { dim })
    assert.deepEqual(formulaFor(module).params, [['归一化轴 dim', String(dim)]])
    const view = formulaFor(module)
    assert.equal(view.equations[0], 'm = max_j x_j')
    assert.equal(view.equations[1].args[1].tag,'mfrac')
    assert.equal(text(view.equations[1].args[1]),'exp ( x_i − m ) ∑_j exp ( x_j − m )')
    assert.ok(view.verified)
  }
  assert.match(formulaFor(standard('Softmax', { dim: null })).note, /轴未核实/)
})

const concept = kind => formulaFor(standard(kind), { concept: true })

test('旧记录、标准记录和数学示意中的复合模块均无公式', () => {
  for (const kind of ['MultiheadAttention', 'ScaledDotProductAttention', 'TransformerEncoderLayer', 'Sequential']) {
    assert.equal(formulaFor({ type: kind }), null)
    assert.equal(formulaFor(standard(kind, { numHeads: 2, embedDim: 8 })), null)
    assert.equal(concept(kind), null)
  }
})

test('示意定义限于指定叶节点，不从父级复用参数或声称实测', () => {
  for (const kind of ['Concat', 'ScoreMatMul', 'Scale', 'Mask', 'ValueMatMul']) {
    assert.equal(formulaFor(standard(kind)), null)
    assert.equal(formulaFor({ type: kind }), null)
  }
  assert.equal(concept('ReLU'), null)
  for (const kind of ['Linear', 'Concat', 'ScoreMatMul', 'Scale', 'Mask', 'Softmax', 'ValueMatMul']) {
    const view = formulaFor(standard(kind, { bias: false, inFeatures: 128, dim: 2 }), { concept: true })
    assert.equal(view.concept, true)
    assert.equal(view.verified, false)
    assert.equal('steps' in view, false)
    assert.deepEqual(view.params, kind === 'Softmax' ? [['归一化轴 dim', '-1']] : [])
  }
})

test('每个示意叶节点仅给出本步的运算，按每头键维数缩放，掩码可选', () => {
  assert.deepEqual(concept('Linear').equations, ['Y = X W^T + b'])
  assert.deepEqual(concept('ScoreMatMul').equations, [
    { tag: 'mrow', args: ['R_h = Q_h', { tag: 'msup', args: ['K_h', 'T'] }] }
  ])
  assert.deepEqual(concept('Scale').equations[0].args[1], {
    tag: 'mfrac', args: ['R_h', { tag: 'msqrt', args: ['d_k'] }]
  })
  assert.match(concept('Scale').note, /每个头的键向量维数/)
  assert.deepEqual(concept('Mask').equations, ['Z_h = S_h + M'])
  assert.match(concept('Mask').note, /可选.*−∞.*不表示本次调用已执行/)
  assert.deepEqual(concept('Softmax').equations, formulaFor(standard('Softmax', { dim: -1 })).equations)
  assert.deepEqual(concept('ValueMatMul').equations, ['H_h = A_h V_h'])
  assert.deepEqual(concept('Concat').equations, ['H = Concat ( H_1 , … , H_n )'])
})

test('基础算子可生成 MathML，参数区分近似、偏置、零值和数组', () => {
  for (const kind of ['Linear', 'ReLU', 'GELU', 'LayerNorm', 'Sigmoid', 'Tanh', 'Dropout', 'Embedding', 'Conv2d', 'LogSoftmax', 'SiLU']) {
    const module = standard(kind)
    assert.ok(formulaFor(module).verified)
    assert.ok(formulaFor(module).equations.length, kind)
  }
  const render = (kind, props) => { const {equations,params,note}=formulaFor(standard(kind,props));return text([equations,note,params]) }
  assert.match(render('GELU', { approximate: 'tanh' }), /0.044715.*tanh/)
  assert.match(render('GELU', { approximate: 'none' }), /Φ/)
  assert.doesNotMatch(render('Linear', { bias: false }), /\+\s*b/)
  assert.match(render('Dropout', { p: 0 }), /丢弃概率 p 0/)
  assert.match(render('LayerNorm', { normalizedShape: [4, 8], eps: 1e-5 }), /\[4, 8\].*0.00001/)
  assert.match(render('Conv2d', { padding: [0, 0] }), /\[0, 0\]/)
})
