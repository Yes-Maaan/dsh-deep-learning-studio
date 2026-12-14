// Static expressions only. Record data goes into text nodes, never into markup.
function dlsMathNode(tag, ...args) {
  return { tag, args }
}
const dlsMathFrac = (a, b) => dlsMathNode('mfrac', a, b)
const dlsMathRoot = x => dlsMathNode('msqrt', x)
const dlsMathRow = (...items) => dlsMathNode('mrow', ...items)
const dlsMathSoftmax = [
  'm = max_j x_j',
  dlsMathRow('y_i =', dlsMathFrac('exp ( x_i − m )', '∑_j exp ( x_j − m )'))
]

export function formulaFor(module, { concept = false } = {}) {
  const op = module?.operator ?? {}
  if (module?.static && !module.operator) return null
  const verified = !concept && !module?.static && module?.operator != null
  const kind = module?.operator != null ? op.kind : module?.type
  const params = []
  function result(title, equations, note) {
    return { kind, verified, concept, title, equations, note, params }
  }
  if (concept) {
    switch (kind) {
      case 'Linear':
        return result('线性投影', ['Y = X W^T + b'], 'X 和 Y 分别代表当前投影的输入和输出。W 的每行对应一个输出特征，偏置 b 可省略。')
      case 'Concat':
        return result('拼接各头', ['H = Concat ( H_1 , … , H_n )'], '将 n 个注意力头的输出沿最后的特征轴拼接。')
      case 'ScoreMatMul':
        return result('查询与转置键相乘', [dlsMathRow('R_h = Q_h', dlsMathNode('msup', 'K_h', 'T'))], '对第 h 个头，查询矩阵乘以键矩阵的转置。结果每行对应一个查询，每列对应一个键。')
      case 'Scale':
        return result('分数缩放', [dlsMathRow('S_h =', dlsMathFrac('R_h', dlsMathRoot('d_k')))], '将原始分数 Rₕ 除以 √dₖ。dₖ 表示每个头的键向量维数。')
      case 'Mask':
        return result('可选掩码', ['Z_h = S_h + M'], 'M 为可选的加性掩码。布尔屏蔽位置等效于加上 −∞，无掩码时 M 取零。' + (module.static ? '' : '此示意不表示本次调用已执行掩码操作。'))
      case 'Softmax':
        params.push(['归一化轴 dim', '-1'])
        return result('指数归一化', dlsMathSoftmax, 'x 表示一个查询对应的分数。i、j 沿最后一轴遍历各键，y 为归一化权重。减去有限的行最大值 m 可避免指数上溢。')
      case 'ValueMatMul':
        return result('与值矩阵相乘', ['H_h = A_h V_h'], '对第 h 个头，用权重矩阵 Aₕ 的每一行加权汇总 Vₕ 中的值向量。若训练时启用 Dropout，Aₕ 表示应用 Dropout 后的权重。')
      default:
        return null
    }
  }
  if (typeof op.bias === 'boolean') params.push(['偏置', op.bias ? '启用' : '关闭'])
  function field(key, label, valid = x => Number.isSafeInteger(x) && x > 0) {
    const value = op[key]
    if (valid(value)) params.push([label, Array.isArray(value) ? `[${value.join(', ')}]` : String(value)])
  }
  const dimensions = x => Array.isArray(x) && x.length > 0 && x.every(n => Number.isSafeInteger(n) && n > 0)
  switch (kind) {
    case 'Softmax':
    case 'LogSoftmax': {
      field('dim', '归一化轴 dim', Number.isSafeInteger)
      const axis = Number.isSafeInteger(op.dim) ? (op.dim < 0 ? `倒数第 ${-op.dim} 轴` : `索引 ${op.dim}，从 0 开始`) : '具体轴未核实'
      const log = kind === 'LogSoftmax'
      return result(log ? '对数归一化' : '指数归一化', log ? ['m = max_j x_j', 'y_i = x_i − m − ln ( ∑_j exp ( x_j − m ) )'] : dlsMathSoftmax,
        `固定其余维度，i、j 沿 dim 轴取值（${axis}）。减去同一切片的最大值 m 可避免指数上溢。`)
    }
    case 'Linear':
      field('inFeatures', '输入特征数')
      field('outFeatures', '输出特征数')
      return result('线性映射', [op.bias === false ? 'Y = X W^T' : 'Y = X W^T + b'], '对最后一轴做映射。W 的行对应输出特征，列对应输入特征。未启用偏置时省略 b。')
    case 'ReLU':
      return result('整流线性单元', ['y = max ( 0 , x )'], '逐元素保留正值，其余置零。')
    case 'GELU': {
      field('approximate', '近似方式', x => x === 'none' || x === 'tanh')
      if (op.approximate === 'tanh') return result('高斯误差线性单元', [dlsMathRow('u =', dlsMathRoot(dlsMathFrac('2', 'π')), '( x + 0.044715 x^3 )'), dlsMathRow('y =', dlsMathFrac('x', '2'), '( 1 + tanh ( u ) )')], '这里采用双曲正切近似。')
      return result('高斯误差线性单元', ['y = x Φ ( x )'], 'Φ 是标准正态分布的累积分布函数。' + (op.approximate === 'none' ? '' : '此处列出精确定义，近似方式未核实。'))
    }
    case 'LayerNorm':
      field('normalizedShape', '归一化形状', dimensions)
      field('eps', '稳定项 ε', Number.isFinite)
      return result('层归一化', ['μ = mean ( x )', dlsMathRow('σ^2 = mean (', dlsMathNode('msup', '( x − μ )', '2'), ')'), dlsMathRow('y_i = γ_i', dlsMathFrac('x_i − μ', dlsMathRoot('σ^2 + ε')), '+ β_i')], '在 normalized_shape 指定的末尾若干轴求均值和总体方差。ε 稳定分母。无缩放时 γ 取 1，无偏置时 β 取 0。')
    case 'Sigmoid':
      return result('逻辑函数', [dlsMathRow('y =', dlsMathFrac('1', '1 + exp ( − x )'))], '逐元素将有限实数映射到 (0, 1)。')
    case 'Tanh':
      return result('双曲正切', [dlsMathRow('y =', dlsMathFrac('exp ( x ) − exp ( − x )', 'exp ( x ) + exp ( − x )'))], '逐元素将有限实数映射到 (−1, 1)。')
    case 'SiLU':
      return result('自门控激活', [dlsMathRow('y =', dlsMathFrac('x', '1 + exp ( − x )'))], '逐元素将输入乘以其 Sigmoid 值。')
    case 'Dropout':
      field('p', '丢弃概率 p', x => Number.isFinite(x) && x >= 0 && x <= 1)
      return result('随机失活', ['r_i ∼ Bernoulli ( 1 − p )', dlsMathRow('y_i =', dlsMathFrac('r_i x_i', '1 − p'), '( p < 1 )')], '上式用于训练，r 为独立采样的保留标记。训练时 p = 1 则全部置零。评估时直接返回输入。')
    case 'Embedding':
      field('numEmbeddings', '词表大小')
      field('embeddingDim', '向量维数')
      return result('嵌入查表', ['Y_i = W [ x_i , : ]'], 'xᵢ 是整数索引，取嵌入表 W 中对应的一整行作为向量。')
    case 'Conv2d':
      field('inChannels', '输入通道')
      field('outChannels', '输出通道')
      field('groups', '分组数')
      field('kernelSize', '核尺寸', dimensions)
      field('stride', '步幅 s', dimensions)
      field('dilation', '膨胀率 d', dimensions)
      field('padding', '填充', x => ['same', 'valid'].includes(x) || (Array.isArray(x) && x.length === 2 && x.every(n => Number.isSafeInteger(n) && n >= 0)))
      return result('二维卷积', ['q = s ⊙ p + d ⊙ k', 'Y_o ( p ) = b_o + ∑_c ∑_k W_oc ( k ) X_c ( q )'], 'PyTorch 计算互相关。p 为输出位置，k 为核内偏移，⊙ 表示逐坐标乘法。X 已按配置填充，c 遍历输出通道 o 所属组的输入通道。b 为可选偏置。')
    default:
      return null
  }
}

export function createFormula(React, api) {
  const h = React.createElement
  const t = text => api?.t?.(text) || text
  // Expressions use space-delimited atoms and single-level scripts. Nested
  // fractions, roots and scripts are represented by explicit MathML nodes.
  function math(expr) {
    if (typeof expr !== 'string') return h(expr.tag, null, ...expr.args.map(math))
    if (expr.includes(' ')) return h('mrow', null, ...expr.split(' ').map(math))
    const script = expr.match(/^(.+)([_^])(.+)$/)
    if (script) return h(script[2] === '_' ? 'msub' : 'msup', null, math(script[1]), math(script[3]))
    if (/^[0-9.]+$/.test(expr)) return h('mn', null, expr)
    if (/^\p{L}+$/u.test(expr)) return h('mi', null, expr)
    return h('mo', null, expr)
  }
  const display = equations => h('div', { className: 'dls-formula-equations', tabIndex: 0, role: 'group', 'aria-label': t('数学表达式') },
    ...equations.map(expr => h('math', { display: 'block' }, math(expr))))
  return function Formula({ module, call, onClose, concept = false }) {
    const def = formulaFor(module, { concept })
    if (!def) return null
    const fromSource = module.static || call?.static
    const source = fromSource ? (concept ? t('注意力数学示意 · 未执行') : `${t('源码算子 · 标准数学定义')} · PyTorch nn.${def.kind}`)
      : concept ? t('数学示意 · 不代表独立的实测调用')
      : `${t(def.verified ? '标准数学定义' : '同名参考通式 · 算子身份未核实')} · PyTorch nn.${def.kind}`
    const path = concept ? call?.m?.path : module.path
    return h('section', { className: 'dls-formula', key: JSON.stringify([module.id, call?.id, def.kind]), 'aria-label': `${def.kind} ${t('数学公式')}` },
      h('div', { className: 'dls-formula-heading' }, h('strong', null, concept ? module.path || t(def.title) : def.kind, ' · ', concept ? def.kind : t(def.title)),
        onClose && h('button', { type: 'button', onClick: onClose, 'aria-label': t('关闭公式') }, '×')),
      call && h('code', null, concept && t('父级模块') + ' ', path == null ? t('路径未知') : path || t('根模块'), !fromSource && ` · ${t('调用')} #${call.id}`),
      h('div', { className: 'dls-formula-source' }, source),
      display(def.equations), h('p', null, t(def.note)),
      def.params.length > 0 && h('div', { className: 'dls-formula-params' },
        ...def.params.map(([name, value]) => h('span', null, t(name), ' ', h('code', null, value)))))
  }
}
