// 此模块同时用于宿主和浏览器，禁止依赖 Node 专属接口。
const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v)
const natural = v => Number.isSafeInteger(v) && v >= 0
const identifier = v => natural(v) || (typeof v === 'string' && /^[\w.-]{1,128}$/.test(v) && !['.', '..', '__proto__', 'constructor', 'prototype'].includes(v))
const optionalText = (obj, keys) => {
  if (obj == null) return
  ensure(isObject(obj) && keys.split(' ').every(k => obj[k] == null || shortText(obj[k],4096)), '文本字段')
}
const shortText = (v, n = 1024) => typeof v === 'string' && v.length <= n && !v.includes('\0')
const ensure = (valid, label) => { if (!valid) throw new Error(`诊断记录无效或版本不兼容（${label}）`) }
const safeRelative = v => shortText(v) && v.length > 0 && !/[:\\\x00-\x1F]/.test(v) &&
  v.split('/').every(part => part && part !== '.' && part !== '..' && part !== '__proto__')

function checkPosition(pos) {
  if (pos == null) return
  ensure(isObject(pos) && safeRelative(pos.file) && natural(pos.line) && pos.line > 0, '源码位置')
}

function checkTensor(t) {
  ensure(isObject(t) && Array.isArray(t.shape) && t.shape.length <= 128 && t.shape.every(natural), '张量形状')
  ensure(t.tensorId == null || (natural(t.tensorId) && t.tensorId > 0), '张量身份')
  ensure(shortText(t.dtype, 80) && shortText(t.device, 80) && shortText(t.path), '张量类型')
  const s = t.stats
  ensure(isObject(s) && ['exact', 'sampled', 'missing'].includes(s.mode), '统计方式')
  ensure(s.constant == null || typeof s.constant === 'boolean', '常量标记')
  for (const k of ['total','sampled','finite','nan','posInf','negInf']) ensure(s[k] == null || natural(s[k]), '计数')
  for (const k of ['min','max','mean','std']) ensure(s[k] == null || Number.isFinite(s[k]), '统计数值')
  if (s.mode !== 'missing') {
    ensure([s.total,s.sampled,s.finite,s.nan,s.posInf,s.negInf].every(natural) &&
      s.sampled === s.finite + s.nan + s.posInf + s.negInf && s.sampled <= s.total, '有效元素数')
    ensure(s.mode !== 'exact' || s.total === s.sampled, '全量计数')
  }
  if (t.slice != null) {
    ensure(isObject(t.slice) && natural(t.slice.start) && Array.isArray(t.slice.values) &&
      t.slice.values.length <= 1048576 && t.slice.values.every(v => v == null || Number.isFinite(v) ||
        typeof v === 'boolean' || ['NaN','Inf','+Inf','-Inf','Infinity','-Infinity'].includes(v)), '切片')
  }
}

function checkEdges(edges, ids) {
  ensure(Array.isArray(edges) && edges.length <= 200000 && edges.every(edge =>
    isObject(edge) && ids.has(edge.from) && ids.has(edge.to)), '连接端点')
}

// 只透传具有确定类型的算子参数。旧版缺少标识时不能把同名自定义类认定为标准算子。
function operatorMetadata(m) {
  const op=m.operator
  if (op==null) return {}
  ensure(isObject(op) && op.kind===m.type && /^[A-Za-z0-9_]{1,64}$/.test(op.kind),'算子身份')
  const out={kind:op.kind}
  for(const key of ['numHeads','embedDim','inFeatures','outFeatures','numEmbeddings','embeddingDim','groups','inChannels','outChannels','kdim','vdim','paddingIdx','dim','eps','p','dropout','negativeSlope','alpha']) {
    if (op[key]==null) continue
    ensure(Number.isFinite(op[key]),'算子数值参数')
    out[key]=op[key]
  }
  for(const key of ['batchFirst','bias','affine','elementwiseAffine','inplace','addZeroAttn']) {
    if(op[key]==null) continue
    ensure(typeof op[key]==='boolean','算子开关')
    out[key]=op[key]
  }
  for(const key of ['normalizedShape','kernelSize','stride','dilation','padding']) {
    if(op[key]==null) continue
    if(key==='padding' && ['same','valid'].includes(op[key])) {out[key]=op[key];continue}
    ensure(natural(op[key]) || (Array.isArray(op[key]) && op[key].length<=128 && op[key].every(natural)),'算子维度')
    out[key]=Array.isArray(op[key])?[...op[key]]:op[key]
  }
  if(['none','tanh'].includes(op.approximate)) out.approximate=op.approximate
  return {operator:out}
}

// Keep this allowlist aligned with studio_probe._parameters. Explicit scalar
// controls never occupy a tensor slot or participate in raw-value sharing.
const dimensions = new Set(`img_height image_height img_width image_width height width h w
  img_size image_size patch_size window_size shift_size kernel_size stride size
  num_heads head_dim embed_dim dim channels in_channels out_channels batch_size
  seq_len sequence_length`.split(/\s+/))
const switches = new Set(`training is_causal causal need_weights average_attn_weights
  use_mask use_cache return_dict return_attention output_attentions output_hidden_states
  batch_first align_corners keepdim`.split(/\s+/))
const masks = new Set('mask attn_mask attention_mask key_padding_mask padding_mask'.split(' '))

function validParameters(rows) {
  if (!Array.isArray(rows) || rows.length > 32) return false
  const names = new Set(), indices = new Set()
  for (const row of rows) {
    if (!isObject(row)) return false
    const {name, index, value} = row
    if (typeof name !== 'string' || !/^[A-Za-z_]{1,32}$/.test(name) || !natural(index) || index >= 128 ||
        names.has(name) || indices.has(index)) return false
    const key = name.toLowerCase()
    if (!(dimensions.has(key) && Number.isSafeInteger(value)) &&
        !(switches.has(key) && (typeof value === 'boolean' || value === null)) &&
        !(masks.has(key) && value === null)) return false
    names.add(name)
    indices.add(index)
  }
  return true
}

export function studioParameterRows(rows) {
  return validParameters(rows) ? rows.map(({name,index,value}) => ({name,index,value})) : []
}

// Mirrors studio_probe._failure. Neither saved text nor event/definition
// positions establish the cause or location of the escaping exception.
const exceptionNames = new Set(`Exception RuntimeError ValueError TypeError IndexError KeyError AttributeError
  AssertionError NotImplementedError ZeroDivisionError OverflowError MemoryError OutOfMemoryError ImportError ModuleNotFoundError
  FileNotFoundError OSError`.split(/\s+/))

function cleanFailure(record) {
  const failure = record?.failure
  if (record?.status !== 'failed' || !Array.isArray(record.events) || !record.events.length ||
      !isObject(failure) || failure.stage !== '前向采集' || !exceptionNames.has(failure.exception)) return null
  const {stage, exception, code, dimensions:d, source} = failure
  if (!Array.isArray(d) || d.length > 13 || (code !== 'unknown' && code !== 'memory' && exception !== 'RuntimeError')) return null
  for (const n of d) if (!(natural(n) && n <= 999999999) && !(code === 'reshape' && n === -1)) return null
  switch (code) {
    case 'matrix': if (d.length !== 4 || d[1] === d[2]) return null; break
    case 'channels': if (d.length !== 2 || d[0] === d[1]) return null; break
    case 'broadcast': if (d.length !== 3 || d[0] === d[1] || d[2] > 99) return null; break
    case 'reshape': if (d.length < 2 || d.at(-1) < 0 || d.filter(n => n === -1).length > 1) return null; break
    case 'memory': if (d.length || !['MemoryError','OutOfMemoryError','RuntimeError'].includes(exception)) return null; break
    case 'unknown': if (d.length) return null; break
    default: return null
  }
  const result = {stage, exception, code, dimensions:[...d]}
  const files = record.source?.files
  if (isObject(source) && safeRelative(source.file) && /^[\p{L}\p{N}_./-]+\.py$/u.test(source.file) &&
      !source.file.toLowerCase().split('/').includes('.dlstudio') &&
      natural(source.line) && source.line > 0 && source.line <= 8 * 1024 * 1024 &&
      isObject(files) && Object.hasOwn(files, source.file) && typeof files[source.file] === 'string' &&
      /^[a-f0-9]{64}$/i.test(files[source.file])) result.source = {file:source.file, line:source.line}
  return result
}

export function studioFailureEvidence(record) {
  const failure = cleanFailure(record)
  if (!failure) return null
  const {stage, exception, code, dimensions:d, source} = failure
  let reason = '未识别出可核实的尺寸冲突。'
  switch (code) {
    case 'memory': reason = '内存不足，请释放内存后重新预检。'; break
    case 'matrix': reason = `矩阵乘法维度不匹配，左矩阵为 ${d[0]}×${d[1]}，右矩阵为 ${d[2]}×${d[3]}。`; break
    case 'channels': reason = `输入通道数不匹配，预期 ${d[0]}，实际 ${d[1]}。`; break
    case 'broadcast': reason = `张量在维度 ${d[2]} 上的尺寸不匹配，分别为 ${d[0]} 和 ${d[1]}。`; break
    case 'reshape': reason = `输入有 ${d.at(-1)} 个元素，无法重塑为 [${d.slice(0,-1).join(', ')}]。`; break
  }
  return {stage, exception, reason, ...(source ? {source} : {})}
}

export function validateRecord(r) {
  ensure(isObject(r) && r.schemaVersion === 1 && identifier(r.runId) && identifier(r.projectId), '版本或标识')
  ensure(['completed', 'partial', 'failed'].includes(r.status), '运行状态')
  optionalText(r,'error createdAt inputDigest outputDigest')
  optionalText(r.source,'codeDigest configDigest weightsDigest stateDigest')
  optionalText(r.environment,'python torch device platform torchvision')
  ensure(r.seed == null || Number.isSafeInteger(r.seed), '随机种子')
  ensure(Array.isArray(r.modules) && r.modules.length <= 50000 && Array.isArray(r.events) && r.events.length <= 100000, '模块或事件数量')
  ensure(Array.isArray(r.warnings) && r.warnings.every(w => shortText(w, 4096)), '提示')
  if (r.source?.files != null) ensure(isObject(r.source.files) && Object.keys(r.source.files).every(safeRelative), '源码清单')
  const ids = new Set(), calls = new Map(), closed = new Set()
  for (const m of r.modules) {
    ensure(isObject(m) && identifier(m.id) && !ids.has(m.id) && shortText(m.path) && shortText(m.type), '模块')
    ensure(['params','trainable','directParams','calls'].every(k => m[k] == null || natural(m[k])), '模块计数')
    ensure(m.aliases == null || (Array.isArray(m.aliases) && m.aliases.every(x => shortText(x))), '共享路径')
    checkPosition(m.source)
    operatorMetadata(m)
    ids.add(m.id)
  }
  let seq = -1
  for (const e of r.events) {
    ensure(isObject(e) && natural(e.seq) && e.seq > seq && natural(e.callId) && e.callId > 0 && ids.has(e.moduleId), '调用标识或顺序')
    seq = e.seq
    optionalText(e,'error')
    ensure(e.occurrence == null || natural(e.occurrence), '调用次序')
    if (Object.hasOwn(e,'parameters')) ensure(e.kind === 'enter' && validParameters(e.parameters), '调用参数')
    if (e.kind === 'enter') {
      ensure(!calls.has(e.callId) && (e.parentCallId == null || (calls.has(e.parentCallId) && !closed.has(e.parentCallId))), '父调用')
      calls.set(e.callId, e.moduleId)
    } else {
      ensure(['exit','error'].includes(e.kind) && calls.get(e.callId) === e.moduleId && !closed.has(e.callId), '调用结束')
      closed.add(e.callId)
    }
    checkPosition(e.source)
    for (const side of ['inputs','outputs']) {
      if (e[side] == null) continue
      ensure(Array.isArray(e[side]), '张量列表')
      e[side].forEach(checkTensor)
    }
  }
  ensure(r.status !== 'completed' || closed.size === calls.size, '未闭合的调用')
  checkEdges(r.edges, calls)
  const graph = r.graph
  optionalText(graph,'reason')
  ensure(isObject(graph) && ['completed','partial','failed','skipped'].includes(graph.status) &&
    Array.isArray(graph.nodes) && graph.nodes.length <= 50000, '符号图')
  const nodes = new Set()
  for (const node of graph.nodes) {
    ensure(isObject(node) && identifier(node.id) && !nodes.has(node.id) && shortText(node.op) && shortText(node.target, 4096), '符号节点')
    nodes.add(node.id)
  }
  checkEdges(graph.edges, nodes)
  return r
}

// Only the synthetic collector knows whether another limitation occurred.
// Neither a complex dtype nor the number of warnings can establish that.
function verifiedComplexStatsGap(r) {
  if (r.statsGap !== 'complex' || r.status !== 'partial' || r.capture?.trace !== false ||
      !natural(r.capture.maxElements) || !r.capture.maxElements || r.graph?.status !== 'skipped') return false
  const checksum = v => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v)
  if (![r.inputDigest,r.outputDigest,r.source?.codeDigest,r.source?.configDigest].every(checksum)) return false
  const files = Object.values(r.source.files ?? {})
  if (!files.length || !files.every(checksum)) return false
  let missing = false
  for (const e of r.events) {
    for (const port of (e.kind === 'enter' ? e.inputs : e.outputs)) {
      if (port.stats?.mode === 'missing') {
        if (port.device !== 'cpu' || !/^torch\.complex(?:32|64|128)$/.test(port.dtype) || port.stats.sampled !== 0 ||
            ['finite','nan','posInf','negInf','min','max','mean','std','constant'].some(key => port.stats[key] != null)) return false
        missing = true
      } else if (!['exact','sampled'].includes(port.stats?.mode)) return false
    }
  }
  return missing
}

const forwardMemoryError = '前向采集时内存不足，请释放内存后重新预检。'
const outputMemoryWarning = '前向已返回，校验输出时内存不足。'
// Both callers validate the record schema first. Only use fixed explanations
// and numeric call IDs, never raw exceptions, warning text or model labels.
export function studioMeasurementIssue(r, shapes) {
  const failed = r.events.find(e => e.kind === 'error')
  if (r.status === 'failed' || r.error || failed) {
    if (cleanFailure(r)?.code === 'memory') return forwardMemoryError
    return failed ? `前向记录中调用 #${failed.callId} 异常结束。请在历史中核对该调用的输入。` :
      '前向执行失败，请核对模型入口和输入。'
  }
  if (r.status === 'partial' && !r.outputDigest && r.warnings?.includes(outputMemoryWarning)) return outputMemoryWarning
  const root = r.events[0]
  if (root?.kind !== 'enter' || r.modules.find(m => m.id === root.moduleId)?.path !== '')
    return '未采集到模型入口的前向调用，请检查所选入口。'
  if (!Array.isArray(root.inputs) || (shapes && JSON.stringify(root.inputs.map(t => t.shape)) !== JSON.stringify(shapes.filter(Boolean))))
    return '前向入口的实测输入与预检不一致，请核对张量顺序和形状。'
  const stack = []
  for (const event of r.events) {
    if (event.kind === 'enter') {
      if ((!stack.length && event !== root) || (event.parentCallId ?? null) !== (stack.at(-1) ?? null))
        return '前向调用的层级与入口不一致，无法核实本次实测结构。'
      if (!Array.isArray(event.inputs)) return `前向调用 #${event.callId} 缺少输入记录。`
      stack.push(event.callId)
    } else if (event.kind !== 'exit' || stack.pop() !== event.callId || !Array.isArray(event.outputs)) {
      return `前向调用 #${event.callId} 缺少匹配的输出记录。`
    }
  }
  if (stack.length) return `前向采集不完整，调用 #${stack.at(-1)} 缺少返回记录。请检查采集限制。`
  if (r.status === 'completed' || verifiedComplexStatsGap(r)) return ''
  return '前向已返回，但记录还有未核实的采集限制。请查看历史中的采集说明，或选“仅按源码分析”。'
}

// 工作台可见的信息比 AI 摘要详细。使用字段白名单避免透传模型自定义的附加数据。
const keep = (obj, keys) => Object.fromEntries(keys.split(' ').filter(k =>
  obj && Object.hasOwn(obj,k) && (obj[k] == null || ['string','boolean','number'].includes(typeof obj[k]))).map(k => [k, obj[k]]))
const position = p => p ? keep(p,'file line') : null
const cleanEdges = items => items.map(x => keep(x,'from to'))
function cleanTensor(t) {
  return { ...keep(t,'path dtype device tensorId'), shape:[...t.shape],
    stats:keep(t.stats,'mode total sampled finite nan posInf negInf min max mean std constant') }
}

export function redactRecord(record, {synthetic = false} = {}) {
  const r = validateRecord(record)
  const files = Object.entries(r.source?.files ?? {}).filter(([,v]) => typeof v === 'string' && /^[a-f0-9]{64}$/i.test(v))
  const complexGap = synthetic === true && r.status === 'partial' && r.statsGap === 'complex' && !studioMeasurementIssue(r)
  const failure = synthetic === true && cleanFailure(r)
  return {
    ...keep(r,'schemaVersion projectId runId parentRunId createdAt status seed inputDigest outputDigest'),
    ...(failure ? {failure} : {}),
    ...(complexGap ? {statsGap:'complex'} : {}),
    source:{...keep(r.source,'codeDigest configDigest weightsDigest stateDigest'), files:Object.fromEntries(files)},
    capture:keep(r.capture,'maxCalls maxBytes maxElements sliceBytes trace'),
    environment:keep(r.environment,'torch python torchvision device platform'),
    modules:r.modules.map(m => ({...keep(m,'id path type params trainable directParams calls'), ...operatorMetadata(m), aliases:[...(m.aliases ?? [m.path])], source:position(m.source)})),
    events:r.events.map(e => ({...keep(e,'seq kind callId moduleId parentCallId occurrence'), source:position(e.source),
      ...(synthetic === true && e.kind === 'enter' && e.parameters?.length ? {parameters:studioParameterRows(e.parameters)} : {}),
      ...(e.inputs ? {inputs:e.inputs.map(cleanTensor)} : {}), ...(e.outputs ? {outputs:e.outputs.map(cleanTensor)} : {}),
      ...(e.kind === 'error' ? {error:'此调用异常结束，原始异常内容未共享。'} : {})})),
    edges:cleanEdges(r.edges), graph:{status:r.graph.status, nodes:r.graph.nodes.map(n=>keep(n,'id op target')),
      edges:cleanEdges(r.graph.edges), ...(r.graph.reason ? {reason:'采集器报告追踪受限，详细原因见本地原始记录。'} : {})},
    warnings:complexGap ? ['前向已返回。复数张量保留实测形状，未计算实数统计量。'] :
      synthetic && r.status === 'partial' && !r.outputDigest && r.warnings.includes(outputMemoryWarning) ? [outputMemoryWarning] :
      r.warnings.length ? [`采集器报告 ${r.warnings.length} 条限制，完整提示保留在本地原始记录。`] : [],
    ...(r.error ? {error:failure?.code === 'memory' ? forwardMemoryError :
      ['加载 PyTorch 与采集模块','构建模型','构建输入','前向采集'].includes(r.failureStage)?
      `${r.failureStage}失败。请检查首个异常调用和它收到的输入。`:'本次运行发生错误，原始错误信息未共享。'} : {})
  }
}

// 仅使用数字与固定词表，不信任张量字段名、模型名称、源码、路径及异常文本。
export function summary(record, callId) {
  const r = validateRecord(record)
  const events = r.events.filter(e => e.callId === callId)
  if (!events.length) throw new Error('当前记录中没有所选调用。')
  const ref = /^[a-f\d]{32,64}$/i.test(r.runId) ? r.runId.slice(0,12) : '当前选择'
  const result = [`诊断 ${ref}，调用 #${callId}，${r.status === 'completed' ? '已完成' : '证据不完整'}。`]
  for (const e of events) {
    const side = e.kind === 'enter' ? '输入' : '输出'
    const tensors = e.kind === 'enter' ? e.inputs : e.outputs
    result.push(`事件 #${e.seq} · ${e.kind === 'error' ? '调用异常' : side}`)
    for (const [i,t] of (tensors ?? []).slice(0,6).entries()) {
      const dtype = /^(?:torch\.)?(?:b?float(?:16|32|64)|u?int(?:8|16|32|64)|bool)$/.test(t.dtype) ? t.dtype : '其他类型'
      const s=t.stats
      const label = `${side} ${i+1} [${t.shape.slice(0,12).join('×')}${t.shape.length>12?'…':''}] ${dtype}`
      if (s.mode === 'missing') { result.push(`${label}，未采集统计。`); continue }
      const count = `有限 ${s.finite}，NaN ${s.nan}，正无穷 ${s.posInf}，负无穷 ${s.negInf}`
      const mean = s.finite>=8 && s.constant===false && Number.isFinite(s.mean) && Number.isFinite(s.std) ? `，均值约 ${s.mean.toPrecision(4)}，标准差约 ${s.std.toPrecision(4)}` : ''
      result.push(`${label}，${s.mode==='exact'?'全量':'抽样'} ${s.sampled}/${s.total}，${count}${mean}。`)
    }
    if (tensors?.length>6) result.push('其余张量已省略。')
  }
  result.push('仅代表本次观测。未采集的算子与原值未知，不能据此断言异常根因。')
  return result.join('\n')
}

export function compare(base, current) {
  validateRecord(base); validateRecord(current)
  const changes = []
  let comparable = true
  function check(label, a, b, required=true) {
    if (a == null || b == null) { changes.push(`${label}无法核实`); if(required) comparable=false }
    else if (a !== b) { changes.push(`${label}有变化`); if(required) comparable=false }
  }
  check('所属项目',base.projectId,current.projectId)
  check('实际输入',base.inputDigest,current.inputDigest)
  check('随机种子',base.seed,current.seed)
  check('代码',base.source?.codeDigest,current.source?.codeDigest,false)
  check('配置',base.source?.configDigest,current.source?.configDigest,false)
  if (base.source?.stateDigest && current.source?.stateDigest) check('模型参数及缓冲区',base.source.stateDigest,current.source.stateDigest)
  else check('权重',base.source?.weightsDigest,current.source?.weightsDigest)
  for (const k of ['python','torch','device']) check(`环境 ${k}`,base.environment?.[k],current.environment?.[k])
  check('输出',base.outputDigest,current.outputDigest,false)
  if (base.status!=='completed'||current.status!=='completed') { changes.push('存在不完整的运行记录'); comparable=false }
  if (!base.outputDigest || !current.outputDigest) comparable=false
  function firstIssue(record) {
    const event = record.events.find(e => e.kind==='error' || [e.inputs,e.outputs].some(side =>
      side?.some(t => t.stats.nan || t.stats.posInf || t.stats.negInf)))
    if (!event) return '未观测到'
    const mod = record.modules.find(m => m.id===event.moduleId)
    return `${mod.path || mod.type} 第 ${event.occurrence ?? '?'} 次 · 事件 ${event.seq}`
  }
  const before = firstIssue(base), after = firstIssue(current)
  if (before !== after) changes.push(`首次可见异常　${before} → ${after}`)
  if (base.events.length!==current.events.length) changes.push(`事件数量 ${base.events.length} → ${current.events.length}`)
  return {changes,comparable}
}

// 仅从明确采集过的完整小张量生成候选。仅一次、仅一个字段；禁止拼接切片补全授权。
export function shareCandidates(record, selectedCall) {
  const candidates=[]
  let size=0
  for (const e of record.events) {
    const raw=e.parentCallId==null && e.kind==='enter'
    if (!raw && e.kind!=='exit') continue
    const fields=(raw ? e.inputs : e.outputs) ?? []
    for (let index=0; index<fields.length; index++) {
      const t=fields[index], slice=t.slice
      if (!slice || slice.start!==0 || !slice.values.length || slice.values.length>128 ||
          slice.values.length!==t.shape.reduce((a,b)=>a*b,1) || t.shape.length>12 ||
          !slice.values.every(v => typeof v==='boolean' || (Number.isFinite(v) && (!Number.isInteger(v)||Number.isSafeInteger(v))))) continue
      const entry={kind:raw?'input':'tensor',callId:e.callId,index,shape:t.shape,values:slice.values}
      size += JSON.stringify(entry).length
      if (size>16384 || candidates.length>=32) return candidates
      if (selectedCall==null || selectedCall===e.callId) candidates.push(entry)
    }
  }
  return candidates
}
