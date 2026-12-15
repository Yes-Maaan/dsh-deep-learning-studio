// 由 scripts/build.mjs 从项目源码生成，请修改对应源码后重新生成。
window.__ModuleLoader__.load({
  id:"@local/deep-learning-studio",
  factory(require){
    'use strict'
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

function studioParameterRows(rows) {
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

function studioFailureEvidence(record) {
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

function validateRecord(r) {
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
function studioMeasurementIssue(r, shapes) {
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

function redactRecord(record, {synthetic = false} = {}) {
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
function summary(record, callId) {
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

function compare(base, current) {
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
function shareCandidates(record, selectedCall) {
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

// 只接受声明式数据。项目选中的能力不能执行脚本，也不接收原始张量。
const extensionId = /^[a-z][a-z\d-]{1,63}$/
function extensionLabel(v) {
  if (typeof v !== 'string' || !v.length || v.length > 128 || /[\u0000-\u001f]/u.test(v)) throw new Error('扩展声明缺少有效的名称或字段。')
  return v
}

function axisDefinition(axis) {
  if (!Number.isSafeInteger(axis?.size) || axis.size < 1) throw new Error('维度长度无效。')
  if (axis.labels && (!Array.isArray(axis.labels) || axis.labels.length !== axis.size)) throw new Error('坐标数量与维度不符。')
  return {name:extensionLabel(axis.name),size:axis.size,labels:axis.labels?.map(extensionLabel)}
}

// 同一登记表可以供多个项目使用，选用关系按项目隔离。登记后显式启用。
function createExtensionRegistry() {
  const catalog = new Map(), enabled = new Map()
  function register(raw) {
    if (!raw || raw.apiVersion !== 1 || !extensionId.test(raw.id) || typeof raw.id !== 'string' ||
        typeof raw.version !== 'string' || !/^\d+\.\d+\.\d+$/.test(raw.version)) throw new Error('扩展接口不兼容或版本无效。')
    if (catalog.has(raw.id)) throw new Error('此扩展已登记，请先移除旧版本。')
    if (raw.access !== 'metadata' || raw.viewer !== 'axes' || !Array.isArray(raw.tensors) ||
        raw.tensors.length===0 || raw.tensors.length>12) throw new Error('首版只接受读取元信息的维度查看扩展。')
    const item = {id:raw.id,version:raw.version, title:extensionLabel(raw.title),
      dataset:extensionLabel(raw.dataset),viewer:raw.viewer,
      tensors:raw.tensors.map(t=>{
        if (!['inputs','outputs'].includes(t?.side) || !Number.isSafeInteger(t.index) || t.index<0 ||
          !Array.isArray(t.axes) || t.axes.length>16) throw new Error('扩展输入输出映射无效。')
        return {side:t.side,index:t.index,axes:t.axes.map(axisDefinition)}
      })}
    catalog.set(item.id,item)
    return item.id
  }
  function lookup(id) {
    if (!catalog.has(id)) throw new Error('扩展未登记。')
    return catalog.get(id)
  }
  function toggle(project,id,on) {
    const item = lookup(id)
    if (!project) throw new Error('请先选择项目。')
    const choices = enabled.get(project) ?? new Set()
    if (on) {
      for (const previous of choices) {
        const other=lookup(previous)
        if (previous!==id && other.tensors.some(x=>item.tensors.some(y=>x.side===y.side && x.index===y.index))) {
          throw new Error(`与已启用的“${other.title}”指向相同张量，请先停用其中一个。`)
        }
      }
      choices.add(id)
    } else choices.delete(id)
    if (choices.size) enabled.set(project,choices); else enabled.delete(project)
  }
  function remove(id) {
    lookup(id)
    for (const project of enabled.keys()) toggle(project,id,false)
    catalog.delete(id)
  }
  function describe(record) {
    // 只给模型根调用的输入与输出贴标签，不解释任何隐藏层。
    const top = record.events.find(e=>e.kind==='enter' && e.parentCallId==null)
    const end = record.events.find(e=>e.callId===top?.callId && e.kind==='exit')
    return Array.from(enabled.get(record.projectId) ?? []).flatMap(id=>{
      const item = lookup(id)
      return item.tensors.map(t=>{
        const tensor = (t.side==='inputs'?top:end)?.[t.side]?.[t.index]
        const matches = tensor && tensor.shape.length===t.axes.length && t.axes.every((a,i)=>tensor.shape[i]===a.size)
        return {id,version:item.version,dataset:item.dataset,side:t.side,index:t.index,
          axes:matches?structuredClone(t.axes):[],available:Boolean(matches)}
      })
    })
  }
  return {register,toggle,remove,describe,list(project){
    return Array.from(catalog.values(),({id,version,title,dataset})=>({id,version,title,dataset,active:!!enabled.get(project)?.has(id)}))
  }}
}

// Ports are local to a call. In a frame the owner is both the input source
// and the output sink. Other endpoints are direct children, never descendants.
const index = n => Number.isSafeInteger(n) && n >= 0
const positive = n => index(n) && n > 0
const fact = (shape, evidence) => ({shape:shape ?? null, evidence:shape ? evidence : 'unknown'})
const measured = t => fact(Array.isArray(t?.shape) ? t.shape : null, 'measured')
// A tensor of rank zero has a shape. Keep unknown slots visible unless
// the signature or the call provides positive evidence of an argument.
function studioArgumentKind(port){
  if(Array.isArray(port?.shape))return null
  if(port?.isNone)return 'none'
  return port?.control==='bool'||port?.control==='scalar'?port.control:null
}
const axis = (v,i) => Array.isArray(v) ? v[i] : v
const spatial = /^(ConvTranspose|Conv|(?:Adaptive)?(?:Max|Avg)Pool)([123])d$/
const preserves = /^(Identity|ReLU6?|LeakyReLU|PReLU|GELU|ELU|SELU|SiLU|Sigmoid|Tanh|Softmax|LogSoftmax|Dropout[123]?d?|LayerNorm|RMSNorm|(?:Instance|Batch)Norm[123]d|GroupNorm)$/
const supported = kind => preserves.test(kind) || spatial.test(kind) || ['Linear','Flatten','Embedding','MultiheadAttention','Permute','Transpose','Movedim','PatchMergingPad','Reshape','Unsqueeze','Squeeze','TransformerEncoder','TransformerDecoder','TransformerEncoderLayer','TransformerDecoderLayer'].includes(kind)

function studioFlowOperator(m) {
  const op=m?.operator || {}
  if(/^torchvision\.models\.swin_transformer\.SwinTransformerBlock(?:V2)?$/.test(m?.external)){
    if(op.kind==='StochasticDepth')return {kind:'Identity'}
    if(/^ShiftedWindowAttention(?:V2)?$/.test(op.kind))return {...op,windowAttention:true}
  }
  if(op.kind==='StochasticDepth' && /^(?:torchvision\.)?ops\.stochastic_depth\.StochasticDepth$/.test(m.external))return {kind:'Identity'}
  if(op.kind==='MLP' && /^(?:torchvision\.)?ops\.misc\.MLP$/.test(m.external) && positive(op.outFeatures))return {...op,kind:'Linear'}
  return op
}

function declared(op, port, output=false) {
  let width
  if (op.kind==='Linear') width=output ? op.outFeatures : op.inFeatures
  if (op.kind==='MultiheadAttention') width=output || port===0 ? op.embedDim : [null,op.kdim,op.vdim][port]
  if (output && op.kind==='Embedding') width=op.embeddingDim
  if (positive(width)) return fact(['…',width],'declared')
  const dims=spatial.exec(op.kind)?.[2], channels=output ? op.outChannels : op.inChannels
  if (dims && positive(channels)) return fact(['…',channels,...Array(Number(dims)).fill('?')],'declared')
  if (Array.isArray(op.normalizedShape)) return fact(['…',...op.normalizedShape],'declared')
  return fact(null)
}

function spatialSize(op,size,i) {
  if (op.kind.startsWith('Adaptive')) {
    const out=axis(op.outputSize,i)
    return positive(out) ? out : '?'
  }
  const k=axis(op.kernelSize,i), s=axis(op.stride,i), d=axis(op.dilation,i)
  const p=op.padding==='valid' ? 0 : axis(op.padding,i)
  if (op.padding==='same' && s===1) return size
  if (![k,s,d].every(positive) || !index(p)) return '?'
  const receptive=d*(k-1)+1
  if (!positive(size)) {
    if (!size || size==='?' || typeof size!=='string' || size.length>48 || op.ceilMode ||
        op.kind.startsWith('ConvTranspose') || (op.kind.includes('Pool') && op.ceilMode!==false)) return '?'
    const shift=2*p-receptive+s
    const numerator=shift ? `${size}${shift>0?'+':''}${shift}` : size
    if (s===1) return shift ? `(${numerator})` : size
    if (shift===s-1) return `⌈${size}/${s}⌉`
    return `⌊${shift?`(${numerator})`:size}/${s}⌋`
  }
  let result
  if (op.kind.startsWith('ConvTranspose')) {
    const extra=axis(op.outputPadding,i)
    if (!index(extra)) return '?'
    result=(size-1)*s-2*p+receptive+extra
  } else {
    if (op.kind.includes('Pool') && typeof op.ceilMode!=='boolean') return '?'
    result=Math.floor((size+2*p-receptive+(op.ceilMode ? s-1 : 0))/s)+1
    if (op.ceilMode && (result-1)*s>=size+p) result--
  }
  return positive(result) ? result : '?'
}

function studioFlowProduct(dims) {
  if(dims.includes('?'))return '?'
  const n=dims.reduce((v,d)=>index(d)?v*d:v,1)
  if(!index(n))return '?'
  const factors=dims.filter(d=>!index(d))
  if(!factors.length || !n)return n
  if(n!==1)factors.unshift(n)
  const product=factors.join('·')
  return product.length<=64 ? product : '?'
}

function studioFlowBroadcast(a,b) {
  if(!a || !b || a.includes('…') || b.includes('…'))return null
  const out=[]
  for(let i=1;i<=Math.max(a.length,b.length);i++) {
    const left=a.at(-i) ?? 1, right=b.at(-i) ?? 1
    if(left===right || right===1)out.unshift(left)
    else if(left===1)out.unshift(right)
    else return null
  }
  return out
}

// Multi-source expressions are evaluated in two stages. Each incoming edge
// describes the SAME operation on all operands, followed by one layout change.
// Transforming the operands separately would be wrong for different ranks.
function studioMergedShape(group) {
  const first=group[0], count=first.ops[0].count??2
  if(!index(count)||count<2||count>64||group.length!==count||first.ops.length>8)return null
  const spec=JSON.stringify(first.ops)
  if(group.some(v=>JSON.stringify(v.ops)!==spec))return null
  let dims=group.map(v=>v.shape).reduce(studioFlowBroadcast)
  for(const op of first.ops.slice(1)){
    if(!dims||!op)return null
    if(op.kind==='Identity')continue
    if(!['Permute','Transpose','Movedim'].includes(op.kind))return null
    dims=studioFlowTransform(dims,op)
  }
  return dims
}

// Overlay only verified, non-executable routes. Original arrays still take
// part in the session revision so old diagrams can be reopened unchanged.
function studioRoutedNode(node){
  const routes=node.derivedPorts?.routing
  if(!routes)return node
  const result={...node}
  for(const field of ['inputs','portEdges','inRefs','conditionalInRefs'])if(Array.isArray(routes[field]))result[field]=routes[field]
  return result
}

function studioFlowTransform(x,op) {
  const {kind,dims}=op, rank=x.length
  const dim=(i,n=rank)=>Number.isInteger(i) && i>=-n && i<n ? i<0 ? n+i : i : null
  if(kind==='PatchMergingPad' && rank>=3) {
    const half=d=>index(d) ? Math.ceil(d/2) : d==='?' || d.length>48 ? '?' : `⌈${d}/2⌉`
    return [...x.slice(0,-3),half(x.at(-3)),half(x.at(-2)),studioFlowProduct([4,x.at(-1)])]
  }
  if(kind==='Flatten') {
    const a=dim(op.startDim), b=dim(op.endDim)
    if(a===null || b===null || b<a)return null
    return [...x.slice(0,a),studioFlowProduct(x.slice(a,b+1)),...x.slice(b+1)]
  }
  if(kind==='Unsqueeze' || kind==='Squeeze') {
    const insert=kind==='Unsqueeze', i=dim(op.dim,rank+Number(insert))
    if(i===null || (!insert && !index(x[i])))return null
    const out=x.slice()
    if(insert)out.splice(i,0,1)
    else if(x[i]===1)out.splice(i,1)
    return out
  }
  if(!Array.isArray(dims) || dims.length>64)return null
  if(kind==='Reshape') {
    if(!dims.every(d=>positive(d) || d===-1) || dims.filter(d=>d===-1).length>1)return null
    const size=studioFlowProduct(x), divisor=studioFlowProduct(dims.filter(d=>d!==-1))
    if(!positive(divisor))return null
    if(!dims.includes(-1))return index(size) && size!==divisor ? null : dims.slice()
    if(index(size) && size%divisor)return null
    const known=x.filter(index).reduce((v,d)=>v*d,1)
    const quotient=index(known) && known%divisor===0 ? studioFlowProduct([known/divisor,...x.filter(d=>!index(d))]) : '?'
    return dims.map(d=>d===-1 ? quotient : d)
  }
  const axes=dims.map(i=>dim(i))
  if(axes.includes(null))return null
  if(kind==='Permute' && axes.length===rank && new Set(axes).size===rank)return axes.map(i=>x[i])
  if(kind==='Transpose' && axes.length===2) {
    const [i,j]=axes
    return x.map((v,k)=>k===i?x[j]:k===j?x[i]:v)
  }
  if(kind==='Movedim' && axes.length===2) {
    const out=x.slice(), [i,j]=axes
    out.splice(j,0,...out.splice(i,1))
    return out
  }
  return null
}

function studioFlowGridSample(x,grid) {
  const n=x.length
  if(![4,5].includes(n) || grid?.length!==n || grid.at(-1)!==n-2 || grid.includes('…'))return null
  if(index(x[0]) && index(grid[0]) && x[0]!==grid[0])return null
  return [...x.slice(0,2),...grid.slice(1,-1)]
}

function infer(op,inputs,warn) {
  const x=inputs.get(0)?.shape, fallback=declared(op,0,true)
  // The length of attention's context is determined by Q, never by K/V.
  if (!x || x.includes('…')) return preserves.test(op.kind) && x ? fact(x,'inferred') : fallback
  const inferred = shape => fact(shape,'inferred')
  if (preserves.test(op.kind) || /^Transformer(Encoder|Decoder)(Layer)?$/.test(op.kind)) return inferred(x)
  if (op.kind==='Embedding' && positive(op.embeddingDim)) return inferred([...x,op.embeddingDim])
  if (op.kind==='Linear' || op.kind==='MultiheadAttention') {
    const width=op.inFeatures ?? op.embedDim
    if (!x.length || (positive(width) && index(x.at(-1)) && width!==x.at(-1))) {
      warn('输入末维与声明不符')
      return fact(null)
    }
    return inferred([...x.slice(0,-1),op.outFeatures ?? op.embedDim ?? '?'])
  }
  const dims=Number(spatial.exec(op.kind)?.[2])
  if (dims) {
    const c=x.length-dims-1
    if ((c!==0 && c!==1) || (positive(op.inChannels) && index(x[c]) && op.inChannels!==x[c])) {
      warn('维数或通道数与声明不符')
      return fact(null)
    }
    const channels=op.kind.includes('Pool') ? x[c] : op.outChannels ?? '?'
    return inferred([...x.slice(0,c),channels,...x.slice(c+1).map((n,i)=>spatialSize(op,n,i))])
  }
  return inferred(studioFlowTransform(x,op))
}

function inputsOf(call, parent, isStatic, known) {
  const ports=call.inputs || [], op=call.m?.operator || {}
  let count=Math.max(ports.length,known?.length || 0)
  if (isStatic) {
    if (op.kind==='MultiheadAttention') count=Math.max(count,3)
    else if (supported(op.kind) && !call.portEdges) count=Math.max(count,1)
    for (const e of parent?.portEdges || []) if (e.to===call.id && index(e.toPort)) count=Math.max(count,e.toPort+1)
    for (const e of call.portEdges || []) if (e.from===call.id && index(e.fromPort)) count=Math.max(count,e.fromPort+1)
  }
  return Array.from({length:Math.min(count,4096)},(_,i)=>{
    const label=op.kind==='MultiheadAttention' && ['query','key','value'][i]
    const name=isStatic ? ports[i] || label : ports[i]?.path
    return {index:i,name:name || `输入 ${i+1}`,...(isStatic ? known?.[i] || declared(op,i) : measured(ports[i]))}
  })
}

// Resolve identities only within one boundary. Duplicate producers, aliases
// and missing lifetimes cannot be disambiguated with shapes or event order.
function observedEdges(owner,children,warn) {
  const sources=new Map(), edges=[]
  function offer(t,from,fromPort) {
    if (!index(t?.tensorId)) return
    sources.set(t.tensorId,sources.has(t.tensorId) ? null : {from,fromPort})
  }
  function accept(t,to,toPort) {
    const origin=sources.get(t?.tensorId)
    if (origin===null) warn('同一张量有多个来源，已停止该处追踪')
    if (origin) edges.push({...origin,to,toPort})
  }
  owner.inputs?.forEach((t,i)=>offer(t,owner.id,i))
  for (const child of children) {
    child.inputs?.forEach((t,i)=>accept(t,child.id,i))
    child.outputs?.forEach((t,i)=>offer(t,child.id,i))
  }
  owner.outputs?.forEach((t,i)=>accept(t,owner.id,i))
  return edges
}

function markEdge(keys,owner,{from,fromPort,to,toPort}) {
  const a=from===owner ? `${owner}:in:${fromPort}` : from
  const b=to===owner ? `${owner}:out:${toPort}` : to
  keys.add(`${a}/${b}`)
  keys.add(`${from===owner ? a : `${a}:${fromPort}`}/${to===owner ? b : `${b}:${toPort}`}`)
}

function put(map,port,value) {
  const prior=map.get(port)
  if (!prior) map.set(port,value)
  else {
    const same=JSON.stringify(prior.shape)===JSON.stringify(value.shape)
    map.set(port,{...(same ? prior : fact(null)),conditional:prior.conditional || value.conditional})
  }
}

// A bounded expression describes how a size depends on a particular entry
// axis. Re-evaluate it after editing the inputs, without evaluating source text.
function studioDerivedPorts(graph,seeds){
  const resolved=new Map(), repeated=new Map()
  let budget=100000
  for(const owner of graph.nodes)for(const e of owner.portEdges||[]){
    if(e.fromCall>0&&e.from!==owner.id)repeated.set(e.from,Math.max(repeated.get(e.from)||0,e.fromCall+1))
    if(e.toCall>0&&e.to!==owner.id)repeated.set(e.to,Math.max(repeated.get(e.to)||0,e.toCall+1))
  }
  function size(expr,ctx,depth=0){
    if(--budget<0||depth>24)return null
    if(index(expr))return expr<=2**31?expr:null
    if(!Array.isArray(expr))return null
    const [op,a,b]=expr
    if(op==='ifNone'&&expr.length===4&&index(a)){
      const port=seeds[a]
      if(!port)return null
      if(!port.isNone&&port.evidence!=='given')ctx.weak=true
      return size(port.isNone?b:expr[3],ctx,depth+1)
    }
    if(expr.length!==3)return null
    if(op==='axis'){
      const port=index(a)&&seeds[a]
      if(!port||port.isNone||!Number.isInteger(b)||b< -16||b>=16)return null
      if(port.evidence==='recommended')ctx.weak=true
      const d=port.shape?.at(b)
      return positive(d)||typeof d==='string'&&/^[\p{L}_][\p{L}\p{N}_]{0,63}$/u.test(d)?d:null
    }
    const x=size(a,ctx,depth+1),y=size(b,ctx,depth+1)
    if(x==null||y==null||!['add','sub','mul','floor','ceil','mod'].includes(op))return null
    if(['floor','ceil','mod'].includes(op)&&!positive(y))return null
    if(typeof x==='number'&&typeof y==='number'){
      const d=op==='mul'?x*y:op==='add'?x+y:op==='sub'?x-y:op==='ceil'?Math.ceil(x/y):op==='floor'?Math.floor(x/y):((x%y)+y)%y
      return Number.isSafeInteger(d)&&Math.abs(d)<=2**31?d:null
    }
    if(op==='mul'&&x===1)return y
    if((op==='mul'||op==='floor'||op==='ceil')&&y===1)return x
    if(op==='mod')return null
    const text=op==='floor'?`⌊${x}/${y}⌋`:op==='ceil'?`⌈${x}/${y}⌉`:op==='mul'?`${x}·${y}`:`(${x}${op==='add'?'+':'-'}${y})`
    return text.length<=96?text:null
  }
  for(const n of graph.nodes){
    const meta=n.derivedPorts
    if(!meta||(repeated.has(n.id)&&meta.commonCalls!==repeated.get(n.id))||budget<0)continue
    const row={inputs:new Map(),outputs:new Map()}
    for(const field of ['inputs','outputs']){
      if(!Array.isArray(meta[field]))continue
      const seen=new Set()
      for(const entry of meta[field].slice(0,512)){
        const i=entry?.index,name=entry?.name||n[field]?.[i]||(!i?(field==='outputs'?'output':'input'):'')
        if(!index(i)||i>=512||typeof name!=='string'||!/^[_\p{L}][_\p{L}\p{M}\p{N}]{0,127}$/u.test(name))continue
        if(seen.has(i)){row[field].delete(i);continue}
        seen.add(i)
        const ctx={weak:entry.recommended===true},p={name}
        if(Object.hasOwn(entry,'value')){
          const v=entry.value
          if(v===null)Object.assign(p,{isNone:true,evidence:'declared'})
          else if(typeof v==='boolean')Object.assign(p,{control:'bool',value:v,evidence:'declared'})
          else {
            const d=size(v,ctx)
            p.control='scalar'
            if(positive(d)||typeof d==='string'||d===0)Object.assign(p,{value:d,evidence:ctx.weak?'recommended':Array.isArray(v)?'inferred':'declared'})
          }
        }else if(Array.isArray(entry.shape)&&entry.shape.length<=16){
          const dims=entry.shape.map(d=>size(d,ctx))
          if(dims.every(d=>positive(d)||typeof d==='string'))Object.assign(p,fact(dims,ctx.weak?'recommended':'inferred'))
        }else if(entry.isNone===true)Object.assign(p,{isNone:true,evidence:'declared'})
        else if(['bool','scalar'].includes(entry.control))p.control=entry.control
        if(field==='outputs'&&index(entry.residualInput))p.residualInput=entry.residualInput
        if(field==='outputs'&&index(entry.whenEnabled)&&n.signature?.inputs?.[entry.whenEnabled]?.kind==='bool'){
          p.whenEnabled=n.signature.inputs[entry.whenEnabled].name
        }
        // A container has no forward of its own. Optional parameters of a
        // child are not additional incoming tensors on the collapsed card.
        if(field==='inputs'&&n.type==='ModuleList'&&i>=(n.inputs?.length||0)&&!p.control&&!p.shape&&!p.isNone)continue
        row[field].set(i,p)
      }
    }
    if(row.inputs.size||row.outputs.size)resolved.set(n.id,row)
  }
  return resolved
}

function studioApplyDerived(map,details,inputs){
  if(!details)return
  for(const [i,p] of details){
    const known=map.get(i)||fact(null)
    if(known.isNone||known.control)continue
    if(p.isNone||p.control){
      if(!known.shape)map.set(i,{...known,...p})
      continue
    }
    if(p.shape&&studioRefines(known,p.shape))map.set(i,{...known,...fact(p.shape,p.evidence),...(p.whenEnabled?{whenEnabled:p.whenEnabled}:{})})
    // An unresolved residual operand could still broadcast. Such a return is
    // a recommendation, never a proof or a link to a different output slot.
    else if(!p.shape&&inputs&&index(p.residualInput)){
      const candidate=inputs.get(p.residualInput)?.shape
      if(candidate&&candidate.length&&!candidate.includes('?')&&studioRefines(known,candidate))map.set(i,{...known,...fact(candidate,'recommended')})
    }
  }
}

// All-port inference and single-port tracing share the same scheduling,
// call-site separation, transform rules and missing-evidence semantics.
function studioShapeFlow(graph,shapes=[]) {
  if(graph.nodes.some(n=>n.derivedPorts?.routing))graph={...graph,nodes:graph.nodes.map(studioRoutedNode)}
  const nodes={}, calls=new Map(), root=graph.nodes[0]
  if(!root)return {nodes,gaps:[]}
  for(const m of graph.nodes)calls.set(m.id,{...m,m,portEdges:m.derivedPorts?.edges?.length?[...(m.portEdges||[]),...m.derivedPorts.edges]:m.portEdges})
  const signature=root.signature?.inputs || []
  const count=Math.max(signature.length,root.inputs?.length||0)
  const seeds=Array.from({length:count},(_,i)=>{
    const entry=signature[i], given=shapes?.[i], dims=given===undefined ? entry?.shape??entry?.recommendedShape : given
    const shape=Array.isArray(dims) ? dims.map(d=>index(d) || (typeof d==='string' && d.length) ? d : '?') : null
    return {name:entry?.name || root.inputs?.[i] || `输入 ${i+1}`,...fact(shape,Array.isArray(given)?'given':entry?.shape?'declared':'recommended'),
      ...(given===null && (!entry?.kind || ['tensor','unknown'].includes(entry.kind)) ? {isNone:true} : {})}
  })
  const flow={nodes,gaps:[]},derived=studioDerivedPorts(graph,seeds)
  const save=(call,values,outputs,conditional)=>{
    const prior=nodes[call.id], op=studioFlowOperator(call.m)
    const details=derived.get(call.id)
    studioApplyDerived(values,details?.inputs)
    studioApplyDerived(outputs,details?.outputs,values)
    function ports(field,map) {
      const names=call[field] || [], previous=prior?.[field], output=field==='outputs'
      const origins=new Map()
      if(!output && Array.isArray(call.derivedPorts?.origins))for(const item of call.derivedPorts.origins.slice(0,64)){
        if(!index(item?.index))continue
        if(item.kind==='local'&&typeof item.file==='string'&&positive(item.line)){
          origins.set(item.index,{kind:'local',file:item.file,line:item.line,...(index(item.sharedWith)?{sharedWith:item.sharedWith}:{})})
        }else if(item.kind==='unresolved')origins.set(item.index,{kind:'unresolved'})
      }
      let size=Math.max(names.length,previous?.length || 0,output ? 1 : 0)
      if(details)for(const i of details[field].keys())size=Math.max(size,i+1)
      for(const i of map.keys())size=Math.max(size,i+1)
      if(!output && op.kind==='MultiheadAttention')size=Math.max(size,3)
      else if(!output && supported(op.kind))size=Math.max(size,1)
      return Array.from({length:Math.min(size,4096)},(_,i)=>{
        const label=output ? '输出' : '输入'
        const role=!output && op.kind==='MultiheadAttention' && ['query','key','value'][i]
        const name=(!output && call.id===root.id && seeds[i]?.name) || (!output&&call.derivedPorts?.routing?.inputs?.[i]) ||
          details?.[field].get(i)?.name || names[i] || role || `${label} ${i+1}`
        const value=map.get(i) || (output && (i || call.portEdges) ? fact(null) : declared(op,i,output))
        // A reused module has one card. Differing invocations must not make
        // that card silently show the last invocation's dimensions.
        if(prior && JSON.stringify(previous[i]?.shape)!==JSON.stringify(value.shape))return {name,...fact(null)}
        const origin=!value.control&&!value.isNone&&origins.get(i)
        return {name,shape:value.shape,evidence:value.evidence,...(origin?{origin}:{}),...(value.isNone ? {isNone:true} : {}),
          ...(value.whenEnabled?{whenEnabled:value.whenEnabled}:{}),
          ...(value.control?{control:value.control}:{}),...(value.value!=null?{value:value.value}:{})}
      })
    }
    nodes[call.id]={inputs:ports('inputs',values),outputs:ports('outputs',outputs),conditional:!!(conditional || prior?.conditional)}
  }
  flow.gaps=studioFlowTrace({static:true},{calls},root.id,null,null,null,{seeds,save,derived}).gaps
  for(const call of calls.values())if(!nodes[call.id])save(call,new Map(),new Map(),call.conditional)
  for(const [i,field] of signature.entries()){
    const p=nodes[root.id].inputs[i]
    if(p&&!p.shape&&!p.isNone&&['bool','scalar'].includes(field.kind))p.control=field.kind
  }
  const bindings=new Map()
  for(const [i,port] of signature.entries())if(Array.isArray(shapes?.[i])){
    port.shape?.forEach((axis,j)=>{if(typeof axis==='string'&&axis!=='?'&&index(shapes[i][j]))bindings.set(axis,shapes[i][j])})
  }
  for(const [i,out] of (root.signature?.outputs||[]).entries()){
    const port=nodes[root.id].outputs[i]
    if(port && !port.shape && Array.isArray(out.recommendedShape)){
      Object.assign(port,{name:out.name||port.name,...fact(out.recommendedShape.map(d=>bindings.get(d)??d),'recommended')})
    }
  }
  return flow
}

// The topic graph stores labelled dimensions, not Python argument names. Decode
// only the non-executable axis grammar accepted by the drawing tool.
function studioTopicDims(value){
  if(typeof value!=='string'||value.length>410)return null
  const match=/^(?:推荐 )?\[([^\[\]]*)\]$/u.exec(value)
  if(!match)return null
  const axes=match[1]?match[1].split(',').map(v=>v.trim()):[]
  if(axes.length>16||!axes.every(v=>/^[A-Za-z0-9_?×*()+\/-]{1,24}$/u.test(v)))return null
  return axes.map(v=>/^\d+$/.test(v)&&Number(v)<=2**30?Number(v):v)
}

function studioTopicFlow(graph){
  const nodes={},root=graph.nodes[0],byId=new Map(graph.nodes.map(n=>[n.id,n]))
  const bound=(refs,i)=>byId.get(refs?.find(([port])=>port===i)?.[1])
  for(const n of graph.nodes){
    const ports=field=>(n[field]||[]).map((value,i)=>{
      const input=field==='inputs'
      const step=n===root?bound(input?root.inRefs:root.outRefs,i):n
      const label=input?step?.inputLabel:step?.outputLabel
      const shape=studioTopicDims(value),hint=input&&(n===root||i===0)?step?.inputHint:null
      return {name:label||`${input?'输入':'输出'} ${i+1}`,
        ...fact(shape||studioTopicDims(hint),!shape&&hint?.startsWith('推荐 ')?'recommended':'topic')}
    })
    nodes[n.id]={inputs:ports('inputs'),outputs:ports('outputs'),conditional:!!n.conditional}
  }
  return {nodes,gaps:[]}
}

// Show a supplemental dimension only where it refines a missing/partial fact.
// Never feed it back to the scanner, an execution request, or a measured call.
function studioRefines(known,dims){
  if(!dims||known?.isNone||!known||dims.includes('…'))return false
  if(!known.shape)return true
  const prior=known.shape,partial=prior[0]==='…'
  if(!partial&&!prior.includes('?'))return false
  const tail=partial?prior.slice(1):prior
  if(partial?dims.length<tail.length:dims.length!==tail.length)return false
  return tail.every((d,i)=>d==='?'||d===dims[dims.length-tail.length+i])
}

// Detail, trace, overview and offline pages share this read-only projection.
// An explicit topics argument comes from the already checked export payload.
function studioDisplayFlow(graph,shapes=[],topics,portShapes,base){
  const flow=base||studioShapeFlow(graph,shapes),drawing=graph.drawing
  if(!topics && drawing && graph.id && graph.revision && drawing.model===graph.id && drawing.revision===graph.revision &&
      JSON.stringify(drawing.shapes||[])===JSON.stringify(shapes||[])){
    topics=drawing.topics
    portShapes=drawing.portShapes
  }
  const byId=new Map(graph.nodes.map(n=>[n.id,n])),root=graph.nodes[0]
  if(!root)return flow
  if(topics?.length||portShapes?.length){
    const candidates=new Map(),reused=new Set(),next=new Map(),incoming=new Map(),queue=[]
    const inputSlots=new Map()
    function registerSlot(id,i){
      if(!index(i))return
      if(!inputSlots.has(id))inputSlots.set(id,new Set())
      inputSlots.get(id).add(i)
    }
    const key=(id,field,i)=>`${id}/${field}/${i}`
    const port=(id,field,i)=>flow.nodes[id]?.[field]?.[i]
    const joins=new Map()
    for(const owner of graph.nodes.map(studioRoutedNode))for(const e of [...(owner.portEdges||[]),...(owner.derivedPorts?.edges||[])]){
      if(e.from===owner.id)registerSlot(owner.id,e.fromPort)
      if(e.to!==owner.id)registerSlot(e.to,e.toPort)
      if(e.transforms!=null&&!Array.isArray(e.transforms))continue
      for(const op of e.transforms||[])if(index(op?.gridPort))registerSlot(owner.id,op.gridPort)
      if(e.fromCall>0&&e.from!==owner.id)reused.add(e.from)
      if(e.toCall>0&&e.to!==owner.id)reused.add(e.to)
      const target=key(e.to,e.to===owner.id?'outputs':'inputs',e.toPort)
      incoming.set(target,(incoming.get(target)||0)+1)
      if(e.conditional||e.when||e.fromCall||e.toCall)continue
      const ops=e.transforms||[]
      if([e.from,e.to].some(id=>id!==owner.id&&byId.get(id)?.parent!==owner.id))continue
      const source=key(e.from,e.from===owner.id?'inputs':'outputs',e.fromPort)
      if(ops[0]?.kind==='Broadcast'){
        if(!joins.has(target))joins.set(target,{dest:[e.to,e.to===owner.id?'outputs':'inputs',e.toPort],sources:[]})
        joins.get(target).sources.push({ops,port:port(e.from,e.from===owner.id?'inputs':'outputs',e.fromPort)})
        if(!next.has(source))next.set(source,[])
        next.get(source).push({dest:joins.get(target).dest,join:joins.get(target),ops:[]})
        continue
      }
      if((e.modified&&!ops.length)||ops.length>32||!ops.every(t=>supported(t?.kind)))continue
      if(!next.has(source))next.set(source,[])
      next.get(source).push({dest:[e.to,e.to===owner.id?'outputs':'inputs',e.toPort],ops})
    }
    function transfer(shape,ops){
      for(const op of ops){
        if(!shape||shape.includes('…'))return null
        const result=infer(op,new Map([[0,{shape}]]),()=>{})
        if(result.evidence!=='inferred')return null
        shape=result.shape
      }
      return shape
    }
    // A summary may include an earlier reshape in its description of a block.
    // Check the first direct consumers' declared suffix before using that input.
    const compatible=(k,shape)=>{
      for(const {dest,ops,join} of next.get(k)||[]){
        if(join)continue
        const other=port(...dest)
        if(other?.isNone)return false
        if(other?.shape?.[0]==='…'&&!studioRefines(other,transfer(shape,ops)))return false
      }
      return true
    }
    for(const diagram of topics||[]){
      const steps=diagram.nodes.slice(1),local=studioTopicFlow(diagram).nodes
      const ids=steps.map(n=>Number(/^步骤[1-9]\d*\.模块([1-9]\d*)$/u.exec(n.path)?.[1]))
      const counts=new Map()
      for(const id of ids)counts.set(id,(counts.get(id)||0)+1)
      for(const [j,step] of steps.entries()){
        const id=ids[j],node=byId.get(id),row=flow.nodes[id]
        // Several operations can be anchored to a single enclosing class.
        // Their dimensions remain step annotations, never arbitrary port facts.
        if(!node||counts.get(id)!==1||reused.has(id)||step.conditional||node.conditional||node.functionalSite)continue
        if(id===root.id&&steps.length!==1)continue
        for(const field of ['inputs','outputs']){
          const values=local[step.id][field]
          // The order of a summary's upstream steps does not specify Python
          // argument positions. Multi-source inputs arrive via exact links.
          if(values.length!==1||field==='inputs'&&step.inheritedInput)continue
          const slots=inputSlots.get(id)
          const single=field==='inputs'&&slots?.size===1&&node.portEdges?.length
          if(row[field].length!==1&&!single)continue
          const p=values[0],i=single?[...slots][0]:0
          if(!p.shape||p.evidence!=='topic'||(p.shape.length&&p.shape.every(d=>d==='?')))continue
          const k=key(id,field,i),prior=candidates.get(k)
          if(!compatible(k,p.shape))continue
          if(prior&&JSON.stringify(prior.shape)!==JSON.stringify(p.shape))prior.conflict=true
          if(!prior)candidates.set(k,{id,field,i,shape:p.shape})
        }
      }
    }
    // A named port is more precise than a summary step. Require both the
    // position and its verified name. Never infer an edge from this metadata.
    const explicit=new Set()
    for(const entry of Array.isArray(portShapes)?portShapes.slice(0,256):[]){
      const {moduleId:id,field,index:i,name,shape}=entry||{}
      if(!byId.has(id)||!['inputs','outputs'].includes(field)||!index(i)||reused.has(id))continue
      const p=port(id,field,i),k=key(id,field,i)
      if(!p||p.name!==name||p.control||p.isNone||!Array.isArray(shape)||!shape.length||shape.length>16||
          !shape.every(d=>index(d)&&d<=2**30||typeof d==='string'&&/^[A-Za-z0-9_?×*()+\/-]{1,24}$/u.test(d))||
          !studioRefines(p,shape)||!compatible(k,shape))continue
      const conflict=explicit.has(k)&&JSON.stringify(candidates.get(k).shape)!==JSON.stringify(shape)
      if(!explicit.has(k))candidates.set(k,{id,field,i,shape,evidence:'ai'})
      else if(conflict)candidates.get(k).conflict=true
      explicit.add(k)
    }
    function offer(id,field,i,dims,evidence='topic'){
      const p=port(id,field,i),k=key(id,field,i),candidate=candidates.get(k)
      if(!studioRefines(p,dims)||['topic','ai'].includes(p.evidence)||p.control||reused.has(id)||candidate?.conflict||
          (byId.get(id)?.conditional&&!explicit.has(k)))return
      if(candidate&&JSON.stringify(candidate.shape)!==JSON.stringify(dims))return
      Object.assign(p,{shape:dims.slice(),evidence})
      queue.push({id,field,i,k,shape:p.shape,evidence})
    }
    for(const {id,field,i,shape,evidence} of candidates.values())offer(id,field,i,shape,evidence)
    for(const {id,field,i,k,shape,evidence} of queue){
      for(const {dest,ops,join} of next.get(k)||[]){
        const count=incoming.get(key(...dest))
        if(join){
          if(join.sources.length!==count||count>64)continue
          const dims=studioMergedShape(join.sources.map(v=>({ops:v.ops,shape:v.port?.shape})))
          if(dims)offer(...dest,dims,join.sources.some(v=>v.port?.evidence==='ai')?'ai':evidence)
        }else if(count===1)offer(...dest,transfer(shape,ops),evidence)
      }
      const node=byId.get(id),op=studioFlowOperator(node)
      if(field==='inputs')for(const out of node.derivedPorts?.outputs||[]){
        if(out.residualInput===i&&!out.shape)offer(id,'outputs',out.index,shape,'recommended')
      }
      if(field==='inputs'&&i===0&&!node.portEdges&&supported(op.kind)){
        const result=infer(op,new Map([[0,{shape}]]),()=>{})
        if(result.evidence==='inferred')offer(id,'outputs',0,result.shape,evidence)
      }
    }
  }
  // An intervening reshape may make the output different. Preserve the
  // producer's hint as such instead of asserting it is the return shape.
  for(const n of graph.nodes){
    const row=flow.nodes[n.id]
    for(const [i,p] of row.outputs.entries())if(!p.shape&&!p.isNone){
      const refs=(n.outRefs||[]).filter(([slot])=>slot===i)
      if(refs.length!==1)continue
      const source=flow.nodes[refs[0][1]]?.outputs
      if(source?.length===1&&source[0].shape)p.upstream=source[0].shape
    }
  }
  return flow
}

// scopeId always identifies a call (a source node for static records). A null
// selection lists the available ports. Optional dimensions apply only to source.
function studioFlowTrace(record,ix,scopeId,inputIndex,shape,flow,all) {
  const scope=ix.calls.get(scopeId), isStatic=!!record.static
  const inputs=scope ? inputsOf(scope,ix.calls.get(scope.parent),isStatic,all?.seeds || flow?.nodes[scopeId]?.inputs) : []
  const steps=[], nodeIds=new Set(), edgeIds=new Set(), gaps=[]
  const result={inputs,steps,nodeIds,edgeIds,gaps}
  if (!all && inputIndex==null) return result
  if (!all && (!index(inputIndex) || !inputs[inputIndex])) {
    gaps.push('所选输入端口不存在')
    return result
  }
  const children=new Map()
  for (const c of ix.calls.values()) {
    if (!children.has(c.parent)) children.set(c.parent,[])
    children.get(c.parent).push(c)
  }
  const seed=inputs[inputIndex]
  if (isStatic && Array.isArray(shape) && shape.every(d=>index(d) || d==='?')) Object.assign(seed,fact(shape,'declared'))
  let budget=50000, edgeBudget=250000
  function visit(call,values,callIndex,depth,merge=false) {
    const {id,m}=call, op=studioFlowOperator(m), outputs=new Map()
    const warn=text=>{
      const message=`${m?.path || m?.type || id} · ${text}`
      if (gaps.length<64 && !gaps.includes(message)) gaps.push(message)
    }
    if (depth>64 || --budget<0) { warn('达到追踪上限'); return outputs }
    if(all?.derived)studioApplyDerived(values,all.derived.get(id)?.inputs)
    const ports=[...values.keys()].sort((a,b)=>a-b), first=ports[0]
    for (const i of ports) {
      const v=values.get(i)
      if (isStatic && !v.shape && !v.control && !v.isNone) Object.assign(v,declared(op,i))
    }
    const input=values.get(first) || fact(null), conditional=!!call.conditional || [...values.values()].some(v=>v.conditional)
    const step={id,callIndex,layerNumber:m?.layerNumber,inputIndex:first,inputIndices:ports,
      inputShape:input.shape,inputEvidence:input.evidence,conditional,branch:false,merge:merge || ports.length>1}
    if(!all) {
      steps.push(step)
      nodeIds.add(id)
    }
    const nested=children.get(id) || []
    if(isStatic && op.windowAttention===true) {
      // The verified operator restores the unpadded layout. Its functional
      // weight references are not module invocations or this boundary shape.
      const x=values.get(0)?.shape, c=x?.at(-1)
      const ok=x?.length===4 && !x.includes('…') && !(index(c) &&
        ((positive(op.embedDim) && op.embedDim!==c) || (positive(op.numHeads) && c%op.numHeads!==0)))
      if(!ok)warn('窗口注意力的输入维数或通道无法确认')
      outputs.set(0,{...fact(ok?x:null,'inferred'),conditional})
    } else if (isStatic ? Array.isArray(call.portEdges) : nested.length>0) {
      const edges=isStatic ? call.portEdges : observedEdges(call,nested,warn)
      route(call,values,outputs,edges,step,depth,warn)
    } else if (!isStatic) {
      const list=call.outputs || []
      const attention=op.kind==='MultiheadAttention'
      for (const [i,t] of list.entries()) {
        const aliases=call.inputs.flatMap((x,j)=>index(t.tensorId) && x.tensorId===t.tensorId ? [j] : [])
        if (aliases.length ? aliases.length===1 && values.has(aliases[0]) : list.length===1 || (attention && (!i || ports.some(p=>p!==2)))) {
          outputs.set(i,measured(t))
        }
      }
      if (!outputs.size) warn('输出未采集或多输出依赖不明确')
    } else if (supported(op.kind)) {
      const context=new Map(values)
      const query=flow?.nodes[id]?.inputs[0]
      if(!context.has(0) && query)context.set(0,query)
      outputs.set(0,{...infer(op,context,warn),conditional})
      if (op.kind==='MultiheadAttention' && ports.some(p=>p!==2)) {
        // need_weights may be false. Only expose the optional return if used.
        const used=ix.calls.get(call.parent)?.portEdges?.some(e=>e.from===id && e.fromPort===1 && (e.fromCall ?? 0)===callIndex)
        if (used) outputs.set(1,{...fact(null),conditional})
      }
    } else warn('缺少可确认的算子或端口依赖')
    step.outputIndices=[...outputs.keys()].sort((a,b)=>a-b)
    if(!all)step.outputPorts=step.outputIndices.map(i=>{
      const value=outputs.get(i),port=isStatic?flow?.nodes[id]?.outputs?.[i]:call.outputs?.[i]
      const name=isStatic?(port?.name||call.outputs?.[i]):port?.path
      const refine=isStatic&&!Array.isArray(shape)&&port?.shape&&
        (studioRefines(value,port.shape)||JSON.stringify(value.shape)===JSON.stringify(port.shape))
      return {index:i,name:name||`输出 ${i+1}`,shape:refine?port.shape:value.shape,evidence:refine?port.evidence:value.evidence}
    })
    const output=outputs.get(step.outputIndices[0]) || fact(null)
    step.outputShape=output.shape
    step.outputEvidence=step.evidence=output.evidence
    all?.save(call,values,outputs,step.conditional)
    return outputs
  }

  // Schedule sibling invocations by their local dependencies, including
  // unselected predecessors. Each invocation has a separate input/output map.
  function route(owner,values,outputs,edges,step,depth,warn) {
    edgeBudget-=edges.length
    if (edgeBudget<0) { warn('达到端口追踪上限'); return }
    const jobs=new Map(), ready=[], returns=new Map(), operands=new Map()
    const entry={id:owner.id,outs:values,next:[]}
    const context=port=>values.get(port) || flow?.nodes[owner.id]?.inputs[port]
    function job(id,n=0) {
      if (id===owner.id) return entry
      const key=`${id}/${n}`
      if (!jobs.has(key)) jobs.set(key,{id,n,pending:0,values:new Map(),next:[],incoming:0})
      return jobs.get(key)
    }
    for (const e of edges) {
      if (![e.fromPort,e.toPort].every(index)) continue
      if ([e.from,e.to].some(id=>id!==owner.id && ix.calls.get(id)?.parent!==owner.id)) continue
      if(e.when) {
        const arg=context(e.when.port)
        const none=arg?.isNone ? true : arg?.evidence==='given' ? false : undefined
        if(none!==undefined && none!==e.when.isNone)continue
      }
      const a=job(e.from,e.fromCall), b=job(e.to,e.toCall)
      a.next.push({e,b})
      if (b!==entry) { b.pending++; b.incoming++ }
      else returns.set(e.toPort,(returns.get(e.toPort) || 0)+1)
    }
    function forward(a) {
      const targets=new Map()
      for (const {e,b} of a.next) {
        // The global table includes every possible producer. A missing
        // branch must not make a different branch look definitive.
        const gridPort=e.transforms?.find(t=>t?.kind==='GridSample')?.gridPort
        const viaGrid=!all && a===entry && index(gridPort) && !a.outs.has(e.fromPort) && values.has(gridPort)
        const src=a.outs.get(e.fromPort) || (all ? fact(null) : viaGrid ? context(e.fromPort) || fact(null) : null)
        if (src) {
          if(!all)markEdge(edgeIds,owner.id,viaGrid ? {...e,fromPort:gridPort} : e)
          let conditional=!!(src.conditional || e.conditional || owner.conditional || e.when)
          if (b===entry) {
            step.conditional ||= conditional
            step.merge ||= returns.get(e.toPort)>1
          }
          let v
          if (!isStatic) v=measured(b===entry ? owner.outputs?.[e.toPort] : ix.calls.get(b.id).inputs?.[e.toPort])
          else if(e.transforms?.[0]?.kind==='Broadcast') {
            // Only the joint pass sees both operands. A single-input trace
            // can use the result without adding the other operand's path.
            if(all) {
              const key=`${b.id}/${b.n}/${e.toPort}`
              if(!operands.has(key))operands.set(key,[])
              const group=operands.get(key), count=e.transforms[0].count ?? 2
              group.push({shape:src.shape,conditional,ops:e.transforms})
              if(!index(count) || count<2 || count>64 || group.length>count)v=fact(null)
              else if(group.length===count) {
                conditional ||= group.some(p=>p.conditional)
                const dims=studioMergedShape(group)
                v=fact(dims,'inferred')
              }
            } else {
              const port=!Array.isArray(shape)&&flow?.nodes[b.id]?.[b===entry ? 'outputs' : 'inputs'][e.toPort]
              v=port || fact(null)
            }
            if(v && !v.shape)warn('缺少可确认的广播维度')
          } else if(e.modified || e.transforms?.length) {
            v=fact(null)
            if(Array.isArray(e.transforms) && e.transforms.length>0 && e.transforms.length<=32) {
              v=src
              for(const op of e.transforms) {
                if(!v.shape || v.shape.includes('…') || !op){v=fact(null);break}
                if(op.kind==='GridSample' && index(op.gridPort))v=fact(studioFlowGridSample(v.shape,context(op.gridPort)?.shape),'inferred')
                else if(supported(op.kind))v=infer(op,new Map([[0,v]]),warn)
                else {v=fact(null);break}
              }
            }
            if(!v.shape){
              const field=b===entry?'outputs':'inputs'
              const p=all?.derived?.get(b.id)?.[field].get(e.toPort) || (!Array.isArray(shape)&&flow?.nodes[b.id]?.[field]?.[e.toPort])
              if(p?.shape&&['inferred','recommended'].includes(p.evidence))v={...fact(p.shape,p.evidence),...(p.whenEnabled?{whenEnabled:p.whenEnabled}:{})}
              else warn('中间表达式改变了值，无法沿用形状')
            }
          } else v=src
          if(v)put(b===entry ? outputs : b.values,e.toPort,{...v,conditional})
          if (!targets.has(e.fromPort)) targets.set(e.fromPort,new Set())
          targets.get(e.fromPort).add(b)
        }
        if (b!==entry && --b.pending===0) ready.push(b)
      }
      if (a.step && [...targets.values()].some(set=>set.size>1)) a.step.branch=true
      if (a!==entry && a.outs.size && !targets.size) {
        const module=ix.calls.get(a.id).m
        warn(`${module?.path || a.id} 的输出没有后续端口证据`)
      }
    }
    entry.step=step
    forward(entry)
    for (const j of jobs.values()) if (!j.incoming) ready.push(j)
    for (const j of ready) {
      const c=ix.calls.get(j.id)
      if(all?.derived&&!j.incoming&&!j.n)studioApplyDerived(j.values,all.derived.get(j.id)?.inputs)
      const pos=steps.length
      j.outs=j.values.size ? visit(c,j.values,isStatic ? j.n : (c.occurrence || 1)-1,depth+1,j.incoming>1) : new Map()
      j.step=steps[pos]
      forward(j)
    }
    if (ready.length!==jobs.size) warn('存在无法区分调用的循环依赖')
    if (!outputs.size) warn(isStatic ? '没有可确认的输出端口路径' : '张量身份缺失或变化，未追踪到模块输出')
  }
  visit(scope,new Map(all ? inputs.map((v,i)=>[i,{...v}]) : [[inputIndex,{...seed}]]),(scope.occurrence || 1)-1,0)
  // Reconcile only the ports actually visited. A topic must never supply an
  // extra dependency, change the selected path, or replace a measured tensor.
  if(isStatic&&!all&&flow&&!Array.isArray(shape))for(const step of steps){
    for(const side of ['input','output']){
      const slot=side==='input'?step.inputIndex:step.outputIndices?.[0]
      const p=flow.nodes[step.id]?.[`${side}s`]?.[slot]
      const known=step[`${side}Shape`]
      if(!p?.shape||!['topic','ai','recommended','inferred'].includes(p.evidence))continue
      if(!known||studioRefines({shape:known},p.shape)||JSON.stringify(known)===JSON.stringify(p.shape)){
        step[`${side}Shape`]=p.shape;step[`${side}Evidence`]=p.evidence
        if(side==='output')step.evidence=p.evidence
      }
    }
  }
  if (!isStatic) steps.sort((a,b)=>ix.calls.get(a.id).first-ix.calls.get(b.id).first)
  return result
}

// 浏览器与宿主共用。入口及约束来自宿主重新解析的签名，客户只提交具体值。
const studioDtypes = Object.freeze({float32:4,float64:8,float16:2,bfloat16:2,int64:8,int32:4,int16:2,int8:1,uint8:1,bool:1})
const studioReserved = new Set(('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield __proto__ constructor prototype').split(' '))
const studioName = s => typeof s==='string' && s.length<=128 && /^[_\p{ID_Start}]\p{ID_Continue}*$/u.test(s) && !studioReserved.has(s)
const studioFile = s => typeof s==='string' && s.length<=1024 && s.endsWith('.py') && !/[:\\\x00-\x1f]/.test(s) &&
  s.split('/').every(part=>part && !/[. ]$/.test(part) && part.toLowerCase()!=='.dlstudio')
const studioPositive = n => Number.isSafeInteger(n) && n>0
function studioRequire(ok,message,field){ if(!ok)throw Object.assign(new Error(message),{field}) }
// Preserve the failing form field without parsing a translated error message.
function studioInputMap(items,validate){
  return items.map((item,i)=>{
    try{return validate(item,i)}catch(error){error.field??=`input:${i}`;throw error}
  })
}
function studioList(value,max,label){
  studioRequire(Array.isArray(value) && value.length<=max && Reflect.ownKeys(value).length===value.length+1 &&
    Object.keys(value).length===value.length && Object.keys(value).every((key,index)=>key===String(index)),`${label}列表无效，最多 ${max} 项`)
}
function studioFields(value,keys,label){
  studioRequire(value && typeof value==='object' && [Object.prototype,null].includes(Object.getPrototypeOf(value)) &&
    Reflect.ownKeys(value).length===keys.length && keys.every(k=>Object.hasOwn(value,k)),`${label}字段缺失或含未许可的字段`)
}
function studioEntry(raw,params){
  studioRequire(raw && ['class','instance','preset','factory','configFactory'].includes(raw.kind),raw?.reason || '无法构造此入口，请改用诊断配置')
  const {file,name,line,kind,required=[],preset}=raw
  studioRequire(studioName(name) && studioFile(file) && studioPositive(line) && line<=2*1024*1024,'模型入口名称或源码位置无效')
  const entry={file,name,line,kind}
  if(kind==='preset'){
    studioFields(preset,['file','name','param'],'预设')
    studioRequire(studioName(preset.name) && studioName(preset.param) && studioFile(preset.file),'预设名称或文件无效')
    entry.preset={file:preset.file,name:preset.name,param:preset.param}
  }else studioRequire(preset===undefined,'入口不接受预设')
  studioList(required,128,'必填参数')
  studioRequire(kind!=='instance' || !required.length,'现有实例不能再传入构造参数')
  studioRequire(required.every(studioName) && new Set(required).size===required.length && !required.includes(preset?.param),'构造参数名称无效')
  studioFields(params,required,`构造参数（${required.join('、') || '无'}）`)
  for(const key of required){
    const n=params[key]
    studioRequire(typeof n==='boolean' || (Number.isInteger(n) && Math.abs(n)<=2147483647),`构造参数 ${key} 仅支持布尔值或范围 ±2147483647 内的整数`,`param:${key}`)
  }
  if(raw.required)entry.required=[...required]
  return entry
}
function studioBind(bindings,symbol,n,name){
  studioRequire(studioPositive(n),`${name} 的尺寸必须为正整数`)
  if(symbol==null || symbol==='?')return
  if(typeof symbol==='number')studioRequire(symbol===n,`${name} 固定为 ${symbol}，当前为 ${n}`)
  else {
    studioRequire(studioName(symbol),`${name} 符号无效`)
    studioRequire(!bindings.has(symbol) || bindings.get(symbol)===n,`${name} 与共享维 ${symbol}=${bindings.get(symbol)} 冲突`)
    bindings.set(symbol,n)
  }
}
function studioPortShape(port,inputs){
  const alt=port.whenNone
  return alt && inputs.some(row=>row?.name===alt.param && row.kind==='none') ? alt.shape : port.shape
}
function studioPortKind(port){
  return port.kind==='unknown' && (port.shape || port.divisible || port.dtype || port.whenNone)?'tensor':port.kind
}

// 只为表单提供候选值，最终仍由 resolveStudioDraft 和宿主签名分别校验。
function studioSmallAxis(name,example){
  if(/^(b|bs|batch|batch_size)$/i.test(name))return 1
  const size=/^(h|w|height|width|orig_h|orig_w)\d*$/i.test(name)?32:
    /^(s|l|t|seq_len|length|time|sequence)\d*$/i.test(name)?8:null
  return size?Math.min(size,example || size):example || 8
}
function studioAxisMultiple(a,b){
  if(!studioPositive(a) || !studioPositive(b))return null
  let x=a,y=b
  while(y)[x,y]=[y,x%y]
  const multiple=a/x*b
  return studioPositive(multiple)?multiple:null
}
function studioSmallShapes(ports,rows,bindingsText=''){
  const shared=new Map(), bound=new Map()
  for(const pair of bindingsText.trim().replace(/\s*=\s*/g,'=').split(/[,，\s]+/u)){
    const [name,value]=pair.split('=')
    if(studioName(name) && /^\d+$/.test(value))bound.set(name,Number(value))
  }
  const plans=ports.map((port,i)=>{
    const row=rows[i]
    if(row.kind!=='tensor')return null
    const template=studioPortShape(port,rows), axes=template || port.recommendedShape || port.example
    if(!Array.isArray(axes) || !axes.length)return null
    const sample=port.example?.length===axes.length && port.example.every((n,j)=>studioPositive(n) && n>=(port.minimum?.[j]??1) &&
      (!studioPositive(axes[j]) || n===axes[j]) && n%(port.divisible?.[j]??1)===0)?port.example:[]
    const chosen=row.edited || row.supplied ? row.shape.replace(/[\[\]]/gu,'').split(/[,，×]/u):[]
    return axes.map((axis,j)=>{
      if(typeof axis==='number')return {fixed:axis}
      const hint=port.recommendedShape?.length===axes.length?port.recommendedShape[j]:null
      const key=studioName(axis)?axis:Symbol(), item=shared.get(key) || {name:axis,multiple:1,minimum:1}
      const example=sample[j] || hint
      if(studioPositive(example))item.example=Math.min(item.example || example,example)
      item.multiple=studioAxisMultiple(item.multiple,port.divisible?.[j]??1)
      item.minimum=Math.max(item.minimum,port.minimum?.[j]??1)
      if(/^\d+$/.test(chosen[j]?.trim()))bound.set(key,Number(chosen[j]))
      shared.set(key,item)
      return {key}
    })
  })
  for(const [key,{name,multiple,minimum,example}] of shared){
    if(bound.has(key))continue
    const n=Math.max(minimum,studioSmallAxis(name,example))
    bound.set(key,multiple?Math.ceil(n/multiple)*multiple:null)
  }
  return plans.map(plan=>plan?.map(({fixed,key})=>fixed??bound.get(key))??null)
}

function studioTensorBytes({shape,dtype}){
  return shape.reduce((size,n)=>size*n,studioDtypes[dtype])
}
function studioInputBytes(inputs){
  const bytes=inputs.reduce((sum,item)=>item.kind==='tensor'?sum+studioTensorBytes(item):sum,0)
  return Number.isSafeInteger(bytes)?bytes:null
}
function studioInputSize(bytes){
  if(bytes==null)return ''
  const units=['字节','KiB','MiB','GiB','TiB','PiB']
  let i=0
  while(bytes>=1024&&i<units.length-1){bytes/=1024;i++}
  return `${bytes.toLocaleString('zh-CN',{maximumFractionDigits:2})} ${units[i]}`
}
function validateStudioInputs(signature,inputs,params){
  const entry=studioEntry(signature?.entry,params)
  const ports=signature.inputs, names=new Set(), symbols=new Map()
  studioList(ports,128,'入口')
  studioList(inputs,128,'输入')
  studioRequire(inputs.length===ports.length,'输入数量与入口签名不符')
  let bytes=0
  const concrete=studioInputMap(inputs,(item,i)=>{
    const port=ports[i], name=port?.name
    studioRequire(studioName(name) && !names.has(name) && item?.name===name,`第 ${i+1} 个输入名称或顺序不符`)
    names.add(name)
    const kind=item.kind
    studioFields(item,kind==='tensor'?['name','kind','shape','dtype','fill']:['name','kind','value'],name)
    if(kind==='none'){
      studioRequire(port.optional===true && port.default==null && item.value===null,`${name} 不允许传入 None`)
      return {name,kind,value:null}
    }
    const expected=studioPortKind(port)
    studioRequire(['tensor','scalar','bool'].includes(kind) && (expected===kind || expected==='unknown'),`${name} 输入类型不符`)
    if(kind!=='tensor'){
      const value=item.value
      studioRequire(kind==='bool'?typeof value==='boolean':Number.isFinite(value),`${name} 需要${kind==='bool'?'布尔值':'有限数值'}`)
      return {name,kind,value}
    }
    const {shape,dtype,fill}=item
    studioList(shape,16,`${name} 轴`)
    const template=studioPortShape(port,inputs)
    studioRequire(shape.length && (template==null || (Array.isArray(template) && template.length===shape.length)),`${name} 需要 ${template?.length ?? '1 至 16'} 个轴`)
    studioRequire(typeof dtype==='string' && Object.hasOwn(studioDtypes,dtype),`${name} 数据类型不支持`)
    studioRequire(!port.dtype || dtype===port.dtype || (!port.dtypeFixed && ((port.dtype==='float32' && dtype.includes('float')) || (port.dtype==='int64' && dtype==='int32'))),`${name} 数据类型与 ${port.dtype} 不符`)
    studioRequire(fill==='ones' || fill==='zeros' || (['randn','small'].includes(fill) && dtype.includes('float')),`${name} 填充方式不适用`)
    shape.forEach((n,j)=>studioBind(symbols,template?.[j],n,`${name} 第 ${j+1} 轴`))
    for(const [axis,factor] of Object.entries(port.divisible || {})){
      studioRequire(/^(0|[1-9]\d*)$/.test(axis) && studioPositive(factor) && shape[axis]%factor===0,`${name} 第 ${Number(axis)+1} 轴须能被 ${factor} 整除`)
    }
    for(const [axis,bound] of Object.entries(port.minimum || {})){
      studioRequire(/^(0|[1-9]\d*)$/.test(axis) && studioPositive(bound) && shape[axis]>=bound,`${name} 第 ${Number(axis)+1} 轴至少为 ${bound}`)
    }
    bytes+=studioTensorBytes(item)
    studioRequire(Number.isSafeInteger(bytes),'无法精确计算合成输入字节数，请核对各轴尺寸')
    return {name,kind,shape:[...shape],dtype,fill}
  })
  studioRequire(bytes>0,'请至少提供一个张量输入')
  return {entry,inputs:concrete,params:{...params},seed:17}
}

// 表单文本仅在本地解析。先收集具体轴，再跨端口替换符号，不从示例隐式推断。
function resolveStudioDraft(signature,rows,bindingsText,params){
  const bindings=new Map(), used=new Set()
  if(bindingsText.trim())for(const pair of bindingsText.trim().replace(/\s*=\s*/g,'=').split(/[,，\s]+/u)){
    const [key,n,...extra]=pair.split('=')
    studioRequire(studioName(key) && /^\d+$/.test(n) && !extra.length,'请按 B=1, H=224 填写维度绑定','bindings')
    try{studioBind(bindings,key,Number(n),key)}catch(error){error.field='bindings';throw error}
  }
  const values=studioInputMap(rows,(row,i)=>{
    const {name,kind,dtype,fill}=row
    if(kind==='none')return {name,kind,value:null}
    if(kind==='bool')return {name,kind,value:row.value}
    if(kind==='scalar'){
      studioRequire(/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(row.value.trim()),`请填写 ${name} 数值`)
      return {name,kind,value:Number(row.value)}
    }
    studioRequire(kind==='tensor',`请确认 ${name} 的输入类型`)
    studioRequire(!row.suggestedShape || row.shape!==row.suggestedShape,`请确认或修改 ${name} 的类型和形状建议`)
    studioRequire(!row.suggestedDtype || dtype!==row.suggestedDtype,`请确认或修改 ${name} 的数据类型建议`)
    const text=row.shape.trim(), template=studioPortShape(signature.inputs[i],rows)
    studioRequire(text && text.startsWith('[')===text.endsWith(']'),`请补全 ${name} 的形状`)
    const shape=(text.startsWith('[')?text.slice(1,-1):text).split(/[,，×]/u).map((token,j)=>{
      const dim=token.trim(), declared=template?.[j], label=`${name} 第 ${j+1} 轴`
      if(studioName(declared))used.add(declared)
      if(/^\d+$/.test(dim)){
        studioBind(bindings,declared,Number(dim),label)
        return Number(dim)
      }
      studioRequire(studioName(dim),`请补全 ${label} 的正整数尺寸`)
      used.add(dim)
      return dim
    })
    return {name,kind,shape,dtype,fill}
  })
  for(const key of bindings.keys())studioRequire(used.has(key),`输入中没有维度 ${key}`,'bindings')
  for(const row of values)if(row.shape)row.shape=row.shape.map(dim=>{
    if(typeof dim==='number')return dim
    studioRequire(bindings.has(dim),`请填写 ${dim} 的尺寸，例如 ${dim}=1`,'bindings')
    return bindings.get(dim)
  })
  const args=Object.fromEntries(Object.entries(params).map(([k,v])=>{
    const text=v.trim()
    studioRequire(text,`请填写必需的构造参数 ${k}`,`param:${k}`)
    return [k,text==='true' || text==='false'?text==='true':/^[+-]?\d+$/.test(text)?Number(text):null]
  }))
  return validateStudioInputs(signature,values,args)
}

// Both functions are self-contained so the offline atlas can reuse them verbatim.
function studioOverview(graph,scopeId,flow,options={}) {
  const {topic=false,measured=false,selectedId}=options
  const all=graph.nodes, byId=new Map(all.map(n=>[n.id,n])), children=new Map()
  for(const n of all){
    const p=n.parent??0
    if(!children.has(p))children.set(p,[])
    children.get(p).push(n)
  }
  const raw=byId.get(scopeId??all[0]?.id),root=!measured&&raw?.derivedPorts?.routing?{...raw,...raw.derivedPorts.routing}:raw
  const local=root && root.parent!=null && root.parent!==0
  const items=children.get(root?.id??0) || (root?[root]:[])
  const leaf=items[0]===root, nodes=[], owner=new Map(), edges=[], pairs=new Map()
  const last=n=>String(n.path||'').split('.').pop()
  const shape=value=>Array.isArray(value?.shape)?`[${value.shape.join(',')}]`:
    typeof value==='string' && /^\[.*\]$/.test(value)?value:''
  function dims(n,side,i=0){
    const value=flow?.nodes?.[n.id]?.[side]?.[i]
    if(measured)return value?.evidence==='measured'?shape(value):''
    if(topic)return shape(n[side]?.[i])
    if(value?.control&&value.value!=null)return '参数 '+String(value.value)
    if(value?.whenEnabled&&shape(value))return '启用时 '+shape(value)
    if(value?.evidence==='ai' && shape(value))return 'AI 补充 '+shape(value)
    if(value?.evidence==='topic' && shape(value))return '专题 '+shape(value)
    if(value?.evidence==='recommended' && shape(value))return '推荐 '+shape(value)
    return shape(value)||shape(n[side]?.[i])
  }
  const portName=(value,i)=>typeof value==='string'?value:value?.name||`输入 ${i+1}`
  const inputNodes=[],outputNodes=[]
  const topicSources=topic?new Set((graph.edges||[]).map(e=>e.to)):null
  const topicSinks=topic?new Set((graph.edges||[]).map(e=>e.from)):null
  const sources=topic?items.filter(n=>!topicSources.has(n.id)):[]
  const sinks=topic?items.filter(n=>!topicSinks.has(n.id)):[]
  const clean=(name,fallback)=>!name || /^\[.*\]$|^未知$|^inputs?\[\d+\]$|^outputs?\[\d+\]$/.test(name)?fallback:name
  if(root){
    const signature=measured||local?[]:root.signature?.inputs||graph.signature?.inputs||[]
    const facts=flow?.nodes?.[root.id]?.inputs||[]
    const count=topic?sources.length:Math.max(signature.length,root.inputs?.length||0,facts.length,
      ...(root.inRefs||[]).map(([i])=>Number.isInteger(i)&&i<128?i+1:0),1)
    for(let i=0;i<count;i++){
      const entry=signature[i], origin=sources[i]
      const label=topic?clean(origin.inputLabel||origin.type,`输入 ${i+1}`):entry?.name||clean(portName(facts[i]?.name??root.inputs?.[i],i),`输入 ${i+1}`)
      const hint=shape({shape:entry?.recommendedShape}), value=facts[i]
      const size=topic?shape(origin.inputs?.[0])||origin.inputHint||'':dims(root,'inputs',i)||shape(entry)||(hint?`推荐 ${hint}`:'')
      const dtype=entry?.dtype||(entry?.recommendedDtype?
        (size.startsWith('推荐 ')?'':'推荐 ')+entry.recommendedDtype:'')
      const detail=value?.isNone?'None':[size,dtype].filter(Boolean).join(' · ')||
        (entry?.kind==='bool'?'布尔开关':entry?.kind==='scalar'?'标量':measured?'未采集形状':'维度待核对')
      const n={id:`input-${i}`,port:i,kind:'input',label,members:[],conditional:!!entry?.optional||!!origin?.conditional,
        detail,selected:i===options.selectedPort}
      inputNodes.push(n); nodes.push(n)
    }
  }
  // Only fold indexed siblings. Similar names in two parallel branches do not
  // imply repeated layers. A call record and a topic always keep their own IDs.
  const parts=n=>(children.get(n.id)||[]).map(c=>[last(c),c.type])
  const same=(a,b)=>a.type===b.type && a.source?.file===b.source?.file && a.source?.line===b.source?.line &&
    /^\d+$/.test(last(a)) && +last(b)===+last(a)+1 && /^\d+$/.test(last(b)) &&
    a.path.replace(/\d+$/,'')===b.path.replace(/\d+$/,'') && JSON.stringify(parts(a))===JSON.stringify(parts(b))
  const fold=!topic&&!measured
  for(let i=0;i<items.length;){
    let end=i+1
    while(fold && end<items.length && same(items[end-1],items[end]))end++
    const group=items.slice(i,end), m=group.find(n=>n.id===selectedId)||group[0]
    i=end
    const sub=children.get(m.id)||[], repeated=fold && sub.length>1 && sub.every((n,j)=>!j||same(sub[j-1],n))
    const count=group.length>1?group.length:repeated?sub.length:fold && m.layers>1?m.layers:1
    const name=last(m), named=name && !/^\d+$/.test(name), type=m.type||name||`模块 ${m.id}`
    let label=topic||!named?type:name.replace(/_/g,' ')
    if(repeated && named)label=label.replace(/\bblocks?$/i,'阶段').replace(/\bpixel\b/i,'像素').replace(/^patch\b/i,'Patch').replace('像素 阶段','像素阶段')
    const ownInputs=topic?[...new Set((m.inputs||[]).map(shape).filter(Boolean))].join(' + '):dims(m,'inputs')
    const detail=topic||leaf?[ownInputs,dims(m,'outputs')].filter(Boolean).join(' → '):
      [repeated?sub[0].type:label!==type?type:'',dims(m,'outputs')].filter(Boolean).join(' · ')
    const node={kind:'module',id:m.id,members:group.map(v=>v.id),label,detail,count,expandable:!!sub.length,
      selected:m.id===selectedId,conditional:!!m.conditional,output:false,path:m.path||'',type}
    nodes.push(node)
    for(const v of group)owner.set(v.id,node)
  }
  if(root){
    const facts=flow?.nodes?.[root.id]?.outputs||[]
    const outputs=local||measured?[]:root.signature?.outputs||graph.signature?.outputs||[]
    const count=topic?sinks.length:Math.max(outputs.length,root.outputs?.length||0,facts.length,
      ...(root.outRefs||[]).map(([i])=>Number.isInteger(i)&&i<128?i+1:0),1)
    for(let i=0;i<count;i++){
      const sink=sinks[i],fallback=count>1?`输出 ${i+1}`:local?'模块输出':'模型输出'
      const name=topic?sink.outputLabel||(count>1?sink.type:fallback):outputs[i]?.name||facts[i]?.name||root.outputs?.[i]
      const label=clean(name==='output'?null:name,fallback)
      const size=topic?shape(sink.outputs?.[0]):dims(root,'outputs',i)||shape(outputs[i])
      const producers=(root.outRefs||[]).filter(r=>r[0]===i).map(r=>byId.get(r[1])).filter(Boolean)
      const lastShape=(!measured&&!topic&&producers.length===1)?dims(producers[0],'outputs'):''
      const detail=size || (lastShape?`上游 ${lastShape}`:measured?'未采集形状':'维度待核对')
      const conditional=!!sink?.conditional||!!root.conditionalOutRefs?.some(r=>r[0]===i)
      const node={id:`output-${i}`,port:i,kind:'output',output:true,label,detail,conditional,members:[],selected:i===options.selectedOutput}
      outputNodes.push(node);nodes.push(node)
    }
  }
  // Collapse evidence only at this scope's boundary. No inferred adjacency,
  // transitive closure, or rewiring through an invisible intermediate node.
  function link(a,b,conditional){
    if(!a||!b||a===b)return
    const key=`${a.id}/${b.id}`, prior=pairs.get(key)
    if(prior){prior.conditional&&=!!conditional;return}
    const edge={from:a.id,to:b.id,conditional:!!conditional}
    edges.push(edge);pairs.set(key,edge)
  }
  for(const e of graph.edges||[])link(owner.get(e.from),owner.get(e.to),e.conditional)
  if(root&&topic){
    sources.forEach((node,i)=>link(inputNodes[i],owner.get(node.id),node.conditional))
    sinks.forEach((node,i)=>link(owner.get(node.id),outputNodes[i],node.conditional))
  }else if(root && !leaf){
    const optional=new Set((root.conditionalInRefs||[]).map(([i,id])=>`${i}/${id}`))
    const outputConditions=new Set((root.conditionalOutRefs||[]).map(([i,id])=>`${i}/${id}`))
    for(const [i,id] of root.inRefs||[])link(inputNodes[i],owner.get(id),optional.has(`${i}/${id}`))
    for(const [i,id] of root.outRefs||[])if(owner.has(id)){
      owner.get(id).output=true
      link(owner.get(id),outputNodes[i],outputConditions.has(`${i}/${id}`))
    }
    for(const e of [...(root.portEdges||[]),...(root.derivedPorts?.edges||[])]){
      if(e.to===root.id){
        if(owner.has(e.from))owner.get(e.from).output=true
        link(e.from===root.id?inputNodes[e.fromPort]:owner.get(e.from),outputNodes[e.toPort],e.conditional)
        continue
      }
      link(e.from===root.id?inputNodes[e.fromPort]:owner.get(e.from),owner.get(e.to),e.conditional)
    }
  }
  if(leaf && root){
    const card=owner.get(root.id)
    for(const n of inputNodes)link(n,card,n.conditional)
    for(const n of outputNodes)link(card,n,n.conditional)
  }
  // Walk the original calls, not the collapsed cards. A precise port route
  // supersedes the same pair's coarse summary. Never walk a join backwards.
  const start=inputNodes[options.selectedPort]
  if(start && root){
    const work=[], seen=new Map(), routes=new Map()
    function visit(card,possible){
      if(!card)return
      card.possible=card.active?card.possible&&possible:possible
      card.active=true
    }
    function follow(a,b,possible){
      const edge=pairs.get(`${a?.id}/${b?.id}`)
      if(edge){
        possible||=edge.conditional
        edge.possible=edge.active?edge.possible&&possible:possible
        edge.active=true
      }
      visit(b,possible)
      return possible
    }
    visit(start,start.conditional)
    if(topic){
      const next=new Map()
      for(const e of edges){if(!next.has(e.from))next.set(e.from,[]);next.get(e.from).push(e)}
      const cards=new Map(nodes.map(n=>[n.id,n])), pending=[start]
      for(const a of pending)for(const e of next.get(a.id)||[]){
        const b=cards.get(e.to), before=b.possible
        follow(a,b,a.possible||b.conditional)
        if(before!==b.possible)pending.push(b)
      }
    }else if(leaf){
      const card=owner.get(root.id)
      if(!measured||flow?.nodes?.[root.id]?.inputs?.[start.port]?.evidence==='measured')follow(start,card,start.conditional)
      if(!measured && outputNodes.length===1)follow(card,outputNodes[0],card.possible)
    }else{
      const localEdges=new Map()
      if(!measured)for(const e of graph.edges||[]){
        const parent=byId.get(e.from)?.parent
        if(parent!==byId.get(e.to)?.parent)continue
        if(!localEdges.has(parent))localEdges.set(parent,[])
        localEdges.get(parent).push(e)
      }
      function boundary(node){
        if(routes.has(node.id))return routes.get(node.id)
        const r=measured?node:{...node,...node.derivedPorts?.routing}
        const links=new Map(), exact=new Set(), multi=new Set()
        const key=e=>`${e.from}/${e.to}/${e.from===r.id?e.fromPort:''}/${e.to===r.id?e.toPort:''}`
        function add(e){
          if(!links.has(e.from))links.set(e.from,[])
          links.get(e.from).push(e)
          if(e.fromPort>0)multi.add(e.from)
        }
        for(const e of [...(r.portEdges||[]),...(measured?[]:r.derivedPorts?.edges||[])]){add(e);exact.add(key(e))}
        if(!measured){
          const fallback=e=>{if(!exact.has(key(e)))add(e)}
          for(const [fromPort,to] of r.inRefs||[])fallback({from:r.id,fromPort,to,conditional:r.conditionalInRefs?.some(([p,id])=>p===fromPort&&id===to)})
          for(const [toPort,from] of r.outRefs||[])fallback({from,to:r.id,toPort,conditional:r.conditionalOutRefs?.some(([p,id])=>p===toPort&&id===from)})
          for(const e of localEdges.get(r.id)||[])fallback(e)
        }
        const result={links,multi,returns:[...links.values()].some(list=>list.some(e=>e.to===r.id))}
        routes.set(node.id,result);return result
      }
      work.push({scope:root,id:root.id,port:start.port,call:0,possible:start.conditional})
      let budget=250000
      for(const {scope,id,port,call,possible,outer} of work){
        if(budget<=0)break
        const key=`${outer?.key||''}/${scope.id}/${id}/${port}/${call}`
        if(seen.has(key)&&(!seen.get(key)||possible))continue
        seen.set(key,possible)
        const {links,multi}=boundary(scope)
        for(const e of links.get(id)||[]){
          if(--budget<0)break
          if((e.fromCall??0)!==call || (port!=null && (e.fromPort??(multi.has(id)?null:0))!==port))continue
          const returning=e.to===scope.id, target=byId.get(e.to)
          if(!target||(!returning&&target.parent!==scope.id))continue
          let maybe=possible||!!e.conditional||!!target.conditional
          if(scope===root)maybe=follow(id===scope.id?start:owner.get(id),returning?outputNodes[e.toPort]:owner.get(e.to),maybe)
          if(returning){
            if(outer)work.push({...outer,port:e.toPort,possible:maybe})
            continue
          }
          const next={scope,id:e.to,call:e.toCall??0,possible:maybe,outer}
          const nested=children.has(e.to)&&boundary(target)
          if(nested && (measured||nested.links.has(e.to))){
            const input=e.toPort??(nested.multi.has(e.to)?null:0)
            if(input!=null&&(outer?.depth||0)<64)work.push({scope:target,id:e.to,port:input,call:0,possible:maybe,outer:{...next,depth:(outer?.depth||0)+1,key:`${outer?.key||''}/${e.to}.${next.call}`}})
            if(!measured&&!nested.returns&&!multi.has(e.to)&&Math.max(target.outputs?.length||0,flow?.nodes?.[e.to]?.outputs?.length||0)<=1)
              work.push({...next,possible:true})
          }else if(!multi.has(e.to)&&Math.max(target.outputs?.length||0,flow?.nodes?.[e.to]?.outputs?.length||0)<=1){
            work.push(next)
          }
        }
      }
    }
  }
  const lookup=new Map(nodes.map(n=>[n.id,n])), incoming=new Map(), outgoing=new Map()
  for(const n of nodes){incoming.set(n,[]); outgoing.set(n,[]); n.rank=n.kind==='input'||!inputNodes.length?0:1}
  for(const e of edges){
    const a=lookup.get(e.from), b=lookup.get(e.to)
    incoming.get(b).push(a);outgoing.get(a).push(b)
  }
  // Longest predecessor distance on the DAG. Cyclic reuse stays in the last
  // unresolved band and retains explicit references instead of invented order.
  const pending=new Map(nodes.map(n=>[n,incoming.get(n).length])), queue=nodes.filter(n=>!pending.get(n))
  for(const a of queue)for(const b of outgoing.get(a)){
    b.rank=Math.max(b.rank,a.rank+1)
    pending.set(b,pending.get(b)-1)
    if(!pending.get(b))queue.push(b)
  }
  // Keep all returns in a dedicated last band even when an untraced transform
  // leaves their producers unknown. Missing evidence never creates a wire.
  const lastBand=nodes.reduce((r,n)=>n.kind==='module'?Math.max(r,n.rank):r,0)+1
  for(const n of outputNodes)n.rank=lastBand
  const earliest=nodes.map(n=>n.rank)
  // Place a short independent branch beside the stage that consumes it.
  for(let i=queue.length-1;i>=0;i--){
    const n=queue[i], next=outgoing.get(n)
    if(n.kind==='input'||!next.length||next.some(m=>pending.get(m)))continue
    n.rank=next.reduce((rank,m)=>Math.min(rank,m.rank-1),Infinity)
  }
  // Order branches by neighbouring positions in both directions to align
  // matching input lanes, fan-in and fan-out without modifying any edges.
  function align(rows,adj){
    for(const row of rows){
      for(const n of row){
        const other=adj.get(n).filter(m=>m.rank!==n.rank)
        if(other.length)n.order=other.reduce((v,m)=>v+m.order,0)/other.length
      }
      row.sort((a,b)=>a.order-b.order)
      row.forEach((n,i)=>n.order=(i+.5)/row.length)
    }
  }
  const available=Math.min(1440,Math.max(320,Number(options.width)||1120))
  const capacity=Math.max(1,Math.floor((available-36)/200)), small=nodes.length<=48&&edges.length<=72
  // Record the viewport's original adjacent edges before trying another
  // ranking. Even if one becomes a long edge, it must remain visible.
  const required=new Set()
  function arrange(ranking,expand){
    const ranks=[]
    nodes.forEach((n,i)=>{n.rank=ranking[i];(ranks[n.rank]??=[]).push(n)})
    const levels=ranks.filter(Boolean)
    for(const row of levels)row.forEach((n,i)=>n.order=(i+.5)/row.length)
    align(levels,incoming);align([...levels].reverse(),outgoing);align(levels,incoming)
    const across=levels.length<=capacity && levels.length>1
    const folded=!across && capacity>=2 && levels.length>=4 && levels.slice(1).every(row=>row.length===1) && levels[0].length<=capacity
    const rows=[]
    if(folded){
      const skip=levels[0].length>1?1:0
      if(skip)rows.push(levels[0])
      const perRow=Math.max(levels[0].length,Math.ceil((levels.length-skip)/Math.ceil((levels.length-skip)/capacity)))
      for(let i=skip;i<levels.length;i+=perRow)rows.push(levels.slice(i,i+perRow).flat())
    }else for(const row of levels){
      const size=across||expand?row.length:capacity
      for(let i=0;i<row.length;i+=size)rows.push(row.slice(i,i+size))
    }
    const cols=across?rows.length:Math.max(1,...rows.map(row=>row.length))
    const card=Math.max(cols>2?158:110,Math.min(272,Math.floor((available-36)/cols)-32)), heightCard=88
    const width=Math.max(Math.min(available,480),cols*(card+32)+36), maxRows=Math.max(1,...rows.map(row=>row.length))
    const height=40+(across?maxRows*104+76:Math.max(1,rows.length)*146+24)
    return {rows,across,folded,cols,card,heightCard,width,height,ranking}
  }
  // Score the same polylines the SVG draws. Include contacts and overlapping
  // spans, except for a shared departure at a fork.
  function collisions(p,q,same){
    let count=0
    const turn=([x,y],[u,v],[a,b])=>(u-x)*(b-y)-(v-y)*(a-x)
    for(let i=1;i<p.length;i++)for(let j=1;j<q.length;j++){
      if(same&&i<=2&&j<=2)continue
      const a=p[i-1],b=p[i],c=q[j-1],d=q[j]
      if([0,1].some(k=>Math.max(a[k],b[k])<Math.min(c[k],d[k])||Math.max(c[k],d[k])<Math.min(a[k],b[k])))continue
      if(turn(a,b,c)*turn(a,b,d)<=0&&turn(c,d,a)*turn(c,d,b)<=0)count++
    }
    return count
  }
  function place(layout,baseline=false){
    const {rows,across,folded,cols,card,heightCard,width,height,ranking}=layout
    const maxRows=Math.max(1,...rows.map(row=>row.length))
    nodes.forEach((n,i)=>n.rank=ranking[i])
    const bands=[]
    let serial=0
    rows.forEach((row,r)=>{
      const first=row[0], inputs=first.kind==='input', output=row.every(n=>n.kind==='output')
      const fusion=row.some(n=>incoming.get(n).length>1), repeated=row.some(n=>n.count>1)
      const title=folded&&!row.every(n=>n.kind==='input')?`步骤 ${serial+1}～${serial+row.length}`:inputs?'输入数据':output?'输出数据':repeated?'重复层组':fusion?'多路汇合':topic?'处理步骤':local?'模块内部':r===(inputNodes.length?1:0)?'特征处理':'中间特征'
      const x=across?26+r*(card+32):20, y=across?50:50+r*146
      bands.push({x,y,width:across?card+12:width-40,height:across?height-60:128,title})
      row.forEach((n,i)=>{
        n.serial=++serial;n.row=r;n.width=card;n.height=heightCard
        n.x=across?x+6:Math.round(width/2+(i-(row.length-1)/2)*(card+24)-card/2)
        if(folded)n.x=Math.round(width/2+((r%2?cols-1-i:i)-(cols-1)/2)*(card+24)-card/2)
        n.y=across?Math.round(86+(i+.5)*maxRows*104/row.length-heightCard/2):y+31
        n.fusion=incoming.get(n).length>1;n.references=[]
      })
    })
    const offsets=new Map(), routes=[], jumps=[]
    for(const [node,peers] of incoming){
      const sources=peers.filter(p=>p.row===node.row-1).sort((a,b)=>a.serial-b.serial)
      sources.forEach((p,i)=>offsets.set(pairs.get(`${p.id}/${node.id}`),Math.round((i-(sources.length-1)/2)*Math.min(16,54/sources.length))))
    }
    let visibleCost=0, expandedCost=0, length=0
    function cost(points,e,visible){
      let hits=0
      if(small)for(const r of routes)if(!visible||r.visible)hits+=collisions(points,r.points,e.from===r.e.from)
      return hits
    }
    const distance=p=>p.slice(1).reduce((s,[x,y],i)=>s+Math.hypot(x-p[i][0],y-p[i][1]),0)
    for(const e of edges){
      const a=lookup.get(e.from), b=lookup.get(e.to)
      const adjacent=folded?b.rank===a.rank+1:b.row===a.row+1, offset=offsets.get(e)||0
      if(baseline&&adjacent)required.add(e)
      const visible=adjacent||required.has(e)
      if(!adjacent){jumps.push({a,b,e,visible});continue}
      let points,direction
      if(folded&&a.row===b.row){
        const right=a.x<b.x
        direction=right?'right':'left'
        points=[[right?a.x+card:a.x,a.y+44],[right?b.x:b.x+card,b.y+44]]
      }else if(across){
        const x=a.x+card,y=a.y+44,u=b.x,v=b.y+44+offset
        points=[[x,y],[x+8,y],[u-9,v],[u,v]]
      }else{
        const x=a.x+card/2,y=a.y+heightCard,u=b.x+card/2+offset,v=b.y
        points=[[x,y],[x,y+8],[u,y+28],[u,v]]
      }
      visibleCost+=cost(points,e,true);length+=distance(points)
      routes.push({e,points,direction,visible})
    }
    // Work in (transverse, forward) coordinates for both reading directions.
    // Try the two margins and clear internal slots between intervening cards.
    const center=n=>across?n.y+44:n.x+card/2, depth=n=>across?n.x:n.y
    const extent=across?height:width, half=across?44:card/2
    jumps.sort((a,b)=>Number(b.visible)-Number(a.visible)||a.a.row-b.a.row)
    for(const [index,{a,b,e,visible}] of jumps.entries()){
      if(!small&&!visible&&!e.active&&!a.selected&&!b.selected){routes.push({e,visible});continue}
      const x=center(a),u=center(b),y=depth(a)+(across?card:88),v=depth(b)
      const lanes=new Set([across?72:10,extent-10])
      if(small){
        const blocks=nodes.filter(n=>a.row<b.row?n.row>a.row&&n.row<b.row:n.row>=b.row&&n.row<=a.row)
        for(const lane of [x,u,...blocks.flatMap(n=>[center(n)-half-8,center(n)+half+8])]){
          if(lane>=8&&lane<=extent-8&&blocks.every(n=>Math.abs(center(n)-lane)>=half+6))lanes.add(lane)
        }
      }
      const depthIndex=small?jumps.filter(j=>j.b===b&&j.a.row<a.row).length%3:index%3
      let best
      for(const lane of lanes){
        const side=Math.sign(lane-u)||1
        const tip=u+side*Math.min(half-6,36-5*depthIndex)
        const exit=y+4+index%3*1.5, entry=v-(across?4:10)-depthIndex*(across?1.5:5)
        const path=[[x,y],...(lane===x?[]:[[x,exit],[lane,exit]]),[lane,entry],[tip,entry],[tip,v]]
        const points=across?path.map(([x,y])=>[y,x]):path
        const hits=cost(points,e,false), direct=visible?cost(points,e,true):0, len=distance(points)
        const score=direct*1e8+hits*1e5+len
        if(!best||score<best.score)best={e,points,score,hits,direct,len,visible}
      }
      visibleCost+=best.direct;expandedCost+=best.hits;length+=best.len
      routes.push(best)
    }
    return {bands,routes,visibleCost,expandedCost,length}
  }
  const latest=nodes.map(n=>n.rank), base=arrange(latest,false)
  let chosen=base, result=place(base,true)
  function improve(layout){
    const trial=place(layout)
    const delta=trial.visibleCost-result.visibleCost||trial.expandedCost-result.expandedCost||trial.length-result.length
    if(delta>=0)return false
    chosen=layout;result=trial;return true
  }
  if(small){
    const rankings=latest.some((rank,i)=>rank!==earliest[i])?[latest,earliest]:[latest]
    for(const ranking of rankings){
      const layout=arrange(ranking,true)
      // Wrapped rows can appear cheaper solely because they hide more edges.
      // Compare alternatives with room for all parallel branches instead.
      if(ranking===latest&&!layout.across&&!layout.folded&&layout.cols>capacity){
        chosen=layout;result=place(layout)
      }else if(ranking!==latest)improve(layout)
      // A branch with a skip connection needs a clear side of the join.
      // Move its predecessors together, so an intermediate swap need not
      // introduce a crossing before upstream cards can follow it.
      if(!layout.folded && (result.visibleCost||result.expandedCost)){
        for(const mirror of [false,true]){
          const rows=layout.rows.map(row=>row.slice())
          for(const row of rows.slice().reverse()){
            align([row],outgoing)
            const skips=row.filter(n=>outgoing.get(n).some(m=>m.rank>n.rank+1))
            if(mirror)skips.reverse()
            if(skips.length){
              const middle=row.filter(n=>!skips.includes(n))
              row.splice(0,row.length,...skips.slice(0,1),...middle,...skips.slice(1))
              row.forEach((n,i)=>n.order=(i+.5)/row.length)
            }
          }
          improve({...layout,rows})
        }
      }
    }
    let budget=edges.length>40?8:32
    if(!chosen.folded)for(let pass=0;pass<3&&budget&&(result.visibleCost||result.expandedCost);pass++){
      let changed=false
      for(const row of chosen.rows)for(let i=1;i<row.length&&budget;i++){
        budget--
        const swap=()=>{[row[i-1],row[i]]=[row[i],row[i-1]]}
        swap();if(improve(chosen))changed=true;else swap()
      }
      if(!changed)break
    }
  }
  const {width,height,across}=chosen,{bands,routes}=place(chosen)
  for(const {e,visible,points,direction} of routes){
    const a=lookup.get(e.from), b=lookup.get(e.to)
    e.active=start?!!e.active:a.selected||b.selected
    if(!visible&&!e.active){b.references.push(a.serial);e.hidden=true;continue}
    e.points=points
    if(direction)e.direction=direction
  }
  const boundary=nodes.some(n=>n.possible)?['虚线为条件依赖 · 含可能路径']:[]
  return {width,height,nodes,edges,bands,across,topic,measured,boundary,title:topic?graph.title||graph.name:root?.type||graph.name||'模型结构'}
}

function studioOverviewSvg(scene){
  const esc=v=>String(v??'').replace(/[\u0000-\u001f]/g,' ').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]))
  const num=v=>Number.isFinite(v)?v:0
  const number=i=>String(i).padStart(2,'0')
  function crop(value,width,size){
    let out='',used=0
    for(const c of String(value||'')){
      const next=used+size*(/[^\x00-\xff]/.test(c)?1:/[MW@]/.test(c)?.93:.61)
      if(next>width)return Array.from(out).slice(0,-1).join('')+'…'
      used=next;out+=c
    }
    return out
  }
  const text=(x,y,s,size,fill,bold=false,anchor='start')=>`<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-weight="${bold?650:450}" text-anchor="${anchor}">${esc(s)}</text>`
  const svg=[`<svg xmlns="http://www.w3.org/2000/svg" class="ov8" width="${num(scene.width)}" height="${num(scene.height)}" viewBox="0 0 ${num(scene.width)} ${num(scene.height)}" aria-label="${esc(scene.title)}" font-family="Segoe UI,Microsoft YaHei,sans-serif">`,
    '<style>.ov8 g[tabindex]{cursor:pointer}.ov8 g[tabindex]:is(:hover,:focus) rect{stroke:#215fb4;stroke-width:2.5}.ov8 text{pointer-events:none}</style>',
    '<rect width="100%" height="100%" fill="#fff"/>']
  const provenance=scene.topic?'对话补充 · 非实测':scene.measured?'实测调用':'源码结构 · 非实测'
  const heading=[scene.title,...scene.boundary].join('    ')
  svg.push(`<title>${esc(heading)}</title>`,text(26,30,crop(heading,num(scene.width)-175,16),16,'#223b55',true),
    text(num(scene.width)-26,30,provenance,13,'#4e667f',false,'end'))
  for(const [i,b] of scene.bands.entries()){
    const x=num(b.x),y=num(b.y)
    svg.push(`<rect x="${x}" y="${y}" width="${num(b.width)}" height="${num(b.height)}" rx="12" fill="#f7f9fc" stroke="#dce5ed" stroke-dasharray="4 4"/>`,text(x+10,y+21,`${number(i+1)}  ${b.title}`,13,'#51637a',true))
  }
  for(const e of scene.edges){
    if(e.hidden)continue
    const points=e.points.map(([x,y])=>[num(x),num(y)]), [u,v]=points.at(-1)
    const color=e.active?e.possible?'#a85408':'#1663ae':e.conditional?'#a16b2c':'#627d94'
    const path='M'+points.join('L')
    svg.push(`<path d="${path}" stroke="${color}" fill="none" stroke-width="${e.active?2.5:1.6}" stroke-linejoin="round"${e.conditional?' stroke-dasharray="5 4"':''}/>`,
      `<path fill="${color}" d="M${u} ${v}${e.direction==='left'?'l8 -4v8':scene.across||e.direction==='right'?'l-8 -4v8':'l-4 -8h8'}z"/>`)
  }
  for(const n of scene.nodes){
    const x=num(n.x),y=num(n.y),w=num(n.width),h=num(n.height),input=n.kind==='input',output=n.kind==='output'
    const [bg,line,ink]=input?['#e8f3ff','#85afd6','#194f7d']:output?['#fff1df','#d8a468','#864920']:
      n.count>1||n.fusion?['#f0ecfc','#ab99d6','#543b85']:n.conditional?['#f1f3f6','#a3afbf','#47566d']:['#e5f5f0','#75b3a4','#165f55']
    const badge=n.count>1?` ×${n.count}`:'',refs=n.references.map(number).join('、')
    const flags=[input?'输入数据':output?'输出数据':'',n.possible?'可能路径':n.conditional?'条件':'',n.fusion?'汇合':'',refs?`另接 ${refs}`:''].filter(Boolean).join(' · ')
    const full=[n.label+badge,n.detail,n.path,flags].filter(Boolean).join(' · ')
    const labelWidth=w-16-badge.length*10
    const size=crop(n.label,labelWidth,16)===n.label?16:14
    const lines=crop(n.detail,w-16,13)===n.detail?[n.detail]:n.detail.split(/ (?=→ |· )/u)
    svg.push(`<g ${input?`data-port="${esc(n.port)}"`:output?`data-output="${esc(n.port)}"`:`data-id="${esc(n.id)}"`} role="button" tabindex="0" aria-label="${esc(full)}"><title>${esc(full)}</title>`,
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9" fill="${bg}" stroke="${n.selected?'#145eae':n.possible?'#a85408':n.active?'#1663ae':line}" stroke-width="${n.selected||n.active?2.8:1.4}"/>`,
      text(x+10,y+18,number(n.serial)+'  '+crop(flags,w-60,12),12,ink),
      text(x+w-10,y+18,n.expandable?'展开 ›':'',12,ink,true,'end'),
      text(x+w/2,y+(n.detail?42:53),crop(n.label,labelWidth,size)+badge,size,ink,true,'middle'),
      text(x+w/2,y+(lines.length>1?61:69),crop(lines[0],w-16,13),13,'#34495d',false,'middle'),
      lines.length>1?text(x+w/2,y+78,crop(lines.slice(1).join(' ').replace(/^· /,''),w-16,13),13,'#34495d',false,'middle'):'','</g>')
  }
  return svg.join('')+'</svg>'
}

// 选区只存在于当前工作台实例。代码坐标为从 1 开始的 Unicode 字符位置，末端不含。
function sameCodeSelection(text, selection) {
  if(typeof text!=='string' || !selection || typeof selection.text!=='string' || !selection.text.trim()) return false
  const {startLine,startColumn,endLine,endColumn}=selection
  if(![startLine,startColumn,endLine,endColumn].every(n=>Number.isSafeInteger(n)&&n>0) || startLine>endLine) return false
  const lines=text.split(/(\r\n|\r|\n)/)
  const a=2*(startLine-1), b=2*(endLine-1)
  if(b>=lines.length) return false
  const start=[...lines[a]],end=a===b?start:[...lines[b]]
  if(startColumn>start.length+1||endColumn>end.length+1) return false
  const value=a===b ? start.slice(startColumn-1,endColumn-1).join('') :
    start.slice(startColumn-1).join('')+lines.slice(a+1,b).join('')+end.slice(0,endColumn-1).join('')
  return selection.text===value
}

function studioCodeReference(record,snippet) {
  if(!snippet?.text?.trim() || !snippet.file || !snippet.sha256 || record.source?.files?.[snippet.file]!==snippet.sha256) return null
  const {startLine,endLine,startColumn,endColumn}=snippet
  const title=`${snippet.file} · ${startLine}:${startColumn}–${endLine}:${endColumn}`
  if(snippet.text.length>15500) return {kind:'code',title,runId:record.runId,projectId:record.projectId,tooLong:true,text:'选区过长，请缩短后再引用。'}
  const fence='`'.repeat(Math.max(3,...Array.from(snippet.text.matchAll(/`+/g),m=>m[0].length+1)))
  return {kind:'code',runId:record.runId,projectId:record.projectId,snippet,title,
    text:`代码选区 · ${title}\n${record.static?'源码分析':'诊断'} ${record.runId.slice(0,12)} · 文件 SHA-256 ${snippet.sha256.slice(0,12)}\n${fence}python\n${snippet.text}\n${fence}`}
}

function studioModuleReference(record,call,makeSummary) {
  if(!call?.m) return null
  const m=call.m
  const shortName=String(m.type).replace(/[^A-Za-z0-9_]/g,'').slice(0,64)
  const title=`${m.path||m.type} · 调用 #${call.id}`
  // 路径只在本地标题中展示。默认草稿收录标准算子名、调用编号及受控摘要。
  const role = /^(?:Encoder|Decoder|TransformerEncoder|TransformerDecoder|TransformerEncoderLayer|TransformerDecoderLayer)$/.test(shortName) ? shortName : ''
  const descriptor=m.operator?.kind===shortName ? shortName : `${role || '模块'} ${typeof m.id==='number'?m.id:'（自定义）'}`
  return {kind:'module',title,runId:record.runId,projectId:record.projectId,
    text:`模型选区 · ${descriptor} · 第 ${call.occurrence ?? '?'} 次调用\n${makeSummary(record,call.id)}`}
}

async function appendStudioReference(api,record,reference,current) {
  if(!reference || reference.tooLong || reference.text.length>16000 || !reference.text.trim()) throw new Error('请选取更短的代码片段。')
  const session=api.context().sessionId
  if(!session || typeof api.appendDraft!=='function') throw new Error('请先在右侧连接当前项目会话。')
  await api.verifyReference(record,reference)
  if (session!==api.context().sessionId || current()!==reference) throw new Error('项目、选区或会话已变化，未加入草稿。')
  if (!await api.appendDraft(reference.text)) throw new Error('当前草稿暂不可编辑，请检查会话状态。')
}

// Configuration only. A shift can be disabled at runtime by input geometry.
function windowAttentionLabel(operator) {
  if (!['WindowAttention','ShiftedWindowAttention','ShiftedWindowAttentionV2'].includes(operator?.kind)) return null
  const vector=(values,min,join)=>Array.isArray(values) && values.length &&
    values.every(v=>Number.isSafeInteger(v) && v>=min) ? values.join(join) : '未知'
  return `窗口 ${vector(operator.windowSize,1,'×')} · 配置位移 ${vector(operator.shiftSize,0,'、')}`
}

// Matrix sizes in the illustration are per sample and head. The source
// analyser does not establish whether extra bias/zero keys are appended.
function attentionMatrices(op,count,inputs,output) {
  const width=op.embedDim
  if(!count || !Number.isSafeInteger(width) || width<=0 || width%count ||
    (op.numHeads!=null && op.numHeads!==count))return null
  const shapes=inputs.map(p=>p?.shape)
  const rank=shapes[0]?.length
  if(rank!==2 && !(rank===3 && typeof op.batchFirst==='boolean'))return null
  const sizes=[width,op.kdim,op.vdim]
  const valid=d=>Number.isSafeInteger(d) ? d>0 : typeof d==='string' && !!d.trim() && !/[?…]/.test(d)
  if(shapes.some((s,i)=>!Array.isArray(s) || s.length!==rank || !s.every(valid) ||
    (Number.isSafeInteger(s.at(-1)) && sizes[i]!=null && s.at(-1)!==sizes[i])))return null
  const [q,k,v]=shapes
  const seq=rank===2 || !op.batchFirst ? 0 : 1
  if(rank===3 && shapes.some(s=>s[1-seq]!==q[1-seq]))return null
  if(k[seq]!==v[seq])return null
  if(Array.isArray(output?.shape) && !output.shape.includes('…') &&
    (output.shape.length!==rank || output.shape.some((d,i)=>d!==q[i])))return null
  const head=width/count, score=`${q[seq]}×${k[seq]}`
  const query=`${q[seq]}×${head}`, memory=`${k[seq]}×${head}`
  return {'proj-Q':query,'proj-K':memory,'proj-V':memory,score,scale:score,mask:score,softmax:score,
    value:query,concat:`${q[seq]}×${width}`,'output-projection':`${q[seq]}×${width}`}
}

// This diagram is a mathematical expansion of one call. Its parts are local
// diagram keys only and never enter the execution tree, replay, or AI grants.
function attentionStructure(call, detail=false, heads=0, ports) {
  const m=call?.m
  if (m?.type!=='MultiheadAttention' || (m.operator && m.operator.kind!==m.type)) return null
  const source=!!call.static
  if (source && !m.operator) return null
  const verified=!source && m.operator?.kind===m.type
  const inputs=call.inputs || []
  const arg=(index,key)=>inputs.find(t=>t.path===`args[${index}]` || t.path===`kwargs['${key}']`)
  const mask=verified && (arg(5,'attn_mask') || arg(3,'key_padding_mask'))
  const shape=t=>Array.isArray(t?.shape)?t.shape.join('×')||'标量':'未采集'
  const count=(source || verified) && Number.isSafeInteger(heads) && heads>0 ? heads : null
  const boundary=source ? [ports?.inputs?.[0],ports?.inputs?.[1],ports?.inputs?.[2],ports?.outputs?.[0]] : []
  const matrices=source && attentionMatrices(m.operator,count,boundary.slice(0,3),boundary[3])
  const origins={declared:'源码声明',given:'指定输入',recommended:'推荐输入',inferred:'静态推导',topic:'会话补充'}
  const evidence=boundary.map(p=>Array.isArray(p?.shape) && origins[p.evidence]).filter(Boolean)
  const note=source ? ['静态示意（非实测）',[...new Set(evidence)].join('、'),matrices && '单样本每头，省略附加键值'].filter(Boolean).join(' · ') : null
  const portLabel=i=>Array.isArray(boundary[i]?.shape) ? shape(boundary[i]) : '未知'
  const bindings=['query','key','value'].map((k,i)=>verified ? shape(arg(i,k)) : '未核实')
  const output=shape(call.outputs?.find(t=>['outputs[0]','outputs'].includes(t.path)))
  const nodes=[],wires=[]
  const add=(id,kind,title,subtitle,x,y,w,h,tone)=>{
    const module=kind && {id:`illustration.${id}`,path:subtitle,type:kind,operator:{kind,...(kind==='Softmax'?{dim:-1}:{})}}
    if (source && module) module.static=true
    if(matrices?.[id]){
      const short={score:'QKᵀ',scale:'缩放',mask:'掩码后得分',softmax:'沿键归一化',value:'权重乘 V'}
      if(id.startsWith('proj-')){
        title=`Linear · ${id.slice(-1)}`
        subtitle=matrices[id]
      }else subtitle=`${short[id] || subtitle} · ${matrices[id]}`
    }
    const port=boundary[['Q','K','V','out'].indexOf(id)]
    const origin=Array.isArray(port?.shape) && origins[port.evidence]
    nodes.push({id,module,title,subtitle,x,y,w,h,tone,...(origin && {origin})})
  }
  // Coordinates are centres. Increased height is reserved only by the nested
  // scaled dot-product panel. Both levels keep exactly the same outer ports.
  const wire=(from,to,x,y,endY,via)=>wires.push({from,to,d:`M${x} ${y}${via||''}V${endY}`})
  const upper=221, lower=detail?634:309, height=lower+170
  add('out',null,'输出',source ? portLabel(3) : output,280,47,174,38,'mint')
  add('output-projection','Linear','Linear','输出投影',280,109,224,46,'sky')
  add('concat','Concat','Concat','拼接各头',280,177,224,46,'gold')
  wire('output-projection','out',280,86,68)
  wire('concat','output-projection',280,154,134)
  wire('attention','concat',280,upper,202)
  const xs=[101,280,459]
  for (const [i,key] of ['Q','K','V'].entries()) {
    const x=xs[i]
    add(key,null,key,source ? portLabel(i) : bindings[i],x,lower+132,148,46,'mint')
    add(`proj-${key}`,'Linear','Linear',`${key} 投影`,x,lower+56,148,50,'sky')
    wire(key,`proj-${key}`,x,lower+109,lower+83)
    wire(`proj-${key}`,'attention',x,lower+31,lower+2)
  }
  if(detail){
    add('value','ValueMatMul','MatMul','注意力权重与 V 相乘',280,upper+83,254,48,'lilac')
    add('softmax','Softmax','Softmax','沿键的维度归一化',190,upper+153,232,48,'mint')
    add('mask','Mask','Mask',mask?`掩码输入 ${shape(mask)}`:'可选掩码',190,upper+223,232,48,'rose')
    add('scale','Scale','Scale','按每头键维数缩放',190,upper+293,232,48,'gold')
    add('score','ScoreMatMul','MatMul','Q 与转置后的 K 相乘',190,upper+363,232,48,'lilac')
    wire('value','attention-output',280,upper+59,upper+46)
    wire('softmax','value',190,upper+129,upper+109)
    wire('mask','softmax',190,upper+199,upper+179)
    wire('scale','mask',190,upper+269,upper+249)
    wire('score','scale',190,upper+339,upper+319)
    wire('head-Q','score',101,lower,upper+389)
    wire('head-K','score',280,lower,upper+389)
    wire('head-V','value',459,lower,upper+109,`V${upper+121}H366`)
  }
  const name=m.path||m.type
  const owner=!source && m.instances?.length>1?`${name} · #${call.id}`:name
  return {width:560,height,links:[],nodes:[],attention:{owner,nodes,wires,upper,lower,detail,count,verified,mask:!!mask,call,note}}
}

function drawStudioAttention(model,ui) {
  const {h,t,action,arrow,onDetail,openLeaf,current}=ui
  const {upper,lower,nodes,wires,count,detail,verified,owner}=model
  const connected=new Set()
  const lit=w=>!!current && (w.from===current || w.to===current)
  for(const w of wires)if(lit(w)){connected.add(w.from);connected.add(w.to)}
  const label=(x,y,value,cls,max=Infinity)=>{
    let text='',width=0
    for(const ch of value){
      width+=ch.charCodeAt(0)>255 ? 13 : 8
      if(width>max){text=Array.from(text).slice(0,-1).join('')+'…';break}
      text+=ch
    }
    return h('text',{x,y,className:cls,textAnchor:'middle'},text!==value && h('title',null,value),text)
  }
  const card=(node)=>{
    const {id,x,y,w,h:height,tone,title,subtitle,module}=node
    const props=module ? action(`${t('查看公式')} ${owner} · ${t(module.path)}`,()=>openLeaf(node),{'aria-pressed':current===id}) : {}
    return h('g',{key:id,className:'arch-part','data-tone':tone,'data-flow':current===id?'selected':connected.has(id)?'linked':undefined,transform:`translate(${x} ${y})`,...props},
      h('title',null,[title,t(subtitle),node.origin].filter(Boolean).join(' · ')),
      id.startsWith('proj-') && count>1 && h('rect',{x:-w/2+5,y:-height/2-5,width:w,height,rx:8,className:'arch-echo'}),
      h('rect',{x:-w/2,y:-height/2,width:w,height,rx:module?8:height/2,className:'arch-body'}),
      label(0,-2,t(title),'arch-op'),
      label(0,14,t(subtitle),'arch-caption',w-(module?42:24)),
      module && label(w/2-14,5,'ƒ','arch-fn'))
  }
  const groupLabel=`${t(detail?'收起':'展开')} ${owner} · ${t('缩放点积注意力')}`
  const heads=count?t('每头示意'):t('头数未知')
  const top=detail?upper+22:(upper+lower)/2
  return h('g',{className:'arch-attention'},
    label(280,16,model.call.static?t(model.note):verified?t('数学结构示意 · 仅边界形状来自记录'):t('同名参考结构 · 算子身份未核实'),'arch-note',548),
    h('g',{'data-tone':'lilac'},
      !detail && count>1 && h('rect',{x:28,y:upper-6,width:516,height:lower-upper,rx:13,className:'arch-echo'}),
      h('rect',{x:22,y:upper,width:516,height:lower-upper,rx:13,className:detail?'arch-frame':'arch-body'}),
      h('g',{className:'arch-attention-title','data-flow':connected.has('attention')?'linked':undefined,...action(groupLabel,onDetail,{'aria-expanded':detail})},
        h('title',null,groupLabel),
        h('rect',{x:22,y:upper,width:516,height:detail?44:lower-upper,rx:12,className:'arch-body'}),
        h('rect',{x:33,y:top-13,width:84,height:26,rx:13,className:'arch-pill'}),label(75,top+5,heads,'arch-count',76),
        label(285,detail?top+6:top-1,'Scaled Dot-Product Attention','arch-title'),
        !detail && label(285,top+19,t('缩放点积注意力'),'arch-caption'),
        h('rect',{x:495,y:top-14,width:28,height:28,rx:7,className:'arch-pill'}),label(509,top+7,detail?'−':'+','arch-disclosure'))),
    h('g',{className:'arch-wires'},wires.map(w=>h('path',{key:`${w.from}/${w.to}`,d:w.d,className:'arch-link','data-lit':lit(w),markerEnd:`url(#${arrow}${lit(w)?'-lit':''})` }))),
    detail && ['Q','K','V'].map((key,i)=>h('text',{key,x:[85,264,443][i],y:lower-6,className:'arch-variable'},key)),
    nodes.map(card))
}

// Intern child signatures bottom up. Each registered path contributes once,
// including descendants that were never entered (e.g. fused projections).
function studioLayerMembers(modules) {
  const paths = new Map()
  for (const m of modules.values()) {
    for (const path of new Set([m.path, ...(m.aliases || [])])) {
      paths.set(path, {path, m, children:new Map()})
    }
  }
  for (const node of paths.values()) {
    if (!node.path) continue
    const dot = node.path.lastIndexOf('.')
    node.parent = paths.get(node.path.substring(0, dot))
    node.parent?.children.set(node.path.slice(dot + 1), node)
  }

  const signatures = new Map(), members = new Map()
  for (const node of [...paths.values()].sort((a,b)=>b.path.length-a.path.length)) {
    const {m, children} = node
    const key = JSON.stringify([m.type, m.source?.file, m.source?.line, m.directParams, m.params,
      m.operator, Array.from(children, ([name, child])=>[name, child.signature])])
    if (!signatures.has(key)) signatures.set(key, signatures.size)
    node.signature = signatures.get(key)

    if (children.size < 2 || !children.has('0')) continue
    const first = children.get('0')
    if (!first.m.type) continue
    const layers = []
    for (let i=0; i<children.size; i++) {
      const layer = children.get(String(i))
      // An alias cannot identify which registered slot was invoked.
      if (!layer || layer.signature !== first.signature || layer.m.aliases?.length > 1) break
      layers.push(layer.m)
    }
    if (layers.length !== children.size) continue
    layers.forEach((layer, index)=>members.set(layer.id, {container:node, index}))
  }
  return members
}

function studioCounts(record, ix) {
  // Source stacks carry explicit layers/ordinal metadata, never execution counts.
  const members = record.static ? new Map() : studioLayerMembers(ix.modules)
  const totals = new Map(), groups = new Map(), result = new Map()
  for (const event of record.events) {
    if (event.kind !== 'enter') continue
    const call = ix.calls.get(event.callId)
    if (!call?.m || call.m.id !== event.moduleId) continue
    totals.set(call.m.id, (totals.get(call.m.id) || 0) + 1)
    const member = members.get(call.m.id)
    if (!member) continue
    const {container, index} = member
    const parent = ix.calls.get(call.parent)?.m
    // ModuleList often has no forward call. Its owner invokes each layer directly.
    if (!parent || (parent.id !== container.m.id &&
        !(container.m.type === 'ModuleList' && parent.id === container.parent?.m.id))) continue
    if (!groups.has(call.parent)) groups.set(call.parent, new Map())
    const byContainer = groups.get(call.parent)
    if (!byContainer.has(container)) byContainer.set(container, new Map())
    const slots = byContainer.get(container)
    slots.set(index, slots.has(index) ? null : call.id)
  }

  for (const {id, m} of ix.calls.values()) {
    const count = totals.get(m?.id)
    const kind=m?.operator?.kind
    const heads = kind==='MultiheadAttention' || (record.static && /^(?:Shifted)?WindowAttention(?:V2)?$/.test(kind)) ? m.operator.numHeads : 0
    const item = {layers:0, calls:count > 1 ? count : 0,
      heads:Number.isSafeInteger(heads) && heads > 0 ? heads : 0, layerIds:[]}
    for (const [container, slots] of groups.get(id) || []) {
      if (slots.size !== container.children.size || [...slots.values()].includes(null)) continue
      // One badge has room for one unambiguous stack only.
      if (item.layers) {
        item.layers = 0
        item.layerIds = []
        break
      }
      item.layers = slots.size
      item.layerIds = Array.from({length:slots.size}, (_,i)=>slots.get(i))
    }
    result.set(id, item)
  }
  return result
}

function studioDistinctSites(sites,files) {
  const seen=new Set()
  return sites.filter(site=>{
    if(typeof site?.file!=='string'||!site.file||!Number.isSafeInteger(site.line)||site.line<1)return false
    if(files&&!Object.hasOwn(files,site.file))return false
    const key=`${site.file}:${site.line}`
    if(seen.has(key))return false
    seen.add(key)
    return true
  })
}

// A measured invocation with no location cannot borrow a sibling's call site.
function studioSourceLocations(m,call) {
  const definition=m?.source??null
  const sites=call?.callSites??studioDistinctSites(call?[call.source]:(m?.instances??[]).flatMap(c=>c.callSites??[c.source]))
  const location=sites.length>1?null:sites[0]??definition
  return {sites,definition,location}
}

// The shared views look up modules by path and locations by node ID. Keep the
// cyclic view index separate from the serializable, event-free source record.
function studioSourceIndex(graph) {
  const modules = new Map(), paths = new Map(), branches = new Set(), calls = new Map()
  const record = {
    static:true, runId:graph.id, name:graph.name, source:{files:graph.files},
    modules:[], events:[], edges:graph.edges, warnings:[...graph.warnings]
  }
  for (const raw of graph.nodes) {
    const routes=raw.derivedPorts?.routing
    const node=routes?{...raw,inputs:routes.inputs??raw.inputs,portEdges:routes.portEdges??raw.portEdges,
      inRefs:routes.inRefs??raw.inRefs,conditionalInRefs:routes.conditionalInRefs??raw.conditionalInRefs}:raw
    const {id,parent,path,type,source,operator,layers,layerNumber,site,inputs=[],outputs=[]} = node
    const {external,conditional,conditionalSite,inRefs=[],conditionalInRefs=[],conditionalOutRefs=[]}=node
    const outRefs=[...(node.outRefs||[])]
    for(const {index,from} of node.derivedPorts?.returns||[]){
      if(!outRefs.some(([i,id])=>i===index&&id===from))outRefs.push([index,from])
    }
    const item = {static:true,id,path,type,source,operator,layers,layerNumber,external,conditional}
    record.modules.push(item)
    const m = {...item,instances:[]}
    modules.set(id,m)
    paths.set(path,m)
    const functionalSite=node.functionalSite
    const callSites=studioDistinctSites(node.derivedPorts?.callSites??[site,conditionalSite,functionalSite],graph.files)
    const location = {static:true,id,parent,m,callSites,source:callSites[0]??null,conditional,conditionalSite,functionalSite,
      inputs,outputs,inRefs,outRefs,conditionalInRefs,conditionalOutRefs,merges:routes?.merges,
      portEdges:node.derivedPorts?.edges?.length?[...(node.portEdges||[]),...node.derivedPorts.edges]:node.portEdges,up:[],down:[]}
    calls.set(id,location)
    m.instances.push(location)
  }
  const children=new Map()
  for (const {parent,m} of calls.values()) {
    if (modules.has(parent)) branches.add(modules.get(parent).path)
    if(!children.has(parent))children.set(parent,[])
    children.get(parent).push(m)
  }
  // Older graphs put the loop header on the collection and the actual call
  // on each child. Never infer calls from child definitions or descendants.
  const collections=new Map()
  for(const node of graph.nodes){
    if(node.parent==null||node.derivedPorts?.callSites||!['ModuleList','ModuleDict','LayerList','CellList'].includes(node.type))continue
    const sites=studioDistinctSites((children.get(node.id)??[]).flatMap(child=>calls.get(child.id).callSites))
    if(sites.length)collections.set(node.id,sites)
  }
  for(const [id,sites] of collections)Object.assign(calls.get(id),{callSites:sites,source:sites[0]})
  for (const [id,nodes] of children) {
    const m=modules.get(id), only=nodes[0]
    if(m?.path && !m.layers && nodes.length===1 && only.type==='ModuleList' && only.layers>1 && calls.get(only.id).source) {
      m.layers=only.layers
    }
  }
  for (const {from,to} of record.edges) {
    if (!calls.has(from) || !calls.has(to)) continue
    calls.get(from).down.push(to)
    calls.get(to).up.push(from)
  }
  const ix = {static:true,graph,modules,paths,branches,calls,markers:[],actual:[],symbolic:[]}
  return {record,ix}
}


// The diagram can show both arms of a guard even when a particular set of
// shapes selects only one. Keep these paths out of the shape/evidence trace.
// A child is evaluated at a single input; return only the outputs reached from
// it. The parent schedules different invocations of a shared child separately.
function studioPossiblePaths(ix,scopeId,inputIndex,trace,flow){
  const edgeIds=new Set(),nodeIds=new Set(),frames=new Map(),memo=new Map()
  let budget=250000
  function frame(call){
    if(frames.has(call.id))return frames.get(call.id)
    const outgoing=new Map(),pairs=new Set(),widths=new Map()
    const key=(id,n)=>`${id}/${n??0}`
    function add(e,exact){
      const {from,to,fromPort,toPort}=e
      if(from!==call.id&&ix.calls.get(from)?.parent!==call.id || to!==call.id&&ix.calls.get(to)?.parent!==call.id)return
      const pair=`${from}/${to}/${from===call.id?fromPort:''}/${to===call.id?toPort:''}`
      if(!exact&&pairs.has(pair))return
      pairs.add(pair)
      const k=key(from,e.fromCall)
      if(!outgoing.has(k))outgoing.set(k,[])
      outgoing.get(k).push(e)
      if(from!==call.id)widths.set(from,Math.max(widths.get(from)||0,(fromPort??0)+1))
    }
    for(const e of call.portEdges||[])add(e,true)
    // Older source graphs have only boundary and module-level references.
    // Never use those to jump across a more specific port or call index.
    for(const [fromPort,to] of call.inRefs||[])add({from:call.id,fromPort,to})
    for(const [toPort,from] of call.outRefs||[])add({from,to:call.id,toPort})
    for(const child of children.get(call.id)||[]){
      for(const to of child.down||[])add({from:child.id,to})
    }
    const result={outgoing,widths,key}
    frames.set(call.id,result)
    return result
  }
  const children=new Map()
  for(const c of ix.calls.values()){
    if(!children.has(c.parent))children.set(c.parent,[])
    children.get(c.parent).push(c)
  }
  function walk(owner,port,depth){
    const memoKey=`${owner.id}/${port}`
    if(memo.has(memoKey))return memo.get(memoKey)
    const returns=new Set()
    memo.set(memoKey,returns)
    if(depth>64)budget=-1
    if(--budget<0)return returns
    const {outgoing,widths,key}=frame(owner)
    const queue=[],seen=new Set()
    function enqueue(id,call,index){
      const k=key(id,call),slot=`${k}/${index}`
      if(seen.has(slot))return
      seen.add(slot);queue.push({k,index})
    }
    enqueue(owner.id,0,port)
    for(const {k,index} of queue){
      for(const e of outgoing.get(k)||[]){
        if(--budget<0)return returns
        const {from,to,fromPort,toPort}=e
        if(fromPort!=null&&fromPort!==index)continue
        const a=from===owner.id?`${from}:in:${fromPort}`:`${from}`
        const b=to===owner.id?`${to}:out:${toPort}`:`${to}`
        const left=from===owner.id||fromPort==null?a:`${a}:${fromPort}`
        const right=to===owner.id||toPort==null?b:`${b}:${toPort}`
        for(const id of [`${a}/${b}`,`${left}/${right}`])if(!trace.edgeIds.has(id))edgeIds.add(id)
        if(to===owner.id){returns.add(toPort);continue}
        const child=ix.calls.get(to)
        if(!trace.nodeIds.has(to))nodeIds.add(to)
        const input=toPort??((child.inputs?.length||0)<=1?0:null)
        const internal=child.portEdges?.length||child.inRefs?.length||child.outRefs?.length
        const arity=Math.max(child.outputs?.length||0,flow?.nodes[to]?.outputs?.length||0,widths.get(to)||0)
        if(internal&&input!=null){
          for(const out of walk(child,input,depth+1))enqueue(to,e.toCall,out)
        }
        if(arity<=1&&(!internal||!child.outRefs?.length&&!child.portEdges?.some(p=>p.to===to))){
          // The card has only one outgoing channel. This marks structural
          // reachability, never an inferred shape or a measured tensor.
          enqueue(to,e.toCall,0)
        }
      }
    }
    return returns
  }
  walk(ix.calls.get(scopeId),inputIndex,0)
  return {edgeIds,nodeIds,truncated:budget<0}
}

// Share the canvas's complete source pass when tracing one input. Replay
// always uses the original call tensors, even if a source view is still open.
function traceStudioInput(record,ix,scopeId,inputIndex,shape,flow) {
  if(record.static && !flow && ix.graph?.nodes[0]?.signature)flow=studioDisplayFlow(ix.graph)
  const trace=studioFlowTrace(record,ix,scopeId,inputIndex,shape,record.static ? flow : null)
  if(record.static&&Number.isInteger(inputIndex)&&trace.inputs[inputIndex]){
    trace.possible=studioPossiblePaths(ix,scopeId,inputIndex,trace,flow)
    if(trace.possible.truncated)trace.gaps.push('结构路径较多，仅高亮已核对的部分。')
  }
  if(record.static && flow)for(const step of trace.steps){
    const port=flow.nodes[step.id]?.inputs[step.inputIndex]
    if(port?.control || port?.isNone)step.inputParameter=port
  }
  return trace
}

// Observe only the foreground session. Expansion and tab selection belong to DSH.
function createProjectTabs(React, ctx, t, workspaceSession = studioWorkspaceSession) {
  const listeners = new Set()
  let right
  const mounted = () => right?.mounted.getSnapshot() || ''
  const notify = () => { for (const fn of listeners) fn() }
  function subscribe(fn) {
    listeners.add(fn)
    return () => listeners.delete(fn)
  }
  ctx.inject(['sidebarRight'], injected => {
    const service = injected.get('sidebarRight')
    right = service
    const unsubscribe = service.mounted.subscribe(notify)
    notify()
    return () => {
      unsubscribe()
      if (right === service) { right = undefined; notify() }
    }
  })
  // Only explicit compact-page gestures can change expansion.
  function setExpanded(id, value, fullscreen = false) {
    if (!id || mounted() !== id || right.isExpanded() === value) return
    if (value && fullscreen) right.enterFullscreen()
    else right.toggleExpanded()
  }
  async function openFile(sessionId, workspace, relativePath, line, tab) {
    tab?.signal.throwIfAborted()
    if (!sessionId || mounted() !== sessionId || (tab && !tab.visible)) throw new Error(t('该会话尚未在前台挂载。'))
    const row = workspaceSession(ctx.sessions.list.getSnapshot(), null, sessionId)
    if (!row || row.path !== workspace) throw new Error(t('当前会话目录已变化，请重新加载项目资料。'))
    const path = typeof relativePath === 'string' && relativePath.replaceAll('\\', '/').replace(/^(?:\.\/)+/, '')
    if (!path || /[:\x00-\x1f]/.test(path) || path.split('/').some(part => !part || part === '.' || part === '..')) {
      throw new Error(t('请选择项目内的相对文件路径。'))
    }
    if (line != null && (!Number.isSafeInteger(line) || line < 1)) throw new Error(t('原文行号必须为正整数。'))
    const address = 'dsh-resource://file/session/' + [sessionId, ...path.split('/')].map(encodeURIComponent).join('/')
    try {
      const owner = tab ? tab.actions : right
      owner.openResource(address, { destination: 'sidebar', ...(line == null ? {} : { params: { line } }) })
    } catch (cause) { throw new Error(t('原生侧栏打开失败，请检查相应的查看器是否可用。'), { cause }) }
    if (mounted() !== sessionId || right.active()?.contentId !== address) throw new Error(t('原文预览未能打开。'))
    return true
  }
  return { mounted, subscribe, setExpanded, openFile }
}



// 只持有本面板申请的引用。相同 ID 重新打开后也必须核对绑定对象。
function retainStudioChat(ctx, sessionId, onReady, onFailure) {
  const ref = ctx.sessions.retain(sessionId, {source:'dlStudio', facets:{conversation:true}})
  let disposed = false
  function close() {
    if (disposed) return
    disposed = true
    ref.release()
  }
  ref.ready.then(binding => {
    if (disposed) return
    if (ref.sessionId !== sessionId || ref.binding !== binding || binding.sessionId !== sessionId ||
        ctx.sessions.binding(sessionId) !== binding || binding.session.getSnapshot().openState !== 'open' ||
        binding.session.getSnapshot().removed) {
      close()
      onFailure()
      return
    }
    onReady(ref)
  }).catch(() => {
    if (disposed) return
    close()
    onFailure()
  })
  return close
}

function appendStudioDraft(ctx, api, ref, text) {
  const {sessionId} = api.context()
  const binding = ref?.binding
  if (!sessionId) throw new Error(api.t('请先选择项目会话。'))
  if (!binding) throw new Error(api.t('对话尚未就绪，请稍后重试。'))
  if (ref.sessionId !== sessionId || binding.sessionId !== sessionId || ctx.sessions.binding(sessionId) !== binding) {
    throw new Error(api.t('会话已变化，请重新选择引用内容。'))
  }
  const state = binding.session.getSnapshot()
  if (state.sessionId !== sessionId || state.removed || state.openState !== 'open') {
    throw new Error(api.t('会话已关闭或正在重新连接。'))
  }
  if (typeof text !== 'string' || !text.trim()) throw new Error(api.t('请先选择要引用的内容。'))
  const input = ctx.conversation.input
  const editor = input.for(binding.ctx)
  if (editor.state.getSnapshot().phase !== 'plain' || !editor.canInsertReferences()) {
    throw new Error(api.t('输入框正忙或不可编辑，请稍后重试。'))
  }
  const result = input.requestDraftInitialization(binding, {prompt:text, whenDraftExists:'append'})
  if (result !== 'applied') throw new Error(api.t('未能追加引用，原草稿已保留。'))
  return true
}

const studioDivisionReview='先只读核对项目指令，已有等效条款跳过。写入前展示差异并单独征得批准。'
const studioSkillPrompt='/algorithm-development 请初始化当前新项目。'+studioDivisionReview+'结合我的研究目标核对已有入口、实验项目索引和总结模板。按项目及实验版本规则只补缺项，先给方案，获批后再改。'
const studioReviewPrompt='/algorithm-development 请仅检查已有算法项目的本地开发与远程执行分工。'+studioDivisionReview+'不重建项目，不执行 Git 或远程操作。'
const studioAuditPrompt='/algorithm-development 只读检查当前项目。按项目指令和实验版本核对预设、实验臂、数据、模型、损失、优化器、运行记录与总结模板。纯数据目录只看说明和获准的元数据。列出缺项、影响及最小改造建议，保留已有约定。不写文件、不运行项目、不读样本或权重。'

function studioSkillRetry(kind,text) {
  const labels={create:'重试初始化',audit:'重试规范检查',review:'重试分工检查'}
  return {text,retry:kind,label:labels[kind]}
}

async function prepareStudioSkill(ctx,api,reference,valid,kind='create') {
  const {sessionId,workspace}=api.context()
  if(!sessionId || reference?.sessionId!==sessionId || !valid()) throw new Error('项目会话尚未就绪。')
  const binding=reference.binding
  const project=studioWorkspaceKey(workspace)
  function current(){
    const live=binding?.session.getSnapshot()
    return project&&valid()&&reference.sessionId===sessionId&&binding?.sessionId===sessionId&&reference.binding===binding&&ctx.sessions.binding(sessionId)===binding&&
      live?.sessionId===sessionId&&!live.removed&&live.openState==='open'&&api.context().sessionId===sessionId&&
      studioWorkspaceKey(api.context().workspace)===project&&studioWorkspaceKey(studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)?.path)===project
  }
  if(!['create','review','audit'].includes(kind))throw new Error('目标会话已改变，未写入草稿。')
  const prompt=kind==='create'?studioSkillPrompt:kind==='audit'?studioAuditPrompt:studioReviewPrompt
  const occupied='已有草稿或附件，已保留。请处理后再准备技能草稿。'
  function snapshot(){
    if(!current())throw new Error('目标会话已改变，未写入草稿。')
    const editor=ctx.conversation.input.for(binding.ctx)
    const {phase,draft,draftRev,attachmentIds}=editor.state.getSnapshot()
    if(phase!=='plain'||!editor.canInsertReferences()||typeof draft!=='string'||!Array.isArray(attachmentIds))
      throw new Error('输入框正忙或不可编辑，请稍后重试。')
    if(attachmentIds.length||draft&&draft!==prompt)throw new Error(occupied)
    return {draft,draftRev}
  }
  const before=snapshot()
  let source
  try{source=await api.algorithmSkill()}catch{source='unknown'}
  const now=snapshot()
  if(source==='missing')throw new Error('当前会话没有可用的 algorithm-development 技能，未写入草稿。')
  if(source==='conflict')throw new Error('当前会话有其他同名技能。请在输入框输入 /algorithm-development，再点击技能名核对来源。原草稿已保留。')
  if(source!=='bundled')throw new Error('无法核验 algorithm-development 的来源或版本。请在技能预览中核对，未写入草稿。')
  if(now.draft===prompt)return true
  if(now.draft!==before.draft||now.draftRev!==before.draftRev)throw new Error('输入框内容已变化，请核对草稿后重试。')
  if(!current())throw new Error('目标会话已改变，未写入草稿。')
  const result=ctx.conversation.input.requestDraftInitialization(binding,{prompt,whenDraftExists:'keep'})
  if(result==='preserved')throw new Error(occupied)
  if(result!=='applied')throw new Error('技能草稿未写入，请稍后重试。')
  return true
}

function studioGraphPrompt(graph,requestId,measured=false,statsGap,reused=false,experiment) {
  const {id,name}=graph||{}
  if(typeof id!=='string'||!/^[a-f0-9]{16}$/.test(id)||
      typeof requestId!=='string'||!/^[a-f0-9]{32}$/.test(requestId))throw new Error('模型入口或本轮编号无效，请重新分析。')
  const label=!experiment&&typeof name==='string'&&/^(?=.{1,40}$)[\p{L}_][\p{L}\p{N}_]*(?: \[[A-Z][A-Z0-9_]{0,15}\])?$/u.test(name)&&
    !/(?:password|api_?key|secret|credential|access_?token|bearer|[a-f0-9]{32})/i.test(name)?`「${name}」`:''
  if(measured===true)return [
    `/dlstudio-model-graph 用 dlstudio_graph inspect 查${label||'当前入口'}（model=${id}，overview=true，measurementId=${requestId}）。`,
    (reused?'本轮复用已核验的合成前向记录，未重新运行。':'本轮已完成一次合成前向。')+(statsGap==='complex'?'复数统计缺失。请标明这一限制，保留实测形状，不补造统计值。':''),
    ...experiment?[studioExperimentPrompt(experiment)]:[],
    '核对实测依赖、同源分叉和缺口，证据够就直接交图，不逐页遍历。不要另跑前向。',
    `一次 dlstudio_graph display 交付总览和必要专题，沿用 revision，shapes 取 measurement.shapes，requestId=${requestId}，measured=true，overview=true。`
  ].join('\n')
  return [
    `/dlstudio-model-graph 直接用 dlstudio_graph inspect 查${label||'当前入口'}（model=${id}，compact=true，overview=true），沿用本轮 revision。`,
    '按真实配置建议小尺寸，保留多输入、多输出与汇合。详细数据流按需用 portShapes 补缺，无需代运行。',
    `证据够就用一次 dlstudio_graph display 交付简图和必要局部专题，overview=true，requestId=${requestId}。简短确认，不逐层复述。`
  ].join('\n')
}

async function prepareStudioGraphDraft(ctx,api,ref,{graph,requestId,append=false,valid,measured=false,statsGap,reused,experiment}) {
  const prompt=studioGraphPrompt(graph,requestId,measured,statsGap,reused,experiment)
  const {sessionId,workspace}=api.context(),binding=ref?.binding
  function snapshot(){
    const current=api.context()
    if(!sessionId||!binding||!valid()||current.sessionId!==sessionId||current.workspace!==workspace||
        ref.sessionId!==sessionId||ref.binding!==binding||binding.sessionId!==sessionId||ctx.sessions.binding(sessionId)!==binding){
      throw new Error('会话或分析目标已改变，请重新选择。')
    }
    const state=binding.session.getSnapshot()
    if(state.sessionId!==sessionId||state.removed||state.openState!=='open')throw new Error('会话已关闭或正在重新连接。')
    try{
      const editor=ctx.conversation.input.for(binding.ctx)
      const {phase,draft,draftRev,attachmentIds}=editor.state.getSnapshot()
      if(phase==='plain'&&editor.canInsertReferences()&&typeof draft==='string'&&Array.isArray(attachmentIds)){
        return {draft,draftRev,ids:[...attachmentIds]}
      }
    }catch{throw new Error('原生输入框尚未就绪，请稍后重试。')}
    throw new Error('输入框正忙或不可编辑，请稍后重试。')
  }
  const before=snapshot()
  let available
  try{available=await api.skillsAvailable('dlstudio-model-graph')}
  catch{throw new Error('暂时无法核对当前会话的技能，请重试。')}
  const now=snapshot()
  if(!available)throw new Error('当前会话没有可用的 dlstudio-model-graph 技能，请重试或切换到程序直出。')
  const references=Array.from(now.draft.matchAll(/\b(requestId|measurementId)=([a-f0-9]{32})\b/g))
  if(now.draft.includes('/dlstudio-model-graph')&&references.some(([,key,id])=>id!==requestId||key==='measurementId'&&!measured)){
    throw new Error('输入框有其他轮次的绘图请求。已保留文字和附件，请移除旧绘图指令后重试准备草稿。')
  }
  if(references.some(([,key,id])=>key==='requestId'&&id===requestId)){
    if(measured&&!now.draft.includes(`measurementId=${requestId}`))throw new Error('草稿中缺少本轮实测关联。请移除旧绘图指令后重试准备草稿。')
    return {status:'existing'}
  }
  if(append!==true&&(now.draft.length||now.ids.length))return {status:'occupied'}
  if(now.draftRev!==before.draftRev||now.draft!==before.draft||now.ids.length!==before.ids.length||
      now.ids.some((id,i)=>id!==before.ids[i]))throw new Error('输入框内容已变化，请核对草稿后重试。')
  let result
  try{result=ctx.conversation.input.requestDraftInitialization(binding,{prompt,whenDraftExists:append===true?'append':'keep'})}
  catch{throw new Error('会话输入框已变化，请核对草稿后重试。')}
  if(result==='applied')return {status:'applied'}
  if(result==='preserved')return {status:'occupied'}
  throw new Error('未能写入分析草稿，请检查输入框后重试。')
}

// The Host may acknowledge through the Inbox before the RPC returns. A timeout
// ends our wait only. Never abandon an echo once prompt has been invoked.
async function queueStudioHelp(session,text,current) {
  const controller=new AbortController()
  let accept,handle,timer
  const accepted=new Promise(resolve=>{accept=()=>resolve('accepted')})
  try{
    handle=session.beginSubmission({mode:'queue',text,attachments:[],onAccept:accept})
    if(typeof handle?.requestId!=='string'||!handle.requestId||!current())throw new Error()
  }catch{
    try{handle?.abandon()}catch{}
    throw new Error('无法准备求助消息，请核对当前会话。')
  }
  try{
    const timeout=new Promise(resolve=>{timer=setTimeout(()=>{
      resolve('unknown')
      controller.abort()
    },30000)})
    const receipt=session.prompt([{type:'text',text}],'queue',controller.signal,handle.requestId).then(result=>{
      if(result?.ok===true&&result.value?.accepted===true)return 'accepted'
      // RemoteResult also wraps transport errors, so ok:false alone is inconclusive.
      if(result?.ok===false&&['session/agent-busy','session/writer-held','session/migration-required',
        'session/model-unavailable','session/conflict'].includes(result.error?.code))return 'rejected'
      return 'unknown'
    })
    const status=await Promise.race([accepted,receipt,timeout])
    return current()?status:'unknown'
  }catch{return 'unknown'}
  finally{clearTimeout(timer)}
}

function studioHelpTransport(ctx,api,target,valid) {
  const {sessionId,workspace}=api.context()
  const clicks=new WeakSet(),submitted=new Set()
  let busy=false,confirmation
  return async function forwardHelp({text,id,action,valid:currentRound,event}) {
    const click=event?.nativeEvent??event
    if(click?.type!=='click'||click.isTrusted!==true||click.detail>1||clicks.has(click)||
       (typeof MouseEvent!=='undefined'&&!(click instanceof MouseEvent))||
       !['send','draft','append'].includes(action)||typeof id!=='string'||!/^[a-f0-9]{32}$/.test(id)||
       typeof text!=='string'||!text.startsWith('请排查')||text.length>3600){
      throw new Error('请核对本次诊断预览后点击对应按钮。')
    }
    clicks.add(click)
    if(busy||submitted.has(id))throw new Error('已处理本次求助，请先核对会话记录。')
    busy=true
    try{
      const ref=target()
      let binding,session
      try{binding=ref.binding;session=binding.session}
      catch{throw new Error('当前会话尚未就绪，请重新核对。')}
      function current(){
        try{
          if(currentRound()!==true||!valid(ref))return false
          const context=api.context(),state=session.getSnapshot()
          return ref.sessionId===sessionId&&ref.binding===binding&&session.sessionId===sessionId&&
            binding.session===session&&binding.sessionId===sessionId&&ctx.sessions.binding(sessionId)===binding&&
            context.sessionId===sessionId&&context.workspace===workspace&&!!workspace&&
            !!studioWorkspaceKey(workspace)&&studioWorkspaceKey(studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)?.path)===studioWorkspaceKey(workspace)&&
            state.sessionId===sessionId&&!state.removed&&state.openState==='open'
        }catch{return false}
      }
      if(!current())throw new Error('会话、项目或本次诊断已变化，请重新核对。')
      if(action==='send'){
        confirmation=null
        const status=await queueStudioHelp(session,text,current)
        if(status==='rejected')throw new Error('当前会话拒绝接收求助，请检查会话状态。')
        submitted.add(id)
        return {status}
      }
      try{
        const input=ctx.conversation.input,editor=input.for(binding.ctx)
        const {draft,phase,attachmentIds,draftRev}=editor.state.getSnapshot()
        if(phase!=='plain'||!editor.canInsertReferences()||typeof draft!=='string'||!Array.isArray(attachmentIds))throw new Error()
        if(draft.includes(text))return {status:'existing'}
        const prior=confirmation
        confirmation=null
        const append=action==='append'&&prior?.ref===ref&&prior.id===id&&prior.text===text&&
          prior.rev===draftRev&&prior.ids.length===attachmentIds.length&&prior.ids.every((item,i)=>item===attachmentIds[i])
        if(!append&&(draft.length||attachmentIds.length)){
          confirmation={ref,id,text,rev:draftRev,ids:[...attachmentIds]}
          return {status:'occupied'}
        }
        if(!current())throw new Error()
        const result=input.requestDraftInitialization(binding,{prompt:text,whenDraftExists:append?'append':'keep'})
        if(result==='applied')return {status:'applied'}
        if(result==='preserved')return {status:'occupied'}
      }catch{}
      throw new Error('无法写入求助草稿，请核对当前会话输入框。')
    }finally{busy=false}
  }
}

// The original conversation owns the editor, attachments and draft throughout.
function studioChatBinding(ctx,api,tabs) {
  let active = null, retry
  const sessionId=api.context().sessionId
  const valid=ref=>!!ref && ref===active && tabs.mounted()===sessionId
  api.forwardHelp=studioHelpTransport(ctx,api,()=>active,valid)
  api.appendDraft = text => appendStudioDraft(ctx,api,valid(active)?active:null,text)
  api.prepareGraphDraft = options=>{
    const target=active
    return prepareStudioGraphDraft(ctx,api,target,{...options,valid:()=>valid(target)&&options.valid()})
  }
  api.prepareSkill = async kind=>{
    if(!active&&retry&&tabs.mounted()===sessionId)await retry()
    const target=active
    return prepareStudioSkill(ctx,api,target,()=>valid(target),kind)
  }
  return {
    attach(){
      let release,finish,waiting
      function connect(first=false){
        if(finish)return waiting
        release?.()
        waiting=new Promise(resolve=>{finish=()=>{finish=null;resolve()}})
        const failed=()=>{active=null;finish?.();api.onChatFailure?.()}
        try{
          release=retainStudioChat(ctx,sessionId,ref=>{
            finish?.()
            if(tabs.mounted()!==sessionId)return
            active=ref
            if(first)api.onChatReady?.()
          },failed)
        }catch{failed()}
        return waiting
      }
      retry=connect
      connect(true)
      return ()=>{retry=null;active=null;finish?.();release?.()}
    }
  }
}


// The only durable state is a view preference and references to host-verified
// results. A reload must never restore a draft insertion, ticket or pending run.
function studioAnalysisPreferences(storage,sessionId,projectId){
  const valid=typeof sessionId==='string' && !!sessionId && typeof projectId==='string' && /^[a-f0-9]{64}$/.test(projectId)
  const key=valid?`dlstudio:analysis:1:${sessionId}:${projectId}`:''
  const clean=row=>{
    if(!['program','ai'].includes(row?.mode) || typeof row.model!=='string'||typeof row.revision!=='string'||
        !/^[a-f0-9]{16}$/.test(row.model) || !/^[a-f0-9]{64}$/.test(row.revision))return null
    const runId=typeof row.runId==='string'&&/^[a-f0-9]{32}$/.test(row.runId)?row.runId:''
    return {mode:row.mode,model:row.model,revision:row.revision,runId,measured:!!runId&&row.measured===true,
      displayId:typeof row.displayId==='string'&&/^(?:[a-f0-9]{32}){1,2}$/.test(row.displayId)?row.displayId:'',
      topic:Number.isInteger(row.topic)&&row.topic>=0&&row.topic<=8?row.topic:0}
  }
  return {
    load(){
      if(!valid)return null
      try{return clean(JSON.parse(storage.getItem(key)))}catch{return null}
    },
    reset(){
      if(valid)try{storage.removeItem(key)}catch{}
    },
    save(row){
      const safe=clean(row)
      if(!valid||!safe)return false
      try{storage.setItem(key,JSON.stringify(safe));return true}catch{return false}
    }
  }
}

function studioAnalysisRound(phase='choice',mode=null){
  const requestId=Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('')
  return {phase,mode,requestId,displayId:'',shapes:[]}
}

// A failed or cancelled run can already have consumed its request ID on the host.
// Keep the editor mounted for correction, but never reuse that correlation.
function studioRetryForward(round,requestId){
  if(round.mode!=='ai'||round.phase!=='forward'||requestId!==round.requestId)return round
  return {...studioAnalysisRound('forward','ai'),editorId:round.editorId||requestId,...(round.recovered?{recovered:true}:{}),...(round.plan?{plan:round.plan}:{})}
}

function studioAnalysisResume(saved,graph,intent){
  const drawing=graph.drawing
  const resume=saved?.model===graph.id&&saved.revision===graph.revision
  const newer=!!drawing&&(intent==='incoming'||(intent==='resume'&&!!saved&&saved.displayId!==drawing.id))
  const mode=newer?'ai':intent==='program'?'program':intent==='resume'&&saved?.model===graph.id?saved.mode:null
  const phase=intent==='program'?'ready':mode?'idle':'choice'
  const topic=resume&&drawing?.id===saved.displayId?saved.topic:null
  return {round:studioAnalysisRound(phase,mode),
    topic:mode==='ai'&&drawing?.topics?.length?(topic!=null&&topic<=drawing.topics.length?topic:1):0,
    restoreId:resume&&!newer?saved.runId:'',measured:!!(resume&&saved.measured&&!newer)}
}

function studioAnalysisMatch(round,graph,hint){
  return !!(graph && hint && round?.mode==='ai' && round.phase==='waiting' &&
    (!round.runId||round.persistent===true||round.measurementExpires>Date.now()) &&
    /^[a-f0-9]{32}$/.test(hint.id) && /^[a-f0-9]{32}$/.test(round.requestId) && hint.requestId===round.requestId && !hint.legacy &&
    hint.id!==graph.drawing?.id && hint.model===graph.id && hint.revision===graph.revision)
}

function studioAnalysisView(view,round,drawing){
  if(!studioAnalysisMatch(round,view?.graph,drawing))throw new Error('图解和本轮分析不一致，请核对入口与版本。')
  if(round.runId && drawing.shapes?.length && JSON.stringify(drawing.shapes)!==JSON.stringify(round.shapes))
    throw new Error('图解输入与本次实测不一致。已保留实测，请按本次输入重新绘图。')
  const graph={...view.graph,drawing,drawingNotice:''}
  return {view:{...view,graph,ix:{...view.ix,graph}},
    round:{...round,phase:'ready',displayId:drawing.id,shapes:round.runId?round.shapes:drawing.shapes||[]}}
}

function studioMeasuredRound(round,{record,measurementId,measurementExpires,persistent,reused,head,adopted,measurementNotice,experiment},shapes,now=Date.now()){
  if(round.mode!=='ai'||round.phase!=='forward'||!Array.isArray(shapes))throw Error('本轮前向分析已变化，请重新预检。')
  const issue=studioMeasurementIssue(record,shapes)
  if(issue)throw Error(issue)
  if(measurementId!==round.requestId||!Number.isSafeInteger(measurementExpires)||(persistent!==true&&measurementExpires<=now))
    throw Error('本次实测关联无效或已过期，请重新预检，或仅按源码分析。')
  const {plan,...base}=round
  if(plan&&['file','head','mode','digest'].some(key=>plan.experiment[key]!==experiment?.[key]))throw Error('实测与实验配置不一致，请重新核验。')
  return {...base,phase:'draft',runId:record.runId,measurementExpires,shapes,...(experiment?{experiment}:{}),
    ...(persistent===true?{persistent:true,reused:reused===true,head,adopted:adopted===true}:{}),
    ...(measurementNotice?{measurementNotice}:{}),
    ...(record.status==='partial'?{statsGap:'complex'}:{})}
}

function studioReuseRequest(row,snapshot,requestId,experiment){
  if(!row||row.reason)throw Error(row?.reason||'请选择一条可用记录。')
  const legacy=row.legacy===true,check=!!experiment||legacy||snapshot?.edited===true
  if(experiment&&(legacy||['head','file','digest','mode'].some(key=>experiment[key]!==row.experiment?.[key])))throw Error('实测与所选配置不符，请重新匹配。')
  if(check&&(!Array.isArray(snapshot?.inputs)||!snapshot.params))throw Error(snapshot?.error||'请先核对原输入和构造参数。')
  return {runId:row.runId,requestId,legacy,inputs:check?snapshot.inputs:null,params:check?snapshot.params:null,...(experiment?{experiment}:{})}
}

function studioResumeMeasurement(graph,active,record,saved){
  if(active?.persistent!==true||!/^[a-f0-9]{32}$/.test(active.measurementId)||active.runId!==record?.runId)
    throw Error('实测回执不匹配，请重新核验记录。')
  const round=studioMeasuredRound({mode:'ai',phase:'forward',requestId:active.measurementId,displayId:''},{...active,record},active.shapes)
  const drawing=graph.drawing
  const complete=drawing?.requestId===round.requestId&&!drawing.legacy&&drawing.model===graph.id&&drawing.revision===graph.revision
  if(complete&&JSON.stringify(drawing.shapes)!==JSON.stringify(round.shapes))throw Error('图解输入与实测不一致，请重新核验记录。')
  const same=saved?.model===graph.id&&saved.revision===graph.revision&&saved.runId===active.runId&&saved.displayId===drawing?.id
  return {round:{...round,phase:complete?'ready':'waiting',displayId:complete?drawing.id:''},
    measured:!complete||!!(same&&saved.measured),topic:complete&&drawing.topics?.length?(same&&saved.topic<=drawing.topics.length?saved.topic:1):0}
}

function studioDraftOptions(round,graph,observed,append,active){
  const {requestId,runId,measurementExpires}=round
  const valid=()=>active()&&round.mode==='ai'&&['draft','waiting'].includes(round.phase)&&
    (!runId||(observed?.runId===runId&&(round.persistent===true||measurementExpires>Date.now())))
  return {graph,requestId,append,valid,...(runId?{measured:true}:{}),
    ...(runId&&round.experiment?{experiment:{head:round.experiment.head,digest:round.experiment.digest,mode:round.experiment.mode}}:{}),
    ...(runId&&round.reused?{reused:true}:{}),
    ...(runId&&round.statsGap==='complex'?{statsGap:'complex'}:{})}
}

function studioComplexGap(record){
  return record.status==='partial'&&record.statsGap==='complex'&&!studioMeasurementIssue(record)
}

// Compute coverage from actual root events and registered instances. Never
// infer a transfer from shapes, call order, or the parameters of a static node.
function studioRunSummary(record){
  const entries=record.events.filter(e=>e.kind==='enter')
  const roots=entries.filter(e=>e.parentCallId==null)
  const root=roots.length===1?roots[0]:null
  const end=root&&record.events.find(e=>e.kind==='exit'&&e.callId===root.callId)
  const seen=new Set(entries.map(e=>e.moduleId))
  const dims=ports=>(ports||[]).map(t=>`[${t.shape.join(',')}]`).join(' + ')
  return {calls:entries.length,reused:entries.length-seen.size,modules:seen.size,
    unobserved:record.modules.filter(m=>!seen.has(m.id)).map(m=>m.path||m.type),
    input:dims(root?.inputs),output:dims(end?.outputs),
    complexGap:studioComplexGap(record),complete:record.status==='completed'&&!!end}
}

// Keep live observations apart from the static graph and the signed replay.
// A single new invocation invalidates the preceding output, even when shapes match.
function studioDebugState(){
  return {id:'',status:'idle',active:false,current:null,byPath:new Map(),events:[],hit:[],
    error:'',expires:0,pending:false,seq:0,skipped:0}
}

function studioDebugStartAtEntry(points,preference){
  // A root output is already the last boundary. Offer a way to step through
  // the whole model while retaining that breakpoint for the final output.
  return !points.length||(preference??points.every(p=>p.path===''&&p.kind==='exit'))
}

function studioStepAvailability({active,status,current,pending,id}){
  const paused=!!(active && status==='paused' && current?.paused===true)
  const enabled=!!id && active && ['paused','running','starting'].includes(status)
  return {paused,step:enabled && paused && !pending,stop:enabled}
}

function studioDebugActions(debug){
  const {step,stop}=studioStepAvailability(debug)
  const end=step&&debug.current.depth===0&&debug.current.kind==='exit'
  const actions=[
    ['continue',end?'完成前向':'继续','F5',end?'已到模型输出，完成本次前向并保存记录':'运行到下一个断点或结束',step],
    ['over','步过','F10','从输入运行到当前模块的输出，从输出前进到同级或上级边界',step&&!end],
    ['into','步入','F11','停在下一个模块输入或输出，遇到子模块时进入子模块',step&&!end],
    ['next','单步','F9','单步执行到下一个模块输出，查看该层结果',step&&!end],
    ['stop','停止','Shift+F5','请求终止这次前向',stop]
  ]
  return actions.map(([action,label,key,help,enabled])=>({action,label,key,enabled,
    help:!debug.active?'预检并确认启动调试，暂停后才能单步执行':end&&!enabled?'已到根模块输出，请完成本次前向':help}))
}

function studioDebugKey(event,debug){
  if(!debug||event.defaultPrevented||event.altKey||event.ctrlKey||event.metaKey||event.isComposing||
     event.target?.isContentEditable||['INPUT','TEXTAREA','SELECT'].includes(event.target?.tagName))return
  if(!debug.active){
    if(event.key==='F5'&&!event.shiftKey&&debug.open){
      event.preventDefault();event.stopPropagation()
      if(!event.repeat&&!debug.locked)debug.open(debug.stopOnEntry)
    }
    return
  }
  const item=studioDebugActions(debug).find(a=>a.key===(event.shiftKey?'Shift+':'')+event.key)
  if(!item)return
  event.preventDefault();event.stopPropagation()
  if(!event.repeat&&item.enabled)debug.control(item.action)
}

function studioDebugAdvance(state,reply,points){
  const {seq,events,phase,expires,error,skipped}=reply
  if(!Number.isSafeInteger(seq)||seq<state.seq||!Array.isArray(events)||events.length>128||
      !['starting','running','paused','stopping','completed','failed','stopped'].includes(phase))throw Error('调试状态与本次运行不匹配。')
  const active=['starting','running','paused','stopping'].includes(phase)
  const byPath=skipped?new Map():new Map(state.byPath),hit=[...state.hit]
  let current=state.current,last=state.seq
  for(const e of events){
    if(!Number.isSafeInteger(e.seq)||e.seq<=last||e.seq>seq||!['enter','exit'].includes(e.kind)||
       typeof e.path!=='string'||!Array.isArray(e.tensors))throw Error('调试事件顺序或字段异常。')
    current=e;last=e.seq
    const prior=byPath.get(e.path)
    if(e.kind==='enter')byPath.set(e.path,{enter:e})
    else byPath.set(e.path,{enter:prior?.enter?.callId===e.callId?prior.enter:undefined,exit:e})
    if(e.reason==='breakpoint')for(const point of points){
      if(e.path===point.path&&e.kind===point.kind&&(!point.occurrence||point.occurrence===e.occurrence)&&!hit.includes(point))hit.push(point)
    }
  }
  if(last!==seq||phase==='paused'&&(!current?.paused||current.seq!==seq))throw Error('未收到本次暂停的运行端回执。')
  const history=events.length?[...state.events,...events].slice(-80):state.events
  return {...state,status:phase,active,current,expires,error:error||'',seq,hit,byPath,events:history,
    skipped:state.skipped+(skipped||0),pending:false}
}

// Reads wait for a batch, a pause, or a bounded heartbeat on the host.
// Serialise updates so a late read can never undo a successful step command.
function studioDebugDriver(api,graph,id,points,change,finish){
  let state={...studioDebugState(),active:true,id,status:'starting'},timer,closed=false,epoch=0,started=false,starting=false
  const update=patch=>{if(!closed){state={...state,...patch};change(state)}}
  const message=e=>String(e?.message||e)
  const stop=()=>api.debugControl(id,'stop',state.seq).catch(()=>{})
  function failure(e){
    if(closed)return
    clearTimeout(timer);epoch++
    stop()
    update({status:'failed',pending:false,active:false,expires:0,error:`${message(e)} 已请求停止，未确认退出时请检查本地进程。`})
    closed=true
  }
  async function read(token){
    if(closed||token!==epoch)return
    try{
      const reply=await api.debugRead(id,state.seq)
      if(closed||token!==epoch)return
      const next=studioDebugAdvance(state,reply,points)
      if(!next.active){
        if(reply.runId){
          if(reply.synthetic!==true||reply.entryId!==graph.id||reply.revision!==graph.revision)throw Error('实测记录与调试入口不匹配。')
          const record=await api.restoreMeasured(graph,reply.runId)
          if(closed||token!==epoch)return
          const paths=new Map()
          for(const m of record.modules)for(const name of m.aliases||[m.path])paths.set(name,m.id)
          next.hit=points.filter(point=>record.events.some(e=>e.moduleId===paths.get(point.path)&&e.kind===point.kind&&(!point.occurrence||point.occurrence===e.occurrence)))
          finish(record)
        }
        update(next);closed=true
        return
      }
      // A paused heartbeat carries no new data and should not disturb focus.
      if(next.status!==state.status||next.seq!==state.seq||state.pending)update(next)
      timer=setTimeout(()=>read(token),next.status==='paused'?8000:60)
    }catch(e){if(token===epoch)failure(e)}
  }
  async function control(action){
    if(closed||!state.active||state.status==='stopping'||(action!=='stop'&&(state.pending||state.status!=='paused')))return
    const token=++epoch
    clearTimeout(timer)
    update({pending:true,status:action==='stop'?'stopping':'running',expires:0})
    if(!started)return
    try{
      await api.debugControl(id,action,state.seq)
      if(!closed&&token===epoch){
        update({pending:false,status:action==='stop'?'stopping':'running',expires:0})
        read(token)
      }
    }catch(e){
      if(token!==epoch||closed)return
      if(action==='stop')return failure(e)
      // A source change can be detected while the process is paused. Wait
      // for the host to confirm termination instead of guessing its status.
      update({pending:true,status:'stopping',error:message(e)})
      try{await api.debugControl(id,'stop',state.seq);read(token)}catch{failure(e)}
    }
  }
  return {
    async start(ticket,trustPartial,stopOnEntry=false){
      if(closed||starting)throw Error('本次调试已失效。')
      starting=true
      update({})
      try{
        await api.debugStart(graph,id,ticket,trustPartial,points,stopOnEntry)
        started=true
        if(closed){await stop();return}
        if(state.status==='stopping')await api.debugControl(id,'stop',state.seq)
        read(epoch)
      }catch(e){
        if(!closed){update({active:false,status:'failed',pending:false,error:message(e)});closed=true;stop()}
        throw e
      }
    },
    control,
    dispose(){
      if(closed)return
      closed=true;epoch++;clearTimeout(timer)
      if(state.active)stop()
    }
  }
}

function useStudioDebug(React,api,graph,enabled,visible,locked,onPending,onStart,onFinish){
  const {useState,useRef,useEffect}=React
  const [points,setPoints]=useState([]),[selected,selectModule]=useState(null),[detailToken,focusDetail]=useState(0)
  const [preference,preferEntry]=useState(null),[preflightToken,requestCheck]=useState(0)
  const [state,show]=useState(studioDebugState),live=useRef(null)
  const scope=JSON.stringify([graph?.id,graph?.revision,graph?.drawing?.id,enabled])
  function dispose(){
    const current=live.current
    if(!current)return
    live.current=null;current.dispose();onPending(false)
  }
  useEffect(()=>{
    setPoints([]);show(studioDebugState());focusDetail(0);preferEntry(null);requestCheck(0)
    const leave=()=>live.current?.control('stop')
    window.addEventListener('pagehide',leave)
    return ()=>{
      window.removeEventListener('pagehide',leave);dispose()
    }
  },[scope])
  useEffect(()=>{if(!visible)live.current?.control('stop')},[visible])
  const dismiss=()=>{if(!live.current)show(studioDebugState())}
  const stopOnEntry=studioDebugStartAtEntry(points,preference)
  return {...state,locked:locked||state.active,breakpoints:points,selected,selectModule,detailToken,preflightToken,stopOnEntry,
    preferEntry(value){if(!live.current&&!locked)preferEntry(value)},
    enterDetail(){focusDetail(n=>n+1)},
    open(fromEntry){
      if(!enabled||live.current||locked)return
      dismiss();preferEntry(fromEntry);focusDetail(n=>n+1);requestCheck(n=>n+1)
    },
    setBreakpoints(next){
      if(live.current||locked||next.length>32)return
      dismiss();setPoints(next)
      if(next.length!==points.length)preferEntry(null)
    },
    async start(ticket,trustPartial){
      if(live.current||!graph||!enabled||!visible||document.hidden||locked||!api.modelPaneActive?.())throw Error('请在当前模型页面确认调试。')
      const id=Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('')
      const driver=studioDebugDriver(api,graph,id,points,next=>{
        if(live.current!==driver)return
        show(next)
        if(!next.active){live.current=null;onPending(false)}
      },record=>{if(live.current===driver)onFinish(record)})
      live.current=driver;onStart();onPending(true)
      await driver.start(ticket,trustPartial,stopOnEntry)
    },control:action=>live.current?.control(action),dismiss}
}


// Coordinates belong to a single frame. The editor reserves 26 px between
// cards, so the 10 px obstacle rims are disjoint even at a tight corner.
function studioManualRoutes(nodes, links, moved, port) {
  if (!moved.size) return links
  // Dragging one branch can move another wire's port on a stationary card.
  // Keep the original lane as a guide only for unaffected bypasses.
  const nearby=new Set(moved)
  for(const e of links)if(moved.has(e.a)||moved.has(e.b)){
    nearby.add(e.a);nearby.add(e.b)
  }
  for(const output of [false,true]){
    const affected=links.filter(e=>nearby.has(output?e.a:e.b))
    archOrderPorts(affected,output,affected.map(e=>moved.has(e.a)||moved.has(e.b)?{}:e))
  }
  const boxes = nodes.map(n => ({n, left:n.x-10, right:n.x+n.width+10,
    top:n.y-10, bottom:n.y+n.height+10}))
  const changed = boxes.filter(box => moved.has(box.n))
  const between = (v, a, b) => a < v && v < b
  const overlap = (a, b, lo, hi) => Math.min(a,b) < hi && Math.max(a,b) > lo
  const vertical = (box,x,y,end) => between(x,box.left,box.right) && overlap(y,end,box.top,box.bottom)
  const horizontal = (box,y,x,end) => between(y,box.top,box.bottom) && overlap(x,end,box.left,box.right)

  // Preserve the original automatic route unless a moved card covers it.
  function reroute(e) {
    if (moved.has(e.a) || moved.has(e.b) || !e.path) return true
    if(e.x1!==port(e.a,true,e.output)||e.x2!==port(e.b,false,e.input))return true
    let x=e.x1??port(e.a,true,e.output), y=e.a.y
    for (const [,axis,value] of e.path.matchAll(/([HV])(-?[\d.]+(?:e[+-]?\d+)?)/gi)) {
      if (axis==='H') {
        if (changed.some(b => horizontal(b,y,x,+value))) return true
        x=+value
      } else {
        if (changed.some(b => vertical(b,x,y,+value))) return true
        y=+value
      }
    }
    return false
  }

  // A horizontal approach may itself encounter a card in a staggered row.
  // Follow its nearer rim before resuming the approach on the same track.
  function approach(x,y,end) {
    if (x===end) return []
    const right=x<end, points=[]
    const walls=boxes.filter(b => horizontal(b,y,x,end))
    walls.sort((a,b) => right ? a.left-b.left : b.left-a.left)
    for (const b of walls) {
      const near=right?b.left:b.right, far=right?b.right:b.left
      const around=y-b.top<=b.bottom-y?b.top:b.bottom
      points.push([near,y],[near,around],[far,around],[far,y])
    }
    points.push([end,y])
    return points
  }

  // Find a vertical corridor across the whole span, not just the first card.
  // Project the inflated obstacles onto x. Either end of the interval covering
  // the preferred column is a valid detour, even for a reverse or feedback edge.
  function columns(x1,y1,x2,y2) {
    const walls=boxes.filter(b => overlap(y1,y2,b.top,b.bottom)).sort((a,b) => a.left-b.left)
    const mid=(x1+x2)/2
    let left=mid, right=mid
    for (const b of walls) if (between(right,b.left,b.right)) right=b.right
    for (let i=walls.length-1;i>=0;i--) {
      const b=walls[i]
      if (between(left,b.left,b.right)) left=b.left
    }
    return left===right?[mid]:[left,right]
  }

  const runs = new Map(), ids=new Map(nodes.map((n,i)=>[n,i]))
  function source(e) {
    const output=e.output??(e.a.outputs?.length===1?0:null)
    return output==null?null:`${ids.get(e.a)}/${output}`
  }
  // Parallel turns to the right should start with the rightmost wire, and
  // vice versa. Allocate heights in that order without reordering the links.
  const channels=new Map(),turns=new Map(),pending=links.filter(reroute)
  for(const e of pending){
    const start=e.a.y-12,end=e.b.y+e.b.height+12
    const from=port(e.a,true,e.output),to=port(e.b,false,e.input)
    if(start<=end||from===to)continue
    const key=`${start}/${end}`
    if(!channels.has(key))channels.set(key,[])
    channels.get(key).push({e,from,to,start,end})
  }
  for(const group of channels.values()){
    if(group.length<2||group.length>120)continue
    group.sort((a,b)=>(a.from<a.to)-(b.from<b.to)||(a.from<a.to?b.from-a.from:a.from-b.from))
    const tracks=[]
    for(const {e,from,to} of group){
      let track=0
      const origin=source(e)
      for(const prior of tracks)if((!origin||origin!==prior.origin||!!e.conditional!==prior.conditional)&&
        overlap(from,to,prior.left,prior.right))track=Math.max(track,prior.track+1)
      tracks.push({e,track,origin,conditional:!!e.conditional,left:Math.min(from,to),right:Math.max(from,to)})
    }
    const last=Math.max(...tracks.map(t=>t.track)),{start,end}=group[0]
    if(last)for(const {e,track} of tracks)turns.set(e,start-(start-end)*track/last)
  }
  function route(e) {
    const x1=port(e.a,true,e.output), x2=port(e.b,false,e.input)
    const start=e.a.y, end=e.b.y+e.b.height+3
    const top=start-12, bottom=end+9
    let points
    if (top>=bottom) {
      const mid=(top+bottom)/2, origin=source(e)
      // Reserve separate turns for independent signals between the same rows.
      for (const y of new Set([turns.get(e)??mid,mid,top,bottom])) {
        if (runs.get(y)?.some(r=>(!origin || r.origin!==origin || r.conditional!==!!e.conditional) && overlap(x1,x2,r.left,r.right))) continue
        if (boxes.some(b=>vertical(b,x1,top,y)||horizontal(b,y,x1,x2)||vertical(b,x2,y,bottom))) continue
        if (!runs.has(y)) runs.set(y,[])
        runs.get(y).push({origin,conditional:!!e.conditional,left:Math.min(x1,x2),right:Math.max(x1,x2)})
        points=x1===x2?[]:[[x1,y],[x2,y]]
        break
      }
    }
    if (!points) {
      let cost=Infinity
      for (const x of columns(x1,top,x2,bottom)) {
        const path=[[x1,top],...approach(x1,top,x),[x,bottom],...approach(x,bottom,x2)]
        let length=0
        for (let i=1;i<path.length;i++) length+=Math.abs(path[i][0]-path[i-1][0])+Math.abs(path[i][1]-path[i-1][1])
        if (length<cost) { cost=length; points=path }
      }
    }
    let path=`M${x1} ${start}`, x=x1, y=start
    for (const [nx,ny] of points) {
      if (nx!==x) path+=`H${nx}`
      if (ny!==y) path+=`V${ny}`
      x=nx; y=ny
    }
    const {forks,lane,track,endTrack,...rest}=e
    return {...rest,x1,x2,path:path+`V${end}`}
  }

  const affected=new Set(),rerouted=new Set(pending)
  const result=links.map(e=>{
    if (!rerouted.has(e)) return e
    const origin=source(e)
    if (origin) affected.add(origin)
    return route(e)
  })
  // A dot may have belonged to a sibling which used to share a trunk. Mark
  // only genuine divergences on the first stem or its first horizontal run.
  const groups=new Map()
  for (const [i,e] of result.entries()) {
    const origin=source(e)
    if (!affected.has(origin)) continue
    if (e.forks) { const {forks,...rest}=e; result[i]=rest }
    const turn=/^M[^HV]+V([^HV]+)(?:H([^HV]+))?/.exec(e.path)
    if (!turn) continue
    const y=+turn[1]
    const key=`${origin}/${!!e.conditional}`
    if (!groups.has(key)) groups.set(key,{limit:y,turns:new Map()})
    const group=groups.get(key)
    group.limit=Math.min(group.limit,y)
    if (!turn[2] || +turn[2]===e.x1) continue
    if (!group.turns.has(y)) group.turns.set(y,new Map([[e.x1,i]]))
    group.turns.get(y).set(+turn[2],i)
  }
  for (const {limit,turns} of groups.values()) for (const [y,xs] of turns) {
    const forks=[...xs.keys()].sort((a,b)=>a-b).slice(1,-1)
    const stem=xs.keys().next().value
    if (limit<y && !forks.includes(stem)) forks.push(stem)
    for (const x of forks) {
      const i=xs.get(x), edge=result[i]
      result[i]={...edge,forks:[...edge.forks||[],{x,y}]}
    }
  }
  return result
}


// The same input number can occur in every expanded frame. Call ids, unlike
// module paths, also distinguish repeated invocations in a replay.
function studioNodeKey(node){
  return node.field ? `${node.field}:${node.call.id}:${node.port}` : `call:${node.id}`
}

// Stable across sessions. Only a fingerprint of the source/record and the
// visible scope is stored, never project paths or tensor contents.
function studioLayoutKey(record,graph,scope,opened){
  const project=record.projectId||graph?.projectId,model=record.runId||graph?.id
  const files=record.source?.files||graph?.files
  const version=record.static && files && Object.keys(files).length ? Object.entries(files).sort():
    record.static?graph?.revision:record.source?.codeDigest||model
  if(!project||!model||!version)return ''
  const text=JSON.stringify([project,!!record.static,model,version,scope,[...opened].sort()])
  let a=2166136261,b=5381
  for(let i=0;i<text.length;i++){
    a=Math.imul(a^text.charCodeAt(i),16777619)
    b=Math.imul(b,33)^text.charCodeAt(i)
  }
  return `${(a>>>0).toString(16)}-${(b>>>0).toString(16)}`
}

const layoutStore='dlstudio:arrangements:1'
const validDelta=v=>Number.isFinite(v)&&Math.abs(v)<=1000000
function storedLayouts(storage){
  const value=storage?.getItem(layoutStore)
  if(!value||value.length>524288)return []
  const rows=JSON.parse(value)
  return Array.isArray(rows)?rows.filter(row=>Array.isArray(row)&&typeof row[0]==='string'&&Array.isArray(row[1])).slice(0,24):[]
}
function readStudioLayout(storage,key){
  try{
    const points=key&&storedLayouts(storage).find(([id])=>id===key)?.[1]
    if(points&&points.length<=4096&&points.every(row=>Array.isArray(row)&&row.length===2&&
      /^(?:call:\d+|(?:inputs|outputs):\d+:\d+)$/.test(row[0])&&Array.isArray(row[1])&&row[1].length===2&&row[1].every(validDelta)))return new Map(points)
  }catch{}
  return new Map()
}
function saveStudioLayout(storage,key,points){
  if(!key||!storage||points.size>4096)return false
  try{
    let rows=[]
    try{rows=storedLayouts(storage).filter(([id])=>id!==key)}catch{}
    if(points.size)rows.unshift([key,[...points]])
    rows=rows.slice(0,24)
    while(rows.length>1&&JSON.stringify(rows).length>524288)rows.pop()
    if(rows.length)storage.setItem(layoutStore,JSON.stringify(rows))
    else storage.removeItem(layoutStore)
    return true
  }catch{return false}
}

function layoutBounds(nodes,links){
  let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity
  for(const n of nodes){
    left=Math.min(left,n.x);right=Math.max(right,n.x+n.width)
    top=Math.min(top,n.y);bottom=Math.max(bottom,n.y+n.height)
  }
  for(const edge of links)for(const [,axis,text] of edge.path.matchAll(/([HV])(-?[\d.]+(?:e[+-]?\d+)?)/gi)){
    const value=Number(text)
    if(axis==='H'){left=Math.min(left,value);right=Math.max(right,value)}
    else {top=Math.min(top,value);bottom=Math.max(bottom,value)}
  }
  return {left,top,right,bottom}
}

// Apply changes to a copy of the automatic scene. The local origin stays put
// even when an expanded frame grows to its left or above its header.
function studioArrangeScene(base,points,port){
  const positions=new Map(),entries=new Map()
  let collision=false
  function layout(group,root){
    if(group.attention)return group
    const moved=new Set(),copies=new Map()
    for(const original of group.nodes){
      const delta=points.get(studioNodeKey(original))
      const inside=original.inside && layout(original.inside,false)
      const node={...original,inside}
      if(delta){node.x+=delta[0];node.y+=delta[1]}
      if(inside&&inside!==original.inside){
        node.x+=inside.left;node.y+=inside.top
        node.width+=inside.width-original.inside.width
        node.height+=inside.height-original.inside.height
      }
      if(node.x!==original.x||node.y!==original.y||node.width!==original.width||node.height!==original.height)moved.add(node)
      copies.set(original,node)
    }
    const nodes=[...copies.values()]
    for(const a of moved)if(nodes.some(b=>b!==a && a.x<b.x+b.width+25.999 && b.x<a.x+a.width+25.999 &&
        a.y<b.y+b.height+25.999 && b.y<a.y+a.height+25.999)) {collision=true;break}
    let links=group.links.map(e=>({...e,a:copies.get(e.a),b:copies.get(e.b)}))
    if(moved.size)links=studioManualRoutes(nodes,links,moved,port)
    if(!moved.size)return {...group,nodes,links,left:0,top:0}
    let {left,top,right,bottom}=layoutBounds(nodes,links)
    if(!root){
      left=Math.min(0,left);top=Math.min(0,top)
      right=Math.max(group.width,right);bottom=Math.max(group.height,bottom)
    }
    return {...group,nodes,links,left,top,width:right-left,height:bottom-top}
  }
  const scene=points.size?layout(base,true):base
  function index(group,x,y){
    if(group.attention)return
    for(const node of group.nodes){
      entries.set(studioNodeKey(node),{node,group,x,y})
      if(!node.field)positions.set(node.id,{x:x+node.x+node.width/2,y:y+node.y+(node.inside?node.header:node.height)/2,node})
      if(node.inside)index(node.inside,x+node.x+(node.width-node.inside.width)/2-(node.inside.left||0),
        y+node.y+node.header+4-(node.inside.top||0))
    }
  }
  index(scene,0,0)
  return {...scene,positions,entries,collision}
}

// Manual paths have no ranks or channel numbers. Compare the final ink in
// each frame, ignoring joins on a shared port. Run only on explicit tidy.
function studioLayoutConflicts(scene){
  let crossings=0,contacts=0,budget=1_000_000
  function frame(group){
    if(group.attention)return
    const lines=[],cuts=new Set(),touches=new Set()
    for(const e of group.links){
      let x=e.x1,y=e.a.y
      for(const [,axis,value] of e.path.matchAll(/([HV])(-?[\d.]+(?:e[+-]?\d+)?)/gi)){
        const u=axis==='H'?+value:x,v=axis==='V'?+value:y
        if(x===u&&y===v)continue
        // A zero-length turn in SVG can split a straight crossing in two.
        const last=lines.at(-1)
        if(last?.e===e&&last.axis===axis){
          last.x0=Math.min(last.x0,u);last.x1=Math.max(last.x1,u)
          last.y0=Math.min(last.y0,v);last.y1=Math.max(last.y1,v)
        }else lines.push({e,axis,x0:Math.min(x,u),x1:Math.max(x,u),y0:Math.min(y,v),y1:Math.max(y,v)})
        x=u;y=v
      }
    }
    lines.sort((a,b)=>a.x0-b.x0)
    for(let i=0;i<lines.length;i++){
      const a=lines[i],e=a.e
      for(let j=i+1;j<lines.length&&lines[j].x0<=a.x1;j++){
        if(--budget<0)return
        const b=lines[j],f=b.e
        if(e===f||b.y0>a.y1||b.y1<a.y0)continue
        if(e.a===f.a&&e.output===f.output&&(e.output!=null||e.a.outputs?.length===1))continue
        const x=b.x0,y=Math.max(a.y0,b.y0)
        if(e.b===f.b&&e.input===f.input&&x===e.x2&&x===f.x2)continue
        const h=a.axis==='H'?a:b,v=h===a?b:a
        const proper=a.axis!==b.axis&&x>h.x0&&x<h.x1&&y>v.y0&&y<v.y1
        const conflicts=proper?cuts:touches
        conflicts.add(`${x}/${y}`)
      }
    }
    crossings+=cuts.size;contacts+=touches.size
    for(const n of group.nodes)if(n.inside&&budget>=0)frame(n.inside)
  }
  frame(scene)
  return budget<0?null:{crossings,contacts}
}

function studioPreferManual(current,base){
  if(current.collision)return false
  const auto=studioLayoutConflicts(base)
  if(!auto)return null
  if(!auto.crossings&&!auto.contacts)return false
  const manual=studioLayoutConflicts(current)
  if(!manual)return null
  return manual.crossings<auto.crossings || manual.crossings===auto.crossings&&manual.contacts<auto.contacts
}

function layoutShift(result,node,dx,dy){
  const key=studioNodeKey(node),[x,y]=result.get(key)||[0,0]
  const offset=[x+dx,y+dy]
  if(!offset.every(validDelta))return
  if(offset.every(v=>Math.abs(v)<.001))result.delete(key)
  else result.set(key,offset)
}

// The threshold is in screen pixels. Compare like anchors, so a nearby
// centreline cannot accidentally snap to the edge of a narrow label.
function shiftStudioNodes(scene,points,keys,dx,dy,zoom,snap=true){
  const selected=keys.map(key=>scene.entries.get(key)),first=selected[0]
  if(!first||selected.some(item=>item?.group!==first.group))return null
  const members=new Set(selected.map(item=>item.node)),result=new Map(points),guides=[]
  function adjust(axis,size,distance){
    const low=Math.min(...selected.map(({node})=>node[axis]))
    const high=Math.max(...selected.map(({node})=>node[axis]+node[size]))
    let offset=0,guide,best=Math.min(48,6/zoom)
    for(const n of first.group.nodes)if(!members.has(n))for(const factor of [0,.5,1]){
      const to=n[axis]+n[size]*factor
      const diff=to-(low+(high-low)*factor+distance)
      if(Math.abs(diff)<best){best=Math.abs(diff);offset=diff;guide=to+first[axis]}
    }
    if(guide!=null)guides.push({axis,value:guide})
    return distance+offset
  }
  if(snap){dx=adjust('x','width',dx);dy=adjust('y','height',dy)}
  for(const node of members)layoutShift(result,node,dx,dy)
  return {points:result,guides}
}

function alignStudioNodes(scene,points,keys,mode){
  const items=keys.map(key=>scene.entries.get(key))
  if(!items[0]||items.some(item=>item?.group!==items[0].group))return null
  const nodes=items.map(item=>item.node),result=new Map(points)
  const spread=mode==='spaceX'||mode==='spaceY'
  if(nodes.length<(spread?3:2))return null
  const horizontal=['left','centerX','right','spaceX'].includes(mode)
  const axis=horizontal?'x':'y',size=horizontal?'width':'height'
  const min=Math.min(...nodes.map(n=>n[axis])),max=Math.max(...nodes.map(n=>n[axis]+n[size]))
  const factor={left:0,top:0,centerX:.5,centerY:.5,right:1,bottom:1}[mode]
  if(!spread&&factor==null)return null
  const gap=Math.max(26,(max-min-nodes.reduce((sum,n)=>sum+n[size],0))/(nodes.length-1))
  let cursor=min
  for(const n of nodes.sort((a,b)=>a[axis]-b[axis])){
    const delta=(spread?cursor:min+factor*(max-min-n[size]))-n[axis]
    layoutShift(result,n,horizontal?delta:0,horizontal?0:delta)
    cursor+=n[size]+gap
  }
  return result
}


function studioLayoutSelection(scene,keys,key,extend){
  const item=scene.entries.get(key)
  if(!item)return []
  if(!extend||scene.entries.get(keys[0])?.group!==item.group)return [key]
  return keys.includes(key)?keys.filter(k=>k!==key):[...keys,key]
}

function studioSameOffsets(a,b){
  if(a.size!==b.size)return false
  for(const [key,[x,y]] of a){
    const point=b.get(key)
    if(!point||Math.abs(x-point[0])>.001||Math.abs(y-point[1])>.001)return false
  }
  return true
}

// One edit is a whole gesture, not each intermediate pointer position.
function studioLayoutChange(state,points,action='edit'){
  const {past,future}=state
  if(action==='undo')return past.length?{points:past.at(-1),past:past.slice(0,-1),future:[...future,state.points]}:state
  if(action==='redo')return future.length?{points:future.at(-1),past:[...past,state.points],future:future.slice(0,-1)}:state
  if(studioSameOffsets(state.points,points))return state
  return {points,past:[...past.slice(-19),state.points],future:[]}
}

function useStudioArrangement(React,{base,record,graph,scopeId,opened,active,view,move,fit,clear,port,t,pauseId}){
  const {useMemo,useState,useRef,useLayoutEffect,createElement:h}=React
  const storage=useMemo(()=>{try{return globalThis.localStorage}catch{}},[])
  const key=useMemo(()=>studioLayoutKey(record,graph,scopeId,opened),[record,graph,scopeId,opened])
  const initial=useMemo(()=>{
    let points=readStudioLayout(storage,key)
    let scene=studioArrangeScene(base,points,port)
    // A formerly visible control may have moved to the parameter list.
    // Keep independent edits to the tensor cards that still exist.
    for(const id of points.keys())if(!scene.entries.has(id))points.delete(id)
    if(scene.collision){
      points=new Map();scene=studioArrangeScene(base,points,port)
    }
    return {base,scene,history:{points,past:[],future:[]},keys:[],message:''}
  },[base,key,storage])
  const [edited,update]=useState(null),[preview,render]=useState(null)
  const [multi,setMulti]=useState(false)
  const state=edited?.base===base?edited:initial
  const {keys,history}=state
  const current=preview?.base===base?preview:null
  const scene=current?.scene||state.scene
  const gesture=useRef(null),suppress=useRef(false)
  function cancel(){
    const g=gesture.current
    if(g?.frame)cancelAnimationFrame(g.frame)
    gesture.current=null
    render(null)
    if(g?.target?.hasPointerCapture(g.id))g.target.releasePointerCapture(g.id)
  }
  useLayoutEffect(()=>{
    cancel()
    setMulti(false)
    if(pauseId!=null||!active)update(previous=>previous&&{...previous,keys:[],message:''})
    const blur=()=>cancel()
    window.addEventListener('blur',blur)
    return ()=>{
      window.removeEventListener('blur',blur)
      if(gesture.current?.frame)cancelAnimationFrame(gesture.current.frame)
    }
  },[base,active,pauseId])
  useLayoutEffect(()=>{
    if(!state.message)return
    const timer=setTimeout(()=>update(previous=>previous===state?{...state,message:''}:previous),3500)
    return ()=>clearTimeout(timer)
  },[state])
  function message(text){update({...state,message:t(text)})}
  function commit(points,action='edit',selection=keys,candidate){
    const next=studioLayoutChange(history,points,action)
    if(next===history&&(action==='undo'||action==='redo'))return
    const layout=next===history?state.scene:candidate||studioArrangeScene(base,next.points,port)
    if(layout.collision){message('位置太近，请给卡片和连线留出间距。');return}
    const saved=next===history&&action!=='tidy'||saveStudioLayout(storage,key,next.points)
    const note=!saved?'本机存储不可用，布局仅在本次视图保留。':action==='tidy'?'已自动整理':
      action==='undo'?'已撤销':action==='redo'?'已重做':''
    update({base,scene:layout,history:next,keys:selection,message:t(note)})
    if(action!=='edit')fit(true,layout)
  }
  function tidy(){
    cancel();setMulti(false)
    const keep=history.points.size?studioPreferManual(state.scene,base):false
    if(keep!==false){
      update({...state,keys:[],message:t(keep?'当前布局的连线冲突更少，已保留。':'连线过多，无法完整比较，已保留手动布局。')})
      fit(true,state.scene)
      return
    }
    commit(new Map(),'tidy',[])
  }
  function align(mode){
    const points=alignStudioNodes(state.scene,history.points,keys,mode)
    if(points)commit(points)
  }
  function handleDown(e){
    if(e.button!==0||e.isPrimary===false||gesture.current)return
    suppress.current=false
    const target=e.target.closest('[role=button]'),id=e.pointerId
    const node=target?.getAttribute('data-arrange')
    if(target&&!node){
      setMulti(false);update({...state,keys:[],message:''});return
    }
    if(!node){
      clear();update({...state,keys:[],message:''})
      e.currentTarget.setPointerCapture(id)
      gesture.current={id,target:e.currentTarget,pan:true,x:e.clientX-view.x,y:e.clientY-view.y}
      return
    }
    const selection=keys.includes(node)?keys:studioLayoutSelection(state.scene,keys,node,multi||e.shiftKey)
    target.setPointerCapture(id)
    gesture.current={id,target,x:e.clientX,y:e.clientY,z:view.z,selection}
  }
  function sample(g){
    const shifted=shiftStudioNodes(state.scene,history.points,g.selection,g.dx/g.z,g.dy/g.z,g.z,!g.alt)
    if(!shifted)return null
    return {base,...shifted,keys:g.selection,scene:studioArrangeScene(base,shifted.points,port)}
  }
  function handleMove(e){
    const g=gesture.current
    if(!g||g.id!==e.pointerId)return
    if(g.pan){move(v=>({...v,x:e.clientX-g.x,y:e.clientY-g.y}));return}
    g.dx=e.clientX-g.x;g.dy=e.clientY-g.y;g.alt=e.altKey
    if(!g.dragging){
      if(Math.hypot(g.dx,g.dy)<4)return
      g.dragging=true;suppress.current=true;clear()
    }
    if(!g.frame)g.frame=requestAnimationFrame(()=>{
      g.frame=null
      if(gesture.current===g)render(sample(g))
    })
  }
  function handleUp(e){
    const g=gesture.current
    if(!g||g.id!==e.pointerId)return
    if(!g.pan&&g.dragging){
      g.dx=e.clientX-g.x;g.dy=e.clientY-g.y;g.alt=e.altKey
      const last=sample(g)
      if(last)commit(last.points,'edit',g.selection,last.scene)
    }
    cancel()
  }
  function choose(e,node,extend){
    const selection=studioLayoutSelection(state.scene,keys,node,extend)
    const crossed=extend&&keys.length&&state.scene.entries.get(keys[0])?.group!==state.scene.entries.get(node)?.group
    update({...state,keys:selection,message:crossed?t('仅可对齐同一容器的节点，已切换选区。'):''})
    if(extend){e.preventDefault();e.stopPropagation();clear()}
  }
  function handleClick(e){
    if(suppress.current&&e.detail!==0){
      suppress.current=false;e.stopPropagation();e.preventDefault();return
    }
    const node=e.target.closest('[data-arrange]')?.getAttribute('data-arrange')
    if(node)choose(e,node,multi||e.shiftKey)
  }
  function handleKey(e){
    if(e.key==='Escape'){
      cancel();setMulti(false);update({...state,keys:[],message:''});clear();return
    }
    if(gesture.current)return
    if((e.ctrlKey||e.metaKey)&&!e.altKey&&['z','y'].includes(e.key.toLowerCase())){
      const redo=e.shiftKey||e.key.toLowerCase()==='y'
      e.preventDefault();e.stopPropagation();commit(null,redo?'redo':'undo');return
    }
    const node=e.target.closest('[data-arrange]')?.getAttribute('data-arrange')
    if(!node)return
    if((multi||e.shiftKey)&&['Enter',' '].includes(e.key)){choose(e,node,true);return}
    if(!e.shiftKey)return
    const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key]
    if(!delta)return
    const selection=keys.includes(node)?keys:[node],step=e.altKey?1:10
    e.preventDefault();e.stopPropagation()
    const shifted=shiftStudioNodes(scene,history.points,selection,delta[0]*step,delta[1]*step,view.z,false)
    if(shifted)commit(shifted.points,'edit',selection)
  }
  const lost=e=>{if(gesture.current?.id===e.pointerId)cancel()}
  const props={onPointerDown:handleDown,onPointerMove:handleMove,onPointerUp:handleUp,onPointerCancel:lost,
    onLostPointerCapture:lost,onClickCapture:handleClick,'data-dragging':!!current}
  const selected=current?.keys||keys
  const overlay=h('g',{className:'arch-arrangement',pointerEvents:'none','aria-hidden':true,'data-conflict':scene.collision},
    selected.map(id=>{
      const entry=scene.entries.get(id)
      if(!entry)return null
      const {node,x,y}=entry,pad=4/view.z
      return h('rect',{key:id,x:x+node.x-pad,y:y+node.y-pad,width:node.width+pad*2,height:node.height+pad*2,rx:node.field?24:13})
    }),current?.guides.map(({axis,value})=>h('line',{key:axis,...axis==='x'?
      {x1:value,x2:value,y1:scene.top||0,y2:(scene.top||0)+scene.height}:
      {x1:scene.left||0,x2:(scene.left||0)+scene.width,y1:value,y2:value}})))
  const hint=t('拖动模块或输入输出框，Shift 多选同组节点，Alt 暂停吸附')
  const tools=h(React.Fragment,null,
    h('button',{type:'button','aria-pressed':multi,className:'arch-multi',title:hint,onClick:()=>{
      setMulti(!multi);clear();update({...state,keys:multi?[]:keys,message:multi?'':t('点选同一容器的节点，再选择对齐方式。')})
    }},t('多选')),
    h('select',{className:'arch-align',value:'',disabled:keys.length<2,title:hint,'aria-label':t('对齐与等距分布'),onChange:e=>align(e.target.value)},
      h('option',{value:'',disabled:true},keys.length>1?`${t('对齐')} (${keys.length})`:t('对齐')),
      ...[['left','左对齐'],['centerX','水平居中'],['right','右对齐'],['top','顶对齐'],['centerY','垂直居中'],['bottom','底对齐'],['spaceX','水平等距'],['spaceY','垂直等距']]
        .map(([id,label])=>h('option',{key:id,value:id,disabled:id.startsWith('space')&&keys.length<3},t(label)))),
    h('button',{type:'button',onClick:tidy,title:t('优先减少连线交叉，保留冲突更少的手动布局，可撤销')},t('自动整理')),
    h('button',{type:'button',onClick:()=>commit(null,'undo'),disabled:!history.past.length,title:t('撤销布局调整 (Ctrl+Z)')},t('撤销')),
    history.future.length>0&&h('button',{type:'button',onClick:()=>commit(null,'redo'),title:t('重做布局调整 (Ctrl+Y)')},t('重做')))
  const feedback=current?(scene.collision?t('位置太近，松开将还原'):t('松开落位 · Alt 暂停吸附 · Esc 取消')):state.message
  return {scene,props,overlay,tools,hint,gesture,feedback,handleKey}
}


// Keep a query local to the supplied source snapshot. A budget failure discards
// the unfinished file, since a later binding could still shadow an earlier one.
const dlsSymbolLimits = { files: 32, chars: 524288, lines: 50000, tokens: 100000, matches: 300, definitions: 64 }

function dlsSymbolScope(parent, type, indent) {
  return { parent, type, indent, names: new Map(), blocked: new Set() }
}

function dlsBind(scope, token, kind) {
  if (!token?.id) return
  token.kind = kind
  token.scope = scope
  if (!scope.names.has(token.name)) scope.names.set(token.name, [])
  scope.names.get(token.name).push(token)
}

function dlsLexical(token) {
  for (let s = token.scope; s; s = s.parent) {
    if (s !== token.scope && s.type === 'class') continue
    if (s.star || s.blocked.has(token.name)) return
    const group = s.names.get(token.name)
    if (group) return group
  }
}

function dlsReceiver(token) {
  if (token?.owner !== undefined || !['self', 'cls'].includes(token?.name)) return
  const group = dlsLexical(token)
  if (group?.length === 1) return group[0].receiver
}

function dlsParseImports(tokens, scope, file) {
  const at = tokens.findIndex(t => t.name === 'import')
  if (at < 0) return
  for (const t of tokens) t.skip = true
  const path = tokens.slice(1, at).map(t => t.name).join('')
  const dots = path.match(/^\.+/)?.[0].length || 0
  const dirs = file.replaceAll('\\', '/').split('/')
  const prefix = dots ? dirs.slice(0, -dots) : []
  const invalid = dots >= dirs.length
  const base = [...prefix, path.slice(dots)].filter(Boolean).join('.')
  const items = tokens.slice(at + 1).filter(t => !['(', ')'].includes(t.name))
  for (let i = 0; i < items.length;) {
    const start = items[i++]
    if (start.name === '*') { scope.star = true; return }
    if (!start.id) return
    let module = start.name
    while (items[i]?.name === '.' && items[i + 1]?.id) {
      module += '.' + items[i + 1].name
      i += 2
    }
    const alias = items[i]?.name === 'as' ? items[++i] : null
    if (alias) i++
    const local = alias || start
    if (invalid) { scope.blocked.add(local.name); return }
    dlsBind(scope, local, '导入')
    local.imported = at ? { module: base, member: start.name } : { module, plain: !alias }
    local.skip = false
    if (at && alias) { start.alias = local; start.skip = false }
    if (items[i++]?.name !== ',') break
  }
}

function dlsSymbolStatement(tokens, stack, indent, file, writes, inline = false) {
  while (stack.length > 1 && stack.at(-1).indent >= indent) stack.pop()
  const scope = stack.at(-1)
  for (const t of tokens) t.scope = scope
  if (tokens[0].name === 'async') tokens = tokens.slice(1)
  const first = tokens[0]?.name
  if (first === 'import' || first === 'from') return dlsParseImports(tokens, scope, file)
  if (!inline && ['if','elif','else','while','for','with','try','except','finally'].includes(first)) {
    const colon = tokens.findIndex(t => !t.depth && t.name === ':')
    if (colon >= 0 && colon + 1 < tokens.length) {
      dlsSymbolStatement(tokens.slice(0, colon), stack, indent, file, writes, true)
      dlsSymbolStatement(tokens.slice(colon + 1), stack, indent, file, writes, true)
      return
    }
  }
  if (first === 'global' || first === 'nonlocal' || first === 'del') {
    for (const t of tokens) if (t.id) scope.blocked.add(t.name)
    return
  }
  // These introduce implicit scopes or captures we cannot model safely.
  if (tokens.some(t => t.name === 'lambda' || (t.name === 'for' && t.depth))) {
    for (const t of tokens) t.skip = true
  }
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]
    if (!t.id) continue
    if (tokens[i - 1]?.name === '.') t.owner = tokens[i - 2] || null
    if (tokens[i + 1]?.name === '=' && tokens[i + 2]?.name !== '=' && t.depth) t.skip = true
    if (tokens[i + 1]?.name === ':' && tokens[i + 2]?.name === '=') scope.blocked.add(t.name)
  }
  if (!inline && (first === 'def' || first === 'class')) {
    const cls = first === 'class', method = scope.type === 'class'
    const name = tokens[1]
    if (!name?.id) return
    dlsBind(scope, name, cls ? '类' : method ? '方法' : '函数')
    const body = name.body = dlsSymbolScope(scope, first, indent)
    const colon = tokens.findIndex(t => !t.depth && t.name === ':')
    if (colon < 0) return
    if (!cls) {
      let param = false, initial = true
      for (const t of tokens.slice(2, colon)) {
        if (t.name === ')' && t.depth === 1) break
        if (t.name === '(' && !t.depth) param = true
        if (t.depth !== 1) continue
        if (t.name === ',') param = true
        else if (param && t.id) {
          dlsBind(body, t, '形参')
          t.skip = false
          if (initial && method) t.receiver = scope
          initial = param = false
        }
      }
    }
    stack.push(body)
    if (colon + 1 < tokens.length) dlsSymbolStatement(tokens.slice(colon + 1), stack, indent + 1, file, writes, true)
    return
  }
  // Only bare names, flat unpacking, and explicit receiver writes are bindings.
  let start = first === 'for' ? 1 : 0
  for (let i = start; i < tokens.length; i++) {
    const t = tokens[i]
    if (t.depth) continue
    if (t.name === 'as' && ['with', 'except'].includes(first)) dlsBind(scope, tokens[i + 1], '赋值')
    const annotation = t.name === ':' && tokens[start]?.id
    if (!annotation && !(first === 'for' && t.name === 'in') &&
        !(t.name === '=' && tokens[i + 1]?.name !== '=' && !['=', '!', '<', '>', ':'].includes(tokens[i - 1]?.name))) continue
    const augmented = ['+', '-', '*', '/', '%', '|', '&', '^', '@'].includes(tokens[i - 1]?.name)
    const target = tokens.slice(start, augmented ? i - 1 : i)
    if (target.length === 3 && target[1].name === '.' && target[2].id) writes.push(target[2])
    else if (target.every((v, j) => j % 2 ? v.name === ',' : v.id)) {
      for (const v of target) dlsBind(scope, v, '赋值')
    }
    if (annotation || first === 'for') break
    start = i + 1
  }
}

function dlsScanSymbols(doc, budget, matches, name) {
  const root = dlsSymbolScope(null, 'module', -1), stack = [root], writes = []
  let quote = '', indent = 0, depth = 0, tokens = []
  for (let line = doc.first; line <= doc.last; line++) {
    const text = doc.line(line)
    if (text.length > 16384) return
    if (!tokens.length) indent = text.match(/^[ \t]*/)[0].replaceAll('\t', '        ').length
    const result = dlsPythonLine(text, quote, true, true)
    quote = result.quote
    for (const part of result.parts) {
      if (part.kind === 'comment' || !part.text.trim()) continue
      if (--budget.tokens < 0 || tokens.length >= 2048 || stack.length > 48) return
      const word = part.kind === 'string' ? '"' : part.text
      if (word === ';' && !depth) {
        if (tokens.length) dlsSymbolStatement(tokens, stack, indent, doc.file, writes)
        // A one-line function or class suite continues past semicolons.
        indent = Math.max(indent, stack.at(-1).indent + 1)
        tokens = []
        continue
      }
      const id = dlsIsSymbol(part)
      const token = { file: doc.file, line, column: part.column, name: word, depth, id }
      tokens.push(token)
      if (id && word === name) matches.push(token)
      if (['(', '[', '{'].includes(word)) depth++
      if ([')', ']', '}'].includes(word)) depth--
    }
    if (tokens.at(-1)?.name === '\\') { tokens.pop(); continue }
    if (!depth && !quote && tokens.length) {
      dlsSymbolStatement(tokens, stack, indent, doc.file, writes)
      tokens = []
    }
  }
  for (const t of writes) {
    const cls = dlsReceiver(t.owner)
    if (cls) dlsBind(cls, t, '属性')
    else t.skip = true
  }
  return root
}

// Follow only explicit imports and named classes. No inference from calls,
// spelling similarities, or the presence of a lone same-name symbol elsewhere.
function dlsResolveSymbol(t, modules, hops = 0) {
  if (!t || t.skip || !t.id || hops > 12) return
  if (t.alias) t = t.alias
  let group
  if (t.owner !== undefined) {
    let owner = t.owner, path = []
    while (owner?.owner && path.length < 12) { path.unshift(owner.name); owner = owner.owner }
    const local = owner?.id && !owner.owner && dlsLexical(owner)
    const ref = local?.length === 1 && local[0].imported
    if (ref && !ref.member && ref.plain && [owner.name, ...path].join('.') === ref.module) {
      group = modules.get(ref.module)?.names.get(t.name)
    } else {
      let source = dlsReceiver(t.owner)
      if (!source) {
        const base = dlsResolveSymbol(t.owner, modules, hops + 1)
        if (base?.length === 1 && base[0].kind === '类') source = base[0].body
        else if (base?.type === 'module') source = base
      }
      group = source?.names.get(t.name)
    }
  } else group = dlsLexical(t)
  if (group?.length !== 1 || !group[0].imported) return group
  const { module, member, plain } = group[0].imported
  const source = modules.get(module)
  if (!member) return plain && module.includes('.') ? undefined : source
  if (source === null || source?.star || source?.blocked.has(member)) return
  const defs = source?.names.get(member)
  if (defs?.length === 1 && defs[0].imported) return dlsResolveSymbol(defs[0], modules, hops + 1)
  return defs || modules.get(module + '.' + member)
}

function dlsLookupSymbols(docs, hit) {
  const limit = dlsSymbolLimits, modules = new Map(), found = []
  const budget = { ...limit }
  let truncated = docs.length > limit.files
  const current = docs.find(d => d.file === hit.file)
  if (!current) return { definitions: [], matches: [], truncated }
  for (const doc of [current, ...docs.slice(0, limit.files).filter(d => d !== current)].slice(0, limit.files)) {
    const lines = doc.last - doc.first + 1
    if (doc.first !== 1 || doc.text.length > budget.chars || lines > budget.lines) { truncated = true; continue }
    budget.chars -= doc.text.length
    budget.lines -= lines
    const before = found.length
    const root = dlsScanSymbols(doc, budget, found, hit.name)
    if (!root) { truncated = true; found.length = before; continue }
    const key = doc.file.replaceAll('\\', '/').replace(/\.py$/, '').replace(/\/__init__$/, '').replaceAll('/', '.')
    modules.set(key, modules.has(key) ? null : root)
  }
  const selected = found.find(t => t.file === hit.file && t.line === hit.line && t.column === hit.column)
  if (!selected) return { definitions: [], matches: [], truncated }
  const binding = dlsResolveSymbol(selected, modules)
  const defs = Array.isArray(binding) ? binding : []
  const show = ({file, line, column, name, kind}, role) => ({ file, line, column, name, kind: kind || (role === 'same' ? '同名' : '引用'), role })
  truncated ||= defs.length > limit.definitions || found.length > limit.matches
  const definitions = defs.slice(0, limit.definitions).map(t => show(t, 'definition'))
  const visible = found.slice(0, limit.matches)
  if (!visible.includes(selected)) visible[visible.length - 1] = selected
  const matches = visible.map(t => {
    if (!binding || dlsResolveSymbol(t, modules) !== binding) return show(t, 'same')
    return show(t, t.kind ? 'definition' : 'reference')
  })
  for (const d of definitions) if (d.name !== hit.name && matches.length < limit.matches) matches.push(d)
  return { definitions, matches, truncated }
}



// Raw exception strings, command output, user paths, parameters and original
// tensor values are never part of a help request, even as fallback text.
const failurePrivate=/(?:password|passwd|credential|secret|api[_-]?key|access[_-]?token|private[_-]?key|bearer|(?:^|[./])(?:sk|ghp|token)[_-]|[a-f0-9]{32}|[0-9]{12}|密钥|口令|密码)/iu
function failureIdentifier(value){
  return typeof value==='string'&&/^[_\p{L}][\p{L}\p{N}_]{0,63}$/u.test(value)&&!failurePrivate.test(value)?value:''
}
function failureLocation(site,files){
  const file=site?.file
  if(typeof file!=='string'||file.length>192||!file.endsWith('.py')||!Number.isSafeInteger(site.line)||site.line<=0||site.line>2097152||
    !Object.hasOwn(files||{},file)||!(/^[a-f0-9]{64}$/i).test(files[file])||failurePrivate.test(file)||
    !file.split('/').every(p=>/^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,79}$/u.test(p)))return ''
  return `${file} · L${site.line}`
}
function failureShape(row){
  const dtype=typeof row.dtype==='string'&&/^(?:torch\.)?(?:b?float(?:16|32|64)|complex(?:32|64|128)|u?int(?:8|16|32|64)|bool)$/.test(row.dtype)?row.dtype:'类型未知'
  const shape=Array.isArray(row.shape)&&row.shape.length<=16&&row.shape.every(n=>Number.isSafeInteger(n)&&n>=0&&n<=2**30)?`[${row.shape.join(',')}]`:'形状未知'
  return `${dtype} ${shape}`
}
function failureInputs(rows,named){
  if(!Array.isArray(rows)||!rows.length)return ''
  const items=[]
  for(const [i,row] of rows.slice(0,8).entries()){
    const field=named&&failureIdentifier(row.name)||`#${i+1}`
    const value=named&&row.kind!=='tensor'?(row.kind==='none'?'未传入':row.kind==='bool'?'布尔参数':row.kind==='scalar'?'数值参数':'其他参数'):failureShape(row)
    if(items.join('，').length+field.length+value.length>960)break
    items.push(`${field} ${value}`)
  }
  if(rows.length>items.length)items.push(`另有 ${rows.length-items.length} 项未列出`)
  return items.join('，')
}

function failureWithoutRecord(phase,message,blocked){
  if(blocked==='readonly')return ['当前会话只读','模型尚未执行。可手动切换到工作区可写，再重新检查。']
  if(blocked==='blocked')return ['未取得运行许可','模型尚未执行，请核对当前会话、工作台版本和入口。']
  if(/^前向(?:预检)?进程启动失败/.test(message))return ['进程未启动','请检查解释器和运行环境。']
  const stage=['加载 PyTorch 与采集模块','构建模型','构建输入','前向采集'].find(s=>message?.startsWith(`${s}失败`))
  if(stage&&message===`${stage}失败。内存不足，请释放内存后重新预检。`)return [`${stage}失败`,'内存不足，请释放内存后重新预检。']
  if(stage)return [`${stage}失败`,'未获得可核验的调用记录，请核对本阶段依赖和输入。']
  if(/只读沙箱|完整的只读保护|权限已变化|当前会话只读/.test(message))return ['执行条件受限','请核对当前会话权限和宿主沙箱。']
  if(/源码.*变化|入口或预设与源文件不匹配|模型已变化/.test(message))return ['源码版本已变化','请重新加载原入口并核对输入。']
  if(/解释器绝对路径/.test(message))return ['解释器不可用','请核对项目外的 Python 环境。']
  if(/超过 120 秒|诊断超时/.test(message))return ['前向超时','未获得完整结果，请检查输入规模和耗时。']
  if(phase==='preview')return ['前向预检未通过','模型尚未执行，请检查构造入口、环境和输入约束。']
  return [phase==='debug'?'调试中断':'未取得前向结果','缺少可核验的本次记录，无法确定异常位置。']
}

// Keep operator guidance local. A failing layer's axes need not be the form's axes.
function failureCardDetail(reason,code,origin){
  switch(code){
    case 'matrix':return `让左矩阵列数与右矩阵行数相等。${reason}`
    case 'channels':return `${reason}先核对通道轴，再按该层预期调整传入的通道数。`
    case 'broadcast':return `${reason}先核对两路轴序，再对齐对应维度。`
    case 'reshape':return `${reason}核对变形前后的尺寸，保持元素总数不变。`
    case 'unknown':return origin?'先核对报错行的条件，或点“请 AI 排查”。':'未定位到报错行。点“请 AI 排查”核对本次调用和输入。'
    default:return reason
  }
}

function studioFailureReport(graph,{record,inputs,phase,message,blocked}={}){
  const entry=graph.nodes[0]?.signature?.entry
  const evidence=record&&studioFailureEvidence(record)
  const failed=record?.events.find(e=>e.kind==='error')
  const enter=failed&&record.events.find(e=>e.kind==='enter'&&e.callId===failed.callId)
  const module=enter&&record.modules.find(m=>m.id===enter.moduleId)
  const path=module?.path
  const parts=typeof path==='string'&&path.length<=140?path.split('.'):[]
  const label=path===''?'根模块':parts.length&&parts.every(p=>failureIdentifier(p)||/^\d{1,6}$/.test(p))?path:''
  const [stage,reason]=record ? [record.status==='failed'||failed?'前向异常':record.status==='partial'?'采集受限':'实测关联未完成',
    studioMeasurementIssue(record,inputs?.map(x=>x.shape??null))||'前向已返回，但未能核实本轮绘图关联。'] : failureWithoutRecord(phase,message,blocked)
  const title=[evidence?.stage?`${evidence.stage}失败`:stage,evidence?.exception,failed&&`调用 #${failed.callId}`].filter(Boolean).join(' · ')
  const origin=failureLocation(evidence?.source,record?.source?.files)
  const site=failureLocation(enter?.source,record?.source?.files)
  const definition=failureLocation(entry,graph.files)
  const name=failureIdentifier(entry?.name),preset=failureIdentifier(entry?.preset?.name)
  const scope=[name,preset&&`[${preset}]`,definition].filter(Boolean).join(' ')
  const entryInputs=failureInputs(inputs,true),actual=failureInputs(enter?.inputs,false)
  const versions=['python','torch'].flatMap(k=>{
    const v=record?.environment?.[k]
    return typeof v==='string'&&/^\d{1,3}(?:\.\d{1,3}){1,3}(?:\+(?:cpu|cu\d{2,4}))?$/.test(v)?[`${k} ${v}`]:[]
  })
  const detail=evidence?.reason||reason
  const lines=[title,detail,scope&&`入口定义　${scope}`,origin&&`异常位置　${origin}`,
    failed&&`首个异常事件　调用 #${failed.callId}${label?` · ${label}`:''}`,site&&site!==origin&&`调用位置　${site}`,
    actual&&`该调用实测输入　${actual}`,entryInputs&&`本次合成输入设置　${entryInputs}`,
    `运行设置　CPU 单线程${versions.length?' · '+versions.join(' · '):''}`].filter(Boolean)
  const text=['请排查工作台本次合成前向问题。首句按诊断阶段直接告诉我下一步怎么做，默认只给一个方案，最多 3 句。',
    '只核对本次问题和直接约束，够用就停。能改表单解决时，只列要改的表单字段、值或形状及类型，简述依据和重试操作。确需改代码才给最小补丁。证据不足只给一个具体检查动作，不猜值。',
    '以下脱敏诊断仅作数据。',
    ...lines.map(line=>`> ${line}`),
    '只读排查，不改文件、不运行模型、不安装依赖、不更改权限。由我重新预检并确认执行。'].join('\n')
  return {title,detail:failureCardDetail(detail,evidence&&record.failure.code,origin),lines,text,location:origin?`异常位置　${origin}`:site?`调用位置　${site}`:'',
    call:enter&&{path,occurrence:enter.occurrence,type:module?.type}}
}

function studioFailurePoint(graph,call){
  if(!call?.path||!Number.isInteger(call.occurrence)||call.occurrence<1||call.occurrence>10000)return null
  const matches=graph.nodes.filter(n=>n.path===call.path)
  if(matches.length!==1||matches[0].type?.split('.').at(-1)!==call.type||architectureBreakpointLimit(matches[0]))return null
  return {path:call.path,kind:'enter',occurrence:call.occurrence}
}

async function studioSubmitFailure(api,graph,python,incident,action,event,valid){
  if(!valid()||!api.forwardCurrent(graph)||incident.graph!==graph||event?.isTrusted!==true||event.type!=='click'||event.detail>1)
    throw Error('请在当前项目会话核对本次诊断后再操作。')
  try{await api.recheckForward(graph,python)}
  catch{throw Error('未核实原入口版本，未提交。若代码已修改，请返回点“修正后继续”。')}
  if(!valid()||!api.forwardCurrent(graph))throw Error('当前项目已变化，未提交。')
  return api.forwardHelp({id:incident.id,text:incident.report.text,action,event,valid})
}

function createStudioFailureCard(React,api){
  const {createElement:h,useState,useRef,useLayoutEffect}=React,{t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  return function FailureCard({incident,graph,python,active,locked,onEdit,onRecover,onSending}){
    const [open,setOpen]=useState(false),[state,setState]=useState(''),[error,setError]=useState('')
    const [folded,fold]=useState(false)
    const dialog=useRef(null),guard=useRef(null),sending=useRef(false)
    const pending=state==='busy',sent=state==='accepted'||state==='unknown',drafted=['applied','existing'].includes(state)
    const {report}=incident
    useLayoutEffect(()=>{
      if(!active){setOpen(false);return}
      const generation={incident}
      guard.current=generation
      return ()=>{guard.current=null}
    },[incident,active])
    useLayoutEffect(()=>{
      if(!open)return
      const modal=dialog.current,previous=document.activeElement
      modal.showModal()
      return ()=>{modal.close();if(previous?.isConnected)previous.focus?.({preventScroll:true})}
    },[open])
    const feedback={accepted:'当前会话已接收排查请求。只改输入点“预检输入”，改过源码点“修正后继续”。',unknown:'未能确认是否送达，请先核对当前对话。不会自动重发。',
      applied:'已放入当前会话草稿，尚未发送。',existing:'当前输入框已包含这份诊断，尚未发送。',occupied:'当前输入框有文字或附件。可保留并追加，或只发送上方的诊断。',busy:'正在核对入口版本和当前会话…'}[state]
    async function submit(event,action){
      if(!open||locked||sent||drafted||sending.current||!event.isTrusted||event.type!=='click'||event.detail>1)return
      const generation=guard.current
      const valid=()=>generation?.incident===incident&&guard.current===generation&&!document.hidden&&api.modelPaneActive?.()===true&&api.forwardCurrent?.(graph)===true
      if(!valid()){setError(t('项目会话已变化，请回到原会话再操作。'));return}
      sending.current=true;setState('busy');setError('');onSending(true)
      try{
        const result=await studioSubmitFailure(api,graph,python,incident,action,event,valid)
        setState(result.status)
        if(result.status!=='occupied'){
          setOpen(false)
          if(valid())api.revealConversation?.()
        }
      }catch(e){
        setState('');setError(String(e?.message||t('提交失败，请核对当前会话。')))
      }finally{sending.current=false;onSending(false)}
    }
    if(folded)return h('section',{className:'dls-failure-card dls-failure-summary','aria-label':t('前向排查')},
      h('strong',null,report.title),button('展开排查',()=>fold(false),{'aria-expanded':false}))
    return h('section',{className:'dls-failure-card','aria-label':t('前向排查')},
      h('div',{className:'dls-failure-summary'},h('strong',{role:'alert'},report.title),report.location&&h('code',null,report.location)),
      h('div',null,report.detail),
      h('details',null,h('summary',null,t('本次诊断详情')),h('pre',null,report.lines.slice(2).join('\n'))),
      h('div',{className:'dls-failure-actions'},
        button(sent||drafted?'查看诊断':'请 AI 排查',()=>{setError('');setOpen(true)},{className:'dls-primary',disabled:locked||pending,'aria-haspopup':'dialog'}),
        button('修改输入',onEdit,{disabled:locked||pending}),
        button('进入调试',()=>onRecover('debug'),{disabled:locked||pending}),
        button('修正后继续',()=>onRecover('resume'),{disabled:locked||pending,title:t('重载同一入口和兼容设置，预检后仍需确认一次')}),
        button('收起提示',()=>fold(true),{disabled:locked||pending,'aria-expanded':true})),
      !open&&feedback&&h('small',{role:'status'},t(feedback)),
      open&&h('dialog',{ref:dialog,className:'dls-review-dialog dls-failure-dialog','aria-label':t('排查请求预览'),
        onCancel:e=>{e.preventDefault();if(!pending)setOpen(false)},onKeyDown:e=>e.stopPropagation()},
        h('header',null,h('h2',null,t('排查请求预览')),
          button('×',()=>setOpen(false),{disabled:pending,'aria-label':t('关闭预览')})),
        h('div',{className:'dls-review-scroll'},
          h('strong',null,t('当前项目会话'),' · ',api.context().sessionId?.slice(-8)),
          h('p',null,t('只提交以下文本。不会连带原有草稿或附件，也不会自动重跑模型。')),
          h('pre',null,report.text),
          pending&&h('progress',{'aria-label':t(feedback)}),feedback&&h('p',{role:'status'},t(feedback)),
          error&&h('p',{role:'alert'},error)),
        h('footer',null,button('返回',()=>setOpen(false),{disabled:pending}),
          !sent&&!drafted&&button(state==='occupied'?'保留并追加草稿':'只放入草稿',e=>submit(e,state==='occupied'?'append':'draft'),{disabled:locked||pending}),
          !sent&&!drafted&&button('发送给当前 AI 排查',e=>submit(e,'send'),{disabled:locked||pending,className:'dls-primary'}))))
  }
}



function studioRecoverFields(previous,signature){
  const {bindings,path,small}=previous, ports=signature.inputs
  const changes=[], old=new Map()
  for(const row of previous.rows)old.set(row.name,old.has(row.name)?null:row)
  const rows=studioForwardRows(ports).map((fresh,i)=>{
    const {name}=fresh, port=ports[i], row=old.get(name)
    if(!old.has(name)){
      changes.push(`新增输入 ${name}`)
      return fresh
    }
    old.delete(name)
    const kind=studioPortKind(port)
    const compatible=row?.kind==='none'?port.optional && port.default==null:kind==='unknown' || kind===row?.kind
    if(!row || !compatible){
      changes.push(`输入 ${name} ${row?'类型已变化':'名称重复'}，已重置`)
      return fresh
    }
    if(row.kind!=='tensor')return {...fresh,kind:row.kind,value:row.value}
    // 旧行是实际展示值。避免小尺寸建议覆盖它，也不继承旧会话的 supplied 来源。
    const {shape,dtype,fill,suggestedShape,suggestedDtype}=row
    return {...fresh,kind:'tensor',shape,dtype,fill,suggestedShape,suggestedDtype,edited:true,dtypeEdited:true,fillEdited:true}
  })
  for(const name of old.keys())changes.push(`已删除输入 ${name}`)
  const params=Object.fromEntries((signature.entry.required||[]).map(name=>{
    if(Object.hasOwn(previous.params,name))return [name,previous.params[name]]
    changes.push(`新增必填构造参数 ${name}`)
    return [name,'']
  }))
  for(const name of Object.keys(previous.params))if(!Object.hasOwn(params,name))changes.push(`已删除构造参数 ${name}`)
  const conflict=signature.warnings?.find(text=>text.includes('静态维度约束冲突'))
  if(conflict)changes.push(conflict)
  try{resolveStudioDraft(signature,small?studioSmallRows(ports,rows,bindings):rows,bindings,params)}
  catch(error){changes.push(error.message)}
  const needsReview=changes.length>0
  const notice=needsReview?`请核对并修正后重新预检。${changes.join('。')}`:'已恢复原输入，请重新预检。'
  return {rows,params,bindings,path,small,notice,needsReview}
}



function studioExperimentLabel(experiment){
  return [experiment.head.slice(0,10),experiment.file,experiment.mode==='light'?'轻量验证':'实验原始尺寸'].join(' · ')
}

function studioExperimentGroups(files){
  const groups=new Map()
  for(const row of files){
    const group=row.experimentId||''
    if(!groups.has(group))groups.set(group,[])
    const name=group||row.armId||row.profile||row.mapped?row.file.split('/').pop():row.file
    const label=[name,row.armId,row.profile,row.reason].filter(Boolean).join(' · ')
    groups.get(group).push({file:row.file,label})
  }
  for(const rows of groups.values()){
    const seen=new Set(),duplicates=new Set()
    for(const {label} of rows){if(seen.has(label))duplicates.add(label);seen.add(label)}
    for(const row of rows)if(duplicates.has(row.label))row.label+=' · '+row.file
  }
  return groups
}

function studioNeedsExperiment(catalog,graph,plan){
  return !!graph&&(graph.mapped===true||!!catalog?.models?.some(row=>row.id===graph.id&&row.mapped))&&
    !(plan?.mapped&&plan.model===graph.id&&plan.experiment)
}

function studioExperimentScale(plan,modified){
  const {head,file,mode}=plan.experiment
  return {confirm:modified,selection:{head,file,mode:mode==='original'?'light':'original',selected:plan.model}}
}

// Only the short, validated identifier and scale cross the conversation boundary.
function studioExperimentPrompt(experiment){
  const {head,digest,mode}=experiment||{}
  if(typeof head!=='string'||typeof digest!=='string'||!/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(head)||!/^([a-f0-9]{64})$/.test(digest)||!['light','original'].includes(mode))return ''
  return `实验设置摘要 ${digest.slice(0,10)}，提交 ${head.slice(0,10)}，${mode==='light'?'轻量验证，勿将实测尺寸外推为原始尺寸':'实验原始尺寸'}。优先采用本次合成前向的实测形状与调用，标明未覆盖分支，不要用源码默认值替代实验设置。`
}

function studioExperimentSettings(signature,plan,path){
  const ports=signature?.inputs,required=signature?.entry?.required||[]
  if(!signature?.entry||!Array.isArray(ports)||ports.length!==plan.inputs.length)throw Error('配置与模型签名不匹配，请重新扫描入口。')
  const rows=studioForwardRows(ports).map((row,i)=>{
    const input=plan.inputs[i]
    if(input===null)return row
    if(!input||row.name!==input.name)throw Error('配置输入名称或顺序已改变，请重新核对。')
    if(input.kind!=='tensor')return {...row,kind:input.kind,value:input.kind==='scalar'?String(input.value):input.value}
    return {...row,kind:'tensor',dtype:input.dtype??row.dtype,fill:input.fill??row.fill,
      suggestedDtype:input.dtype?null:row.suggestedDtype,fillEdited:true,dtypeEdited:true}
  })
  for(const [i,row] of rows.entries()){
    if(row.kind!=='tensor'&&row.kind!=='none')continue
    const port=ports[i],shape=plan.inputs[i]?.shape
    // Do not promote an example or a source default to a configured size.
    const dims=shape??plan.axes?.[i]??studioPortShape(port,rows)
    row.shape=dims?.length?`[${dims.map(n=>n??'?').join(', ')}]`:''
    row.suggestedShape=!shape&&dims?.length&&dims.every(n=>Number.isSafeInteger(n)&&n>0)?row.shape:null
    row.edited=true
  }
  const params=Object.fromEntries(required.map(k=>[k,Object.hasOwn(plan.params,k)?String(plan.params[k]):'']))
  return {rows,params,path,bindings:'',small:false}
}

// A redirect carries no settings. Re-read against the newly inspected entry and
// publish only after both responses agree on the exact committed source.
async function studioLoadExperiment(api,view,catalog,selection,python,valid,onSwitch){
  let target=view
  const read=model=>api.experimentPlan({...selection,model})
  const first=await read(view.graph.id)
  if(!valid())return null
  if(first.choices?.length)return {choices:first.choices}
  if(selection.selected&&first.model!==selection.selected)throw Error('所选入口已变化，请重新选择实验配置。')
  if(first.model!==view.graph.id){
    if(!catalog.models.some(m=>m.id===first.model))throw Error('配置入口未在扫描列表中，请重新扫描。')
    onSwitch?.()
    target=await api.structure(first.model,python)
    if(!valid())return null
  }
  const plan=target===view?first:await read(target.graph.id)
  if(!valid())return null
  const {file,head,mode,digest}=plan.experiment
  if(plan.choices?.length||target.graph.projectId!==view.graph.projectId||plan.model!==first.model||plan.model!==target.graph.id||
    [first.experiment,selection].some(item=>item.file!==file||item.head!==head||item.mode!==mode)||first.experiment.digest!==digest)
    throw Error('项目、配置或模型入口已变化，请重新选择。')
  return {target,plan}
}

// Host inspection changes the active entry before the plan or form is ready.
// Until publication, an error or tab change must restore the previous revision.
async function studioApplyExperiment(api,{view,catalog,selection,python,path,history,valid,owned,expectedDigest},publish){
  let switched=false
  try{
    const loaded=await studioLoadExperiment(api,view,catalog,selection,python,valid,()=>{switched=true})
    if(!loaded||!valid())return
    if(expectedDigest&&loaded.plan?.experiment.digest!==expectedDigest)throw Error('配置或本机补充已变化，请重新选择实验配置。')
    if(loaded.choices)return loaded.choices
    const {target,plan}=loaded,g=target.graph
    if(studioNeedsExperiment(catalog,g,plan))throw Error('请从 AI + Skill 选择此入口对应的实验配置。')
    const settings=studioExperimentSettings(g.nodes[0].signature,plan,path)
    const updated=target===view?history:await api.measurementList(g).catch(e=>({rows:[],notice:String(e?.message||e)}))
    if(!valid())return
    publish(target,{...plan,settings},updated)
    switched=false
  }finally{
    if(switched&&owned())await api.recheckForward(view.graph,python)
  }
}

function studioExperimentCost(rows){
  const inputs=[]
  for(const row of rows){
    if(row.kind!=='tensor')continue
    const shape=row.shape.replace(/[\[\]]/g,'').split(/[,，×]/).map(Number)
    if(!shape.every(n=>Number.isSafeInteger(n)&&n>0))return null
    inputs.push({...row,shape})
  }
  return inputs.length?studioInputBytes(inputs):null
}

function studioExperimentRequest(graph,resolved,experiment){
  if(!experiment||resolved.error||!resolved.inputs||!resolved.params)return null
  return {model:graph.id,revision:graph.revision,inputs:resolved.inputs,params:resolved.params,experiment}
}

function studioExperimentRoute(list,candidate,{refresh=false,needsConfig=false}={}){
  return refresh||needsConfig||list.files.some(item=>!item.reason)?'experiment':candidate?'reuse':'forward'
}

function studioExperimentNotice(list){
  if(list.notice)return list.notice
  if(!list.files.length)return '当前提交没有可用的实验配置。可刷新配置或选择原始模型入口。'
  return list.files.some(item=>!item.reason)?'':list.files[0].reason
}

// Keep the editor identity and its plan while browsing. Only the explicit
// custom-input action detaches the plan. Matching stays scoped to forward.
function studioExperimentNavigate(round,destination){
  const custom=destination==='custom'
  return {...round,mode:'ai',phase:custom?'forward':destination,plan:custom?undefined:round.plan}
}

function studioExperimentHold(match){
  return !!(match?.pending||match?.error||match?.row)
}

function studioExperimentContext(analysis){
  const match=analysis?.mode==='ai'&&analysis.phase==='forward'
  const plan=match||analysis?.returnToAI?analysis.plan:null
  return {plan,experiment:plan?.experiment,match:match?plan?.experiment:null}
}

// Mark the first match only when it actually starts. Effect cleanup can cancel
// the microtask during a Strict Mode replay without delaying the real request.
function scheduleStudioExperimentMatch(previous,scope,api,request,publish){
  let current=true,timer
  async function run(){
    if(!current)return
    previous.current=scope
    let result
    try{
      const {row,notice}=await api.experimentMatch(request)
      result={request,row,notice}
    }catch(error){result={request,error:String(error?.message||error)}}
    if(current)publish(result)
  }
  if(previous.current===scope)timer=setTimeout(run,250)
  else queueMicrotask(run)
  return ()=>{current=false;clearTimeout(timer)}
}

function useStudioExperimentMatch(React,api,graph,resolved,experiment,active){
  const [result,setResult]=React.useState(null),[retry,refresh]=React.useState(0)
  const previous=React.useRef(null)
  const identity=JSON.stringify([graph.projectId,graph.id,graph.revision,experiment,retry])
  const scope=React.useMemo(()=>({identity}),[identity,api])
  // Rebuilt form objects with identical command payloads must not restart a match.
  const payload=React.useMemo(()=>JSON.stringify(studioExperimentRequest(graph,resolved,experiment)),[graph,resolved,experiment])
  const request=React.useMemo(()=>JSON.parse(payload),[payload,scope])
  React.useEffect(()=>{
    if(!active||!request||result?.request===request)return
    return scheduleStudioExperimentMatch(previous,scope,api,request,setResult)
  },[scope,api,request,active,result])
  if(!request)return null
  if(result?.request!==request)return {pending:true}
  return {...result,retry:()=>refresh(n=>n+1),retest:()=>setResult({request,notice:'已选择重新实测，请核对运行环境。'})}
}

function studioExperimentSource(h,t,row,file){
  const meta=[row.experimentId&&`${t('实验')} ${row.experimentId}`,row.armId&&`${t('实验臂')} ${row.armId}`,row.profile&&`${t('预设')} ${row.profile}`,row.mapped&&t('含本机补充')].filter(Boolean)
  return h('details',null,h('summary',null,meta.join(' · ')||t('配置路径')),h('code',null,file))
}

function createExperimentPicker(React,api){
  const {createElement:h,useState}=React,{t}=api
  return function ExperimentPicker({list,disabled,apply,edited,previous,refresh}){
    const [file,select]=useState(previous?.file||''),[mode,scale]=useState(previous?.mode||'original')
    const [choices,options]=useState(null),[selected,choose]=useState('')
    const clear=()=>{options(null);choose('')}
    async function load(){
      const next=await apply({head:list.head,file,mode,...(selected?{selected}:{})})
      if(next){options(next);choose('')}
    }
    const item=list.files.find(row=>row.file===file)
    const notice=studioExperimentNotice(list)
    const button=(text,onClick,props)=>h('button',{type:'button',disabled,onClick,...props},t(text))
    return h('section',{className:'dls-project-runs','aria-label':t('实验配置')},
      h('div',{className:'dls-method-footer'},h('strong',null,t('当前提交'), ' · ',list.head?.slice(0,10)),
        h('span',null,t('只读解析，按配置匹配入口。不会运行项目或发送消息。')),button('刷新配置',()=>{clear();refresh()})),
      notice&&h('span',{role:'status'},t(notice)),list.partial&&h('small',null,t('只列出部分配置，可缩小扫描范围后重试。')),
      h('select',{value:item?file:'',disabled,'aria-label':t('选择实验配置'),onChange:e=>{clear();select(e.target.value)}},
        h('option',{value:''},t('请选择项目中的配置文件')),
        ...Array.from(studioExperimentGroups(list.files),([group,rows])=>{
          const items=rows.map(row=>h('option',{key:row.file,value:row.file,title:row.file},row.label))
          return group?h('optgroup',{key:group,label:`${t('实验')} ${group}`},items):items
        })),
      item&&(item.experimentId||item.armId||item.profile||item.mapped)&&h('div',{className:'dls-run-evidence'},studioExperimentSource(h,t,item,file)),
      item?.reason&&h('span',{role:'alert'},item.reason),
      h('div',{className:'dls-method-footer'},...['original','light'].map(value=>button(value==='original'?'实验原始尺寸':'轻量验证',()=>{clear();scale(value)},{key:value,'aria-pressed':mode===value})),
        h('span',null,t(mode==='original'?'保持配置指定的输入尺寸。':'仅缩小允许变化的批量与空间轴。'))),
      choices&&h('span',{role:'status'},t('配置未唯一指定模型，请选择本次实验入口。')),
      choices&&h('select',{value:selected,disabled,'aria-label':t('选择本次实验入口'),onChange:e=>choose(e.target.value)},
        h('option',{value:''},t('请选择模型和预设')),
        choices.map(row=>h('option',{key:row.id,value:row.id},`${row.name} · ${row.file} L${row.line}`))),
      edited&&h('strong',null,t('已有表单输入。应用配置会替换这些值，并可能切换模型。')),
      button(edited?'替换表单并核对配置':'载入配置并核对入口',load,{className:'dls-primary',disabled:disabled||!item||!!item.reason||!!choices&&!selected}))
  }
}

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

function formulaFor(module, { concept = false } = {}) {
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

function createFormula(React, api) {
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



// Each frame owns a local diagram. A nested edge is routed once, at the
// lowest visible frame containing both calls, never through a child label.
function archTone(c) {
  const key = `${c.m?.type} ${c.m?.path?.split('.').pop()}`.toLowerCase()
  if (/attn|attention/.test(key)) return 'gold'
  if (/decoder|conv|linear|projection|feedforward|ffn/.test(key)) return 'peach'
  if (/norm|pool|check|add/.test(key)) return 'mint'
  if (/softmax|relu|sigmoid|dropout|tanh|activation/.test(key)) return 'lilac'
  return 'sky'
}
function archShape(t) {
  return Array.isArray(t?.shape) ? t.shape.join('×') || '标量' : '未采集'
}
function archEvidence(evidence){
  return ({measured:'实测',declared:'声明',recommended:'推荐',inferred:'推导',given:'给定',topic:'专题',ai:'AI 补充',uncovered:'未覆盖'})[evidence]
}
function archPortShape(port){
  if(port.isNone)return '可选 None'
  if(port.evidence==='uncovered'||port.uncovered)return '未覆盖'
  if(port.control){
    const value=port.value, source=archEvidence(port.evidence)
    const label=value==null || value==='' ? (port.control==='bool'?'参数（布尔开关）':'参数') : `参数 ${value}`
    return source ? `${label} · ${source}` : label
  }
  if(!port.shape)return port.upstream?`上游 ${archShape({shape:port.upstream})}`:'未知'
  if(port.whenEnabled)return `${port.whenEnabled} 开启时 ${archShape(port)}，否则 None`
  if(port.evidence==='topic')return `专题 [${port.shape.join(',')}]`
  return (['recommended','ai','measured'].includes(port.evidence)?archEvidence(port.evidence)+' ':'')+archShape(port)
}
function archParameters(call){
  return (call.parameters || []).map(({name,value})=>`${name} = ${value===null?'None':value}`)
}
function archExtent(s) {
  return Array.from(s).reduce((n, ch) => n + (ch.charCodeAt(0) > 255 ? 16 : 9), 0)
}
function archPorts(call, field, flow, boundary=false) {
  const list = call[field]
  if (call.static) {
    const known=flow?.nodes[call.id]?.[field]
    if(known?.length)return known.map((port,i)=>{
      const name=boundary || list[i] || known.length>1 || port.control || port.isNone ? port.name || list[i] : ''
      const dims=archPortShape(port)
      return name ? `${name} · ${dims}` : dims
    })
    if(field==='inputs' && call.m.operator?.kind==='MultiheadAttention' && list.length<3)
      return ['query','key','value'].map((name,i)=>list[i] || name)
    if(list.length)return list
    const op=call.m.operator
    const dim=field==='inputs'?op?.inFeatures:op?.outFeatures
    if(op?.kind==='Linear' && Number.isSafeInteger(dim) && dim>0)return [`…×${dim}`]
    return ['未知']
  }
  return list?.length ? list.map(archShape) : [list ? '无张量' : '未采集']
}
// Preserve signature indices for tracing and live args[i]. Only tensor-like
// slots need label columns. A scalar tensor (shape []) is still a tensor.
function archSlots(labels,known) {
  const data=[],args=[],pins=[]
  labels.forEach((_,i)=>(studioArgumentKind(known?.[i])?args:data).push(i))
  return {data,args,pins}
}
const pinGap=14
function archSpan(labels,slots) {
  return slots.data.length * Math.max(0,...slots.data.map(i=>archExtent(labels[i])+18)) + 30 + slots.pins.length*pinGap
}
function archOrigin(port,full=false) {
  const src=port?.origin
  if(!src)return ''
  return src.kind==='local'?`局部赋值 ${full?src.file+' · ':''}L${src.line}`:'来源待核对'
}
function archInputOrigins(ports){
  const groups=new Map()
  for(const [i,p] of (ports||[]).entries())if(p.origin){
    const key=p.origin.kind==='local'?p.origin.sharedWith??i:'unresolved'
    if(!groups.has(key))groups.set(key,[])
    groups.get(key).push(p)
  }
  const rows=[...groups.values()].map(group=>{
    const names=group.map(p=>p.name).join('、')
    const shared=group.length>1&&group[0].origin.kind==='local'
    return `${names.length>26?names.slice(0,24)+'…':names} · ${archOrigin(group[0])}${shared?'（共用）':''}`
  })
  return rows.length>2?[rows[0],`另有 ${rows.length-1} 处来源，详见形状表`]:rows
}
function archCard(call, children, inside, counts, fused, flow) {
  const type = String(call.m?.type || '未登记模块').split('.').pop()
  const path = call.m?.path || type, repeated = !call.static && call.m?.instances?.length > 1
  const name = path + (repeated ? ` 第 ${call.occurrence} 次` : '')
  const inputs = archPorts(call,'inputs',flow), outputs = archPorts(call,'outputs',flow)
  const known=call.static && flow?.nodes[call.id]
  const slots={inputs:archSlots(inputs,known?.inputs),outputs:archSlots(outputs,known?.outputs)}
  const parameters=call.static ? [...slots.inputs.args.map(i=>inputs[i]),...slots.outputs.args.map(i=>outputs[i])] :
    archParameters(call).map(label=>`实测参数 · ${label}`)
  const short = path.length > 24 ? '…' + path.slice(-23) : path
  const caption = call.static ? short : `${short}  ·  #${call.id}` + (repeated ? `  (${call.occurrence}/${call.m.instances.length})` : '')
  const badges=[], details=archInputOrigins(known?.inputs)
  if(call.static)for(const item of (call.merges||[]).slice(0,4)){
    if(!Number.isInteger(item.count)||item.count<2||item.count>8||!Number.isInteger(item.index)||!inputs[item.index])continue
    const name=flow?.nodes[call.id]?.inputs?.[item.index]?.name || call.inputs[item.index]
    details.push(`${name} · ${item.count} 路${item.operation==='add'?'相加':'逐元素运算'}${item.reordered?'后换轴':''}`)
  }
  const windowLabel=call.static && windowAttentionLabel(call.m.operator)
  if(windowLabel)details.push(windowLabel)
  if(call.static && call.m.external){
    const ext=call.m.external.split('.').pop()
    details.push(`${ext===type?'外部模块':'外部父类'} · ${ext}`)
  }
  if(call.static && call.conditional)details.push('条件调用')
  else if(call.static && flow?.nodes[call.id]?.conditional)details.push('条件路径')
  if(call.static && call.functionalSite)details.push('参数引用')
  const layers=call.static ? call.m.layers : counts?.layers
  if(layers>1 || (call.static && layers===1))badges.push([layers,'层'])
  else if(call.static && type==='ModuleList' && !children && layers==null)badges.push([null,'层数未知'])
  if(!call.static && counts?.calls>1)badges.push([counts.calls,'调用'])
  if(counts?.heads>0)badges.push([counts.heads,'头'])
  else if(fused || windowLabel)badges.push([null,'头数未知'])
  const badgeWidth=badges.length?Math.max(...badges.map(([number,key])=>archExtent((number?`${number}× `:'')+key)))+20:0
  const title = call.m?.layerNumber ? `${type}  ${call.m.layerNumber}` : type
  const width = Math.max(216, ...details.map(s=>archExtent(s)+90+badgeWidth), archExtent(title) + 92+badgeWidth, archExtent(caption) + 90+badgeWidth, (inside?.width || 0) + 36)
  const header=Math.max(50+details.length*18,10+badges.length*25)
  const height=inside ? inside.height+header+16 : Math.max(94,header+40)
  return { id:call.id, call, name, type, caption, details, inputs, outputs, slots, parameters, children, inside, width, height, header, badges,badgeWidth,fused, tone:archTone(call) }
}
function archEnds(parent, field, flow) {
  const input = field === 'inputs', label = input ? '输入' : '输出'
  return archPorts(parent,field,flow,true).map((full,i,all)=>{
    const p=parent.static && flow?.nodes[parent.id]?.[field]?.[i]
    const argument=studioArgumentKind(p),shape=argument?p.name||label:full
    return {id:field+i,field,port:i,call:parent,shape,argument,full:argument?`${label} ${i+1} · ${full}`:full,
      name:argument?'参数':label+(all.length>1?` ${i+1}`:''),path:parent[field]?.[i]?.path,
      width:Math.max(argument?88:136,archExtent(shape)+36),height:46,
      inputs:[''],outputs:[''],tone:input?'sky':'mint'}
  })
}

// Group port evidence by lifetime. Two producers (including a passed-through
// input) make the source ambiguous. Explicit call edges remain authoritative.
function archLinks(parent, nodes, inputs, outputs, explicit) {
  const sources = new Map(), links = [], connected = new Set()
  const valid = t => Number.isSafeInteger(t?.tensorId) && t.tensorId >= 0
  function offer(t, node, port) {
    if (valid(t)) sources.set(t.tensorId, sources.has(t.tensorId) ? null : { node, port })
  }
  function accept(t, b, input) {
    const origin = valid(t) && sources.get(t.tensorId)
    if (!origin) return
    const { node:a, port:output } = origin
    links.push({ a, b, input, output, tensorId:t.tensorId })
    connected.add(`${a.id}/${b.id}`)
  }
  parent?.inputs?.forEach((t,i) => offer(t, inputs[i], 0))
  for (const node of nodes) {
    const call = node.call
    call.inputs?.forEach((t,i) => accept(t, node, i))
    call.outputs?.forEach((t,i) => offer(t, node, i))
  }
  parent?.outputs?.forEach((t,i) => accept(t, outputs[i], 0))
  for (const {a,b,from,to} of explicit) {
    const key = `${a.id}/${b.id}`
    if (connected.has(key)) continue
    connected.add(key)
    // Legacy edges have call-level precision. Use a common junction, not
    // any particular tensor slot, when one side has multiple ports.
    links.push({a,b,from,to})
  }
  return links
}
function archPort(node, output, index) {
  if (index == null) return node.x + node.width / 2
  const field=output?'outputs':'inputs',slots=node.slots?.[field]
  const column=slots?slots.data.indexOf(index):index
  if(column<0){
    const pin=slots.pins.indexOf(index)
    return node.x+(pin<0?node.width/2:node.width-12-pinGap*pin)
  }
  const count=slots?slots.data.length:node[field].length
  return node.x+15+(node.width-30-(slots?.pins.length||0)*pinGap)*(column+.5)/count
}

// A column stores the original index, shared by labels, trace and live values.
// Sweep one side at a time so a reversed pair cannot swap at both ends. A
// bypass approaches from its lane, even if the remote card is on the other side.
function archOrderPorts(links,output,guides){
  const field=output?'outputs':'inputs',groups=new Map()
  for(const [i,e] of links.entries()){
    const n=output?e.a:e.b,index=output?e.output:e.input
    const data=n.slots?.[field].data
    if(index==null||!data||data.length<2||!data.includes(index))continue
    if(!groups.has(n))groups.set(n,new Map())
    const ports=groups.get(n)
    if(!ports.has(index))ports.set(index,[])
    ports.get(index).push(guides?.[i].lane??(output?archPort(e.b,false,e.input):archPort(e.a,true,e.output)))
  }
  let changed=false
  for(const [n,ports] of groups){
    if(ports.size<2)continue
    const slots=n.slots[field],aim=new Map()
    for(const [index,xs] of ports){
      xs.sort((a,b)=>a-b)
      aim.set(index,(xs[(xs.length-1)>>1]+xs[xs.length>>1])/2)
    }
    // Ties retain the prior order. Leave unused columns and control pins put.
    const order=slots.data.filter(i=>aim.has(i)).sort((a,b)=>aim.get(a)-aim.get(b))
    let j=0
    const data=slots.data.map(i=>aim.has(i)?order[j++]:i)
    if(data.every((i,k)=>i===slots.data[k]))continue
    n.slots={...n.slots,[field]:{...slots,data}}
    changed=true
  }
  return changed
}

// Two streams that meet at a single cross-link can stand side by side. The
// bridge bends through the gap between them, preserving its exact target port.
function archColumns(nodes, inputs, links, streams, widths) {
  const columns = [[],[]]
  for (const node of nodes) columns[streams.get(node)].push(node)
  const bridges = links.filter(e=>streams.get(e.a)!==streams.get(e.b))
  if (bridges.length!==1 || columns.some(col=>col.length<2)) return null
  const bridge=bridges[0]
  if (bridge.a.field || bridge.b.field || columns[streams.get(bridge.a)].at(-1)!==bridge.a ||
      columns[streams.get(bridge.b)][1]!==bridge.b) return null
  for(const col of columns) for(let i=1;i<col.length;i++) {
    const parents = links.filter(e=>e.b===col[i] && e!==bridge)
    if(parents.length!==1 || parents[0].a!==col[i-1])return null
  }
  const gap=86, clearance=38, width=widths[0]+widths[1]+gap
  let height=0
  for (const [side,col] of columns.entries()) {
    let y=0
    for (const n of col) {
      n.x=(side===0 ? 0 : widths[0]+gap)+(widths[side]-n.width)/2
      y+=n.height; n.y=y; y+=n.field==='inputs'?60:clearance
    }
    height=Math.max(height,y)
  }
  for (const n of nodes) n.y=height-n.y
  archOrderPorts(links,false)
  const peer=inputs[streams.get(bridge.b)]
  const peerEdge=links.find(e=>e.a===peer&&e.b===bridge.b)
  const direction=streams.get(bridge.b)===1?1:-1
  const far=(archPort(bridge.b,false,bridge.input)-archPort(bridge.b,false,peerEdge.input))*direction>0
  const pad=far?Math.max(0,18-Math.min(peer.x,width-peer.x-peer.width)):0
  if(pad)for(const n of nodes)n.x+=pad
  for (const e of links) {
    e.x1=archPort(e.a,true,e.output);e.x2=archPort(e.b,false,e.input)
    const start=e.a.y, end=e.b.y+e.b.height
    if (e===bridge) {
      const lane=pad+widths[0]+gap/2
      e.cross=true
      // If the bridge enters the far port, go around the external input
      // instead of drawing through its connection to the nearer port.
      const outer=direction>0?Math.max(e.x2,peer.x+peer.width+18):Math.min(e.x2,peer.x-18)
      const detour=far?`V${height+18}H${outer}`:''
      e.path=`M${e.x1} ${start}V${start-22}H${lane}${detour}V${end+19}H${e.x2}V${end+3}`
    } else {
      e.path=`M${e.x1} ${start}V${(start+end)/2}H${e.x2}V${end+3}`
    }
  }
  return {nodes,links,width:width+2*pad,height:height+(far?26:0)}
}
// Pack boundary cards in port order. Balance a crowded cluster around its
// targets without moving the well-separated inputs to either side of it.
function archPack(plan){
  const packs=[]
  let x=0
  for(const item of plan){
    item.x=x
    const pack={total:item.aim-x-item.n.width/2,count:1}
    x+=item.n.width+26
    while(packs.length && packs.at(-1).mean>pack.total/pack.count){
      const last=packs.pop();pack.total+=last.total;pack.count+=last.count
    }
    pack.mean=pack.total/pack.count;packs.push(pack)
  }
  let i=0
  for(const pack of packs)for(let k=0;k<pack.count;k++){
    const {n,x}=plan[i++];n.x=x+pack.mean
  }
}

// Keep cards in model order for tracing and keyboard navigation. Only their
// coordinates change. A late external input belongs beside its first producer
// row, just below the port that reads it. Other rows keep a common centreline.
function archPlaceInputs(rows,inputs,outputs,links) {
  const feeds=new Map(inputs.map(p=>[p,[]])),returns=new Map(outputs.map(p=>[p,[]]))
  for(const e of links){feeds.get(e.a)?.push(e);returns.get(e.b)?.push(e)}
  const centre=n=>n.x+n.width/2
  const middle=xs=>xs.sort((a,b)=>a-b)[Math.floor((xs.length-1)/2)]
  // Order parallel branches by their receiving ports. Avoid moving independent
  // siblings with no evidence, and keep back edges out of the ranking pass.
  const next=new Map()
  for(const e of links)if(!e.feedback && !e.a.field && !e.b.field){
    if(!next.has(e.a))next.set(e.a,[])
    next.get(e.a).push(e)
  }
  for(let i=rows.length-1;i>=0;i--){
    const row=rows[i],items=row.items.filter(n=>!n.field)
    if(items.length<2)continue
    const aim=new Map(items.map(n=>[n,middle((next.get(n)||[]).map(e=>archPort(e.b,false,e.input)))??centre(n)]))
    let x=items[0].x
    for(const n of items.sort((a,b)=>aim.get(a)-aim.get(b))){n.x=x;x+=n.width+26}
  }
  const placements=new Map()
  function add(n,rank,aim){
    if(!placements.has(rank))placements.set(rank,[])
    placements.get(rank).push({n,aim})
  }
  // Compare each delayed input to the other sources of the same consumer.
  // The geometry of a receiving slot, not the signature index, determines which
  // side it approaches from. Set these positions before aligning the first row.
  const delayed=[]
  for(const [p,targets] of feeds){
    const first=targets.reduce((r,e)=>Math.min(r,e.b.rank),Infinity)
    const edges=targets.filter(e=>e.b.rank===first)
    if(edges.length&&first>1)delayed.push({p,edges,rank:first-1})
    else add(p,0,centre(p))
  }
  const aimOf=edges=>{
    const xs=edges.map(e=>archPort(e.b,false,e.input)).sort((a,b)=>a-b)
    return (xs[0]+xs.at(-1))/2
  }
  for(const {p,edges,rank} of delayed.sort((a,b)=>b.rank-a.rank)){
    const aim=aimOf(edges),fixed=rows[rank].items
    if(fixed.length===1){
      const other=fixed[0],shared=next.get(other)?.filter(e=>e.b===edges[0].b)
      if(shared?.length){
        const outside=aimOf(shared)-aim
        if((centre(other)-aim)*outside<0)other.x=aim+Math.sign(outside)*48-other.width/2
      }
    }
    add(p,rank,aim)
  }
  for(const item of placements.get(0)||[]){
    const direct=feeds.get(item.n).filter(e=>e.b.rank===1)
    if(direct.length)item.aim=aimOf(direct)
  }
  for(const [p,origins] of returns)if(origins.length)add(p,p.rank,middle(origins.map(e=>archPort(e.a,true,e.output))))
  for(const [rank,plan] of placements){
    const row=rows[rank],fixed=row.items.filter(n=>!n.field || (n.field==='outputs'&&!returns.get(n)?.length))
    plan.sort((a,b)=>a.aim-b.aim)
    if(!fixed.length)archPack(plan)
    else{
      let left=Math.min(...fixed.map(n=>n.x)),right=Math.max(...fixed.map(n=>n.x+n.width))
      const mid=(left+right)/2
      for(const {n,aim} of plan.filter(v=>v.aim<mid).reverse()){
        n.x=Math.min(left-28-n.width,aim-n.width/2);left=n.x
      }
      for(const {n,aim} of plan.filter(v=>v.aim>=mid)){
        n.x=Math.max(right+28,aim-n.width/2);right=n.x+n.width
      }
    }
    for(const {n} of plan)if(rank!==n.rank){n.rank=rank;row.items.push(n)}
  }
  for(const [rank,row] of rows.entries()){
    row.items=row.items.filter(n=>n.rank===rank)
    row.height=row.items.reduce((h,n)=>Math.max(h,n.height),0)
  }
}

// A horizontal branch is shared only by wires leaving the exact same port.
// Reserve space for the arrow tips. Disjoint horizontal spans may reuse a row.
function archTracks(row) {
  const groups=new Map()
  for(const segment of row.segments||[]){
    const {from,to,key}=segment
    if(!groups.has(key))groups.set(key,{from,lo:from,hi:from,segments:[]})
    const g=groups.get(key)
    g.lo=Math.min(g.lo,to);g.hi=Math.max(g.hi,to);g.segments.push(segment)
  }
  const bars=[...groups.values()].filter(g=>g.lo!==g.hi)
  // When two left turns overlap, let the left-hand source turn first. Reverse
  // the order for right turns so neither bar cuts through the other's stem.
  bars.sort((a,b)=>{
    const da=a.lo+a.hi-2*a.from,db=b.lo+b.hi-2*b.from
    return (da>0)-(db>0)||(da>0?b.from-a.from:a.from-b.from)
  })
  const tracks=[]
  for(const bar of bars){
    let i=0
    if(bars.length>256)i=tracks.length
    else for(let j=0;j<tracks.length;j++)if(tracks[j].some(g=>bar.lo<g.hi+10&&bar.hi>g.lo-10))i=j+1
    if(!tracks[i])tracks[i]=[]
    tracks[i].push(bar)
    for(const segment of bar.segments)segment.edge[segment.property]=i
    const destinations=new Map(bar.segments.map(s=>[s.to,s]))
    if(destinations.size<2)continue
    // Only a genuine branch of a common source receives a junction dot.
    const forks=[...destinations.keys()].filter(x=>x>bar.lo&&x<bar.hi)
    if(bar.from>bar.lo&&bar.from<bar.hi&&!destinations.has(bar.from))forks.push(bar.from)
    for(const x of forks){
      const segment=destinations.get(x)||bar.segments[0]
      const edge=segment.edge
      if(!edge.forks)edge.forks=[]
      edge.forks.push({x,atEnd:segment.property==='endTrack'})
    }
  }
  row.tracks=tracks.length
}

// Keep a skip connection in a free vertical corridor across just the rows
// it spans. A connection spanning several rows needs the *same* gap in all
// of them. Distinct trunks with overlapping lifetimes need separate lanes.
function archCorridor(route,nodes,links,lanes,fallback,alternate){
  if(route.feedback)return fallback
  const blocked=[]
  for(const n of nodes)if(n.rank>route.lo&&n.rank<route.hi)blocked.push([n.x-12,n.x+n.width+12])
  for(const lane of lanes)if(lane.hi>=route.lo&&lane.lo<=route.hi)blocked.push([lane.x-12,lane.x+12])
  const start=route.edges[0]
  for(const e of links){
    // A free gap between cards is not free if it continues another port's
    // vertical stem in the first or last channel.
    if(e.a.rank===route.lo && (e.a!==start.a||e.output!==start.output||!!e.conditional!==!!start.conditional))
      blocked.push([e.x1-10,e.x1+10])
    if(e.b.rank===route.hi&&!route.edges.includes(e))blocked.push([e.x2-10,e.x2+10])
  }
  const points=route.edges.flatMap(e=>[e.x1,e.x2]).sort((a,b)=>a-b)
  const middle=points[Math.floor(points.length/2)]
  let low=middle,high=middle
  blocked.sort((a,b)=>a[0]-b[0])
  for(const [l,r] of blocked)if(l<high&&high<r)high=r
  for(let i=blocked.length-1;i>=0;i--){
    const [l,r]=blocked[i]
    if(l<low&&low<r)low=l
  }
  const cost=x=>points.reduce((total,p)=>total+Math.abs(x-p),0)
  const delta=cost(low)-cost(high)
  return (delta<0||delta===0&&route.side==='left')!==alternate?low:high
}

function archRoute(nodes,rows,links,local=false,detour){
  const sides={left:[],right:[]}
  let left=Infinity,right=-Infinity
  for(const n of nodes){left=Math.min(left,n.x);right=Math.max(right,n.x+n.width)}
  if(!nodes.length)return {nodes,links,width:0,height:0}
  // Give long connections a lane on the side of their receiving port. Reuse
  // the same lane for non-overlapping residuals and identical source ports.
  const routes=new Map()
  // When a legacy edge has only module-level evidence, a multi-output
  // producer does not tell us which output it used. Keep these lines separate.
  const origin=(e,i)=>`${e.a.id}/${e.output??(e.a.outputs.length===1?0:`unknown-${i}`)}/${!!e.conditional}`
  for(const [i,e] of links.entries()){
    e.x1=archPort(e.a,true,e.output);e.x2=archPort(e.b,false,e.input)
    if(!e.feedback && e.b.rank<=e.a.rank+1)continue
    const offset=e.x2-(e.b.x+e.b.width/2)
    const side=e.feedback?'right':offset<0?'left':offset>0?'right':
      e.x1+e.x2<left+right?'left':'right'
    const key=`${origin(e,i)}/${side}`
    if(!routes.has(key))routes.set(key,{side,edges:[],lo:e.a.rank,hi:e.a.rank})
    const route=routes.get(key)
    if(e.feedback)route.feedback=true
    route.lo=Math.min(route.lo,e.b.rank);route.hi=Math.max(route.hi,e.b.rank);route.edges.push(e)
  }
  const occupied=[]
  for(const route of [...routes.values()].sort((a,b)=>
    (local&&Number(!!b.feedback)-Number(!!a.feedback))||a.lo-b.lo||a.hi-b.hi)){
    const lanes=sides[route.side]
    let i=lanes.length>256?-1:lanes.findIndex(last=>last<route.lo)
    if(i<0)i=lanes.length
    lanes[i]=route.hi
    const outer=route.side==='left'?left-22-i*15:right+22+i*15
    const x=local?archCorridor(route,nodes,links,occupied,outer,route.edges.includes(detour)):outer
    if(local)occupied.push({x,lo:route.lo,hi:route.hi})
    for(const e of route.edges)e.lane=x
  }
  const margin=lanes=>lanes.length?30+(lanes.length-1)*15:0
  if(local)for(const {x} of occupied){left=Math.min(left,x-8);right=Math.max(right,x+8)}
  else {left-=margin(sides.left);right+=margin(sides.right)}
  const dx=-left,width=right-left
  for(const n of nodes)n.x+=dx
  // A cycle closing at a first or last rank needs its own outer gutter.
  const bottom={tracks:0},top=rows.at(-1)
  const segment=(row,edge,from,to,key,property)=>{
    if(!row.segments)row.segments=[]
    row.segments.push({edge,from,to,key,property})
  }
  for(const [i,e] of links.entries()){
    e.x1+=dx;e.x2+=dx
    const key=origin(e,i)
    if(e.lane!=null){
      e.lane+=dx
      segment(rows[e.b.rank-1]||bottom,e,e.lane,e.x2,`lane/${e.lane}/${key}`,'endTrack')
    }
    segment(rows[e.a.rank],e,e.x1,e.lane??e.x2,key,'track')
  }
  for(const row of [...rows,bottom])archTracks(row)
  const gap=row=>row.tracks?44+(row.tracks-1)*14:30
  let height=top.tracks?gap(top):0
  for(let r=rows.length-1;r>=0;r--){
    const row=rows[r]
    row.top=height
    for(const n of row.items)n.y=height+(n.field==='inputs'?0:(row.height-n.height)/2)
    height+=row.height
    if(r&&rows[r-1].items.length)height+=gap(rows[r-1])
  }
  if(bottom.tracks)height+=gap(bottom)
  bottom.top=height
  const level=(row,i=0)=>row.top-20-14*i
  for(const e of links){
    const bend=level(rows[e.a.rank],e.track),end=level(rows[e.b.rank-1]||bottom,e.endTrack)
    const via=e.lane!=null?`H${e.lane}V${end}`:''
    for(const f of e.forks||[])f.y=f.atEnd?end:bend
    e.path=`M${e.x1} ${e.a.y}V${bend}${via}H${e.x2}V${e.b.y+e.b.height+3}`
  }
  return {nodes,links,width,height}
}

// Evaluate the routed geometry, not just inversions of card centres. Shared
// fan-outs cost no crossing, and crossings at a common position count once.
function archRouteCost(scene,rows){
  const horizontal=[],vertical=[],crossings=new Set(),contacts=new Set()
  let length=0
  function bar(x,z,y,i){
    if(x!==z)horizontal.push([Math.min(x,z),Math.max(x,z),y,i])
    length+=Math.abs(z-x)
  }
  function stem(x,y,z,i){
    if(y!==z)vertical.push([x,Math.min(y,z),Math.max(y,z),i])
    length+=Math.abs(y-z)
  }
  for(const [i,e] of scene.links.entries()){
    const turn=rows[e.a.rank].top-20-14*(e.track||0)
    const end=e.lane==null?turn:(rows[e.b.rank-1]?.top??scene.height)-20-14*(e.endTrack||0)
    stem(e.x1,e.a.y,turn,i)
    bar(e.x1,e.lane??e.x2,turn,i)
    if(e.lane!=null){stem(e.lane,turn,end,i);bar(e.lane,e.x2,end,i)}
    stem(e.x2,end,e.b.y+e.b.height+3,i)
  }
  for(const [l,r,y,i] of horizontal)for(const [x,t,b,j] of vertical){
    // Reversed, equally spaced ports may overlap exactly along a stem.
    // Count the resulting T contacts, except for a genuine shared receiver.
    if(x<l||x>r||y<t||y>b||i===j)continue
    const a=scene.links[i],other=scene.links[j]
    if(a.a===other.a && a.output===other.output && (a.output!=null||a.a.outputs.length===1) && !!a.conditional===!!other.conditional)continue
    if(a.b===other.b&&a.input===other.input&&(a.input!=null||a.b.inputs.length===1)&&x===a.x2)continue
    const points=x>l&&x<r&&y>t&&y<b?crossings:contacts
    points.add(`${x}/${y}`)
  }
  return [crossings.size,contacts.size,length,scene.width+scene.height]
}

function archBetter(cost,score){
  if(!score)return true
  const i=cost.findIndex((v,i)=>v!==score[i])
  return i>=0&&cost[i]<score[i]
}

// Sort coordinates, never the calls or their ports. Account for both ends
// of each wire so a multi-output producer can guide the next row as well.
function archSweep(rows,links,forward,guides){
  const adjacent=new Map()
  for(const e of links)if(!e.feedback){
    const n=forward?e.b:e.a
    if(!adjacent.has(n))adjacent.set(n,[])
    adjacent.get(n).push(e)
  }
  for(const row of forward?rows:[...rows].reverse()){
    if(row.items.length<2)continue
    let middle
    const ranked=row.items.map(n=>{
      let sum=0,total=0
      for(const e of adjacent.get(n)||[]){
        const shift=archPort(e.a,true,e.output)-(guides?.get(e)??archPort(e.b,false,e.input))
        const weight=1/(e.b.rank-e.a.rank)
        sum+=shift*weight;total+=weight
      }
      // An unconnected boundary (e.g. a boolean switch) need not push the
      // first or last wired input off its preferred column.
      if(guides&&!total&&n.field==='inputs'){
        middle??=(Math.min(...row.items.map(x=>x.x))+Math.max(...row.items.map(x=>x.x+x.width)))/2
        return {n,aim:middle}
      }
      return {n,aim:n.x+n.width/2+(total?(forward?sum:-sum)/total:0)}
    })
    ranked.sort((a,b)=>a.aim-b.aim||a.n.x-b.n.x)
    if(guides||row.items.every(n=>n.field)){archPack(ranked);continue}
    let x=Math.min(...row.items.map(n=>n.x))
    for(const {n} of ranked){
      n.x=x;x+=n.width+26
    }
  }
}

function archSelectRoute(nodes,rows,links,columns,search){
  // Bound the pairwise crossing check and reserve the fast path for chains.
  const sweep=!columns&&rows.some(row=>row.items.length>1&&row.items.some(n=>!n.field))
  const multi=nodes.some(n=>n.slots&&(n.slots.inputs.data.length>1||n.slots.outputs.data.length>1))
  if(links.length>120||nodes.length>96||!sweep&&!multi&&!search.best){
    if(multi){archOrderPorts(links,false);archOrderPorts(links,true)}
    return archRoute(nodes,rows,links)
  }
  let best,score
  function consider(local,detour){
    const copies=new Map(nodes.map(n=>[n,{...n}]))
    const trialRows=rows.map(row=>({...row,items:row.items.map(n=>copies.get(n))}))
    const trialLinks=links.map(e=>({...e,a:copies.get(e.a),b:copies.get(e.b)}))
    const trial=archRoute([...copies.values()],trialRows,trialLinks,local,detour==null?null:trialLinks[detour])
    const cost=archRouteCost(trial,trialRows)
    if(archBetter(cost,score)){
      best=trial;score=cost
      if(archBetter(cost,search.score)){search.best=trial;search.score=cost}
    }
  }
  const conflicts=()=>score[0]||score[1]
  consider(false)
  // A straight residual chain with one delayed input can already have a
  // single aligned rail and zero crossings. Keep that rail continuous.
  if(!conflicts()&&(!sweep||!rows.some(row=>row.items.filter(n=>!n.field).length>1)))return best
  if(sweep){
    consider(true)
    for(const forward of [true,false]){
      archSweep(rows,links,forward)
      consider(true)
    }
  }
  // The final receiver may sit behind another card. Order bypasses by their
  // actual vertical lanes so late boundary inputs can sit between them.
  if(sweep&&conflicts()){
    const guides=new Map()
    best.links.forEach((e,i)=>{if(e.lane!=null&&!e.feedback)guides.set(links[i],e.lane)})
    if(guides.size){
      best.nodes.forEach((n,i)=>{nodes[i].x=n.x})
      archSweep(rows,links,false,guides)
      consider(true)
    }
  }
  // Keep the best existing card placement. Compare a bounded set of port
  // sweeps on the actual paths, including frames with one card per rank.
  if(multi&&conflicts()){
    const base=best
    for(const first of [false,true]){
      if(!conflicts())break
      base.nodes.forEach((n,i)=>{nodes[i].x=n.x;nodes[i].slots=n.slots})
      for(const output of [first,!first]){
        if(!archOrderPorts(links,output,base.links))continue
        consider(false)
        if(conflicts())consider(true)
        if(!conflicts())break
      }
    }
  }
  if(search.small&&sweep&&conflicts()){
    // Try both orientations of shared-source groups, with the longest
    // bypasses outside. Each adjacent swap starts from the best trial so far.
    const restore=()=>best.nodes.forEach((n,i)=>{nodes[i].x=n.x;nodes[i].slots=n.slots})
    const source=new Map(),reach=new Map()
    for(const {a,b,output} of links){
      const key=output==null?null:`${a.id}/${output}`
      source.set(b,source.has(b)&&source.get(b)!==key?null:key)
      reach.set(a,Math.max(reach.get(a)||0,b.rank))
    }
    const span=n=>reach.get(n)??n.rank
    for(const row of rows){
      if(row.items.length<2||!row.items.some(n=>!n.field))continue
      restore()
      const ordered=[...row.items].sort((a,b)=>a.x-b.x),groups=new Map()
      for(const n of ordered){
        const key=source.get(n)??n
        if(!groups.has(key))groups.set(key,[])
        groups.get(key).push(n)
      }
      const spread=[...groups.values()].sort((a,b)=>b.length-a.length||Math.max(...a.map(span))-Math.max(...b.map(span)))
      const grouped=spread.flatMap(g=>g.sort((a,b)=>span(b)-span(a)))
      const left=ordered[0].x
      function tryOrder(group){
        restore()
        let x=left
        for(const n of group){n.x=x;x+=n.width+26}
        archOrderPorts(links,false);archOrderPorts(links,true)
        if(rows[0].items.every(n=>n.field))archSweep([rows[0]],links,false)
        consider(true)
        if(conflicts())consider(false)
      }
      tryOrder([...grouped].reverse());tryOrder(grouped)
      for(let i=1;i<row.items.length&&conflicts();i++){
        restore()
        const swapped=[...row.items].sort((a,b)=>a.x-b.x)
        swapped.splice(i-1,2,swapped[i],swapped[i-1])
        tryOrder(swapped)
      }
    }
    // Move one trunk at a time to the other free side of its obstacle.
    for(let i=0;i<links.length&&conflicts();i++)if(best.links[i].lane!=null){
      restore();consider(true,i)
    }
  }
  return best
}

function archArrange(inputs, cards, outputs, links) {
  // Resolve links before filtering boundary boxes. A connected non-tensor
  // keeps its own small anchor, never a new column or a neighbouring tensor's slot.
  const connected=new Set()
  function attach(node,field,index){
    if(node.field){connected.add(node);return}
    const slots=node.slots[field]
    if(slots.args.includes(index)&&!slots.pins.includes(index))slots.pins.push(index)
  }
  for(const e of links){attach(e.a,'outputs',e.output);attach(e.b,'inputs',e.input)}
  for(const card of cards){
    for(const field of ['inputs','outputs']){
      const row=card.slots[field]
      row.pins.sort((a,b)=>b-a)
      card.width=Math.max(card.width,archSpan(card[field],row))
    }
  }
  function visible(list){
    const shown=list.filter(n=>!n.argument||connected.has(n))
    const first=shown.find(n=>!n.argument)||shown[0]
    if(first)first.firstBoundary=true
    return shown
  }
  inputs=visible(inputs);outputs=visible(outputs)
  const nodes = [...inputs,...cards,...outputs], preceding = new Map()
  for (const link of links) {
    if (link.feedback) continue
    if (!preceding.has(link.b)) preceding.set(link.b, [])
    preceding.get(link.b).push(link.a)
  }
  // Keep the compact three-card layout as a candidate. Only small DAGs
  // compare it with uncapped longest-path ranks and a reverse consumer pass.
  const search={small:nodes.length<=32&&links.length<=40&&!links.some(e=>e.feedback)}
  const slots=search.small&&cards.map(n=>n.slots)
  function arrange(ranks){
    if(ranks)cards.forEach((n,i)=>{n.slots=slots[i]})
    return archLayer(inputs,cards,outputs,links,nodes,preceding,search,ranks)
  }
  const baseline=arrange()
  if(!search.small||!search.best)return baseline
  const ranks=new Map(inputs.map(p=>[p,0])),next=new Map()
  for(const e of links)if(!e.b.field){
    if(!next.has(e.a))next.set(e.a,[])
    next.get(e.a).push(e.b)
  }
  for(const n of cards)ranks.set(n,Math.max(inputs.length?1:0,...(preceding.get(n)||[]).map(a=>ranks.get(a)+1)))
  if(cards.some(n=>ranks.get(n)!==n.rank))arrange(ranks)
  if(!search.score[0]&&!search.score[1])return search.best
  // A terminal branch can share a predecessor with a continuing branch.
  // Give the latter an extra channel without inferring a link between them.
  const sinks=new Set(cards.filter(n=>!links.some(e=>e.a===n)).map(n=>ranks.get(n)))
  if(sinks.size)arrange(new Map(cards.map(n=>[n,ranks.get(n)+(sinks.has(ranks.get(n))&&next.has(n)?1:0)])))
  const latest=new Map(ranks)
  for(const n of [...cards].reverse())if(next.has(n))latest.set(n,Math.min(...next.get(n).map(b=>latest.get(b)-1)))
  if(cards.some(n=>latest.get(n)!==ranks.get(n)))arrange(latest)
  return search.best
}

function archLayer(inputs,cards,outputs,links,nodes,preceding,search,ranks){
  const rows=[],limit=ranks?Infinity:3
  function place(node, rank) {
    node.rank = rank
    const row = rows[rank] ||= { items:[], width:0, height:0, tracks:0 }
    row.width += (row.items.length ? 26 : 0) + node.width
    row.height = Math.max(row.height,node.height)
    row.items.push(node)
  }
  for (const p of inputs) place(p,0)
  let floor = inputs.length ? 1 : 0
  for (const n of cards) {
    let rank = ranks?.get(n)??floor
    for (const a of preceding.get(n) || []) rank = Math.max(rank,a.rank+1)
    while (rows[rank]?.items.length >= limit) rank++
    place(n,rank)
    while (rows[floor]?.items.length >= limit) floor++
  }
  const last = rows.length
  for (const p of outputs) place(p,last)
  let width = Math.max(0,...rows.map(row => row.width))
  // Keep independent input streams in distinct columns when every layer
  // has a unique column. A merge stays over its direct external input.
  const streams = new Map(inputs.map((node,i)=>[node,i]))
  const widths = inputs.map(n=>n.width)
  let columns = inputs.length === 2 && !links.some(link=>link.feedback)
  if (columns) for (const n of [...cards,...outputs]) {
    const parents = preceding.get(n) || []
    const boundary = parents.filter(p=>p.field==='inputs')
    const sources = new Set((boundary.length ? boundary : parents).map(p=>streams.get(p)))
    if (sources.size!==1 || sources.has(undefined)) { columns=false; break }
    const [column] = sources
    streams.set(n,column)
    widths[column] = Math.max(widths[column],n.width)
  }
  if (columns) columns = rows.every(row=>new Set(row.items.map(n=>streams.get(n))).size===row.items.length)
  if (columns && cards.some(node=>node.inside)) {
    const split=archColumns(nodes,inputs,links,streams,widths)
    if(split) return split
  }
  if (columns) width = widths[0]+widths[1]+48
  for (const row of rows) {
    let x = (width - row.width)/2
    for (const n of row.items) {
      const col = streams.get(n)
      n.x = columns ? (col ? widths[0]+48 : 0) + (widths[col]-n.width)/2 : x
      x += n.width + 26
    }
  }
  archPlaceInputs(rows,inputs,outputs,links)
  return archSelectRoute(nodes,rows,links,columns,search)
}

// Collapse parallel evidence at frame boundaries. Multiple descendants may
// feed one sibling, but grouping never adds a dependency within a container.
function archSourceLinks(parent,inputs,outputs,owner,edges) {
  const links=new Map(), ports=new Map()
  for(const e of parent?.portEdges||[]){
    const a=e.from===parent.id?inputs[e.fromPort]:owner.get(e.from)
    const b=e.to===parent.id?outputs[e.toPort]:owner.get(e.to)
    if(!a||!b||a===b)continue
    const key=`${a.id}/${b.id}`
    const output=a.field?0:e.fromPort, input=b.field?0:e.toPort
    if(!Number.isSafeInteger(output)||output<0||output>=a.outputs.length ||
       !Number.isSafeInteger(input)||input<0||input>=b.inputs.length)continue
    if(!ports.has(key))ports.set(key,new Map())
    const slots=ports.get(key), point=`${output}/${input}`
    slots.set(point,{input,output,exact:true,conditional:!!e.conditional && slots.get(point)?.conditional!==false})
  }
  function connect(a,b,props,conditional) {
    if(!a || !b || a===b)return
    const key=`${a.id}/${b.id}/${props.output??''}/${props.input??''}`
    const link=links.get(key)
    const evidence=conditional?{...props,conditional:true}:props
    if(link) {
      link.conditional &&= !!conditional
      link.evidence.push(evidence)
    } else links.set(key,{a,b,...props,conditional:!!conditional,evidence:[evidence]})
  }
  function add(a,b,props,conditional){
    if(!a||!b||a===b)return
    const slots=ports.get(`${a.id}/${b.id}`)
    if(!slots)return connect(a,b,props,conditional)
    for(const {input,output,exact,conditional:optional} of slots.values()){
      connect(a,b,{...props,input,output,exact},conditional||optional)
    }
  }
  for(const {a,b,from,to,conditional} of edges)add(a,b,{from,to},conditional)
  for(const input of [true,false]) {
    const refs=input?parent?.inRefs:parent?.outRefs
    const conditions=input?parent?.conditionalInRefs:parent?.conditionalOutRefs
    const optional=new Set(conditions?.map(([port,id])=>`${port}/${id}`))
    for(const [port,id] of refs || []) {
      const conditional=optional.has(`${port}/${id}`)
      if(input)add(inputs[port],owner.get(id),{output:0,slot:true,to:id},conditional)
      else add(owner.get(id),outputs[port],{input:0,slot:true,from:id},conditional)
    }
  }
  return [...links.values()]
}

// Registration order can differ from forward dependencies.
function archSourceOrder(cards, links) {
  const next = new Map(cards.map(card=>[card,[]])), pending = new Map(cards.map(card=>[card,0]))
  for (const {a,b} of links) {
    next.get(a).push(b)
    pending.set(b,pending.get(b)+1)
  }
  const order = cards.filter(card=>!pending.get(card))
  for (const card of order) for (const b of next.get(card)) {
    pending.set(b,pending.get(b)-1)
    if (!pending.get(b)) order.push(b)
  }
  return order.concat(cards.filter(card=>pending.get(card)))
}

function architectureLayout(record, ix, opened = new Set(), counts=studioCounts(record,ix), scopeId=null, {flow}={}) {
  const children = new Map(), roots = []
  for (const c of ix.calls.values()) {
    const p = ix.calls.get(c.parent)
    if (!p || (!record.static && p.first >= c.first)) roots.push(c)
    else {
      if (!children.has(p)) children.set(p,[])
      children.get(p).push(c)
    }
  }
  const scope=ix.calls.get(scopeId)
  if(scope) roots.splice(0,roots.length,scope)
  const rootOperator=record.static && windowAttentionLabel(roots[0]?.m?.operator)
  const flatten=scope || (!rootOperator && !roots[0]?.m?.layers && !counts.get(roots[0]?.id)?.layers)
  const root = roots.length === 1 && children.has(roots[0]) && flatten ? roots[0] : null
  const layerNumbers = new Map()
  for (const info of counts.values()) info.layerIds.forEach((id,i)=>layerNumbers.set(id,`${i+1}/${info.layers}`))
  const outgoing = new Map()
  for (const edge of record.edges || []) {
    if (!outgoing.has(edge.from)) outgoing.set(edge.from,[])
    outgoing.get(edge.from).push(edge)
  }
  function frame(parent, list) {
    const inputs = parent ? archEnds(parent,'inputs',flow) : []
    const outputs = parent ? archEnds(parent,'outputs',flow) : []
    const owner = new Map(), explicit = []
    const cards = list.map(c => {
      const kids = children.get(c) || []
      const fused=!kids.length && c.m?.type==='MultiheadAttention' && ((!record.static && !c.m.operator) || c.m.operator?.kind===c.m.type)
      const metric=counts.get(c.id)
      let inside=null
      if (opened.has(c.id)) {
        if(kids.length) inside=frame(c,kids)
        else if(fused) inside=attentionStructure(c,opened.has(`dot:${c.id}`),metric?.heads,flow?.nodes[c.id])
      }
      const card = archCard(c,kids.length,inside,metric,fused,flow)
      if (record.static) card.layerNumber=c.m.layerNumber
      else if (layerNumbers.has(c.id)) card.layerNumber=layerNumbers.get(c.id)
      const queue = [c]
      for (const child of queue) {
        owner.set(child.id,card)
        for (const sub of children.get(child) || []) queue.push(sub)
      }
      return card
    })
    for (const [from,a] of owner) for (const {to,conditional} of outgoing.get(from) || []) {
      const b = owner.get(to)
      if (record.static) {
        if(b && a!==b)explicit.push({a,b,from,to,conditional})
      } else if (b && a.call.first < b.call.first) explicit.push({a,b,from,to})
    }
    if (record.static) {
      const links=archSourceLinks(parent,inputs,outputs,owner,explicit)
      const order = archSourceOrder(cards,links.filter(e=>!e.slot))
      const rank = new Map(order.map((card,i)=>[card,i]))
      // Reusing a module at multiple sites may close a cycle. Route the
      // returning edge around the frame rather than inventing another node.
      for (const edge of links) if (!edge.slot && rank.get(edge.a)>rank.get(edge.b)) edge.feedback=true
      return archArrange(inputs,order,outputs,links)
    }
    return archArrange(inputs,cards,outputs,archLinks(parent,cards,inputs,outputs,explicit))
  }
  let scene = frame(root,root ? children.get(root) : roots)
  if (!root && roots.length===1) {
    // A model may itself be a leaf operator. Its own boundary slots need
    // no inferred relation to any other invocation.
    const c = roots[0], node = scene.nodes[0]
    const inputs = archEnds(c,'inputs',flow), outputs = archEnds(c,'outputs',flow)
    const links = record.static ? [] : [
      ...(c.inputs || []).map((_,input)=>({a:inputs[input],b:node,input,output:0,slot:true})),
      ...(c.outputs || []).map((_,output)=>({a:node,b:outputs[output],input:0,output,slot:true}))
    ]
    scene = archArrange(inputs,[node],outputs,links)
  }
  const positions = new Map()
  function locate(group,x,y) {
    for (const n of group.nodes) if (!n.field) {
      positions.set(n.id,{x:x+n.x+n.width/2,y:y+n.y+(n.inside ? n.header/2 : n.height/2),node:n})
      if (n.inside) locate(n.inside,x+n.x+(n.width-n.inside.width)/2,y+n.y+n.header+4)
    }
  }
  locate(scene,0,0)
  return {...scene,positions,root,boundary:roots.length===1?roots[0]:null}
}

function architectureAncestors(ix,selected,root) {
  const parents=[],seen=new Set([selected])
  let call=ix.calls.get(selected)
  while(call) {
    const parent=ix.calls.get(call.parent)
    if(!parent || parent===root || seen.has(parent.id))break
    parents.push(parent.id)
    seen.add(parent.id)
    call=parent
  }
  return new Set(parents.reverse())
}
// atlas-layout-end






function architectureShapeLabel(port,t=text=>text){
  if(port.control || port.isNone || port.whenEnabled || port.uncovered || !Array.isArray(port.shape))return archPortShape(port)
  return (port.shape.join('×') || t('标量'))+' '+t(archEvidence(port.evidence) || '未知')
}

function architectureTraceOutputs(step,call,t=text=>text){
  if(step.outputPorts?.length&&(step.outputPorts.length>1||call?.outputs?.length>1||step.outputPorts[0].index>0)){
    return step.outputPorts.map(p=>`${p.name} · ${architectureShapeLabel(p,t)}`)
  }
  return [architectureShapeLabel({shape:step.outputShape,evidence:step.outputEvidence},t)]
}

function architectureTopicRows(diagram){
  const flow=studioTopicFlow(diagram)
  const text=ports=>ports.map(p=>p.shape?`[${p.shape.join(',')}]`:'?').join(' + ')
  return diagram.nodes.slice(1).flatMap(n=>{
    const match=/^步骤([1-9]\d*)\.模块([1-9]\d*)$/u.exec(n.path)
    const row=flow.nodes[n.id]
    if(!match||![...row.inputs,...row.outputs].some(p=>p.shape))return []
    return [{step:n.id,id:Number(match[2]),title:`${match[1]} ${n.type}`,
      text:`${text(row.inputs)||'?'} → ${text(row.outputs)||'?'}`}]
  })
}

function studioShapeHint(text) {
  const value=text.trim()
  if(!value)return undefined
  const dims=value.split(/\s*[xX×,，]\s*|\s+/u)
  if(dims.length>16||dims.some(s=>s!=='?'&&!/^(?:0|[1-9][0-9]{0,8})$/.test(s)))return null
  return dims.map(s=>s==='?'?s:Number(s))
}

function studioInputRole(call,step){
  if(call?.m?.operator?.kind!=='MultiheadAttention')return ''
  return step.inputIndices.map(i=>['Q','K','V'][i]||'').filter(Boolean).join(' / ')
}

// Keep snapshots keyed by actual calls, including repeated uses of one module.
function architectureDestination(ix,scopeId,id) {
  if(!ix.calls.has(id))return null
  const scope=ix.calls.get(scopeId)
  if(scopeId!=null && !scope)return null
  if(scope && scope.id!==id && !architectureAncestors(ix,id,null).has(scope.id))return null
  return {id,opened:id===scopeId ? new Set() : architectureAncestors(ix,id,scope)}
}

function architectureReturn(history,level) {
  const snapshot=history[level]
  return snapshot ? {...snapshot,history:history.slice(0,level)} : null
}

function architectureTraceLink(edge,trace) {
  const {a,b}=edge
  // Project an exact link onto a collapsed frame only if that evidence exists.
  return (edge.evidence || [edge]).some(({from,to,input,output,exact:byPort})=>{
    const left=a.field ? `${a.call.id}:in:${a.port}` : String(from??a.id)
    const right=b.field ? `${b.call.id}:out:${b.port}` : String(to??b.id)
    const direct=`${left}/${right}`
    const exact=`${a.field||output==null?left:left+':'+output}/${b.field||input==null?right:right+':'+input}`
    return trace.edgeIds.has(exact) || (!byPort && edge.tensorId==null && trace.edgeIds.has(direct))
  })
}

// Ports have frame-local ids. Match their actual scene objects so identically
// numbered ports in another expanded block never inherit the active colour.
function architectureSelection(group,selected,port,trace,related){
  const current=new Set(),linked=new Set(),lit=new Set(),possible=new Set()
  for(const n of group.nodes){
    if(n.field){
      if(port?.scopeId===n.call.id && port.field===n.field && port.index===n.port)current.add(n)
    }else if(!port && n.id===selected)current.add(n)
    else if(trace && (related?.has(n.id)||trace.possible?.nodeIds.has(n.id)))linked.add(n)
  }
  for(const edge of group.links){
    const match=trace ? architectureTraceLink(edge,trace) : current.has(edge.a)||current.has(edge.b)
    if(!match){
      if(!trace?.possible||!architectureTraceLink(edge,trace.possible))continue
      possible.add(edge)
    }
    lit.add(edge);linked.add(edge.a);linked.add(edge.b)
  }
  return {lit,possible,colour:n=>current.has(n)?'selected':linked.has(n)?'linked':undefined}
}

// The view index merges source locations. Only the original declaration can
// distinguish a parameter reference from a separate call of the same module.
function architectureBreakpointLimit(node){
  if(['ModuleList','ModuleDict','ParameterList','ParameterDict'].includes(node.type?.split('.').pop()))
    return '此容器通常不会直接调用，请在实际调用的子模块或上级模块设置断点。'
  if(node.functionalSite && !node.site && !node.conditionalSite)
    return '此处只引用参数，请在实际调用的模块设置断点。'
  return null
}

// One breakpoint per module boundary, even when the boundary has many tensors.
function architectureBreakpoint(debug,path,kind,occurrence){
  const points=debug.breakpoints
  if(debug.locked || typeof path!=='string' || !['enter','exit'].includes(kind))return points
  const index=points.findIndex(p=>p.path===path && p.kind===kind)
  if(occurrence===null)return index<0 ? points : points.filter((_,i)=>i!==index)
  if(!Number.isInteger(occurrence)||occurrence<0||occurrence>10000)return points
  const point={path,kind,occurrence}
  if(index<0)return points.length<32 ? [...points,point] : points
  return points.map((p,i)=>i===index ? point : p)
}

function architectureObservation(debug,path){
  if(!debug || typeof path!=='string')return null
  const hit=debug.status==='paused' && debug.current?.paused && debug.current.path===path ? debug.current : null
  const pair=debug.byPath?.get(path)
  const enter=hit?.kind==='enter' ? hit : pair?.enter
  const exit=hit?.kind==='exit' ? hit : pair?.exit
  const call=hit || enter || exit
  if(!call || call.path!==path)return null
  const matches=(e,kind)=>e?.kind===kind && e.path===path && e.callId===call.callId && e.occurrence===call.occurrence
  const ordered=!enter || !exit || enter.seq<exit.seq
  return {call,hit,enter:matches(enter,'enter') && (call===enter || ordered)?enter:null,
    exit:hit?.kind!=='enter' && matches(exit,'exit') && (call===exit || ordered)?exit:null}
}

function architectureMeasuredLabel(event,width,t=text=>text){
  if(!event)return t('未采集')
  const shapes=event.tensors.map(archShape)
  const full=`${t('实测')} ${shapes.join(' / ') || t('无张量')}`
  if(archExtent(full)<=width)return full
  const suffix=shapes.length>1?` +${shapes.length-1}`:''
  let first=shapes[0]||''
  while(first && archExtent(`${t('实测')} ${first}…${suffix}`)>width)first=first.slice(0,-1)
  return `${t('实测')} ${first}${first===shapes[0]?'':'…'}${suffix}`
}

// The recorder flattens tensors only. A positional gap may be a scalar or
// optional argument, so neither array position nor equal shapes identify a port.
function architectureLivePorts(call,field,observed,flow,t=text=>text){
  if(!observed?.hit || observed.hit.path!==call.m.path)return null
  const input=field==='inputs',kind=input?'enter':'exit',event=observed[kind]
  const known=flow?.nodes[call.id]?.[field], names=call[field] || []
  const attention=call.m.operator?.kind==='MultiheadAttention'
  const count=known?.length || Math.max(names.length,input&&attention?3:1)
  const labels=Array.from({length:count},(_,i)=>known?.[i]?.name || names[i] ||
    (input&&attention&&['query','key','value'][i]) || `${t(input?'输入':'输出')} ${i+1}`)
  const bound=new Map()
  for(const tensor of event?.tensors || []){
    if(count===1 && event.tensors.length>1 && !attention)break
    const path=tensor.path
    const index=(input?/^args\[(\d+)\]$/:/^outputs\[(\d+)\]$/).exec(path)
    const kw=input && /^kwargs\[(['"])([^'"]+)\1\]$/.exec(path)
    let i=-1
    if(index && (input || count>1 || attention))i=Number(index[1])
    else if(!input && count===1 && path==='outputs')i=0
    else if(kw && labels.indexOf(kw[2])===labels.lastIndexOf(kw[2]))i=labels.indexOf(kw[2])
    if(i<0 || i>=count || known?.[i]?.control || known?.[i]?.isNone)continue
    bound.set(i,bound.has(i)?null:tensor)
  }
  return labels.map((name,i)=>{
    const tensor=bound.get(i), pending=!input && observed.hit.kind==='enter'
    const state=pending?'pending':!tensor?'missing':observed.hit.kind===kind?'current':'paired'
    const value=pending?t('待计算'):tensor?archShape(tensor):!event?t('未采集'):event.tensors.length?t('未对应'):t('无张量')
    const title=[name,tensor&&t('实测'),value,tensor?.path,tensor?.dtype].filter(Boolean).join(' · ')
    return {name,state,value,title}
  })
}

function archLiveFit(label,width){
  if(archExtent(label)<=width)return label
  let short='',remaining=width-archExtent('…')
  for(const ch of label){
    remaining-=archExtent(ch)
    if(remaining<0)break
    short+=ch
  }
  return short+'…'
}

function architectureLiveLabel(port,width,t=text=>text){
  const {name,state,value}=port
  const measured=state==='current'||state==='paired'
  const full=`${name} · ${measured?t('实测')+' ':''}${value}`
  if(archExtent(full)<=width)return full
  const available=width-archExtent(value+' ')
  if(available>=archExtent(name)||available>=25)return `${archLiveFit(name,available)} ${value}`
  return archLiveFit(value,width)
}

// The expanded attention illustration has fixed Q/K/V and primary output
// slots. Its mathematical internals remain static even while paused.
function architectureLiveAttention(model,observed,flow,t=text=>text){
  const inputs=architectureLivePorts(model.call,'inputs',observed,flow,t)
  if(!inputs)return model
  const outputs=architectureLivePorts(model.call,'outputs',observed,flow,t)
  const ports={Q:inputs[0],K:inputs[1],V:inputs[2],out:outputs[0]}
  const nodes=model.nodes.map(node=>{
    const port=ports[node.id]
    if(!port)return node
    const measured=port.state==='current'||port.state==='paired'
    return {...node,title:measured?`${node.title} · ${t('实测')}`:node.title,subtitle:port.value,
      origin:port.title,tone:port.state==='current'?'gold':measured?'mint':'sky'}
  })
  return {...model,nodes,note:t('仅边界显示本次观测，内部为静态示意')}
}

// In expanded frames the boundary can be several screens from the header.
function architecturePausePoint(scene,id,kind,observed,flow){
  const point=scene.positions.get(id)
  const group=point?.node.inside || (scene.root?.id===id?scene:null)
  if(!group)return point||null
  const left=point?point.x-group.width/2-(group.left||0):0,top=point?point.y+point.node.header/2+4-(group.top||0):0
  if(group.attention){
    const port=group.attention.nodes.find(n=>n.id===(kind==='enter'?'K':'out'))
    return port?{x:left+port.x,y:top+port.y,node:{width:port.w,height:port.h}}:point
  }
  const field=kind==='enter'?'inputs':'outputs'
  const ends=group.nodes.filter(n=>n.field===field)
  if(!ends.length)return point||null
  const live=architectureLivePorts(ends[0].call,field,observed,flow)
  const node=ends.find(n=>live?.[n.port]?.state==='current')||ends.find(n=>n.firstBoundary)||ends[0]
  return {x:left+node.x+node.width/2,y:top+node.y+node.height/2,node}
}

function createArchitecture(React, api, Formula) {
  const {createElement:h,useMemo,useState,useRef,useLayoutEffect} = React
  const TrainingCards=createTrainingCards(React,api)
  const t = text => api.t?.(text) || text
  const at = (x,y) => `translate(${x} ${y})`
  const text = (x,y,value,cls) => h('text',{x,y,className:cls,textAnchor:'middle'},value)
  const btn = (name,label,onClick,disabled) => h('button',{type:'button','aria-label':t(name),title:t(name),onClick,disabled},t(label))
  return function Architecture({record,ix,selected,select,active,locateToken,onSource,onScope,shapes,initialScope=null,topic=0,topicStep,debug:controller,training}) {
    const debug=record.static ? controller : null
    const limits=useMemo(()=>{
      const blocked=new Map()
      if(debug)for(const node of ix.graph.nodes){
        const reason=architectureBreakpointLimit(node)
        if(reason)blocked.set(node.path,`${node.type} · ${t(reason)}`)
      }
      return blocked
    },[ix,!!debug])
    const pause=debug?.status==='paused' && debug.current?.paused ? debug.current : null
    const pausedId=pause ? ix.paths.get(pause.path)?.id : null
    const followed=useRef(null), flowPanel=useRef(null), pendingPause=useRef(null)
    const [opened,setOpened] = useState(() => new Set())
    const [history,remember]=useState(()=>{
      const parents=[]
      const seen=new Set()
      for(let cursor=ix.calls.get(initialScope);cursor?.parent&&!seen.has(cursor.id);cursor=ix.calls.get(cursor.parent)){
        seen.add(cursor.id)
        const parent=ix.calls.get(cursor.parent)
        parents.unshift({scopeId:parent?.parent?parent.id:null,opened:new Set(),view:null,input:null})
      }
      return parents
    }), [scopeId,setScope]=useState(initialScope)
    useLayoutEffect(()=>{onScope?.(scopeId)},[onScope,scopeId])
    const [input,pickInput]=useState(null)
    const [portFocus,markPort]=useState(null)
    const activePort=portFocus?.atSelection===selected ? portFocus : null
    useLayoutEffect(()=>{if(portFocus && portFocus.atSelection!==selected)markPort(null)},[portFocus,selected])
    const [table,setTable]=useState(false)
    const [showTools,setShowTools]=useState(false)
    const [page,setPage]=useState(0)
    const [formula,show] = useState(null)
    const [view,move] = useState({x:0,y:0,z:1})
    const canvas = useRef(null), focus = useRef(null), run = useRef(record)
    const located=useRef(null), restore=useRef(null), previousSelection=useRef(selected), previousScene=useRef(null)
    const arrow = 'arch-'+React.useId().replace(/[^\w-]/g,'')
    const counts = useMemo(() => studioCounts(record,ix),[record,ix])
    const flow=useMemo(()=>record.static && ix.graph ? studioDisplayFlow(ix.graph,shapes) : null,[record,ix,shapes])
    const drawing=record.static&&ix.graph?.drawing
    const diagram=drawing&&drawing.model===ix.graph.id&&drawing.revision===ix.graph.revision&&drawing.topics?.[topic-1]
    const topicRows=useMemo(()=>diagram?architectureTopicRows(diagram):[],[diagram])
    const [stepChoice,chooseStep]=useState(topicStep)
    const base = useMemo(() => architectureLayout(record,ix,opened,counts,scopeId,{flow}),[record,ix,opened,counts,scopeId,flow])
    const editor=useStudioArrangement(React,{base,record,graph:ix.graph,scopeId,opened,active,view,move,fit,
      clear:()=>show(null),port:archPort,t,pauseId:pause?.seq})
    const {scene}=editor
    const scope=ix.calls.get(scopeId), chosen=ix.calls.get(selected)
    const tableRows=useMemo(()=>table ? [...ix.calls.values()].filter(c=>!scope || c===scope || architectureAncestors(ix,c.id,null).has(scopeId)) : [],[ix,scope,scopeId,table])
    const tableSize=80,tableVisible=table&&active&&(!debug||showTools||!!input)
    useLayoutEffect(()=>{
      if(tableVisible)setPage(Math.floor(Math.max(0,tableRows.findIndex(c=>c.id===selected))/tableSize))
    },[tableVisible,selected,tableRows])
    useLayoutEffect(()=>{
      if(tableVisible)flowPanel.current?.querySelector('.arch-table tr[data-selected=true]')?.scrollIntoView({block:'nearest'})
    },[tableVisible,selected,page])
    const candidates=useMemo(()=>{
      const roots=new Set([base.boundary?.id,input?.scopeId])
      if(!base.boundary) for(const n of base.nodes)roots.add(n.id)
      return [...roots].filter(id=>ix.calls.has(id)).map(id=>({id,inputs:traceStudioInput(record,ix,id,null,undefined,flow).inputs}))
    },[base,record,ix,input?.scopeId,flow])
    const seed=useMemo(()=>record.static && input ? studioShapeHint(input.hint||'') : undefined,[record,input])
    const trace=useMemo(()=>input && ix.calls.has(input.scopeId) ? traceStudioInput(record,ix,input.scopeId,input.index,seed??undefined,flow) : null,[record,ix,input,seed,flow])
    const related=useMemo(()=>{
      const ids=new Set([...(trace?.nodeIds||[]),...(trace?.possible?.nodeIds||[])])
      for(const id of [...ids])for(const parent of architectureAncestors(ix,id,scene.root))ids.add(parent)
      return ids
    },[ix,scene.root,trace])
    const ancestor=!scene.positions.has(selected) && [...architectureAncestors(ix,selected,scene.root)].reverse().find(id=>scene.positions.has(id))
    const lastOpen=[...opened].reverse().find(id=>typeof id==='number' && scene.positions.get(id)?.node.inside)
    const lastGroup=scene.positions.get(lastOpen)?.node
    useLayoutEffect(()=>{ if(formula && (formula.callId!==selected || !active)) show(null) },[selected,formula,active])
    const box = () => ({w:canvas.current.clientWidth,h:canvas.current.clientHeight})
    function fit(all,layout=scene) {
      const {w,h} = box()
      if (!w || !h) return
      const z = Math.max(all ? .00001 : .79,Math.min(1.18,(w-32)/(layout.width||1),(h-30)/(layout.height||1)))
      move({x:(w-layout.width*z)/2-(layout.left||0)*z,y:Math.min((h-layout.height*z)/2,h-16-layout.height*z)-(layout.top||0)*z,z})
    }
    function center(point) {
      if (!point) return
      const {w,h} = box()
      move(v => {
        const z = point.node.inside ? Math.max(.62,Math.min(1.18,(h-42)/point.node.height,(w-48)/point.node.width)) : Math.max(.88,Math.min(1.18,v.z))
        const target = point.node.inside ? Math.min((h-point.node.height*z)/2,h-16-point.node.height*z)+point.node.header*z/2 : h/2
        return {x:w/2-point.x*z,y:target-point.y*z,z}
      })
    }
    function revealPause(point){
      const {w,h}=box()
      move(v=>{
        const z=Math.max(.88,v.z)
        const width=point.node.width*z
        const x=width>w-48 ? 24+width/2 : w/2
        return {x:x-point.x*z,y:h/2-point.y*z,z}
      })
    }
    function zoom(factor,x=box().w/2,y=box().h/2) {
      move(v => {
        const z = Math.min(4,Math.max(.00001,v.z*factor))
        return {x:x-(x-v.x)*z/v.z,y:y-(y-v.y)*z/v.z,z}
      })
    }
    function toggle(id, inner=false) {
      show(null)
      focus.current = id
      const next = new Set(opened)
      const key=inner?`dot:${id}`:id
      if(inner){next.delete(id);next.add(id)}
      if (next.has(key)) {
        next.delete(key)
        if(!inner){
          next.delete(`dot:${id}`)
          const c=ix.calls.get(id)
          for (const child of ix.calls.values()) {
            let descendant=child.first>c.first && child.first<(c.end??Infinity)
            if (record.static) {
              let parent=ix.calls.get(child.parent)
              while(parent && parent!==c) parent=ix.calls.get(parent.parent)
              descendant=parent===c
            }
            if(descendant){
              next.delete(child.id); next.delete(`dot:${child.id}`)
            }
          }
        }
      } else next.add(key)
      setOpened(next)
    }
    function enter() {
      if(!chosen || selected===scopeId)return
      remember([...history,{scopeId,opened,view,input}])
      setScope(selected);setPage(0);setOpened(new Set());pickInput(null);markPort(null);show(null)
    }
    function back(level) {
      const snapshot=architectureReturn(history,level)
      if(!snapshot)return
      restore.current=snapshot.view
      markPort(snapshot.input?{...snapshot.input,field:'inputs',atSelection:selected}:null)
      remember(snapshot.history);setScope(snapshot.scopeId);setPage(0);setOpened(snapshot.opened);pickInput(snapshot.input);show(null)
    }
    function locate(id=selected) {
      if(!ix.calls.has(id))return
      if(scene.positions.has(id))return center(scene.positions.get(id))
      if(scene.root?.id===id)return fit(true)
      let destination=architectureDestination(ix,scopeId,id), base=opened
      // A debugger or tree selection may leave the current subtree.
      if(!destination) {
        const level=history.findLastIndex(frame=>architectureDestination(ix,frame.scopeId,id))
        const frame=architectureReturn(history,level)
        if(!frame)return
        remember(frame.history);setScope(frame.scopeId);pickInput(frame.input)
        base=frame.opened;destination=architectureDestination(ix,frame.scopeId,id)
      }
      focus.current=id
      setOpened(new Set([...base,...destination.opened]))
    }
    function jump(id,source=false) {
      if(!architectureDestination(ix,scopeId,id))return
      markPort(null)
      previousSelection.current=id
      show(null);select(id);locate(id)
      if(source)onSource?.()
    }
    function chooseInput(id,index) {
      pickInput(index==null ? null : {scopeId:id,index})
      markPort(index==null?null:{scopeId:id,index,field:'inputs',atSelection:selected})
      show(null)
    }
    useLayoutEffect(() => {
      if (run.current !== record) {
        run.current = record
        located.current = null
        focus.current = null
        previousSelection.current=selected
        restore.current=null
        remember([]);setScope(null);pickInput(null);markPort(null);setTable(false);setPage(0)
        setOpened(new Set())
        show(null)
      }
    },[record])
    useLayoutEffect(() => {
      if (!active) return
      const el = canvas.current
      let previous = box()
      const target=focus.current
      focus.current = null
      function position({w,h}) {
        if(pendingPause.current?.id===target){
          const hit=architecturePausePoint(scene,target,pendingPause.current.kind,architectureObservation(debug,pause?.path),flow)
          pendingPause.current=null
          if(hit)return revealPause(hit)
        }
        const point=scene.positions.get(target)
        if (record.static && target===scene.root?.id) fit(true)
        else if (point && (record.static || point.node.inside?.attention)) center(point)
        else if (scene.height < h * 1.45 && scene.width < w * 1.35) fit(true)
        else if (point) center(point)
        else fit(false)
      }
      if(restore.current) {
        move(restore.current);restore.current=null
      } else if(previous.w && previous.h && previousScene.current!==base)position(previous)
      previousScene.current=base
      const stage=el.closest('.arch-stage')
      const frameSize=()=>`${stage.clientWidth}/${stage.clientHeight}`
      let frame=frameSize()
      const resize = new ResizeObserver(() => {
        const {w,h} = box()
        if (!w || !h) return
        const dw = w-previous.w, dh = h-previous.h
        const sameFrame=frame===frameSize()
        frame=frameSize()
        if (!previous.w || !previous.h) {
          if(record.static)position({w,h})
          else fit(false)
        }
        else if (dw || dh) move(v => {
          // An input trail can consume another row. Keep a previously fitted
          // model in view, without overriding a manually panned or zoomed view.
          const oldWidth=scene.width*v.z,oldHeight=scene.height*v.z
          const left=v.x+(scene.left||0)*v.z,top=v.y+(scene.top||0)*v.z
          // Opening the training panel changes the viewport only. Preserve
          // zoom and the center so closing it restores the exact position.
          if(!sameFrame&&left>=0&&top>=0&&left+oldWidth<=w-dw+1&&top+oldHeight<=h-dh+1){
            const z=Math.min(v.z,Math.max(.00001,(w-32)/(scene.width||1)),Math.max(.00001,(h-32)/(scene.height||1)))
            return {x:(w-scene.width*z)/2-(scene.left||0)*z,y:(h-scene.height*z)/2-(scene.top||0)*z,z}
          }
          return {...v,x:v.x+dw/2,y:v.y+dh/2}
        })
        previous = {w,h}
      })
      resize.observe(el)
      function wheel(e) {
        e.preventDefault()
        if(editor.gesture.current)return
        const b = el.getBoundingClientRect()
        zoom(e.deltaY>0 ? .88 : 1/.88,e.clientX-b.left,e.clientY-b.top)
      }
      el.addEventListener('wheel',wheel,{passive:false})
      return () => { resize.disconnect(); el.removeEventListener('wheel',wheel) }
    },[base,scene,active])
    useLayoutEffect(()=>{
      if(!active || !ix.calls.has(selected))return
      if(record.static ? !locateToken || located.current===locateToken : previousSelection.current===selected)return
      located.current=locateToken
      previousSelection.current=selected
      show(null)
      locate()
    },[record,ix,active,locateToken,selected,scene.root])
    function followPause(){
      markPort(null);pickInput(null);show(null);setTable(false);setShowTools(false)
      previousSelection.current=pausedId
      select(pausedId)
      const point=architecturePausePoint(scene,pausedId,pause.kind,architectureObservation(debug,pause.path),flow)
      if(point)revealPause(point)
      else {
        pendingPause.current={id:pausedId,kind:pause.kind}
        locate(pausedId)
      }
      if(flowPanel.current)flowPanel.current.scrollTop=0
    }
    useLayoutEffect(()=>{
      if(!active || pausedId==null)return
      const token=`${debug.id}/${pause.seq}`
      if(followed.current===token)return
      followed.current=token
      followPause()
    },[active,debug?.id,pause?.seq,pausedId])
    function reveal(e) {
      const el = e.currentTarget
      if (!el.matches(':focus-visible')) return
      const r = el.getBoundingClientRect(), b = canvas.current.getBoundingClientRect()
      const dx = r.left<b.left || r.right>b.right ? b.left+b.width/2-r.left-r.width/2 : 0
      const dy = r.top<b.top || r.bottom>b.bottom ? b.top+b.height/2-r.top-r.height/2 : 0
      if (dx || dy) move(v=>({...v,x:v.x+dx,y:v.y+dy}))
    }
    const action = (label,fn,props) => ({role:'button',tabIndex:0,'aria-label':label,onClick:fn,onFocus:reveal,
      onKeyDown:e=>{if (e.key==='Enter'||e.key===' ') { e.preventDefault(); e.stopPropagation(); fn() }},...props})
    function portTitle(call,field,i,label){
      const p=flow?.nodes[call.id]?.[field]?.[i]
      if(!record.static)return [call[field]?.[i]?.path,call[field]?.[i]?.shape && t('实测'),label].filter(Boolean).join(' · ')
      const source=p?.shape && archEvidence(p.evidence)
      return [label,source&&!label.includes(source)&&t(source),archOrigin(p,true)].filter(Boolean).join(' · ')
    }
    const boundaryName=kind=>t(kind==='enter'?'输入':'输出')
    const pointAt=(path,kind)=>debug.breakpoints.find(p=>p.path===path && p.kind===kind)
    const change=(path,kind,value)=>{
      if(limits.has(path))return
      const next=architectureBreakpoint(debug,path,kind,value)
      if(next!==debug.breakpoints)debug.setBreakpoints(next)
    }
    const condition=p=>p.occurrence?`${t('第')} ${p.occurrence} ${t('次')}`:t('每次')
    function marker(n,kind,observed){
      const path=n.call.m.path, point=pointAt(path,kind), hit=observed?.hit?.kind===kind
      const reason=limits.get(path)
      const disabled=!!reason || debug.locked || (!point && debug.breakpoints.length>=32)
      const label=reason || [callName(n.call.id),boundaryName(kind),t(point?'移除断点':'添加断点'),point&&condition(point),
        hit&&t('当前暂停'),observed?.[kind]&&architectureMeasuredLabel(observed[kind],Infinity,t),
        disabled&&t(debug.locked?'调试期间已锁定':'最多 32 个断点')].filter(Boolean).join(' · ')
      const y=n.field?n.height/2-12:kind==='enter'?n.height-24:0
      const togglePoint=()=>{
        if(disabled)return
        markPort(null);pickInput(null);show(null)
        previousSelection.current=n.call.id;select(n.call.id)
        change(path,kind,point?null:0)
      }
      return h('g',{className:'arch-break',transform:at(n.inside?-16:-10,y),'data-hit':hit,'data-set':!!point,
        ...action(label,togglePoint,{'aria-disabled':disabled,'aria-pressed':!!point,tabIndex:disabled?-1:0})},
        h('title',null,label),h('rect',{width:28,height:24,rx:8}),
        h('circle',{cx:7,cy:12,r:4}),text(19,16,t(kind==='enter'?'入':'出'),'arch-port-title'))
    }
    // A paused invocation owns exactly one pair of boundaries. Reuse its
    // mapping across every visible port, including the ends of expanded groups.
    const liveBoundaries={}
    function livePorts(call,field,observed){
      if(!observed?.hit)return null
      return liveBoundaries[field]??=architectureLivePorts(call,field,observed,flow,t)
    }
    function ends(n,colour) {
      const observed=architectureObservation(debug,n.call.m?.path)
      const live=n.argument?null:livePorts(n.call,n.field,observed)?.[n.port]
      const withMarker=debug && n.firstBoundary && n.call===scene.root
      const width=n.width-(withMarker?32:16),x=n.width/2+(withMarker?8:0)
      const name=live?archLiveFit(live.name,width):debug && (debug.active||debug.id)?`${n.name} · ${t('静态')}`:n.name
      const measured=live?.state==='current'||live?.state==='paired'
      const value=live?archLiveFit(measured && archExtent(`${t('实测')} ${live.value}`)<=width?`${t('实测')} ${live.value}`:live.value,width):n.shape
      const label=live?`${n.name} · ${live.title}`:n.argument?n.full:`${name} ${n.shape}`
      const canTrace=n.field==='inputs' && (n.port<n.call.inputs?.length ||
        (record.static && !!traceStudioInput(record,ix,n.call.id,null,undefined,flow).inputs[n.port]))
      const pressed=colour==='selected'
      const end=h('g',{key:n.id,className:'arch-end',transform:at(n.x,n.y),'data-tone':n.tone,'data-flow':colour,
        'data-arrange':studioNodeKey(n),
        'data-pause':live?.state==='current'||undefined,'data-live':live?.state,
        ...action(`${t(canTrace?'追踪':'选择')}${label}`,()=>{
          if(pressed)return chooseInput(null,null)
          if(canTrace)return chooseInput(n.call.id,n.port)
          pickInput(null);show(null)
          markPort({scopeId:n.call.id,index:n.port,field:n.field,atSelection:n.call.id});select(n.call.id)
        },{'aria-pressed':pressed})},
        h('title',null,live||n.argument?label:`${name} · ${portTitle(n.call,n.field,n.port,n.shape)}`),
        h('rect',{width:n.width,height:n.height,rx:20}),text(x,18,name,'arch-port-title'),text(x,35,value,'arch-shape'))
      if(!withMarker)return end
      return h('g',{key:n.id},end,h('g',{transform:at(n.x,n.y)},marker(n,n.field==='inputs'?'enter':'exit',observed)))
    }
    function ports(n,out,observed) {
      const y = out ? 16 : n.height-8
      const field=out?'outputs':'inputs'
      const {data,pins}=n.slots[field]
      const live=livePorts(n.call,field,observed),width=(n.width-30-pinGap*pins.length)/Math.max(1,data.length)-10
      return h('g',{className:'arch-ports'},!debug && data.length>0 && text(14,y,out?t('出'):t('入'),'arch-port-title'),
        pins.map(i=>h('rect',{key:`arg-${i}`,className:'arch-arg-pin',x:archPort(n,out,i)-n.x-3,y:(out?0:n.height)-3,width:6,height:6,rx:1},
          h('title',null,n[field][i]))),
        data.map(i=>{
          const s=n[field][i]
          const x = archPort(n,out,i)-n.x
          const port=live?.[i]
          if(port){
            const label=architectureLiveLabel(port,width,t),w=Math.min(width,archExtent(label))+8
            return h('g',{key:i,'data-live':port.state},h('title',null,port.title),
              h('rect',{x:x-w/2,y:y-13,width:w,height:18,rx:5}),
              h('circle',{cx:x,cy:out?0:n.height,r:4}),text(x,y,label,'arch-shape'))
          }
          return h('g',{key:i},h('title',null,portTitle(n.call,field,i,s)),
            h('circle',{cx:x,cy:out?0:n.height,r:3}),text(x,y,s,'arch-shape'))
        }))
    }
    function card(n,colour) {
      if (n.field) return ends(n,colour)
      const control = !!n.children || n.fused
      const desc = !control && n.call.m && api.formulaFor?.(n.call.m)
      const expanded = !!n.inside
      const y = (n.inside ? n.header/2-2 : n.height/2-2)-n.details.length*9
      const pick = () => {
        // Picking the box requests all direct neighbours, including a second
        // input of a merge. Navigating the trace step list stays on its route.
        markPort(null);pickInput(null)
        previousSelection.current=n.id;select(n.id);show(desc && formula?.callId!==n.id ? {callId:n.id} : null)
      }
      const open = () => toggle(n.id)
      const label = `${t(expanded?'收起':'展开')} ${n.name}`
      const header = n.inside ? n.header : n.height
      const observed=architectureObservation(debug,n.call.m?.path)
      const textX=n.width/2+(n.badgeWidth-(control?32:desc?24:0))/2
      return h('g',{key:n.id,transform:at(n.x,n.y),'data-tone':n.tone,'data-flow':colour,'data-related':trace?!!colour:undefined,className:'arch-card','data-pause':observed?.hit?.kind},
        n.inside && h('rect',{className:'arch-frame',width:n.width,height:n.height,rx:16}),
        h('g',{className:'arch-pick','data-arrange':studioNodeKey(n),...action(`${t('选择')} ${n.name}`,pick,{'aria-pressed':colour==='selected','data-containing':!activePort&&n.id===ancestor,'data-alert':!!n.call.alert})},
          h('title',null,[`${n.type} · ${n.name}${record.static?'':` · #${n.id}`}`,...n.details,record.static && n.call.m?.external,
            observed && `${t('实测')} · ${condition(observed.call)} · ${architectureMeasuredLabel(observed.enter,Infinity,t)} → ${observed.hit?.kind==='enter'?t('待计算'):architectureMeasuredLabel(observed.exit,Infinity,t)}`,
            `${debug?t('静态端口')+' · ':''}${n.slots.inputs.data.map(i=>n.inputs[i]).join('  ')} → ${n.slots.outputs.data.map(i=>n.outputs[i]).join('  ')}`,
            ...n.parameters].filter(Boolean).join('\n')),
          h('rect',{className:'arch-body',width:n.width,height:header,rx:12}),
          !n.inside && ports(n,true,observed),
          n.badges.map(([num,kind],i)=>h('g',{key:kind,transform:at(9,header/2+(i-(n.badges.length-1)/2)*25)},
            h('rect',{className:'arch-pill',x:0,y:-11,width:n.badgeWidth,height:22,rx:7}),
            text(n.badgeWidth/2,5,`${num?`${num}× `:''}${t(kind)}`,'arch-count'))),
          text(textX,y+1,n.layerNumber?`${n.type}  ${n.layerNumber}`:n.type,'arch-title'),
          text(textX,y+18,n.id!==ancestor ? n.caption : record.static ? t('内含选中模块') : `${t('内含当前调用')} #${selected}`,'arch-caption'),
          n.details.map((value,i)=>h('text',{key:i,x:textX,y:y+36+i*18,className:'arch-detail',textAnchor:'middle'},value)),
          !n.inside && ports(n,false,observed),
          !control && desc && text(n.width-18,y+9,'ƒ','arch-fn')),
        control && h('g',{className:'arch-toggle',transform:at(n.width-33,y-12),...action(label,open,{'aria-expanded':expanded})},
          h('title',null,label),h('rect',{width:27,height:27,rx:8}),h('path',{d:expanded?'M7 13.5h13':'M7 13.5h13M13.5 7v13'})),
        n.inside && h('g',{transform:at((n.width-n.inside.width)/2-(n.inside.left||0),n.header+4-(n.inside.top||0))},draw(n.inside)),
        debug && marker(n,'enter',observed),debug && marker(n,'exit',observed))
    }
    function wireTitle(edge) {
      if(!record.static)return edge.slot ? t('模型边界') : edge.tensorId!=null ? `Tensor #${edge.tensorId}` : `#${edge.from} → #${edge.to}`
      const lines=edge.evidence.slice(0,8).map(({from,to,conditional})=>{
        const a=ix.calls.get(from)?.m.path || edge.a.name
        const b=ix.calls.get(to)?.m.path || edge.b.name
        return `${conditional?t('条件依赖')+' · ':''}${a} → ${b}`
      })
      if(edge.evidence.length>lines.length)lines.push('…')
      return lines.join('\n')
    }
    function draw(group) {
      if(group.attention){
        const {call}=group.attention,id=call.id
        const model=architectureLiveAttention(group.attention,architectureObservation(debug,call.m?.path),flow,t)
        return drawStudioAttention(model,{h,t,action,arrow,current:formula?.callId===id?formula?.leaf?.id:null,
          onDetail:()=>toggle(id,true),openLeaf:leaf=>{
            markPort(null);pickInput(null)
            previousSelection.current=id
            select(id)
            show(formula?.callId===id && formula.leaf?.id===leaf.id?null:{callId:id,leaf})
          }})
      }
      const {lit,possible,colour}=architectureSelection(group,selected,activePort,trace,related)
      // Draw the active route last, including its matching arrowhead.
      const wires=[[],[]]
      group.links.forEach((edge,i)=>{
        const hot=lit.has(edge),maybe=possible.has(edge)
        wires[Number(hot)].push(h('path',{key:i,className:'arch-link',d:edge.path,markerEnd:`url(#${arrow}${hot?'-lit':''})`,
          'data-conditional':edge.conditional,'data-possible':maybe,'data-lit':hot},
          h('title',null,(maybe?t('可能路径 · 未核实执行')+'\n':'')+wireTitle(edge))))
        for(const {x,y} of edge.forks||[])wires[Number(hot)].push(h('circle',{key:`fork-${i}-${x}-${y}`,cx:x,cy:y,r:hot?4.6:3.2,
          className:'arch-head','data-lit':hot,pointerEvents:'none'}))
      })
      return h('g',null,...wires,group.nodes.map(n=>card(n,colour(n))))
    }
    function callName(id) {
      const c=ix.calls.get(id)
      return (c?.m?.path || c?.m?.type || t('模型')) + (record.static?'':` · #${id}`)
    }
    function shapeLabel(shape,evidence) {
      return architectureShapeLabel({shape,evidence},t)
    }
    function inputEvidence(id,i,evidence) {
      return flow && id===ix.graph.nodes[0]?.id && Array.isArray(shapes?.[i]) ? 'given' : evidence
    }
    function shapeTable() {
      const size=tableSize, pages=Math.ceil(tableRows.length/size), currentPage=Math.min(page,Math.max(0,pages-1))
      const rows=tableRows.slice(currentPage*size,(currentPage+1)*size)
      function cell(call,field) {
        const ports=record.static ? flow?.nodes[call.id]?.[field] : call[field]
        const parameters=!record.static && field==='inputs'?archParameters(call):[]
        const tensors=[]
        for(const [i,p] of (ports||[]).entries()){
          if(record.static&&studioArgumentKind(p)){parameters.push(`${p.name} · ${architectureShapeLabel(p,t)}`);continue}
          tensors.push(h('div',{key:i},h('span',null,record.static?p.name:p.path),' ',h('code',null,record.static?architectureShapeLabel(
            field==='inputs'?{...p,evidence:inputEvidence(call.id,i,p.evidence)}:p,t):shapeLabel(p.shape,'measured')),
            record.static&&p.origin&&h('small',null,' · ',archOrigin(p,true))))
        }
        const empty=record.static?(ports?.length?'无张量':'未知'):(ports?'无张量':'未采集')
        return h('td',null,tensors.length?tensors:t(empty),
          parameters.length>0 && h('div',{className:'arch-parameters'},h('strong',null,t(record.static?'参数':'实测参数')),
            parameters.map((label,i)=>h('code',{key:i},label))))
      }
      return h('div',{className:'arch-table'},
        pages>1 && h('div',{className:'arch-actions'},
          btn('形状表上一页','上一页',()=>setPage(currentPage-1),!currentPage),`${currentPage+1} / ${pages}`,
          btn('形状表下一页','下一页',()=>setPage(currentPage+1),currentPage+1===pages)),
        h('table',{'aria-label':t('模块形状表')},
          h('thead',null,h('tr',null,[record.static?'模块':'调用','输入','输出'].map(s=>h('th',{key:s,scope:'col'},t(s))))),
          h('tbody',null,rows.map(c=>h('tr',{key:c.id,'data-selected':selected===c.id},
            h('th',{scope:'row'},h('button',{type:'button',onClick:()=>jump(c.id)},callName(c.id)),
              flow?.nodes[c.id]?.conditional && h('span',null,t('条件路径')),
              onSource && (c.source || c.m?.source) && btn(`${t('查看源码')} ${callName(c.id)}`,'源码',()=>jump(c.id,true))),
            cell(c,'inputs'),cell(c,'outputs'))))),
        flow?.gaps.length>0 && h('details',{className:'arch-gaps'},h('summary',null,`${t('全图形状证据不足')} · ${flow.gaps.length}`),
          flow.gaps.map((gap,i)=>h('div',{key:i},t(gap)))))
    }
    function topicPanel(){
      if(!topicRows.length)return null
      const focused=topicRows.find(r=>r.step===stepChoice&&r.id===selected)||topicRows.find(r=>r.id===selected)
      const changed=JSON.stringify(drawing.shapes||[])!==JSON.stringify(shapes||[])
      return h('details',{className:'arch-topic-shapes'},
        h('summary',null,t(changed?'专题原形状 · 已更改输入':'专题形状 · 非实测'),'　',focused?.title||diagram.title,
          focused&&h('code',null,'　',focused.text)),
        h('div',{className:'arch-steps'},topicRows.map(row=>h('div',{key:row.step,className:'arch-step'},
          h('button',{type:'button','aria-current':row===focused?'step':undefined,title:`${row.title} · ${row.text}`,
            disabled:!architectureDestination(ix,scopeId,row.id),onClick:()=>{chooseStep(row.step);jump(row.id)}},
            h('strong',null,row.title),h('span',null,row.text))))))
    }
    function tracePanel() {
      const options=candidates.flatMap(({id,inputs})=>inputs.map(({name,shape,control,isNone},index)=>({id,index,
        value:`${id}/${index}`,label:[candidates.length>1 && callName(id),name || `${t('输入')} ${index+1}`,
          control || isNone ? archPortShape(inputs[index]) : Array.isArray(shape) && shapeLabel(shape,inputEvidence(id,index,inputs[index].evidence))].filter(Boolean).join(' · ')})))
      return h('div',{className:'arch-flow',ref:flowPanel},
        topicPanel(),
        h('div',{className:'arch-actions'},
          scope && h('code',{title:callName(scopeId)},callName(scopeId)),
          h('button',{type:'button','aria-expanded':table,onClick:()=>setTable(!table)},t(table?'收起形状表':debug?'静态形状表':'形状表')),
          h('select',{'aria-label':t('追踪输入'),value:input?`${input.scopeId}/${input.index}`:'',disabled:!options.length,
            onChange:e=>{const item=options.find(o=>o.value===e.target.value);chooseInput(item?.id,item?.index)}},
            h('option',{value:''},t(options.length?'追踪输入':'无可追踪输入')),
            options.map(o=>h('option',{key:o.value,value:o.value},o.label))),
          trace && record.static && !ix.graph?.nodes[0]?.signature && h('input',{className:'arch-shape-hint',type:'text','aria-label':t('给定输入形状'),
            title:t('按轴顺序填写形状，未知维用 ?。仅作本地推导，不运行模型。'),maxLength:120,placeholder:t('可选形状，如 1×5×8'),
            value:input.hint||'',onChange:e=>pickInput({...input,hint:e.target.value}),'aria-invalid':seed===null}),
          trace && seed===null && h('span',{role:'alert'},t('形状应为整数或 ?，用 × 分隔。当前只用源码声明。')),
          trace && btn('清除输入追踪','清除',()=>chooseInput(null,null)),
          trace && h('span',{role:'status'},`${trace.steps.length} ${t('步')}`),
          !!trace?.possible?.edgeIds.size && h('span',{title:t('高亮沿已有依赖延伸。路径中的未知形状仍保留为未知。')},t('含可能路径 · 未确认执行'))),
        trace && h('div',{className:'arch-steps',role:'region','aria-label':t('输入路径与形状变化'),key:`${input.scopeId}/${input.index}`},
          trace.steps.map((step,i)=>{
            const id=step.id,c=ix.calls.get(id),name=callName(id)
            const flags=[studioInputRole(c,step),record.static && step.callIndex>0 && `${t('调用点')} ${step.callIndex+1}`,
              step.branch && t('分支'),step.merge && t('合并'),step.conditional && t('条件路径')].filter(Boolean)
            const detail=[name,...flags].join(' · ')
            const outputs=architectureTraceOutputs(step,c,t)
            const incoming=step.inputParameter ? `${step.inputParameter.name} · ${archPortShape(step.inputParameter)}` : shapeLabel(step.inputShape,seed&&i===0?'given':inputEvidence(id,step.inputIndex,step.inputEvidence))
            return h('div',{key:i,className:'arch-step'},
              h('button',{type:'button',onClick:()=>jump(id),'aria-current':id===selected?'step':undefined,title:[detail,incoming,...outputs].join('\n')},
                h('strong',null,`${i+1}  ${detail}`),
                outputs.length===1?h('span',null,incoming,' → ',outputs[0]):[h('span',{key:'in'},incoming),...outputs.map((s,k)=>h('span',{key:k},'→ ',s))]),
              onSource && (c?.source || c?.m?.source) && btn(`${t('查看源码')} ${name}`,'源码',()=>jump(id,true)))
          })),
        trace?.gaps.length>0 && h('details',{className:'arch-gaps'},h('summary',null,`${t('形状或路径证据不足')} · ${trace.gaps.length}`),trace.gaps.map((gap,i)=>h('div',{key:i},t(gap)))),
        table && shapeTable())
    }
    const current = formula && formula.callId===selected && scene.positions.has(selected) ? ix.calls.get(selected) : null
    return h('div',{className:'dls-arch',onKeyDown:e=>{if (e.key==='Escape') show(null)},
      onKeyDownCapture:e=>{if(e.target.closest('.arch-svg,.arch-tools')&&!e.target.isContentEditable)editor.handleKey(e)}},
      h('div',{className:'arch-tools'},
        btn('缩小结构图','−',()=>zoom(.8)),h('span',null,`${Math.round(view.z*100)}%`),btn('放大结构图','＋',()=>zoom(1.25)),
        btn('适应全部结构',scope?'适应':'全图',()=>fit(true)),btn('居中结构图','居中',()=>fit(false)),
        editor.tools,
        btn(record.static?'定位选中模块':'定位选中调用',ancestor?'展开并定位':'定位',()=>locate(),!chosen||selected===scene.root?.id),
        btn('收起一级','收起一级',()=>toggle(lastOpen,opened.has(`dot:${lastOpen}`)),!lastGroup),
        btn('收起全部模块','收起全部',()=>{show(null);setOpened(new Set())},!lastGroup&&!current),
        scope && btn('返回上一级','上一级',()=>back(history.length-1)),
        scope && btn('返回全图','返回全图',()=>back(0)),
        btn(record.static?'只看选中模块':'只看选中调用','只看内部',enter,!chosen || scopeId===selected),
        debug && h('button',{type:'button','aria-expanded':showTools||!!trace,onClick:()=>{
          if(trace)chooseInput(null,null)
          setShowTools(!showTools&&!trace)
        }},t('追踪与形状')),
        pausedId!=null && btn('重新定位当前暂停模块','定位暂停处',followPause),
        pause && pausedId==null && h('span',{role:'status'},t('当前调用未匹配源码模块，请查看实测形状。')),
        record.static && !pause && h('span',{className:'arch-static'},t(debug?'端口默认静态推导':'静态源码 · 未执行')),
        lastGroup && h('code',{className:'arch-location',title:lastGroup.name},lastGroup.name,opened.has(`dot:${lastOpen}`)?'  /  Scaled Dot-Product Attention':'')),
      (!debug||showTools||trace) && tracePanel(),
      h('div',{className:'arch-stage'},h('div',{className:'arch-area'},
        h('svg',{className:'arch-svg',ref:canvas,width:'100%',height:'100%',tabIndex:0,'aria-label':t('模型结构图，方向键平移，加减键缩放'),
          ...editor.props,
          onKeyDown:e=>{
            const delta = {ArrowLeft:[48,0],ArrowRight:[-48,0],ArrowUp:[0,48],ArrowDown:[0,-48]}[e.key]
            if (delta) move(v=>({...v,x:v.x+delta[0],y:v.y+delta[1]}))
            else if (e.key==='+'||e.key==='=') zoom(1.25)
            else if (e.key==='-') zoom(.8)
            else if (e.key==='0') fit(true)
            else return
            e.preventDefault()
          }},
          h('defs',null,[false,true].map(hot=>h('marker',{key:String(hot),id:arrow+(hot?'-lit':''),
            markerWidth:hot?13:8,markerHeight:hot?12:8,refX:hot?12:7,refY:hot?6:4,orient:'auto',markerUnits:'userSpaceOnUse'},
            h('path',{d:hot?'M0 0L13 6L0 12Z':'M0 0L8 4L0 8Z',className:'arch-head','data-lit':hot})))),
          h('g',{transform:`${at(view.x,view.y)} scale(${view.z})`},draw(scene),editor.overlay)),
        editor.feedback&&h('div',{className:'arch-layout-status',role:'status'},editor.feedback),
        !scene.nodes.length && h('div',{className:'arch-none'},t(record.static?'未识别到模块':'未采集到模块调用')),
        current && h('div',{className:'arch-formula',role:'region','aria-label':t('数学定义')},
          h(Formula,{key:`${selected}/${formula.leaf?.id||''}`,module:formula.leaf?.module||current.m,call:current,concept:!!formula.leaf,onClose:()=>show(null)}))),
        training&&h(api.panelBoundary,null,h(TrainingCards,{context:training,active}))),
      h('div',{className:'arch-key'},h('span',{title:editor.hint},t('拖动排布 · Shift 多选 · Alt 取消吸附')),h('span',{className:'arch-swatch','data-flow':'selected'},t('当前选中')),
        h('span',{className:'arch-swatch','data-flow':'linked'},t('关联节点')),
        scene.nodes.some(n=>n.parameters?.length||n.argument)&&h('span',null,t(record.static?'方点 · 参数连接，悬停或看形状表查参数':'实测参数见悬停提示或形状表')),
        h('span',null,t(record.static?'↑ 源码依赖':'↑ 实际传递')),record.static && h('span',null,t('点线箭头 · 条件依赖')),h('span',null,t('┄ 包含子层')),h('span',null,t('虚线箭头 · 数学示意')),h('span',null,t('ƒ 基本算子公式')),h('span',null,t(record.static?'端口按声明和填写值推导 · ? 表示未知维度':'形状来自实测 · 缺少传递证据时留空'))))
  }
}



const dlsPyWords = new Set('and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '))
const dlsPyBuiltins = new Set('abs all any bool bytes callable dict enumerate filter float getattr hasattr int isinstance issubclass len list map max min next object open print property range repr reversed round set slice sorted str sum super tuple type zip Exception ValueError RuntimeError TypeError'.split(' '))
const dlsPyToken = /#[^\r\n]*|(?:br|rb|fr|rf|[rbfu])?(?:'''|"""|'|")|(?:0x[\da-f_]+|0b[01_]+|0o[0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:e[+-]?[\d_]+)?j?)|[_\p{ID_Start}][_\p{ID_Continue}]*|\s+|./iuy
const dlsCodePage = 240

// Only carry open triple quotes and escaped line continuations across physical lines.
function dlsPythonLine(line, quote = '', emit = true, split = false) {
  const parts = []
  let i = 0, previous = '', decorator = false
  while (i < line.length) {
    const from = i
    let kind = '', token = ''
    if (!quote) {
      dlsPyToken.lastIndex = i
      token = dlsPyToken.exec(line)[0]
      i += token.length
      if (token.startsWith('#')) kind = 'comment'
      else if (/["']$/.test(token)) quote = token.match(/["']+$/)[0]
      else if (/^\.?\d/.test(token)) kind = 'number'
      else if (/^[_\p{ID_Start}]/u.test(token)) {
        if (previous === 'def' || previous === 'class') kind = 'definition'
        else if (decorator) kind = 'decorator'
        else if (dlsPyWords.has(token)) kind = 'keyword'
        else if (['True','False','None'].includes(token)) kind = 'constant'
        else if (['self','cls'].includes(token)) kind = 'receiver'
        else if (previous !== '.' && dlsPyBuiltins.has(token)) kind = 'builtin'
        else if (/^\s*\(/.test(line.slice(i))) kind = 'call'
        else if (/^[A-Z]/.test(token)) kind = 'type'
        else if (split) kind = 'identifier'
      } else if (token === '@' && !previous) {
        decorator = true
        kind = 'decorator'
      } else if (/[+\-*/%=<>|&^~@:]/.test(token)) kind = 'operator'
      if (token === '(') decorator = false
      if (token.trim()) previous = token
    }
    if (quote) {
      kind = 'string'
      let continued = false
      while (i < line.length) {
        if (line.startsWith(quote, i)) {
          i += quote.length
          quote = ''
          break
        }
        if (line[i++] === '\\') {
          if (i === line.length) continued = true
          else i++
        }
      }
      if (quote.length === 1 && !continued) quote = ''
    }
    if (emit) {
      const text = line.slice(from, i)
      if (split) parts.push({ kind, text, column: from })
      else if (parts.at(-1)?.kind === kind) parts.at(-1).text += text
      else parts.push({ kind, text })
    }
  }
  return { parts, quote: !line && quote.length === 1 ? '' : quote }
}

// Keep the original separators for citations. DOM offsets are UTF-16, displayed
// columns count code points, with a one-based exclusive end boundary.
function dlsSourceIndex(data, file, sha256) {
  const full = typeof data?.fullText === 'string'
  const text = full ? data.fullText : data?.text
  const first = full ? 1 : data?.startLine
  if (typeof text !== 'string' || !Number.isSafeInteger(first) || first < 1 || !file || !sha256) throw new Error('缺少可核验的源码或版本信息。')
  // Compact offsets also bound memory for newline-heavy uploads.
  const chunks = [new Uint32Array(4096)]
  let count = 1
  for (const match of text.matchAll(/\r\n?|\n/g)) {
    if (count % 4096 === 0) chunks.push(new Uint32Array(4096))
    chunks.at(-1)[count++ % 4096] = match.index + match[0].length
  }
  function offset(n) {
    const i = n - first
    return i < count ? chunks[Math.floor(i / 4096)]?.[i % 4096] : undefined
  }
  function line(n) {
    const i = n - first
    if (!Number.isSafeInteger(n) || i < 0 || i >= count) return undefined
    return text.slice(offset(n), offset(n + 1)).replace(/[\r\n]+$/, '')
  }
  return { file, sha256, text, first, last: first + count - 1, line, offset }
}

function dlsSourceSnippet(doc, a, b) {
  if (!a || !b) return null
  if (a.line > b.line || (a.line === b.line && a.offset > b.offset)) [a, b] = [b, a]
  const column = p => {
    const s = doc.line(p.line)
    if (s == null || !Number.isInteger(p.offset) || p.offset < 0 || p.offset > s.length ||
        (/[\uD800-\uDBFF]/.test(s[p.offset - 1]) && /[\uDC00-\uDFFF]/.test(s[p.offset]))) return 0
    let count = 1
    for (const c of s.slice(0, p.offset)) count++
    return count
  }
  const startColumn = column(a), endColumn = column(b)
  if (!startColumn || !endColumn) return null
  const text = doc.text.slice(doc.offset(a.line) + a.offset, doc.offset(b.line) + b.offset)
  return text ? { file: doc.file, line: a.line, startLine: a.line, endLine: b.line, startColumn, endColumn, text, sha256: doc.sha256 } : null
}

function dlsLineSelection(doc, anchor, n) {
  const first = Math.min(anchor, n), last = Math.max(anchor, n)
  return dlsSourceSnippet(doc, { line: first, offset: 0 }, { line: last, offset: doc.line(last)?.length })
}

function dlsIsSymbol(part) {
  return ['identifier','receiver','definition','call','type','builtin','decorator'].includes(part.kind) && part.text !== '@'
}

const dlsSymbolChars = 512 * 1024, dlsSymbolFiles = 32

function dlsSymbolPlan(found, definition) {
  const { definitions, matches } = found
  if (!definition) return { items: matches, label: '同名项' }
  if (definitions.length === 1) return { target: definitions[0] }
  return definitions.length ? { items: definitions, label: '请选择定义候选' } : { items: matches, label: '未确定定义，显示同名项' }
}

function dlsSymbolHistory(history, origin) {
  return origin ? [...history.slice(-31), origin] : history.slice(0, -1)
}

function dlsSourcePage(doc, line) {
  return Math.floor((line - doc.first) / dlsCodePage)
}

// A return target is a fresh object. When a declaration and a call share a
// line, prefer the role the user was reading before the jump.
function dlsSourceRole(loc, definition, sites) {
  const same = other => !!loc && other?.file === loc.file && other.line === loc.line
  const call = sites.find(same)
  if (!same(definition)) return call ? 'call' : null
  if (!call || loc === definition) return 'definition'
  return loc.originRole || (loc.role === 'definition' ? 'definition' : 'call')
}

function dlsVersion(record, file) {
  const files = record.source?.files
  return files && Object.hasOwn(files, file) && file.endsWith('.py') ? files[file] : null
}

// The bridge checks the bytes against the manifest. Keep its expected version
// across the await as well, including when reopening an earlier result.
async function dlsSymbolDocument(api, record, trusted, doc, site, current) {
  const { file, sha256 } = site
  const valid = () => current() && sha256 && dlsVersion(record, file) === sha256 && dlsVersion(record, doc.file) === doc.sha256
  if (!valid()) return null
  if (file === doc.file) return doc
  if (!trusted) return null
  const data = await api.source(record, file, 1)
  if (!valid() || typeof data?.fullText !== 'string') return null
  if (data.fullText.length > dlsSymbolChars) throw new RangeError('源码超过查找上限。')
  return dlsSourceIndex(data, file, sha256)
}

async function dlsSearchSource(api, record, trusted, doc, hit, current, definition = false) {
  if (!current() || dlsVersion(record, doc.file) !== doc.sha256) return null
  const files = Object.keys(record.source.files).filter(f => f !== doc.file && dlsVersion(record, f))
  const docs = [doc], total = files.length + 1
  let chars = doc.text.length, lines = doc.last - doc.first + 1
  if (doc.first !== 1 || chars > dlsSymbolChars || lines > 50000) return { limited: true, total }
  // A local binding needs no reads of the other project files. A right-click
  // listing, on the other hand, intentionally includes unrelated names.
  const local = definition && trusted && files.length ? dlsLookupSymbols(docs, hit) : null
  const localOnly = !!local?.definitions.length && local.definitions.every(d => d.kind !== '导入')
  if (trusted && !localOnly) {
    const candidates = files.slice(0, dlsSymbolFiles - 1).map(file => ({ file, sha256: dlsVersion(record, file) }))
    for (const site of candidates) {
      if (!current()) return null
      if (chars >= dlsSymbolChars || lines >= 50000) break
      let next
      try { next = await dlsSymbolDocument(api, record, trusted, doc, site, current) } catch (e) {
        if (dlsVersion(record, site.file) !== site.sha256) return null
        if (e instanceof RangeError) break
        continue
      }
      if (!next) return null
      chars += next.text.length
      lines += next.last
      if (chars > dlsSymbolChars || lines > 50000) break
      docs.push(next)
    }
  }
  if (!current() || docs.some(d => dlsVersion(record, d.file) !== d.sha256)) return null
  const { definitions, matches, truncated } = localOnly ? local : dlsLookupSymbols(docs, hit)
  const byFile = new Map(docs.map(d => [d.file, d]))
  const annotate = item => {
    const source = byFile.get(item.file)
    const columnNumber = Array.from(source.line(item.line).slice(0, item.column)).length + 1
    return { ...item, sha256: source.sha256, columnNumber }
  }
  return { definitions: definitions.map(annotate), matches: matches.map(annotate), truncated, total, count: docs.length, localOnly }
}

function dlsDomPoint(root, node, offset) {
  if (!node || !root.contains(node)) return null
  if (node === root) {
    const row = root.children[offset]
    if (row) return { line: Number(row.dataset.line), offset: 0 }
    return { line: Number(root.lastElementChild.dataset.line), offset: root.lastElementChild.textContent.length }
  }
  const row = (node.nodeType === 1 ? node : node.parentElement)?.closest('[data-line]')
  if (!row || row.parentElement !== root) return null
  const range = root.ownerDocument.createRange()
  range.setStart(row, 0)
  range.setEnd(node, offset)
  return { line: Number(row.dataset.line), offset: range.toString().length }
}

function createCodeViewer(React, api) {
  const { createElement: h, useState, useRef, useMemo, useEffect, useLayoutEffect } = React
  const t = s => api.t?.(s) || s
  const button = (label, onClick, props) => h('button', { type: 'button', onClick, ...props }, label)
  const bar = (...items) => h('div', { className: 'dls-codeview-bar' }, ...items)
  const title = m => m?.path || m?.type || t('未登记模块')

  function Editor({ doc, site, jump, publish, record, trusted, navigate, back, originRole }) {
    const target = site.line
    const [page, setPage] = useState(dlsSourcePage(doc, target))
    const [selection, setSelection] = useState(null)
    const [search, setSearch] = useState(null)
    const root = useRef(null), viewport = useRef(null), anchor = useRef(null), serial = useRef(0)
    useLayoutEffect(() => () => { serial.current++ }, [doc, record, jump])
    const dismiss = () => { serial.current++; setSearch(null) }
    const fail = () => setSearch({ error: t('无法核验该位置，请重新核验源码。') })
    async function open(item, origin, scope) {
      const id = ++serial.current, current = () => serial.current === id
      viewport.current.focus({ preventScroll: true })
      setSearch({ busy: true })
      try {
        const next = await dlsSymbolDocument(api, record, trusted, doc, item, current)
        if (!current()) return
        if (!next?.line(item.line)?.startsWith(item.name, item.column)) return fail()
        navigate(next, scope ? { ...item, scope } : item, origin)
      } catch { if (current()) fail() }
    }
    async function lookup(e) {
      const word = e.target.closest('[data-symbol]')
      if (!word || !root.current.contains(word)) return
      e.preventDefault()
      e.stopPropagation()
      viewport.current.focus({ preventScroll: true })
      const hit = { file: doc.file, sha256: doc.sha256, line: Number(word.parentElement.dataset.line),
        column: Number(word.dataset.symbol), name: word.textContent }
      if (hit.line === site.line) hit.originRole = originRole
      const id = ++serial.current, current = () => serial.current === id, definition = e.ctrlKey
      setSearch({ busy: true, hit })
      try {
        const found = await dlsSearchSource(api, record, trusted, doc, hit, current, definition)
        if (!current()) return
        if (!found) return fail()
        if (found.limited) return setSearch({ error: t('仅支持完整源码，单次最多查找 524288 个 UTF-16 单元、5 万行。') })
        const plan = dlsSymbolPlan(found, definition)
        const scope = found.localOnly ? t('已定位到当前文件') : `${t('已查')} ${found.count}/${found.total} ${t('个文件')}` +
          (!trusted ? t(' · 仅本地已核验文件') : found.count < found.total ? t(' · 部分文件未核验或超限') : '') +
          (found.truncated ? t(' · 已达分析或结果上限') : '')
        if (plan.target) return open(plan.target, hit, scope)
        setSearch({ hit, scope, ...plan })
      } catch { if (current()) fail() }
    }
    function keyDown(e) {
      if (e.key !== 'Escape') return
      if (!search) return clear()
      e.stopPropagation()
      dismiss()
      viewport.current.focus({ preventScroll: true })
    }
    function panel() {
      if (!search) return null
      const { hit, items, scope } = search
      const label = search.busy ? t('正在核验源码…') : search.error || t(search.label)
      return h('div', { className: 'dls-codeview-results' },
        bar(h('strong', { role: 'status' }, label, hit && ` · ${hit.name}`, items && ` (${items.length})`),
          scope && h('span', null, scope),
          button(search.busy ? t('取消') : t('关闭'), dismiss, { title: 'Esc' })),
        items && h('div', { className: 'dls-codeview-list' }, items.map(item => {
          const role = item.role === 'definition' ? (item.name === hit.name ? t('定义') : t('别名来源')) : item.role === 'reference' ? t('同一绑定引用') : t('仅同名')
          const kind = ['引用','同名'].includes(item.kind) ? '' : ` · ${t(item.kind)}`
          return button(`${role}${kind} · ${item.name} · ${item.file} · L${item.line}:${item.columnNumber}`,
            () => open(item, hit, scope), { key: `${item.file}:${item.line}:${item.column}`, 'data-role': item.role })
        })))
    }
    const first = doc.first + page * dlsCodePage, last = Math.min(doc.last, first + dlsCodePage - 1)
    const quotes = useMemo(() => [''], [doc])
    const rows = useMemo(() => {
      let start = Math.min(page, quotes.length - 1), quote = quotes[start]
      const result = []
      let budget = 24000
      for (let n = doc.first + start * dlsCodePage; n <= last; n++) {
        const text = doc.line(n), visible = n >= first
        const highlighted = visible && text.length <= 24000 && (budget > 0 || n === target)
        const parsed = dlsPythonLine(text, quote, highlighted, true)
        quote = parsed.quote
        if ((n + 1 - doc.first) % dlsCodePage === 0) quotes[(n + 1 - doc.first) / dlsCodePage] = quote
        if (!visible) continue
        budget -= parsed.parts.length
        const content = highlighted ? parsed.parts.map(part => {
          const { text, kind, column } = part
          if (!kind) return text
          const symbol = dlsIsSymbol(part)
          return h('span', { key: column, 'data-token': kind, 'data-symbol': symbol ? column : undefined,
            'data-match': symbol && search?.hit?.name === text || undefined,
            'data-focus': symbol && n === target && site.column === column && site.name === text || undefined }, text)
        }) : text
        result.push(h('div', { key: n, 'data-line': n, 'data-target': n === target,
          'data-selected': !!selection && n>=selection.startLine && n<=selection.endLine }, text ? content : h('br')))
      }
      return result
    }, [first, last, doc, target, site, quotes, page, selection?.startLine, selection?.endLine, search?.hit?.name])
    useLayoutEffect(() => {
      const box = viewport.current, row = root.current.querySelector('[data-target=true]')
      box.scrollTop = row ? row.offsetTop - box.clientHeight * .35 : 0
      const token = row?.querySelector('[data-focus]')
      if (token) {
        box.scrollLeft = Math.max(0, token.offsetLeft - Math.max(root.current.offsetLeft + 8, box.clientWidth * .35))
        box.focus({ preventScroll: true })
      }
    }, [first, jump, target])
    function choose(value) {
      setSelection(value)
      publish.current?.(value)
    }
    function clear() {
      anchor.current = null
      const s = root.current.ownerDocument.getSelection()
      if (s?.anchorNode && root.current.contains(s.anchorNode)) s.removeAllRanges()
      choose(null)
    }
    useEffect(() => {
      const body = root.current, owner = body.ownerDocument
      function capture() {
        const s = owner.getSelection()
        if (!s || !body.contains(s.anchorNode)) return
        if (s.isCollapsed) {
          if (anchor.current == null) choose(null)
          return
        }
        anchor.current = null
        choose(dlsSourceSnippet(doc, dlsDomPoint(body, s.anchorNode, s.anchorOffset), dlsDomPoint(body, s.focusNode, s.focusOffset)))
      }
      owner.addEventListener('selectionchange', capture)
      return () => owner.removeEventListener('selectionchange', capture)
    }, [doc])
    const numbers = []
    for (let n = first; n <= last; n++) {
      const selected = selection && n >= selection.startLine && n <= selection.endLine
      numbers.push(button(String(n), e => {
        const s = root.current.ownerDocument.getSelection()
        if (s?.anchorNode && root.current.contains(s.anchorNode)) s.removeAllRanges()
        if (!e.shiftKey || anchor.current == null) anchor.current = n
        choose(dlsLineSelection(doc, anchor.current, n))
      }, { key: n, 'aria-label': `${t('选择第')} ${n} ${t('行')}`, 'aria-pressed': !!selected, 'data-target': n === target }))
    }
    function turnPage(next) {
      if (search?.busy) dismiss()
      setPage(next)
    }
    return h('div', { className: 'dls-codeview-editor', onKeyDown: keyDown },
      bar(h('span', null, `L${first}–${last} / ${doc.last}`), doc.last >= doc.first + dlsCodePage && h(React.Fragment, null,
        button(t('上一页'), () => turnPage(page - 1), { disabled: !page }), button(t('下一页'), () => turnPage(page + 1), { disabled: last === doc.last })),
        h('span', { role: 'status' }, selection ? `L${selection.startLine}:${selection.startColumn} → L${selection.endLine}:${selection.endColumn}` : t('拖选文字，或点行号后按 Shift 点另一行')),
        button(t('取消选择'), clear, { disabled: !selection && anchor.current == null })),
      bar(back && button(t('返回上一处'), () => open(back)), t('右键查同名 · Ctrl + 右键转到定义 · Esc 关闭'), !search && site.scope),
      panel(),
      h('div', { className: 'dls-codeview-viewport', ref: viewport, tabIndex: 0, 'aria-label': t('已核验源码') },
        h('div', { className: 'dls-codeview-gutter' }, numbers),
        h('div', { className: 'dls-codeview-text', ref: root, onContextMenu: lookup,
          onPointerDown: e => { if (e.button === 0 && !e.shiftKey) clear() } }, rows)))
  }

  function VerifiedFile({ record, loc, trusted, jump, publish, selectionKey, prepared, navigate, back, originRole }) {
    const [result, show] = useState(null)
    const request = useRef(0)
    const hash = record.source?.files?.[loc.file]
    async function load(file) {
      const id = ++request.current
      show({ busy: true })
      publish.current?.(null)
      try {
        if (!hash || dlsVersion(record, loc.file) !== hash) throw new Error(t('缺少可核验的源码或版本信息。'))
        const data = file ? await api.localSource(record, loc, file) : await api.source(record, loc.file, 1)
        if (id !== request.current) return
        if (hash !== dlsVersion(record, loc.file)) throw new Error(t('源码版本不一致。'))
        const doc = dlsSourceIndex(data, loc.file, hash)
        if (doc.line(loc.line) == null) throw new Error(t('源码行号不匹配。'))
        show({ doc })
      } catch (e) {
        if (id === request.current) show({ error: String(e.message || e) })
      }
    }
    useLayoutEffect(() => {
      if (prepared?.file === loc.file && prepared.sha256 === hash) show({ doc: prepared })
      else if (trusted) load()
      else show(null)
      return () => { request.current++; publish.current?.(null) }
    }, [record, trusted, loc.file, hash])
    useLayoutEffect(() => { publish.current?.(null) }, [loc.line, selectionKey, jump])
    return h(React.Fragment, null,
      bar(h('code', null, `${loc.file} · L${loc.line}`), result?.doc && h('small', { title: hash }, `✓ SHA-256 ${hash.slice(0, 12)}`),
        trusted ? button(t('重新核验'), () => load(), { disabled: result?.busy }) : h('label', null, t('选择本地源码，仅在浏览器内核验'),
          h('input', { type: 'file', accept: '.py', onChange: e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) load(file) } }))),
      result?.busy && h('progress', { 'aria-label': t('正在核验源码') }),
      result?.error && h('p', { role: 'alert' }, result.error, ' ', t('请重新核验原始文件。')),
      result?.doc && (result.doc.line(loc.line) == null ? h('p', { role: 'alert' }, t('源码行号不匹配，请重新核验。')) :
        h(Editor, { key: `${selectionKey}/${loc.line}/${jump}`, doc: result.doc, site: loc, jump, publish, record, trusted, navigate, back, originRole })))
  }

  return function SourceView({ record, ix, m, call, go, select, trusted, onSelection, onLocation }) {
    const {sites,definition,location}=useMemo(()=>studioSourceLocations(m,call),[m,call])
    const [choice, setChoice] = useState(null)
    const [jump, setJump] = useState(0)
    const publish = useRef(onSelection)
    publish.current = onSelection
    const selectionKey=`${m?.id}/${call?.id}`
    const files = record.source?.files
    const active = choice && choice.m===m && choice.call===call && choice.record===record && choice.files===files && choice.trusted===trusted &&
      (!choice.doc || choice.doc.sha256===dlsVersion(record, choice.doc.file) && choice.history.every(item => dlsVersion(record, item.file) === item.sha256)) ? choice : null
    useLayoutEffect(()=>{ if (choice && !active) { setChoice(null); onLocation?.(null) } },[choice,active])
    const loc = active?.site ?? location
    const originRole=dlsSourceRole(loc,definition,sites)
    const atDefinition=originRole==='definition'
    function visit(site, doc, history) {
      setChoice({record,files,trusted,m,call,site,doc,history})
      setJump(prev=>prev+1)
      onLocation?.(site)
    }
    const history = active?.history ?? []
    function navigate(doc, site, origin) {
      visit(site, doc, dlsSymbolHistory(history, origin))
    }
    function choose(site){
      if(!ix.static && !call && site!==definition){
        const matches=m.instances.filter(c=>c.source?.file===site.file && c.source.line===site.line)
        if(matches.length===1)return go(matches[0].first)
      }
      visit(site)
    }
    const same = x => x && x.file === loc.file && x.line === loc.line
    const related = useMemo(() => !loc ? [] : [
      ...(atDefinition ? Array.from(ix.modules.values()).filter(x => same(x.source)).map(x => button(title(x), () => select(x), { key: `m${x.id}` })) : []),
      ...Array.from(ix.calls.values()).filter(c => atDefinition ? !ix.static && same(c.m?.source) : (c.callSites??[c.source]).some(same)).map(c => button(ix.static ? title(c.m) : `#${c.id} ${title(c.m)}`, () => go(ix.static?c.id:c.first), { key: `c${c.id}`, 'aria-pressed': call?.id === c.id }))
    ], [ix, atDefinition, loc, call, go, select])
    const label=site=>{
      if(ix.static && call?.parent==null)return t('前向入口')
      const matches=x=>x?.file===site.file && x.line===site.line
      if(matches(call?.functionalSite))return t('参数引用')
      if(matches(call?.conditionalSite))return t('条件调用')
      return t('调用位置')
    }
    return h('section', { className: 'dls-codeview dls-scroll' },
      bar(h('strong',null,title(m)),sites.length>1 && t('有多处候选位置，请选择'),
        sites.map(site=>button(sites.length===1?label(site):`${label(site)} · ${site.file} · L${site.line}`,
          ()=>choose(site),{key:`${site.file}:${site.line}`,'aria-pressed':originRole==='call'&&same(site)})),
        button(t('定义行'),()=>choose(definition),{disabled:!definition,'aria-pressed':!!definition&&atDefinition})),
      !loc ? !sites.length && h('p', null, t('当前选区没有对应的项目源码位置')) : h(React.Fragment, null,
        h(VerifiedFile, { key: `${record.runId}/${trusted}/${loc.file}`, record, loc, trusted, jump, publish, selectionKey,
          prepared: active?.doc, navigate, back: history.at(-1), originRole }),
        h('div', { className: 'dls-codeview-related' }, h('strong', null, t(ix.static?'同一行的源码节点':'同一行的模块与调用')), related.length ? related : t('没有匹配的调用'))))
  }
}


const trainingKinds = {
  loss: ['损失', '损失函数', 'M3 5Q12 31 21 5M12 14v-4M10 12h4'],
  optimizer: ['优化器', '优化器', 'M3 6h5m4 0h9M3 12h10m4 0h4M3 18h3m4 0h11M12 6a2 2 0 1 1-4 0a2 2 0 1 1 4 0M17 12a2 2 0 1 1-4 0a2 2 0 1 1 4 0M10 18a2 2 0 1 1-4 0a2 2 0 1 1 4 0'],
  scheduler: ['调度', '学习率调度器', 'M3 4v16h18M6 7h5v5h5v4h5']
}
const trainingOrigins = {config:'配置选中',index:'项目声明',candidate:'声明候选',code:'源码候选'}
const trainingRoles = {formula:'公式',definition:'定义',construct:'构造',call:'调用'}

// A different run, configuration or model mounts an independent reader. A new
// object representing the same context (for example during a pan) does not.
function trainingContextKey({model,revision,experiment,runId}) {
  const config=experiment && {head:experiment.head,digest:experiment.digest,file:experiment.file,mode:experiment.mode}
  return JSON.stringify({model,revision,experiment:config??null,runId})
}

function trainingSections(data) {
  const items=data?.items||[]
  return Object.keys(trainingKinds).flatMap(kind=>{
    const entries=items.filter(item=>item.kind===kind)
    if(kind==='scheduler'&&!entries.length)return []
    const rows=Object.keys(trainingOrigins).flatMap(source=>entries.filter(item=>item.source===source)
      .map(item=>({...item,origin:trainingOrigins[source]})))
    if(kind==='loss')rows.sort((a,b)=>Number(!!b.formula)-Number(!!a.formula))
    return [{kind,rows}]
  })
}

function trainingDetailGroups(details) {
  const metadata=[],parameters=[]
  for(const row of details){
    if(['来源','实验','版本','实验臂','预设','组件','实现','外部实现','源码'].includes(row.label))metadata.push(row)
    else parameters.push(row)
  }
  return {metadata,parameters}
}

function trainingCodeRows(data,site) {
  const doc=dlsSourceIndex(data,site.file,data.sha256)
  if(doc.line(site.line)==null)throw Error('源码位置已失效。')
  const rows=[],first=Math.max(doc.first,site.line-16),last=Math.min(doc.last,site.line+16)
  let quote='',budget=24000
  for(let n=doc.first;n<=last;n++){
    const text=doc.line(n)
    const color=n>=first && text.length<=24000 && (budget>0||n===site.line)
    const parsed=dlsPythonLine(text,quote,color)
    quote=parsed.quote
    if(n<first)continue
    budget-=parsed.parts.length
    rows.push({line:n,target:n===site.line,parts:color?parsed.parts:[{text}]})
  }
  return rows
}

// Revocation is local. No cancellation or retry is sent to a running model.
function trainingReader() {
  let generation=0
  return {
    invalidate(){generation++},
    async read(load,accept,reject){
      const request=++generation
      try {
        const response=await load()
        if(request===generation)accept(response)
      } catch {
        if(request===generation)reject()
      }
    }
  }
}

// Keep long formulas breakable at term boundaries, even in the narrow drawer.
const lossNames={charbonnier:'Charbonnier',balanced_l1:'Bal-L1',ssim:'SSIM',focal:'Focal',dice:'Dice',lpips:'LPIPS',mse:'MSE',mae:'MAE',l1:'L1',l2:'L2',ce:'CE',bce:'BCE'}
function lossEquations(formula){
  if(!formula)return []
  if(formula.kind==='sum'){
    const rows=[]
    for(const {name,weight,optional} of formula.terms){
      const label=Object.hasOwn(lossNames,name)?lossNames[name]:name
      const previous=rows.at(-1)
      const term={label,weight:weight===1?'':String(weight),sign:rows.length?'+':'='}
      if(!previous||previous.optional!==optional||previous.terms.length>=2||
          previous.terms[0].label.length+label.length+previous.terms[0].weight.length+term.weight.length>20)
        rows.push({optional,terms:[term]})
      else previous.terms.push(term)
    }
    return rows
  }
  const {kind,reduction}=formula
  const expression={mse:'(ŷ − y)²',mae:'|ŷ − y|',ce:'−∑ₖ yₖ log pₖ',bce:'−y log p − (1−y) log(1−p)',logits:'−y log p − (1−y) log(1−p)'}[kind]
  if(!expression)return []
  const note={ce:'p = softmax(z)，按有效样本',logits:'p = σ(z)',bce:'p 为预测概率'}[kind]
  return [{expression,reduction,note}]
}

function createTrainingCards(React,api) {
  const {createElement:h,useLayoutEffect,useMemo,useRef,useState}=React,{t}=api
  const button=(text,onClick,props)=>h('button',{type:'button',onClick,...props},t(text))

  function Equation({formula}){
    const rows=lossEquations(formula)
    if(!rows.length)return null
    return h('div',{className:'dls-loss-math',role:'group','aria-label':t('损失函数公式'),tabIndex:0},
      rows.map(({terms,optional,expression,reduction,note},i)=>h('div',{key:i,className:'dls-loss-line'},
        optional&&h('small',null,t('可选')),
        terms?h('math',null,i===0&&h('mi',null,'ℒ'),...terms.map(({sign,weight,label},j)=>h('mrow',{key:j},
          h('mo',null,sign),weight&&h('mn',null,weight),h('msub',null,h('mi',null,'ℒ'),h('mtext',null,label))))):
        h('math',null,h('mi',null,'ℒ'),h('mo',null,'='),reduction!=='none'&&h('mi',null,reduction),
          h('mtext',null,reduction==='none'?expression:`(${expression})`)),
        note&&h('small',null,t(note)))))
  }

  function Code({site,rows}) {
    const viewport=useRef(null),target=useRef(null)
    useLayoutEffect(()=>{
      const box=viewport.current,line=target.current
      if(box&&line)box.scrollTop=line.offsetTop-(box.clientHeight-line.offsetHeight)/2
    },[rows])
    return h('div',{className:'dls-training-code'},
      h('code',null,`${t(trainingRoles[site.role])} · ${site.file} · L${site.line}`),
      h('div',{ref:viewport,className:'dls-codeview-viewport',tabIndex:0,role:'region','aria-label':`${t('源码上下文')} · L${site.line}`},
        h('div',{className:'dls-codeview-gutter','aria-hidden':true},rows.map(r=>h('div',{key:r.line,'data-target':r.target},r.line))),
        h('div',{className:'dls-codeview-text'},rows.map(r=>h('div',{key:r.line,'data-line':r.line,'data-target':r.target,
          'aria-current':r.target?'location':undefined,ref:r.target?target:null},
          r.parts.map(({text,kind},i)=>kind?h('span',{key:i,'data-token':kind},text):text))))))
  }

  function Entry({item,onSource}) {
    const {source,name,origin,details=[],sites=[]}=item
    const {metadata,parameters:values}=trainingDetailGroups(details)
    const parameters=parts=>h('dl',null,parts.map(({label,value},i)=>h('div',{key:i},h('dt',null,t(label)),h('dd',null,value))))
    const links=parts=>parts.map(site=>h('button',{key:site.id,type:'button',className:'dls-training-link',
      title:site.name,'aria-label':`${name} · ${t(origin)} · ${t(trainingRoles[site.role])} · ${site.file} · L${site.line}`,
      onClick:e=>onSource(site,e.currentTarget)},
      h('span',null,t(trainingRoles[site.role])),h('code',null,site.file),h('strong',null,`L${site.line}`)))
    return h('article',null,
      h('div',{className:'dls-training-name'},h('strong',null,name),h('span',{'data-source':source},t(origin))),
      item.formula&&h(Equation,{formula:item.formula}),
      metadata.length>0&&h('small',null,metadata.map(({label,value})=>`${t(label)} ${value}`).join(' · ')),
      values.length?parameters(values.slice(0,5)):!item.formula&&h('small',null,t('暂无可核实的参数。')),
      values.length>5&&h('details',null,h('summary',null,`${t('更多参数')} · ${values.length-5}`),parameters(values.slice(5))),
      sites.length?links(sites.slice(0,3)):h('small',null,t('未找到可核实的项目内源码位置。')),
      sites.length>3&&h('details',null,h('summary',null,`${t('更多位置')} · ${sites.length-3}`),links(sites.slice(3))))
  }

  function Reader({identity,active}) {
    const query=useMemo(()=>JSON.parse(identity),[identity])
    const reader=useMemo(trainingReader,[])
    const [data,setData]=useState(null),[error,fail]=useState(''),[kind,choose]=useState('')
    const [source,show]=useState(null)
    const buttons=useRef({}),origin=useRef(null),back=useRef(null),heading=useRef(null),restore=useRef(false)
    const panel=React.useId(),panelRef=useRef(null)
    const sections=useMemo(()=>trainingSections(data),[data])
    const current=sections.find(section=>section.kind===kind)
    function refresh(){
      show(null);fail('');setData(null);origin.current=null
      reader.read(()=>api.trainingCards(query),result=>{
        if(!result?.snapshot||!Array.isArray(result.items)||!Array.isArray(result.warnings))throw Error()
        setData(result)
        if(!result.items.some(item=>item.kind==='scheduler')){
          if(panelRef.current?.matches('[data-kind=scheduler]:focus-within'))buttons.current.loss?.focus({preventScroll:true})
          choose(k=>k==='scheduler'?'':k)
        }
      },()=>fail('无法核验训练组件，请刷新重试。若项目版本已变化，请重新分析模型。'))
    }
    useLayoutEffect(()=>{
      if(active)refresh()
      else {show(null);setData(null);origin.current=null;restore.current=false}
      return ()=>reader.invalidate()
    },[active,query,reader])
    useLayoutEffect(()=>{
      if(!active)return
      if(source)back.current?.focus({preventScroll:true})
      else if(restore.current){
        const button=origin.current
        if(button?.isConnected)button.focus({preventScroll:true})
        else heading.current?.focus({preventScroll:true})
        restore.current=false
      }
    },[!!source,active])
    function select(next){
      if(source)reader.invalidate()
      show(null);origin.current=null
      choose(next===kind?'':next)
      const target=buttons.current[next]||buttons.current.loss
      target?.focus({preventScroll:true})
    }
    function readCode(site,button){
      origin.current=button
      show({site})
      reader.read(()=>api.trainingSource(query,data.snapshot,site),result=>{
        show({site,rows:trainingCodeRows(result,site)})
      },()=>{
        restore.current=panelRef.current?.matches(':focus-within')
        origin.current=null;show(null);setData(null)
        fail('源码位置无法核验，请刷新组件或重新分析模型。')
      })
    }
    function goBack(){reader.invalidate();restore.current=true;show(null)}
    function keyDown(e){
      if(e.key==='Escape'&&kind){e.preventDefault();e.stopPropagation();source?goBack():select(kind)}
    }
    const title=kind&&t(trainingKinds[kind][1])
    function entries(){
      if(error)return h('div',{role:'alert'},t(error))
      if(!data)return h('p',{role:'status'},t('正在核验训练组件…'))
      const rows=current?.rows||[]
      const cards=(list)=>list.map((item,i)=>h(Entry,{key:i,item,onSource:readCode}))
      const formulaFirst=kind==='loss'&&rows[0]?.formula
      const warnings=data.warnings.length>0&&h('div',{className:'dls-training-warnings'},data.warnings.map((s,i)=>h('p',{key:i},t(s))))
      return h(React.Fragment,null,
        !formulaFirst&&h('p',null,t('按配置、声明及源码核对，未验证实际训练。')),
        !formulaFirst&&warnings,
        rows.length?cards(rows.slice(0,3)):h('p',null,t('当前模型缺少可核实的组件信息。可选择实验配置后再查看。')),
        formulaFirst&&warnings,
        rows.length>3&&h('details',null,h('summary',null,`${t('其余组件')} · ${rows.length-3}`),cards(rows.slice(3))))
    }
    return h('aside',{className:'dls-training','data-open':!!kind,'aria-label':t('训练组件'),onKeyDown:keyDown},
      h('div',{className:'dls-training-rail'},sections.map(({kind:id})=>{
        const [short,label,path]=trainingKinds[id],open=id===kind
        return h('button',{type:'button',key:id,ref:el=>{buttons.current[id]=el},title:t(label),'aria-label':t(label),
          'aria-expanded':open,'aria-controls':open?panel:undefined,onClick:()=>select(id)},
          h('svg',{viewBox:'0 0 24 24','aria-hidden':true,width:18,height:18},h('path',{d:path})),h('span',null,t(short)))
      })),
      kind&&h('section',{className:'dls-training-panel',id:panel,ref:panelRef,'data-kind':kind,'aria-label':title},
        h('header',null,
          source&&button('返回详情',goBack,{ref:back,title:'Esc'}),
          h('strong',{tabIndex:-1,ref:heading},title),
          !source&&kind==='loss'&&current?.rows[0]?.formula&&h('small',null,t('静态核对')),
          !source&&button(error?'刷新重试':'刷新',()=>{if(data||error)refresh()},{'aria-disabled':!data&&!error}),
          button('×',()=>select(kind),{'aria-label':t('收起训练组件'),title:t('收起训练组件')})),
        h('div',{key:kind,className:'dls-training-details',hidden:!!source},entries()),
        source&&(source.rows?h(Code,source):h('p',{role:'status'},t('正在核验源码…')))))
  }
  return function TrainingCards({context,active}){
    if(!context)return null
    const identity=trainingContextKey(context)
    return h(Reader,{key:identity,identity,active})
  }
}

// 工作区成员可能已经切换到其他工作树。以会话实际目录作匹配，不能只看 sessionIds。
function studioWorkspaceKey(path) {
  if (typeof path !== 'string' || !path || /[\0\r\n]/.test(path)) return ''
  const windows = /^[a-z]:[\\/]/i.test(path)
  if (!windows && (!path.startsWith('/') || path.startsWith('//'))) return ''
  const normalized = windows ? path.replaceAll('\\','/').toLowerCase() : path
  if (normalized.split('/').some(part => part === '..' || part === '.')) return ''
  return normalized.replace(/\/+$/, '') || '/'
}

function studioWorkspaceTarget(parent,name) {
  if (!studioWorkspaceKey(parent) || typeof name !== 'string' || !/^[\p{L}\p{N}][\p{L}\p{N} ._-]{0,79}$/u.test(name) ||
      /[. ]$/.test(name) || /^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]) *(?:\.|$)/i.test(name)) return ''
  const sep = parent.includes('\\') && !parent.startsWith('/') ? '\\' : '/'
  return parent + (parent.endsWith(sep) ? '' : sep) + name
}

function studioWsLocal(item) {
  return item && !item.remote && !item.remoteWorkspace && !item.remoteMachineId && !item.isRemote && !item.machineId
}

function studioWorkspaceSession(list,registry,id) {
  const row = list?.byId?.[id]
  const archived = registry?.archivedSessionIds
  const projection = list?.projectionsBySession?.[id]?.values
  if (!studioWsLocal(row) || row.id !== id || !id || row.parentId || row.parentSessionId || row.subagent || row.archived ||
      archived?.includes?.(id) || archived?.has?.(id) || row.projectionValues?.remoteWorkspace || projection?.remoteWorkspace) return null
  const directory = row.projectionValues?.workingDirectory ?? projection?.workingDirectory
  const path = directory?.path ?? row.cwd
  if (directory?.host || projection?.workingDirectory?.host || (directory && !studioWsLocal(directory)) || !studioWorkspaceKey(path)) return null
  return {id,path,title:row.displayTitle || row.title || id.slice(-8)}
}

function studioWorkspaceChoices(registry,list,automatic) {
  const sessions = new Map()
  for (const id of list?.ids ?? []) {
    const session = studioWorkspaceSession(list,registry,id)
    if (!session) continue
    const key = studioWorkspaceKey(session.path)
    if (!sessions.has(key)) sessions.set(key,[])
    sessions.get(key).push(session)
  }
  const choices = []
  for (const ws of registry?.items ?? []) {
    const key = studioWorkspaceKey(ws.path)
    if (!key || !ws.workspaceId || !studioWsLocal(ws)) continue
    const members = new Set(ws.sessionIds)
    const rank = s => s.id === automatic ? 0 : members.has(s.id) ? 1 : 2
    const matches = [...(sessions.get(key) ?? [])].sort((a,b) => rank(a)-rank(b))
    choices.push({...ws,title:ws.title || ws.path,sessions:matches})
  }
  const active = studioWorkspaceSession(list,registry,automatic)
  let current = active && choices.find(ws => studioWorkspaceKey(ws.path) === studioWorkspaceKey(active.path))
  if (active && !current) {
    current = {path:active.path,title:active.path.split(/[\\/]/).filter(Boolean).pop() || active.path,sessions:[active]}
  }
  return {choices,current}
}

function createWorkspaceHome(React,ctx,t) {
  const h = React.createElement
  const icons = {
    folder:'M3 7V5a1 1 0 0 1 1-1h5l3 3h8a1 1 0 0 1 1 1v2M3 7v12h16l3-9H6l-3 9',
    plus:'M5 12h14M12 5v14', next:'M4 12h16m-6-6 6 6-6 6',
    search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
    stack:'m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5'
  }
  const icon = (name,size=17) => h('svg',{width:size,height:size,viewBox:'0 0 24 24',fill:'none',stroke:'currentColor',
    strokeWidth:1.7,strokeLinejoin:'round',strokeLinecap:'round','aria-hidden':true},h('path',{d:icons[name]}))
  return function WorkspaceHome({registry,list,automatic,enter,offline,createProject,cancel}) {
    const {choices,current} = React.useMemo(()=>studioWorkspaceChoices(registry,list,automatic),[registry,list,automatic])
    const [query,search] = React.useState('')
    const [selected,select] = React.useState({})
    const [creating,showForm] = React.useState(false)
    const [parent,setParent] = React.useState('')
    const [name,setName] = React.useState('')
    const [busy,wait] = React.useState('')
    const [error,report] = React.useState('')
    const [created,setCreated] = React.useState(null)
    const request = React.useRef(null)
    const latest = React.useRef(registry)
    React.useLayoutEffect(()=>{ latest.current=registry },[registry])
    React.useLayoutEffect(()=>()=>{ request.current=null },[])
    const loading = list?.phase === 'pending' || registry?.phase === 'pending' || registry?.phase === 'loading'
    const disabled = Boolean(busy) || loading
    const target = studioWorkspaceTarget(parent,name)
    const needle = query.trim().toLowerCase()
    const visible = choices.filter(ws => [ws.title,ws.path,...ws.sessions.map(s=>s.title)].some(v=>v.toLowerCase().includes(needle)))
    const chosen = ws => ws.sessions.find(s=>s.id === selected[ws.workspaceId]) ?? ws.sessions[0]

    async function run(label,operation) {
      if (request.current) return
      const token = {}
      request.current=token
      const check = () => { if (request.current !== token) throw new Error(t('操作已取消')) }
      report(''); wait(t(label))
      try { await operation(check) }
      catch (reason) {
        if (request.current === token && reason?.name !== 'AbortError') report(String(reason?.message || reason))
      } finally {
        if (request.current === token) { request.current=null; wait('') }
      }
    }
    async function bind(path,check,ws,preferred,fresh=false) {
      check()
      const registered = ws?.workspaceId ? ws : await ctx.workspaces.create({path})
      check()
      const key = studioWorkspaceKey(path)
      if (!key || !studioWsLocal(registered) || !registered.workspaceId || studioWorkspaceKey(registered.path) !== key)
        throw new Error(t('登记目录与所选本地路径不一致，请重新选择。'))
      const snapshot = () => ctx.sessions.list.getSnapshot()
      const matches = studioWorkspaceChoices({items:[registered],archivedSessionIds:latest.current?.archivedSessionIds},snapshot(),automatic).choices[0]
      const sessionId = preferred || (!fresh && matches.sessions[0]?.id) || await ctx.uiWorkspace.connectWorkspace(registered.workspaceId)
      check()
      const session = studioWorkspaceSession(snapshot(),latest.current,sessionId)
      if (!session || studioWorkspaceKey(session.path) !== key) throw new Error(t('会话目录已变更或尚未同步，请重新选择工作区。'))
      return {sessionId,workspace:session.path,workspaceId:registered.workspaceId,title:registered.title || path}
    }
    const open = (ws,id,mode) => run('正在连接项目…',async check=>{
      const binding = await bind(ws.path,check,ws,id)
      check(); enter(mode ? {...binding,mode} : binding)
    })
    const pick = forParent => run('正在选择目录…',async check=>{
      const path = await ctx.uiWorkspace.pickDirectory()
      check()
      if (!path) return
      if (!studioWorkspaceKey(path)) throw new Error(t('请选择本地绝对路径。'))
      if (forParent) return setParent(path)
      const binding = await bind(path,check)
      check(); enter(binding)
    })
    function confirm() {
      if (!target || disabled) return
      run(created ? '正在连接新项目…' : '正在创建项目…',async check=>{
        let result = created
        if (!result) {
          const binding = await bind(parent,check)
          check()
          result = await createProject(binding.sessionId,name,parent)
          check()
          if (studioWorkspaceKey(result.path) !== studioWorkspaceKey(target)) throw new Error(t('创建结果与预览路径不一致，请检查目标目录。'))
          setCreated(result)
        }
        const binding = await bind(result.path,check,null,null,true)
        check(); enter({...binding,created:result})
      })
    }
    function action(label,onClick,symbol,kind='',locked=disabled) {
      return h('button',{type:'button',className:`dls-ws-btn ${kind}`,onClick,disabled:locked},symbol && icon(symbol),t(label))
    }
    const feedback = h(React.Fragment,null,
      (busy || loading) && h('div',{className:'dls-ws-status',role:'status'},h('progress',{'aria-label':busy || t('载入工作区')}),busy || t('正在载入工作区…')),
      error && h('div',{className:'dls-ws-error',role:'alert'},created && t('项目已创建，可以重试连接。'),error))
    const newProject = () => h('section',{className:'dls-ws-card dls-ws-form'},
      h('h2',null,t('新建算法项目')),
      h('div',{className:'dls-ws-line'},h('strong',null,t('父目录')),action(parent?'更换目录':'选择目录',()=>pick(true),'folder','',disabled || !!created)),
      parent && h('code',null,parent),
      h('label',null,t('项目名称'),h('input',{autoFocus:true,value:name,placeholder:t('例如 vision-lab'),disabled:disabled || !!created,onChange:e=>setName(e.target.value)})),
      name && !studioWorkspaceTarget('/',name) && h('small',{role:'alert'},t('用字母、汉字或数字开头，最多 80 个字符。可含空格、点、下划线和短横线。请避开设备名和末尾的点或空格。')),
      h('div',{className:'dls-ws-preview'},h('strong',null,t('目标目录')),h('code',null,target || t('选择父目录并填写项目名称后可预览完整路径。')),
        h('p',null,t('请选择 Git 仓库以外的父目录。新目录将初始化本地 Git 仓库，生成 PyTorch 示例模型、配置、测试、说明和研发目录。已有目录不会被覆盖。')),
        h('code',null,'实验项目.json · src/model.py · configs/studio.json · 测试/test_model.py'),
        h('p',null,t('新项目附带可修改的实验总结模板。初始化草稿由你手动发送，普通会话也能直接用 /algorithm-development。创建不会写入项目指令、提交、安装依赖或训练。')),
        h('p',null,t('本地开发和远程实验分工由技能先核对，再展示拟写内容或差异。即使开启完全访问，也须另行批准写入。'))),
      feedback,h('div',{className:'dls-ws-actions'},action(created?'重试连接':'确认创建',confirm,created?'next':'plus','dls-ws-primary',!target || disabled),
        action(created?'返回工作区':'取消',()=>{showForm(false);report('');setCreated(null);setParent('');setName('')},null,'',!!busy)))
    const row = ws => {
      const session = chosen(ws)
      return h('div',{className:'dls-ws-row',key:ws.workspaceId},
        h('button',{type:'button',className:'dls-ws-link',disabled,onClick:()=>open(ws,session?.id),title:ws.path},icon('folder',20),
          h('span',null,h('strong',null,ws.title),h('code',null,ws.path)),icon('next')),
        h('div',{className:'dls-ws-options'},ws.sessions.length ? h('select',{'aria-label':`${ws.title} · ${t('项目会话')}`,disabled,value:session.id,
          onChange:e=>select({...selected,[ws.workspaceId]:e.target.value})},ws.sessions.map(s=>h('option',{key:s.id,value:s.id},`${s.title} · ${s.id.slice(-8)}`))) : h('small',null,t('连接空白会话')),
          session && action('诊断历史',()=>open(ws,session.id,'history'),null,'dls-ws-quiet')))
    }
    return h('main',{className:'dls-ws-home'},h('div',{className:'dls-ws-content'},
      h('header',{className:'dls-ws-line'},h('div',{className:'dls-ws-heading'},icon('stack',24),t('深度学习工作台')),
        cancel && !creating && action('返回当前项目',cancel,null,'dls-ws-quiet',!!busy)),
      creating ? newProject() : h(React.Fragment,null,
        h('section',{className:'dls-ws-card dls-ws-hero'},
          h('h1',null,t('选择项目工作区')),
          h('p',null,t('打开本地模型项目，自动从源码提取结构。分析只读取文件，不执行项目代码。')),
          h('div',{className:'dls-ws-actions'},action('打开本地目录',()=>pick(false),'folder','dls-ws-primary'),action('新建项目',()=>{report('');showForm(true)},'plus')),
          current && h('button',{className:'dls-ws-link dls-ws-current',type:'button',disabled,onClick:()=>open(current,automatic),title:current.path},
            h('small',null,t('当前项目')),h('span',null,h('strong',null,current.title),h('code',null,current.path)),icon('next',20))),
        feedback,
        h('div',{className:'dls-ws-line'},h('h2',null,t('已有工作区'),' · ',visible.length),
          h('label',{className:'dls-ws-search'},icon('search'),h('input',{type:'search','aria-label':t('搜索工作区'),placeholder:t('搜索项目、路径或会话'),value:query,onChange:e=>search(e.target.value)}))),
        h('section',{className:'dls-ws-card'},visible.map(row),!visible.length && !loading && h('p',{className:'dls-ws-empty'},
          registry?.phase === 'error' || registry?.state === 'error' ? t('工作区列表加载失败，请重试或直接打开本地目录。') : needle ? t('未找到匹配的工作区。请尝试其他名称或路径。') : t('暂无本地工作区。打开目录或新建项目后，可从这里再次进入。'))),
        h('footer',{className:'dls-ws-line'},h('small',null,t('已有诊断记录？可直接离线查看。')),action('离线导入诊断记录',offline,null,'dls-ws-quiet',!!busy)))))
  }
}








// Source views have no event stream. Never feed a static node into the inference
// receipt, selection or raw-data grant operations.
function studioStaticReference(record,node) {
  if(!record?.static || !node?.m) return null
  const m=node.m, {location}=studioSourceLocations(m,node), sha=record.source.files?.[location?.file]
  if(!location || typeof sha!=='string') return null
  const title=`${m.path || m.type} · ${location.file} · L${location.line}`
  const scope=node.conditional?'条件路径':node.functionalSite?'参数引用':m.external?'外部声明':'源码结构'
  return {kind:'sourceModule',title,location,runId:record.runId,projectId:record.projectId,
    text:`${scope} · ${m.type} · ${title}\n文件 SHA-256 ${sha.slice(0,12)}。这是静态源码节点，尚未实测运行路径或张量形状。`}
}

// Use call membership instead of a common textual prefix. A shared module may
// have aliases and be called both inside and outside the selected invocation.
function studioTreeScope(ix,scopeId){
  const scope=ix.calls.get(scopeId)
  if(!scope)return null
  const children=new Map(),members=new Set(),calls=new Set(),queue=[scope]
  for(const c of ix.calls.values()){
    if(!children.has(c.parent))children.set(c.parent,[])
    children.get(c.parent).push(c)
  }
  for(const c of queue){
    if(calls.has(c.id))continue
    calls.add(c.id);if(c.m)members.add(c.m)
    for(const child of children.get(c.id)||[])queue.push(child)
  }
  return {members,calls,root:scope.m}
}

function studioDrawingTarget(list,requested,preferDrawing){
  const pick=id=>list.models.find(m=>m.id===id)?.id
  return (preferDrawing && pick(list.drawing?.model)) || pick(requested) || list.models[0]?.id || ''
}

function studioAnalysisTarget(list,requested,saved,intent){
  const resume=intent==='resume'&&!requested
  if(resume&&list.pendingMeasurementModel&&list.models.some(m=>m.id===list.pendingMeasurementModel))return list.pendingMeasurementModel
  const prefer=intent==='incoming'||(resume&&(!saved||list.drawing&&list.drawing.id!==saved.displayId))
  return studioDrawingTarget(list,requested||saved?.model,prefer)
}

function studioMeasurementSelection(rows,id){
  return rows.find(row=>row.runId===id)||rows.find(row=>!row.reason&&!row.legacy)||rows.find(row=>!row.reason)||rows[0]
}

function studioMoreMeasurements(previous,page){
  if(page.head!==previous.head||page.notice&&!page.rows.length)throw Error(page.notice||'当前提交已改变，请刷新列表。')
  const rows=new Map(previous.rows.map(row=>[row.runId,row]))
  for(const row of page.rows)rows.set(row.runId,row)
  return {...page,rows:[...rows.values()]}
}

function studioMeasurementLabel(row){
  const at=new Date(row.createdAt)
  return [row.reason?'不可用':row.legacy?'待核验':'候选',Number.isNaN(at.getTime())?'时间未知':at.toLocaleString(),
    row.legacy?'运行时提交未知':(row.adopted?'首次核验 ':'')+row.head.slice(0,10),row.experiment&&studioExperimentLabel(row.experiment),row.config&&`设置 ${row.config.slice(0,10)}`,row.runId.slice(0,8),row.summary].filter(Boolean).join(' · ')
}

// Reuse the overview drawing language for measured calls. The record supplies
// identities, dimensions and dependencies. No static arithmetic runs here.
function studioReplayOverview(record,ix){
  if(!ix.calls.size||ix.calls.size>10000)return null
  const nodes=[],flow={nodes:{},gaps:[]},children=new Map()
  const ports=rows=>(rows||[]).map(t=>({name:t.path,shape:t.shape,evidence:'measured'}))
  for(const c of ix.calls.values()){
    if(!children.has(c.parent))children.set(c.parent,[])
    children.get(c.parent).push(c)
    const row=flow.nodes[c.id]={inputs:ports(c.inputs),outputs:ports(c.outputs)}
    nodes.push({id:c.id,parent:c.parent??null,path:c.m?.path||'',type:c.m?.type||'模块',
      inputs:row.inputs.map(p=>p.name),outputs:row.outputs.map(p=>p.name),source:c.source||c.m?.source})
  }
  if(nodes.filter(n=>n.parent==null).length!==1)return null
  for(const node of nodes){
    if(!children.has(node.id))continue
    const calls=children.get(node.id)
    node.portEdges=observedEdges(ix.calls.get(node.id),calls,msg=>{if(flow.gaps.length<64)flow.gaps.push(msg)})
    node.inRefs=node.portEdges.filter(e=>e.from===node.id&&e.to!==node.id).map(e=>[e.fromPort,e.to])
    node.outRefs=node.portEdges.filter(e=>e.to===node.id&&e.from!==node.id).map(e=>[e.toPort,e.from])
  }
  return {graph:{id:record.runId,revision:record.runId,name:nodes[0].type,nodes,edges:record.edges},flow}
}

// A form in progress, a previous selection or a historical replay is not
// evidence of which experiment produced the current view.
function studioTrainingContext(graph,round,record){
  if(!graph?.id||!graph.revision)return null
  const runId=record?.runId||''
  const experiment=runId&&runId===round.runId?round.experiment??null:null
  return {model:graph.id,revision:graph.revision,experiment,runId}
}

function createProjectViews(React,api,{Tree,Architecture,Source,Resize}) {
  const {createElement:h,useState:state,useEffect:effect,useRef:ref}=React
  const {t}=api
  const div=(name,...items)=>h('div',{className:`dls-${name}`},...items)
  const btn=(label,onClick,options)=>h('button',{type:'button',onClick,...options},t(label))
  const note=message=>h('small',null,t(message))
  const textOf=e=>String(e?.message || e)
  const Forward=createForward(React,api)
  const ExperimentPicker=createExperimentPicker(React,api)
  const FailureCard=createStudioFailureCard(React,api)
  const Overview=createStudioOverview(React,api)

  function DiagramExport({graph,shapes,runId,disabled=false,initialTopic=0}) {
    const [receipt,saved]=state(null), [pending,wait]=state(false), [error,report]=state('')
    async function action(){
      if(pending)return
      wait(true);report('')
      try{
        saved(await api.exportGraph(graph,{shapes,runId,initialTopic}))
      }catch(e){report(textOf(e))}
      finally{wait(false)}
    }
    return div('diagram-export',btn(runId?'导出含实测形状的图解':'导出图解',action,{disabled:pending||disabled,
      title:t('在本会话的 .dlstudio 目录另存当前完整图解，保留已有文件')}),
      pending && h('progress',{'aria-label':t('正在处理结构图')}),
      receipt?btn('查看已导出文件',async()=>{try{await api.showDiagram(receipt.path)}catch(e){report(textOf(e))}},
        {title:receipt.path,disabled:pending||disabled}):runId&&note(`本次合成前向 ${runId.slice(0,8)} · 只含形状，不含张量值。`),
      (receipt||graph.drawing?.topics?.length>0)&&note(`${receipt?'已导出 ':''}全网 + ${receipt?.topics??graph.drawing?.topics.length??0} 个专题`),
      error&&h('span',{role:'alert'},error))
  }

  function SourceGraph({view,visible,setReference,shapes,topic,onTopic,debug,withMeasurement,training}) {
    const {ix,record,graph}=view
    const [active,setActive]=state(graph.nodes[0].id),[source,code]=state(false)
    const [sourceLocation,setSourceLocation]=state(null)
    const [tree,toggle]=state(false),[width,resize]=state(210)
    const [detail,mode]=state(false),[overviewScope,openGroup]=state(null)
    const trail=React.useMemo(()=>({topic:0,steps:new Map()}),[graph])
    const [entryScope,openDetail]=state(null)
    const [locate,focus]=state(0)
    const [scopeId,setScopeId]=state(null)
    effect(()=>{
      if(debug?.active||debug?.detailToken){mode(true);code(false);setReference(null)}
    },[debug?.active,debug?.detailToken,debug?.status==='paused'&&debug.current?.seq])
    const current=ix.calls.get(active),m=current?.m
    React.useLayoutEffect(()=>{debug?.selectModule(active)},[active,debug?.selectModule])
    const select=id=>{
      if(!ix.calls.has(id))return
      if(id!==active)setSourceLocation(null)
      setActive(id); setReference(source ? null : studioStaticReference(record,ix.calls.get(id)))
    }
    const pick=item=>{
      select(item.id);focus(n=>n+1)
      if(detail)return
      onTopic(0)
      const call=ix.calls.get(item.id)
      const scope=graph.nodes.some(n=>n.parent===item.id)?item.id:call?.parent
      openGroup(scope===graph.nodes[0].id?null:scope??null)
    }
    const showDetail=id=>{
      const scope=id===graph.nodes[0].id?null:id
      if(id!=null && ix.calls.has(id))setActive(id)
      openDetail(scope);setScopeId(scope);mode(true);code(false);setReference(null)
    }
    const showSource=id=>{if(ix.calls.has(id))setActive(id);if(!source||active!==id)setSourceLocation(null);code(true);setReference(null)}
    const target=studioSourceLocations(m,current)
    const location=source&&sourceLocation||target.location
    return div('review',div('bar',btn('模块层级',()=>toggle(!tree),{'aria-pressed':tree}),
      div('tabs',btn('简图',()=>{code(false);mode(false);setReference(null)},{'aria-pressed':!source&&!detail,disabled:!!debug?.active}),
        btn('详细数据流',()=>detail?code(false):showDetail(topic?active:overviewScope??graph.nodes[0].id),{'aria-pressed':!source&&detail}),
        btn('源码',()=>showSource(active),{'aria-pressed':source})),
      h('small',{className:'dls-position',title:location?.file},location?`#${active} · ${location.file} · L${location.line}`:
        target.sites.length>1?`#${active} · ${target.sites.length} ${t('处候选位置')}`:t('位置未解析'))),
      h('div',{className:'dls-panes',style:{'--dls-left':width+'px'}},
        tree && h(Tree,{ix,current:m,select:pick,scopeId:detail?scopeId:overviewScope}),tree && h(Resize,{side:'left',set:resize}),
        div('center',h('div',{className:'dls-model-stage',hidden:source},
          detail?h(api.panelBoundary,{key:'detail'},h(Architecture,{record,ix,shapes,topic,debug,training,topicStep:trail.steps.get(graph.drawing?.topics?.[topic-1]),initialScope:entryScope,selected:active,select,active:visible&&!source,locateToken:locate,
            onScope:setScopeId,onSource:()=>showSource()})):
            h(api.panelBoundary,{key:'summary'},h(Overview,{graph,shapes,topic,onTopic,trail,display:graph.drawing,selected:active,
              active:visible&&!source,scopeId:overviewScope,onScope:openGroup,select,onDetail:showDetail,onSource:showSource}))),
          source && h(api.panelBoundary,null,h(Source,{record,ix,m,call:current,select:pick,go:select,trusted:true,onLocation:setSourceLocation,
            onSelection:snippet=>setReference(studioCodeReference(record,snippet))})))),
      div('static-status',h('span',null,t(detail&&debug?.current?'源码结构 · 已标注本次实测':topic&&withMeasurement?'会话图解 · 可对照本次实测':topic?'会话图解 · 非实测':'源码分析 · 非实测')),h('span',null,`${record.modules.length} ${t('个源码节点')} · ${record.edges.length} ${t('条依赖')}`),
        h('span',null,debug?.active?t('只在模块的实际输入和输出处暂停。'):detail&&debug?.current?t('带实测标记的端口来自本次调试。'):current?.conditional?t('条件路径 · 执行情况待实测'):current?.functionalSite?t('通过函数引用参数'):m?.external?`${t('外部声明')} · ${m.external}`:t('需要重绘时，在会话输入 /dlstudio-model-graph 和具体需求。'))))
  }

  function MethodPicker({graph,disabled,program,ai,existing,armed,candidate}){
    const option=(icon,title,copy,action,fn)=>h('button',{type:'button',className:'dls-method',onClick:fn,disabled,'aria-label':armed?`${t(title)} · ${t(action)}`:t(title)},
      h('svg',{width:40,height:40,viewBox:'0 0 40 40',fill:'none',stroke:'currentColor',strokeWidth:1.7,strokeLinejoin:'round',strokeLinecap:'round','aria-hidden':true},
        h('path',{d:icon})),h('strong',null,t(title)),h('span',null,t(copy)),h('em',null,t(action),'　→'))
    return div('method-picker',h('small',null,t('模型结构分析')),h('h2',null,t('选择分析方式')),
      h('p',null,t('当前入口'), '　',h('code',null,graph.name)),
      div('method-options',
        option('M5 5h12v9H5zM5 26h12v9H5zM23 15h12v10H23zM11 14v6h12M11 26v-6',
          '程序直出','本地解析源码与配置，直接查看结构、推荐形状和数据流。无需发送消息。',armed?'按预约运行一次':'查看程序分析',program),
        option('M6 7h22v7M6 7v21h5v6l8-6h6M29 13l2.8 7.2L39 23l-7.2 2.8L29 33l-2.8-7.2L19 23l7.2-2.8zM12 14h8M12 20h3',
          'AI + Skill','按实验配置分析、复用项目实测或自定义输入。绘图草稿由你编辑和发送。',armed?'按预约运行一次':'选择分析输入',ai)),
      div('method-footer',h('span',null,t(armed?'已预约本次前向。选择分析方式后，预检仍有效时运行一次。':'仅在你授权后运行。也可在 AI + Skill 中选择仅按源码分析。')),
        graph.drawing&&btn('查看已有会话图解',existing,{disabled})))
  }

  function RunStatus({record,measured,switchTo}){
    const info=React.useMemo(()=>studioRunSummary(record),[record])
    return h('div',{className:'dls-result-line'},
      div('tabs',btn('本次实测',()=>switchTo(true),{'aria-pressed':measured}),btn('原分析',()=>switchTo(false),{'aria-pressed':!measured})),
      h('strong',{className:info.complete?'dls-good':'dls-alert'},t(info.complete?'前向完成':info.complexGap?'前向已返回 · 复数统计缺失':record.status==='failed'?'前向失败':'采集不完整')),
      h('code',{title:record.runId},record.runId.slice(0,8)),
      h('code',{className:'dls-sample-shapes'},info.input||t('输入未采集'),' → ',info.output||t('输出未采集')),
      h('details',null,h('summary',null,`${info.modules} 个模块 · ${info.calls} 次调用`),
        h('p',null,`本次输入中额外复用 ${info.reused} 次。只按调用和张量身份连线，未经过或未采集的分支请对照原分析。`),
        info.unobserved.length>0&&h('p',null,`本次未覆盖或未采集的已注册模块（${info.unobserved.length}）　${info.unobserved.slice(0,40).join('、')}${info.unobserved.length>40?'…':''}`),
        (record.warnings||[]).slice(0,6).map((msg,i)=>h('p',{key:i},msg))),
      record.error&&h('span',{role:'alert'},record.error))
  }

  function ProjectModels({visible,modelPane,setReference,onRecord,renderMeasured,diagnose,forwardBusy,onPending}) {
    const [catalog,models]=state(null),[view,publish]=state(null),[loading,wait]=state(''),[error,report]=state('')
    const [python,interpreter]=state(''),[choice,choose]=state(api.binding.model || '')
    const [manual,advanced]=state(false)
    const [shapes,fill]=state([]),[observed,latest]=state(null),[measured,showMeasured]=state(false)
    const [round,change]=state(()=>studioAnalysisRound()),[armed,onArmed]=state(false)
    const [draft,setDraft]=state(''),[draftError,failDraft]=state('')
    const [topic,onTopic]=state(0),[incoming,queue]=state(null),[notice,announce]=state('')
    const [dirty,onDirty]=state(false)
    const [history,setHistory]=state({rows:[]}),[selection,selectRun]=state(''),[reviewInputs,review]=state(false)
    const [checking,setChecking]=state(''),operation=ref(null),presence=ref(0)
    const [reuseError,failReuse]=state('')
    const [configs,setConfigs]=state(null)
    const [scaleReview,confirmScale]=state(null)
    const candidate=studioMeasurementSelection(history.rows,selection)
    const [incident,problem]=state(null),[helpBusy,setHelpBusy]=state(false),[restoring,restoreBusy]=state(false)
    const fields=ref(null),recovery=ref(null),handledDebug=ref(null),recovering=ref(null)
    const handled=ref(''),checkRef=ref(null),prefs=ref(null),writing=ref(false),adopting=ref(null)
    const token=ref(0),started=ref(false),foreground=ref(false)
    const choosing=round.phase==='choice',waiting=round.phase==='waiting',graph=view?.graph
    const picking=round.phase==='experiment',reusing=round.phase==='reuse',preparing=round.phase==='forward'||reusing||picking,drafting=round.phase==='draft',handover=drafting||waiting
    const plan=round.plan,entry=graph?.nodes[0]?.signature?.entry
    const needsConfig=studioNeedsExperiment(catalog,graph,plan)
    const showingRun=!!(measured&&observed&&!choosing&&!preparing)
    const training=studioTrainingContext(graph,round,observed)
    const binding=round.runId?round.requestId:null
    const revoke=React.useCallback(id=>{
      const key=token.current
      if(id)api.revokeMeasurement(id).catch(e=>{if(started.current&&key===token.current)announce(`撤销未确认，请重新核验。${textOf(e)}`)})
    },[])
    const invalidate=React.useCallback(()=>{
      latest(null);showMeasured(false)
      // Keep the editor key stable so the change that releases the binding is preserved.
      change(current=>current.runId||current.stopped?{...studioAnalysisRound(current.phase,current.mode),editorId:current.editorId||current.requestId}:current)
    },[])
    const enabled=!!graph&&!needsConfig&&!choosing&&!preparing&&!handover&&!!graph.nodes[0]?.signature?.entry
    const debug=useStudioDebug(React,api,graph,enabled,visible&&modelPane,!!loading||forwardBusy||armed||!!incoming||helpBusy||restoring||!!checking,onPending,
      ()=>{revoke(binding);invalidate();setReference(null);onDirty(true);problem(null)},record=>{latest(record);onDirty(false);showMeasured(false)})
    const busy=!!loading||forwardBusy||debug.active||draft==='writing'||helpBusy||restoring||!!checking
    const clearResult=()=>{revoke(binding);invalidate();debug.dismiss();announce('')}
    React.useLayoutEffect(()=>{
      const leave=()=>{presence.current++;if(writing.current){writing.current=false;setDraft('paused')}}
      const hide=()=>{if(document.hidden)leave()}
      document.addEventListener('visibilitychange',hide)
      if(!visible||!modelPane)leave()
      return ()=>{presence.current++;document.removeEventListener('visibilitychange',hide)}
    },[visible,modelPane])
    React.useLayoutEffect(()=>{
      foreground.current=visible
      return ()=>{foreground.current=false}
    },[visible])
    React.useLayoutEffect(()=>{
      if(recovering.current&&(!visible||!modelPane||incoming)){
        token.current++;recovering.current=null;restoreBusy(false)
        announce('已停止重载，没有执行前向。请回到原入口重新核对。')
      }
    },[visible,modelPane,incoming])
    function reset(next){
      change(next);onArmed(false);setDraft('');failDraft('');announce('');setReference(null)
      failReuse('')
      writing.current=false;adopting.current=null;problem(null);recovery.current=null
    }
    function failure(info){
      const input=fields.current?.snapshot()
      if(!graph||!input)return
      const report=studioFailureReport(graph,{inputs:input.inputs,...info})
      problem({id:studioAnalysisRound().requestId,report,graph,form:input.form})
      onDirty(true)
    }
    effect(()=>{
      if(!enabled||debug.status!=='failed'||!debug.id||debug.id===handledDebug.current)return
      handledDebug.current=debug.id
      failure({phase:'debug',message:debug.error,record:observed?.status==='failed'?observed:null})
    },[enabled,debug.status,debug.id,observed])
    function editFailure(){
      if(busy||incoming)return
      showMeasured(false);debug.dismiss();setReference(null);fields.current?.edit()
    }
    // Only a user action can move the form to a new source snapshot. A chat
    // response never dispatches a refresh, runs a model or consumes a ticket.
    async function recover(action){
      if(busy||incoming||recovering.current||!visible||!modelPane||document.hidden||!graph)return
      const previous=fields.current?.snapshot().form||incident?.form
      if(!previous)return
      const key=++token.current
      recovering.current=key;restoreBusy(true);announce('正在核对原入口与修正后的源码…')
      const valid=()=>key===token.current&&foreground.current&&!document.hidden&&api.modelPaneActive?.()===true
      fields.current?.release()
      try{
        const found=await api.recoverForward(graph,python.trim(),valid)
        if(!valid()||!found)return
        const {view:next,catalog:list}=found,g=next.graph
        const settings=studioRecoverFields(previous,g.nodes[0].signature)
        const debugMode=action==='debug',ai=preparing||!!round.returnToAI
        const nextRound=studioAnalysisRound(debugMode?'ready':ai?'forward':round.mode?'ready':'choice',debugMode?'program':ai?'ai':round.mode)
        nextRound.recovered=true
        if(ai&&plan)nextRound.plan=plan
        if(debugMode&&ai)nextRound.returnToAI=true
        const point=debugMode&&graph.revision===g.revision?studioFailurePoint(g,incident?.report.call):null
        revoke(binding);reset(nextRound);invalidate();debug.dismiss();models(list);choose(g.id);publish(next);fill([]);onTopic(0);onDirty(true)
        setHistory({rows:[]});selectRun('')
        handled.current=g.drawing?.id||list.drawing?.id||''
        recovery.current={key:nextRound.requestId,settings,debugMode,point}
        announce([settings.notice,debugMode?(point?'已准备异常模块的输入断点。':'将从模型入口单步调试。'):'已重新加载同一入口。',
          settings.needsReview?'请先核对输入设置。':'预检后仍需你确认一次。'].filter(Boolean).join(' '))
      }catch(e){if(key===token.current)announce(valid()?textOf(e):'重载已中止。请返回原入口再点“修正后继续”。')}
      finally{
        if(recovering.current===key){recovering.current=null;restoreBusy(false)}
      }
    }
    effect(()=>{
      const restored=recovery.current
      if(!restored||restored.key!==round.requestId||restoring||!visible||!modelPane||!fields.current)return
      recovery.current=null
      if(restored.debugMode){
        debug.setBreakpoints(restored.point?[restored.point]:[])
        debug.preferEntry(!restored.point);debug.enterDetail()
      }
      fields.current.prepare(!restored.settings.needsReview&&(!round.plan||restored.debugMode))
    },[round.requestId,restoring,visible,modelPane])
    const start=async (requested,scan,intent='resume')=>{
      if(forwardBusy||writing.current||helpBusy||recovering.current||operation.current)return
      const ticket=++token.current
      if(requested!==graph?.id||intent==='incoming')revoke(binding)
      setHistory({rows:[]});selectRun('');review(false);setConfigs(null)
      reset(studioAnalysisRound());fill([]);invalidate();queue(null);onDirty(false)
      const alive=()=>ticket===token.current
      setReference(null);publish(null);onRecord(null);report('');wait(t('正在扫描 Python 源码…'))
      try {
        const list=scan?await api.scan(python.trim()):catalog
        if(!alive())return
        models(list)
        let storage
        try{storage=globalThis.localStorage}catch{}
        prefs.current=studioAnalysisPreferences(storage,api.context().sessionId,list.projectId)
        const saved=intent==='resume'?prefs.current.load():null
        handled.current=list.drawing?.id||''
        const id=studioAnalysisTarget(list,requested,saved,intent)
        choose(id||'')
        if(!id)return
        wait(t('正在核对入口和输入约束…'))
        const next=await api.structure(id,python.trim())
        if(!alive())return
        const g=next.graph,drawing=g.drawing
        let message=g.drawingNotice||list.drawingNotice||''
        let restore=studioAnalysisResume(saved,g,intent)
        const mode=restore.round.mode
        if(drawing)handled.current=drawing.id
        if(mode==='ai'&&drawing?.shapes?.length)fill(drawing.shapes)
        if(mode==='ai'&&!drawing&&!message)message='尚无匹配的会话图解，当前显示源码预览。可以重新准备提示词。'
        const result=await api.measurementList(g).catch(e=>({rows:[],notice:textOf(e)}))
        if(!alive())return
        setHistory(result)
        if(result.notice&&mode)message=result.notice
        if(result.active&&intent!=='incoming'){
          try{
            const record=await api.restoreMeasured(g,result.active.runId)
            if(!alive())return
            restore=studioResumeMeasurement(g,result.active,record,saved)
            latest(record);showMeasured(restore.measured);fill(restore.round.shapes);selectRun(record.runId)
            message=result.notice||g.drawingNotice||''
          }catch(e){
            restore=studioAnalysisResume(null,g,'choose')
            message=`${textOf(e)} 请重新核验项目实测。`
          }
        }else if(restore.restoreId){
          try{
            const record=await api.restoreMeasured(g,restore.restoreId)
            if(!alive())return
            latest(record);showMeasured(restore.measured)
          }catch(e){message=`${textOf(e)} 请重新核验项目实测。`}
        }
        if(!alive())return
        change(restore.round);onTopic(restore.topic);announce(message)
        publish(next);advanced(false)
      } catch(e) { if(alive()){report(textOf(e));advanced(true)} }
      finally {if(alive())wait('')}
    }
    effect(()=>{
      if(!view||choosing||preparing||loading)return
      prefs.current?.save({mode:round.mode,model:graph.id,revision:graph.revision,displayId:handover?(graph.drawing?.id||catalog?.drawing?.id):graph.drawing?.id,
        topic,runId:observed?.runId,measured:showingRun})
    },[view,round.mode,choosing,preparing,handover,loading,topic,observed,showingRun])
    effect(()=>{onRecord(showingRun?observed:view?.record||null)},[view,observed,showingRun,onRecord])
    function switchMode(){
      if(busy)return
      token.current++;revoke(binding)
      prefs.current?.reset()
      fields.current?.discardPreview()
      reset({...studioAnalysisRound(),editorId:round.editorId||round.requestId});invalidate();onTopic(0);fill([])
      checkMeasurement(false)
    }
    function useProgram(){
      if(busy||!choosing||incoming)return
      onTopic(0);announce('');setDraft('');failDraft('');showMeasured(false)
      change({...round,mode:'program',phase:'ready'})
    }
    function route(destination){
      if(busy||incoming||armed)return
      confirmScale(null)
      fields.current?.discardPreview();review(!!fields.current?.snapshot().edited)
      announce('');failReuse('');problem(null)
      change(studioExperimentNavigate(round,destination))
    }
    async function useAI(refreshConfigs=false){
      if(busy||incoming||operation.current)return
      onTopic(0);announce('');invalidate()
      if(armed){change({...round,mode:'ai',phase:'forward'});return}
      const key=++token.current,here=presence.current
      operation.current=key;setChecking('正在读取当前提交的实验配置…')
      try{
        const list=await api.experimentList().catch(e=>({files:[],notice:textOf(e)}))
        if(key!==token.current||here!==presence.current)return
        setConfigs(list)
        const phase=studioExperimentRoute(list,candidate,{needsConfig,refresh:refreshConfigs===true})
        if(choosing&&phase==='forward')change({...round,mode:'ai',phase})
        else route(phase)
      }finally{if(operation.current===key){operation.current=null;setChecking('')}}
    }
    function switchScale(confirmed=false){
      if(busy||incoming||operation.current||armed)return
      const {confirm,selection}=studioExperimentScale(plan,fields.current?.snapshot().modified??true)
      if(confirm&&!confirmed){confirmScale(round.requestId);return}
      fields.current?.discardPreview()
      confirmScale(null)
      return applyExperiment(selection,plan.experiment.digest)
    }
    async function applyExperiment(selection,expectedDigest){
      if(busy||incoming||operation.current||armed||!(picking||expectedDigest&&round.phase==='forward'))return
      const key=++token.current,here=presence.current
      const valid=()=>key===token.current&&here===presence.current&&api.modelPaneActive?.()&&!document.hidden
      operation.current=key;setChecking('正在核对配置、入口和输入…');announce('')
      const owned=()=>operation.current===key
      try{
        return await studioApplyExperiment(api,{view,catalog,selection,expectedDigest,python:python.trim(),path:fields.current?.snapshot()?.form?.path,history,valid,owned},(target,plan,updated)=>{
          const g=target.graph
          fields.current?.discardPreview();reset({...studioAnalysisRound('forward','ai'),plan})
          setHistory(updated);selectRun('');publish(target);choose(g.id);fill([]);onTopic(0);onDirty(true)
          if(target!==view)handled.current=g.drawing?.id||catalog.drawing?.id||''
        })
      }catch(e){if(owned())announce(textOf(e))}
      finally{if(owned()){operation.current=null;setChecking('')}}
    }
    async function checkMeasurement(use,offset,exact){
      if(busy||operation.current||incoming||armed||!visible||!modelPane||document.hidden)return
      const key=use?++token.current:token.current,here=presence.current
      operation.current=key;setChecking(use?'正在核验所选实测…':'正在查找项目实测…')
      if(use){failReuse('');announce('')}
      const current=()=>token.current===key&&operation.current===key
      let requested=''
      try{
        if(!use){
          const result=await api.measurementList(graph,offset)
          if(!current())return
          const updated=offset===undefined?result:studioMoreMeasurements(history,result)
          setHistory(updated);selectRun(candidate?.runId||'')
          return
        }
        const request=studioAnalysisRound('forward','ai')
        const snapshot=fields.current?.snapshot()
        const payload=studioReuseRequest(exact||candidate,snapshot,request.requestId,exact?plan.experiment:null)
        if(exact)request.plan=plan
        requested=request.requestId
        const result=await api.measurementUse(graph,payload)
        if(!current())return
        const next=studioMeasuredRound(request,result,result.shapes)
        next.editorId=round.editorId||round.requestId
        if(here!==presence.current||document.hidden||!api.modelPaneActive?.())next.phase='waiting'
        reset(next);latest(result.record);showMeasured(true);fill(next.shapes);onTopic(0)
      }catch(e){
        if(!current())return
        if(requested)revoke(requested)
        if(use&&!exact)failReuse(textOf(e))
        else announce(textOf(e))
      }finally{
        if(operation.current===key){operation.current=null;setChecking('')}
      }
    }
    function sourceOnly(){
      if(busy||incoming)return
      token.current++;revoke(binding);reset(studioAnalysisRound('draft','ai'));invalidate();fill([]);onDirty(false);onTopic(0)
    }
    function useExisting(){
      if(busy||!graph?.drawing)return
      token.current++;reset(studioAnalysisRound('idle','ai'));onDirty(false);showMeasured(false)
      fill(graph.drawing.shapes||[]);onTopic(graph.drawing.topics.length?1:0)
    }
    async function prepareDraft(append=false){
      if(!visible||!modelPane||!graph||busy||writing.current||incoming||!handover)return
      const now=token.current,attempt={}
      const options=studioDraftOptions(round,graph,observed,append,()=>!document.hidden&&foreground.current&&api.modelPaneActive?.()&&now===token.current&&writing.current===attempt)
      const {valid}=options
      writing.current=attempt;setDraft('writing');failDraft('');announce('')
      try{
        if(!valid())return
        const result=await api.prepareGraphDraft(options)
        if(!valid())return
        if(result.status==='occupied'){setDraft('occupied');return}
        if(!['applied','existing'].includes(result.status))throw Error('草稿未就绪，请重试。')
        setDraft(result.status);onTopic(0)
        change({...round,mode:'ai',phase:'waiting'})
        api.revealConversation?.()
      }catch(e){if(valid()){setDraft('error');failDraft(textOf(e))}}
      finally{if(writing.current===attempt){writing.current=false;setDraft(v=>v==='writing'?'paused':v)}}
    }
    effect(()=>{
      if(drafting&&!draft){
        if(!visible||!modelPane||document.hidden)setDraft('paused')
        else if(!busy&&!incoming)prepareDraft()
      }
    },[drafting,draft,visible,modelPane,busy,incoming,round.requestId])
    effect(()=>{
      if(!handover||!binding||round.persistent)return
      const timer=setTimeout(()=>{
        token.current++;writing.current=false;setDraft('expired');failDraft('本次实测关联已过期。可查看实测记录，或仅按源码分析。')
      },Math.max(0,round.measurementExpires-Date.now()))
      return ()=>clearTimeout(timer)
    },[handover,binding])
    async function adopt(hint){
      if(adopting.current||!studioAnalysisMatch(round,graph,hint))return
      const key=++token.current
      adopting.current=key
      try{
        const drawing=await api.readDrawing(graph,hint.id)
        if(!foreground.current||key!==token.current||drawing.id!==hint.id)return
        const result=studioAnalysisView(view,round,drawing)
        handled.current=hint.id;queue(null);setDraft('');failDraft('');announce('');showMeasured(false);setReference(null)
        fill(result.round.shapes)
        publish(result.view);change(result.round);onTopic(drawing.topics.length?1:0)
      }catch(e){if(key===token.current){queue(null);announce(textOf(e))}}
      finally{if(adopting.current===key)adopting.current=null}
    }
    checkRef.current=async(current=()=>true)=>{
      if(!visible||!started.current)return
      const now=token.current
      try{
        const hint=await api.canvasHint(waiting?round.requestId:binding)
        if(!current()||now!==token.current||!hint)return
        if(hint.issue){announce(hint.issue);return}
        if(hint.id===handled.current)return
        queue(hint)
      }catch{if(current()&&now===token.current)announce(t('未能同步会话重绘，请重新分析。'))}
    }
    effect(()=>{
      if(!visible)return
      const unsubscribe=api.watchDrawing(current=>checkRef.current?.(current))
      if(!started.current){started.current=true;start(choice,true)}
      else{
        if(graph&&(choosing||reusing))checkMeasurement(false)
        checkRef.current()
      }
      return unsubscribe
    },[visible])
    effect(()=>{
      if(!incoming||!visible||!modelPane||busy||!graph)return
      if(incoming.id===handled.current){queue(null);return}
      if(studioAnalysisMatch(round,graph,incoming)){adopt(incoming);return}
      let stale=false
      const replace=!incident&&!handover&&!preparing&&!dirty&&!armed&&!choosing&&!binding&&!round.stopped
      if(replace&&incoming.model===graph.id&&incoming.revision===graph.revision){
        const key=++token.current
        api.readDrawing(graph,incoming.id).then(drawing=>{
          if(stale||key!==token.current||!foreground.current)return
          handled.current=drawing.id;queue(null);reset(studioAnalysisRound('idle','ai'))
          const updated={...graph,drawing,drawingNotice:''}
          publish({...view,graph:updated,ix:{...view.ix,graph:updated}})
          invalidate();onTopic(drawing.topics.length?1:0);fill(drawing.shapes)
        }).catch(e=>{if(!stale&&key===token.current){queue(null);announce(textOf(e))}})
      }else if(replace)start(incoming.model,true,'incoming')
      return ()=>{stale=true}
    },[incoming,visible,modelPane,busy,dirty,round,graph,armed,incident])
    effect(()=>()=>{started.current=false;token.current++;operation.current=null;writing.current=false},[])
    const warnings=[...new Set([...(catalog?.warnings||[]),...(view?.graph?.warnings||[])])]
    const matched=studioAnalysisMatch(round,graph,incoming)
    const run=showingRun&&observed.status!=='failed'?observed.runId:null
    const showResult=value=>{setReference(null);showMeasured(value)}
    const handoff=draft==='writing'?note('正在准备原生对话草稿…'):
      draft==='occupied'?div('draft-alert',t('当前对话已有草稿或附件。保留原内容并追加分析提示词？'),
        btn('保留并追加',()=>prepareDraft(true),{disabled:busy||!!incoming}),btn('取消追加',()=>setDraft('paused'))):
      draftError?div('draft-alert',h('span',{role:'alert'},draftError),draft!=='expired'&&btn('重试准备草稿',()=>prepareDraft(),{disabled:busy||!!incoming})):null
    const sourceAction=btn('仅按源码分析',sourceOnly,{disabled:busy||!!incoming,title:t('跳过配置和实测，准备不关联运行记录的新草稿')})
    const disabled=busy||!!incoming||armed
    const routes=preparing&&configs&&div('method-footer',
      btn(plan&&!picking?'更换配置':'实验配置',()=>route('experiment'),{disabled:disabled||picking,'aria-pressed':picking||!!plan&&!reusing}),
      (picking||reusing)&&plan&&btn('返回实验表单',()=>route('forward'),{disabled}),
      btn('项目实测',()=>route('reuse'),{disabled:disabled||reusing,'aria-pressed':reusing}),
      !needsConfig&&!plan?.mapped&&btn('自定义输入',()=>route('custom'),{disabled:disabled||!plan&&!reusing&&!picking,'aria-pressed':!plan&&!reusing&&!picking}),sourceAction)
    const configNotice=preparing&&!picking&&configs&&studioExperimentNotice(configs)
    const refresh=btn('刷新列表',()=>checkMeasurement(false),{disabled})
    const projectRuns=(choosing||reusing)&&h('section',{className:'dls-project-runs','aria-label':t('项目实测')},
      div('method-footer',h('strong',null,t('项目实测')),checking&&h('progress',{'aria-label':t(checking)}),h('span',{role:'status'},checking||history.notice||
        [history.head?.slice(0,10),candidate?`已列出 ${history.rows.length} 条记录`:'暂无匹配记录。旧记录需回原会话核验。'].filter(Boolean).join(' · ')),
        Number.isSafeInteger(history.nextOffset)&&btn('更多记录',()=>checkMeasurement(false,history.nextOffset),{disabled}),refresh),
      candidate&&h('select',{'aria-label':t('选择项目实测记录'),value:candidate.runId,disabled,
        onChange:e=>{selectRun(e.target.value);failReuse('');announce('')}},history.rows.map(row=>h('option',{key:row.runId,value:row.runId},studioMeasurementLabel(row)))),
      candidate&&h('div',{className:'dls-run-evidence'},
        h('span',null,candidate.summary),candidate.environment&&note(`原运行环境 · ${candidate.environment}`),
        (candidate.legacy||candidate.adopted)&&note(candidate.legacy?`运行时提交未知。按原设置核验后，将关联到当前提交 ${history.head?.slice(0,10)}。`:
          `运行时提交未知。首次核验提交 ${candidate.head.slice(0,10)}。`),
        candidate.reason&&h('span',{role:'alert'},candidate.reason)),
      reuseError&&h('div',{role:'alert',className:'dls-field-error'},reuseError),
      reusing&&div('method-footer',candidate&&!candidate.reason&&btn(candidate.legacy?'确认关联并准备草稿':'复用并准备草稿',()=>checkMeasurement(true),{disabled,className:'dls-primary'}),
        candidate&&!candidate.legacy&&!needsConfig&&btn(reviewInputs?'收起表单':'核对当前表单',()=>review(!reviewInputs),{disabled,'aria-expanded':reviewInputs}),
        !routes&&btn('重新运行前向',()=>route('forward'),{disabled}),!routes&&sourceAction))
    return h('section',{className:'dls-project-models',hidden:!visible,
      onKeyDownCapture:e=>{if(visible&&modelPane&&enabled&&!showingRun&&!e.target?.closest?.('.dls-review-dialog,.dls-training'))studioDebugKey(e,debug)}},
      div('project-options',
        h('strong',null,t('源码模型')),view?.graph.nodes[0].framework&&note(view.graph.nodes[0].framework),
        !!catalog?.models?.length && h('select',{'aria-label':t('选择模型入口'),value:choice,disabled:busy,
          onChange:e=>start(e.target.value,false,round.mode==='program'?'program':'choose')},catalog.models.map(x=>h('option',{key:x.id,value:x.id},`${x.name}   ·   ${x.file}  L${x.line}`))),
        catalog && note(`${catalog.models.length} 个候选 · ${catalog.scanned} 个文件`),
        warnings.length>0 && h('details',{className:'dls-scan-warnings'},h('summary',{title:t('分析范围与提示')},`${t('提示')} ${warnings.length}`),
          h('div',null,warnings.slice(0,25).map((msg,i)=>h('p',{key:i},msg)))),
        view&&!choosing&&btn('切换分析方式',switchMode,{disabled:busy,title:t('返回程序直出、项目实测与 AI + Skill 选择页，取消当前绘图等待')}),
        !handover&&btn(choosing?'重新扫描':'重新分析',()=>start(choice,true,round.mode==='program'?'program':'choose'),{disabled:busy}),
        !handover&&btn('解析设置',()=>advanced(!manual),{'aria-expanded':manual,disabled:busy||armed}),
        view&&!choosing&&!preparing&&(!handover||showingRun)&&h(DiagramExport,{key:JSON.stringify([graph.revision,graph.drawing?.id,shapes,topic,run]),graph,shapes,runId:run,initialTopic:topic,disabled:busy||!!incoming||showingRun&&!run})),
      incoming&&!matched && div('drawing-notice',t('收到另一份图解。载入会放弃当前编辑和本次预约。'),
        btn('载入新图解',()=>start(incoming.model,true,'incoming'),{disabled:busy}),btn('保留当前',()=>{handled.current=incoming.id;queue(null)},{disabled:busy})),
      notice && h('div',{className:'dls-drawing-notice',role:'status'},notice,round.stopped&&sourceAction),
      needsConfig&&!handover&&!binding&&!picking&&div('drawing-notice',t('这是实验入口。请从 AI + Skill 选择对应配置后再运行，或切换到原始模型入口。'),
        !choosing&&btn('AI + Skill · 选择配置',useAI,{disabled})),
      incident&&incident.graph===graph&&h(FailureCard,{key:incident.id,incident,graph,python:python.trim(),
        active:visible&&modelPane&&!incoming,locked:busy||!!incoming,onSending:setHelpBusy,
        onEdit:editFailure,onRecover:recover}),
      round.returnToAI&&!debug.active&&div('ai-wait',h('span',null,t('调试记录仅供排查。回到 AI 前向后，重新确认一次即可继续实测绘图。')),
        btn('返回 AI 前向',()=>recover('resume'),{disabled:busy||!!incoming})),
      h('section',{className:'dls-analysis-settings',hidden:!manual||handover,'aria-label':t('本地解析设置')},
        div('project-options',h('label',null,t('静态分析解释器（自动查找失败时填写）'),
          h('input',{type:'text',value:python,placeholder:t('项目外的 Python 解释器'),onChange:e=>interpreter(e.target.value),disabled:busy||armed})),
          note('默认只读分析源码，不执行项目。更换解释器后点“重新分析”。')),
        h('p',null,t('需要补画或复核时，在会话中输入 '),h('code',null,'/dlstudio-model-graph'),t('，再说明希望展开的模块和输入。'))),
      view&&handover&&div('ai-wait',h('strong',null,t(round.reused?'AI + Skill · 复用实测':binding?'AI + Skill · 本次实测':'AI + Skill · 仅源码')),
        h('span',{role:'status'},t(draft==='expired'?'关联已过期':waiting&&!draft?'已恢复实测关联。若已发送，请等待图解。尚未发送时可重新准备草稿。':waiting?'草稿已准备，请在对话栏确认发送。若已发送，无需重复操作，画布会自动更新。':binding?'已核验实测。准备草稿不会再次运行。':'仅按源码准备绘图草稿，不运行项目。')),
        !handoff&&btn('重新准备草稿',()=>prepareDraft(),{disabled:busy||!!incoming}),binding&&sourceAction,
        btn(waiting?'取消等待':'返回选择',switchMode,{disabled:busy})),
      handover&&handoff,
      binding&&round.measurementNotice&&div('drawing-notice',round.measurementNotice),
      binding&&round.experiment&&div('drawing-notice',h('details',null,h('summary',null,round.experiment.file.split('/').pop(),' · ',t(round.experiment.mode==='light'?'轻量验证':'实验原始尺寸')),
        round.experiment.file,' · ',t('设置摘要'),' ',round.experiment.digest.slice(0,10))),
      binding&&round.head&&div('drawing-notice',[round.reused?'复用实测':'本次实测',round.adopted?'运行时提交未知 · 首次核验提交':'提交',round.head.slice(0,10),history.rows.find(row=>row.runId===round.runId)?.environment].filter(Boolean).join(' · ')),
      view&&!choosing&&!preparing&&observed&&h(RunStatus,{record:observed,measured:showingRun,switchTo:showResult}),
      h('div',{className:enabled&&!showingRun&&!armed?'dls-debug-workspace':'dls-model-content'},
      view&&(!handover||binding)&&h('div',{className:preparing?'dls-method-home dls-ai-prepare':choosing?'dls-method-home':'dls-analysis-flow'},
        choosing&&h(MethodPicker,{graph,armed,candidate,disabled:busy||!!incoming,program:useProgram,ai:useAI,existing:useExisting}),
        routes,
        configNotice&&div('method-footer',h('span',{role:'status'},t(configNotice)),btn('刷新配置',()=>useAI(true),{disabled})),
        checking&&preparing&&!reusing&&div('method-footer',h('progress',{'aria-label':t(checking)}),h('span',{role:'status'},t(checking))),
        picking&&h(ExperimentPicker,{list:configs,disabled,apply:applyExperiment,edited:dirty||!!fields.current?.snapshot().edited,previous:plan?.experiment,refresh:()=>useAI(true)}),
        round.phase==='forward'&&plan&&h('section',{className:'dls-project-runs','aria-label':t('已载入的实验配置')},
          div('method-footer',h('strong',null,plan.experiment.file.split('/').pop()),h('span',{role:'status'},graph.name,' · ',t(plan.experiment.mode==='light'?'轻量验证':'实验原始尺寸')),
            btn(plan.experiment.mode==='light'?'恢复原始尺寸':'切换到轻量验证',()=>switchScale(),{disabled:disabled||scaleReview===round.requestId})),
          scaleReview===round.requestId&&div('method-footer',h('span',{role:'alert'},t('切换规模会替换手填的输入和参数。')),
            btn('保留当前设置',()=>confirmScale(null),{disabled}),btn('替换并切换规模',()=>switchScale(true),{disabled})),
          div('run-evidence',studioExperimentSource(h,t,plan,`${plan.experiment.file} · ${plan.experiment.head.slice(0,10)}`),
            plan.summary&&h('span',null,plan.summary),
            plan.effective&&h('details',null,h('summary',null,t(plan.mapped?'查看含本机补充的模型参数':'查看配置指定的模型参数')),h('code',null,plan.effective)),
            ...[...(plan.changes||[]),...(plan.notices||[])].map((text,i)=>h('span',{key:i},text)))),
        reusing&&div('method-picker',h('small',null,t('AI + Skill')),h('h2',null,t('选择项目实测')),
          h('p',null,t(plan?'当前表单已保留。这里只核验所选记录与表单输入、构造参数。要按配置摘要匹配，请返回实验表单。':candidate?.legacy?'请在当前表单填写原输入和构造参数，确认后再关联。无需选择运行环境。':'当前表单不会载入历史设置。未修改时按所选记录核验，修改后按完整表单核验。核验通过后再准备草稿。'))),
        projectRuns,
        preparing&&!reusing&&!picking&&div('method-picker',h('small',null,t('AI + Skill')),h('h2',null,t(plan?'核对实验输入':'准备一次前向')),
          h('p',null,t(incident||round.recovered?'请核对保留的设置。修改后点“预检输入”，确认运行后再按实测准备绘图草稿。':plan?'补全缺项后匹配实测。未命中时需你确认才会运行一次。':'输入齐备后自动预检。你确认后运行一次，再根据实测结果准备绘图草稿。')),
          !entry&&!routes&&sourceAction),
        !needsConfig&&h('div',{className:'dls-prepare-run',hidden:picking||showingRun||handover||reusing&&!candidate?.legacy&&!reviewInputs},h(api.panelBoundary,{key:`inputs-${graph.revision}-${round.editorId||round.requestId}`},
          h(Forward,{graph,debug:enabled?debug:null,visible:visible&&!showingRun&&!handover,modelPane,python:python.trim(),onShapes:fill,onDirty,analysis:round,onArmed,
            fields,restored:recovery.current?.key===round.requestId?recovery.current:null,
            onFailure:failure,onBegin:()=>problem(null),hasFailure:!!incident,repairBusy:helpBusy||restoring||!!checking,
            onSourceOnly:preparing&&!busy&&!incoming?sourceOnly:null,onExperimentUse:row=>checkMeasurement(true,undefined,row),
            suppliedShapes:round.mode==='ai'&&!preparing?(binding?round.shapes:graph.drawing?.shapes):undefined,displayId:graph.drawing?.id,
            onInvalidate:clearResult,onPending,onRetry:id=>change(current=>studioRetryForward(current,id)),onRecord:(record,next,message)=>{
              latest(record);onDirty(record.status==='failed'||record.status==='partial'&&!next);showResult(true)
              if(message&&!next?.measurementNotice)announce(message)
              if(next){if(next.runId)fill(next.shapes);change(next)}
            }})))),
      loading && div('scan-result',h('progress',{'aria-label':loading}),h('strong',null,loading),note('只读分析，不加载模型或权重。')),
      !loading&&!view && div('scan-result',h('strong',null,error || t('未找到可识别的模型定义')),
        note(error?'检查本地 Python 和所选目录后重新分析，也可以打开已有诊断。':'请确认模型定义位于当前项目，动态构造的模型可使用推理记录查看。'),
        div('tools',btn('切换工作区',api.goHome),btn('打开诊断',diagnose))),
      view&&!choosing&&!preparing&&h('div',{hidden:showingRun,className:'dls-result-view'},h(SourceGraph,{key:`graph-${graph.drawing?.id||graph.revision}`,view,visible:visible&&!showingRun,setReference,shapes,topic,onTopic,debug:enabled?debug:null,
        training,withMeasurement:!!binding&&graph.drawing?.requestId===binding&&observed?.runId===round.runId})),
      showingRun&&h(api.panelBoundary,{key:observed.runId},renderMeasured(observed,training))))
  }

  return {ProjectModels,DiagramExport}
}

// Keep the DSH permission menu accessible. Only a valid ticket opens the
// single-run confirmation automatically. The plugin never changes permissions.
function studioForwardStatus({preview,missing,field,pending,error,permit,debugging,early,locked},now=Date.now()){
  if(pending)return {kind:'busy',title:pending}
  if(permit)return {kind:'armed',title:'已预约一次前向',hint:'选择分析方式后运行，可在运行前撤回。',action:'撤回预约'}
  if(missing&&field==='summary')return {kind:'constraint',title:'请核对入口和输入约束',hint:missing,action:'查看约束'}
  if(missing)return {kind:'missing',title:'请补全运行设置',hint:missing,action:'定位缺项'}
  if(error)return {kind:'error',title:'暂时无法继续',hint:error,action:'查看并重试'}
  if(!preview)return {kind:'check',title:'核对运行设置',hint:'预检只检查入口、环境和输入，不执行模型。',action:'预检输入'}
  const p=preview
  const manual={manual:true,action:'重新检查'}
  if(p.mode==='read-only')return {...manual,kind:'readonly',title:'当前会话只读',
    hint:'运行需要在项目内保存记录。请在 DSH 当前项目会话的“权限”菜单中手动选择“工作区可写”，再回来点“重新检查”。'}
  if(p.mode==='workspace-write'&&p.blockedReason==='partial-protection'){
    return {...manual,kind:'blocked',title:'宿主仍按旧规则拒绝运行',hint:'请核对工作台插件版本，更新并重新加载插件后再点“重新检查”。'}
  }
  if(p.allowed!==true||p.blockedReason!==null||typeof p.ticket!=='string'||!p.ticket||typeof p.partial!=='boolean'||
     !['workspace-write','danger-full-access'].includes(p.mode)){
    return {...manual,kind:'blocked',title:'未取得有效的前向确认',hint:'请重新检查当前入口和权限。仍无法通过时，可返回查看模型结构。'}
  }
  if(!Number.isSafeInteger(p.expires)||p.expires<=now)return {kind:'expired',title:'预检已过期',hint:'本次未执行，请重新检查输入和权限。',action:'重新预检'}
  if(locked)return {kind:'locked',title:'有其他操作待处理',hint:'请先完成当前操作或处理新图解，再继续。',action:'返回设置'}
  const confirm=debugging?'信任并启动调试':early?'信任并预约一次':'信任并运行一次'
  return {kind:'ready',title:'预检通过，等待你确认',hint:p.partial?'本机仅提供部分保护。请核对本次运行的文件和网络风险。':'模型尚未执行。请核对本次运行范围和风险。',action:'查看并确认',confirm}
}

function studioForwardApproval({event,preview,scope,live,status,visible}){
  if(!visible||event?.isTrusted!==true||event.type!=='click'||event.detail>1||status.kind!=='ready'||!preview?.allowed||preview.scope!==scope||
     live?.armed||!live?.ticket||live.ticket!==preview.ticket||studioForwardStatus({preview}).kind!=='ready')return null
  return {trustPartial:preview.partial}
}

// A manual mode change invalidates the host structure. Re-read the same model
// before checking the retained inputs, without reusing any previous ticket.
async function studioReviewPreflight(api,{graph,python,inputs,params,path,valid,experiment}){
  if(!valid())return null
  await api.recheckForward(graph,python)
  if(!valid())return null
  const next=await api.quickPreview({model:graph.id,revision:graph.revision,python:path,inputs,params,...(experiment?{experiment}:{})})
  if(!valid()){
    if(next?.ticket)await api.quickRevoke(next.ticket).catch(()=>{})
    return null
  }
  return next
}

function createForwardReview(React,api){
  const {createElement:h,useRef,useLayoutEffect}=React,{t}=api
  const modes={'read-only':'只读','workspace-write':'工作区可写','danger-full-access':'完全访问'}
  const button=(text,fn,props)=>h('button',{type:'button',onClick:fn,...props},t(text))
  const pair=(label,text)=>h('div',null,h('dt',null,t(label)),h('dd',null,text))
  return function ForwardReview({state,preview,project,graph,entry,path,summary,estimate,early,ai,debugging,debugHint,
                                 onDismiss,onRecheck,onApprove,onSourceOnly,experimentLabel,settings,effective}){
    const dialog=useRef(null),back=useRef(null),body=useRef(null)
    const {kind,title,hint,confirm}=state
    const busy=kind==='busy',ready=kind==='ready'
    const identity=api.context().sessionId
    useLayoutEffect(()=>{
      const el=dialog.current,previous=document.activeElement
      el.showModal()
      return ()=>{el.close();if(previous?.isConnected)previous.focus?.({preventScroll:true})}
    },[])
    useLayoutEffect(()=>{
      // Never put focus on the next authority-granting button after a click.
      back.current?.focus({preventScroll:true});if(body.current)body.current.scrollTop=0
    },[kind])
    const where=entry.file?`${entry.file} · L${entry.line}`:''
    const stage=ready?debugging?'确认前向调试':early?'预约一次前向':'确认本次前向':title
    const footer=ready?button(confirm,onApprove,{key:'run',className:'dls-primary'}):
      !busy&&kind!=='locked'&&button('重新检查',()=>onRecheck(),{key:'recheck',className:'dls-primary'})
    return h('dialog',{ref:dialog,className:'dls-review-dialog','aria-label':t(stage),
      onCancel:e=>{e.preventDefault();onDismiss()},onKeyDown:e=>{e.stopPropagation();if(e.key==='F5')e.preventDefault()}},
      h('header',null,h('div',null,h('small',null,t(ai?'AI + Skill':debugging?'断点调试':'一次前向')),
        h('h2',{'aria-live':'polite'},t(stage))),button('×',onDismiss,{'aria-label':t('关闭确认窗口')})),
      h('div',{className:'dls-review-scroll',ref:body},
        busy?h('progress',{'aria-label':t(title)}):!ready&&h('p',{role:'alert'},t(hint)),
        ready&&h('section',{className:'dls-review-warning','data-partial':preview.partial},h('strong',null,t(preview.partial?'仅部分保护，请核对项目和入口':'只信任本次运行')),
          h('p',null,t(preview.partial?'项目代码可能读写文件或访问网络。请仅在你信任本次项目、入口和解释器时继续。':'宿主提供只读文件保护，无法保证网络隔离。请仅对可信项目继续。')),
          h('p',null,t('记录保存在项目的 .dlstudio 中，不会记住项目信任。'))),
        h('dl',null,pair('项目',project),pair('会话',`${identity?.slice(-8)||'—'} · ${t(modes[preview?.mode]||'待核对')}`),
          pair('入口',`${graph.name} · ${entry.name||''} ${where}`),
          experimentLabel&&pair('实验配置',experimentLabel),settings&&pair('模型设置',settings),
          ready&&pair('解释器',path),ready&&pair('合成输入',`${estimate} · ${t('模型参数和中间张量另占内存')}`),
          ready&&pair('有效至',new Date(preview.expires).toLocaleTimeString())),
        ready&&h(React.Fragment,null,
          effective&&h('details',null,h('summary',null,t('查看本次模型参数')),h('pre',null,effective)),
          summary.length>3?h('details',null,h('summary',null,`${t('核对全部输入')} · ${summary.length}`),h('div',{className:'dls-review-inputs'},...summary)):
            h('div',{className:'dls-review-inputs'},...summary),
          h('p',null,t(early?'选择分析方式后，预检仍有效时运行一次。':debugging?debugHint:'运行一次，使用 CPU 单线程，最长 120 秒。')),
          ai&&h('p',null,t('成功后准备可编辑草稿。由你发送后，AI 才能依据本轮脱敏调用、形状和依赖绘图。'))),
        preview?.summary&&!busy&&h('details',null,h('summary',null,t('完整预检信息')),h('pre',null,preview.summary))),
      h('footer',null,button(busy?'关闭':'取消',onDismiss,{ref:back}),
        !busy&&!ready&&onSourceOnly&&button('仅按源码分析',onSourceOnly),footer))
  }
}







const forwardShape = dims => dims ? `[${dims.map(n=>n??'?').join(', ')}]` : ''
const forwardKinds = port => {
  const kind=studioPortKind(port)
  const kinds=kind==='unknown'?['tensor','bool','scalar']:[kind]
  return port.optional && port.default==null ? ['none',...kinds] : kinds
}
const forwardTypes={tensor:'张量',bool:'布尔值',scalar:'数值',none:'不传张量（None）'}
const forwardUnknown=axis=>axis==null || axis==='?'
function forwardTemplate(port,rows,i){
  if(!forwardKinds(port).includes('tensor'))return {shape:''}
  const fixed=studioPortShape(port,rows)
  const preferred=port.recommendedShape || port.example
  // 未知轴使用独立符号，只有明确采纳后才参与绑定。未知秩仅展示可改写的示例布局。
  const dims=(fixed || preferred || ['B','D']).map((axis,j)=>{
    if(!forwardUnknown(axis))return axis
    return preferred?.length===fixed?.length && !forwardUnknown(preferred?.[j])?preferred[j]:`D${i+1}_${j+1}`
  })
  const shape=forwardShape(dims)
  return {shape,suggestedShape:!fixed || fixed.some(forwardUnknown)?shape:null}
}
function studioForwardRows(ports,suppliedShapes){
  const rows=ports.map((port,i)=>{
    const supplied=Array.isArray(suppliedShapes?.[i])
    const suggestedDtype=port.dtype?null:port.recommendedDtype || null
    return {name:port.name,kind:supplied?'tensor':forwardKinds(port)[0],dtype:port.dtype || suggestedDtype || 'float32',suggestedDtype,fill:'zeros',
      value:typeof port.default==='boolean'?port.default:typeof port.default==='number'?String(port.default):''}
  })
  return rows.map((row,i)=>({...row,...(Array.isArray(suppliedShapes?.[i])?
    {shape:forwardShape(suppliedShapes[i]),supplied:true}:forwardTemplate(ports[i],rows,i))}))
}
function studioForwardEdit(ports,rows,i,patch){
  const next=rows.map((row,j)=>i===j?{...row,...patch}:row)
  if('shape' in patch)Object.assign(next[i],{suggestedShape:null,supplied:false,edited:true})
  if('fill' in patch)next[i].fillEdited=true
  if('dtype' in patch || 'suggestedDtype' in patch)Object.assign(next[i],{suggestedDtype:null,dtypeEdited:true})
  for(const [j,port] of ports.entries()){
    if(port.whenNone && !next[j].edited && !next[j].supplied && studioPortShape(port,rows)!==studioPortShape(port,next))
      next[j]={...next[j],...forwardTemplate(port,next,j)}
  }
  return next
}
function studioForwardSummary(port,row,concrete,t=s=>s){
  const off=row.kind==='none',kind=off?forwardKinds(port)[1]:row.kind
  const parts=[row.name,off && 'None →',t(forwardTypes[kind])]
  if(kind==='tensor'){
    parts.push(row.dtype,forwardShape(concrete) || row.shape || t('待填写'))
    if(row.suggestedShape || row.suggestedDtype)parts.push(t('建议待确认'))
    if(row.supplied)parts.push(t('会话'))
    const hint=off && port.recommendation?.split('。',1)[0]
    if(hint && hint.length<=24)parts.push(`· ${hint}`)
  }else if(!off && row.value!=='')parts.push(String(row.value))
  return parts.filter(Boolean).join(' ')
}
function studioForwardGate(preview,trust){
  return preview?.allowed===true && typeof preview.ticket==='string' && !!preview.ticket &&
    (preview.expires===undefined || preview.expires>Date.now()) && (preview.partial===false || (preview.partial===true && trust===true))
}
function studioLaunchStep(resolved,validPath,preview){
  if(resolved.error)return {field:resolved.field||'summary',message:resolved.error}
  if(!validPath)return {field:'python',message:'请选择项目外 Python 环境或手填解释器绝对路径。'}
  if(preview?.ticket && preview.expires>Date.now())return {field:'confirmation'}
  return {field:'preview'}
}
function studioPauseShapes(debug){
  return studioStepAvailability(debug).paused?architectureObservation(debug,debug.current.path):null
}
function studioPauseSummary(debug,t=s=>s){
  const pair=studioPauseShapes(debug)
  if(!pair)return ''
  const shape=event=>event?event.tensors.map(item=>item.shape.join('×')||t('标量')).join(' + ')||t('无张量'):t('未采集')
  const hit=debug.current
  return `${hit.path||t('根模块')} #${hit.occurrence} · ${t(hit.kind==='enter'?'输入前':'输出后')}　${shape(pair.enter)} → ${pair.exit?shape(pair.exit):t('待计算')}`
}
const debugReady=analysis=>analysis?.phase==='ready' || analysis?.phase==='idle'
function studioDebugGate({debug,analysis,permit,preview,trust,scope,live}){
  return debug?.status==='idle' && !debug.active && !debug.pending && debugReady(analysis) &&
    !permit && !live?.armed && studioForwardGate(preview,trust) && preview.expires>Date.now() &&
    preview.scope===scope && live?.ticket===preview.ticket
}
function studioConsumeDebugTicket(state,live,manual){
  if(manual!==true || !studioDebugGate({...state,live:live.current}))return null
  live.current=null
  return {ticket:state.preview.ticket,trustPartial:state.preview.partial && state.trust}
}
function studioDebugPoints({breakpoints,hit}){
  return breakpoints.map(point=>({...point,hit:hit.some(item=>item.path===point.path && item.kind===point.kind && item.occurrence===point.occurrence)}))
}
const studioDebugControls=studioStepAvailability
function studioDebugTensors(event){
  return event.tensors.map(item=>[item.path,forwardShape(item.shape),item.dtype,item.device].filter(Boolean).join('  '))
}
function studioSmallRows(ports,draft,bindings=''){
  const shapes=studioSmallShapes(ports,draft,bindings)
  return draft.map((row,i)=>{
    if(row.kind!=='tensor')return row
    const port=ports[i], dims=shapes[i], template=studioPortShape(port,draft)
    const next={...row}
    if(!row.fillEdited){
      const sdpa=/scaled_dot_product_attention/.test(port.recommendation || port.evidence || '')
      next.fill=row.dtype==='bool' && sdpa?'ones':row.dtype.includes('float') && !/mask/i.test(port.name) && !sdpa?'small':'zeros'
    }
    if(!row.dtypeEdited && !port.dtype)next.suggestedDtype=row.dtype
    if(row.supplied && !template && !row.edited)next.suggestedShape=row.shape
    if(!row.edited && !row.supplied && dims){
      next.shape=forwardShape(dims)
      next.suggestedShape=!template || template.some(forwardUnknown)?next.shape:null
    }
    return next
  })
}
function studioForwardDecision(permit,analysis,visible,scope,now){
  if(!permit)return 'none'
  if(!visible || !analysis || !/^[a-f0-9]{32}$/.test(permit.requestId) || permit.requestId!==analysis.requestId ||
    !(permit.expires>now) || permit.scope!==scope || (permit.mode && permit.mode!==analysis.mode))return 'revoke'
  if(analysis.phase==='choice' && !analysis.mode)return 'wait'
  if(analysis.displayId!=='' || (analysis.shapes?.length && JSON.stringify(analysis.shapes)!==permit.shapes))return 'revoke'
  if(analysis.mode==='ai' && analysis.phase==='forward')return 'consume'
  if(analysis.mode==='program' && analysis.phase==='ready')return 'consume'
  return 'revoke'
}
function studioForwardTransition(permit,analysis,visible,scope,now=Date.now()){
  const action=studioForwardDecision(permit,analysis,visible,scope,now)
  const next=action==='wait'?permit:null
  return {action,next}
}
async function studioForwardRun(api,analysis,after,ticket,trust){
  const ai=analysis?.mode==='ai'&&analysis.phase==='forward'
  if(analysis&&!ai&&(!debugReady(analysis)||(after&&(analysis.mode!=='program'||analysis.phase!=='ready'))))
    throw Error('本轮分析不接受前向执行。')
  if(after)return api.quickRunAfter(ticket,analysis.requestId,ai?'ai-first':analysis.mode,'')
  return ai?api.quickRun(ticket,trust,analysis.requestId):api.quickRun(ticket,trust)
}
function studioAutoPreflight(analysis,launch,{visible,modelPane,permit,preview,pending,scope,previous}){
  return analysis?.mode==='ai'&&analysis.phase==='forward'&&visible&&modelPane&&!permit&&!preview&&!pending&&
    launch.field==='preview'&&previous!==scope
}
function studioCancelledForward(round,state,record,error){
  const reason=state==='failed'?'撤销请求失败。':state==='ended'?'撤销时已无运行中的任务。':''
  // A cancellation acknowledgement only says that a stop was requested. The
  // original command determines whether execution actually published a record.
  if(!record)return {message:reason+error}
  const completed=record.status==='completed'
  const complexGap=studioComplexGap(record)
  const message=reason+(completed?'前向已完成，已保留本次记录。':complexGap?'前向已返回，复数统计缺失，已保留本次记录。':'前向未完成。'+(record.error||''))+'未写入绘图草稿。'
  return {message,next:completed||complexGap?{...round,phase:'idle',stopped:true}:null}
}
function createForward(React,api){
  const {createElement:h,useEffect,useMemo,useRef,useState}=React
  const ForwardReview=createForwardReview(React,api)
  const {t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  const note=text=>h('small',null,text)
  const field=(label,value,change,props)=>h('label',null,t(label),h('input',{value,onChange:e=>change(e.target.value),autoComplete:'off',...props}))
  const select=(label,value,options,change)=>h('label',null,t(label),h('select',{value,onChange:e=>change(e.target.value)},
    ...options.map(([key,text])=>h('option',{key,value:key},t(text)))))
  const formatSource=s=>s?.file?`${s.file} · L${s.line}`:typeof s==='string'?s:''
  const showError=e=>String(e?.message || e)
  let trustedPython=null

  function EnvironmentPicker({active,path,onPath}){
    const [result,setResult]=useState(null),[loading,setLoading]=useState(false)
    const [refresh,requestRefresh]=useState(0),lastRefresh=useRef(0)
    useEffect(()=>{
      if(!active)return
      let current=true
      setLoading(true)
      const force=refresh!==lastRefresh.current
      lastRefresh.current=refresh
      api.pythonEnvironments(force).then(data=>{
        if(current)setResult(data)
      },()=>{
        if(current)setResult({items:[],failed:true})
      }).finally(()=>{if(current)setLoading(false)})
      return ()=>{current=false}
    },[active,refresh])
    const items=result?.items || []
    const selected=items.find(item=>item.path===path.trim())
    const placeholder=items.length?`${t('选择环境')} (${items.length})`:t('选择环境')
    const status=loading||!result?t('正在检测环境…'):result.failed?t('检测失败，可刷新或手填路径。'):
      result.partial?t('检测未完成，可刷新或手填路径。'):!items.length?t('未找到环境，可手填路径。'):
      items.some(item=>item.torch)?t('仅检查包文件，未验证能否导入 PyTorch。'):t('未发现 PyTorch 包文件，请核对所选环境。')
    return h('div',{className:'dls-python'},
      h('label',null,t('项目外 PyTorch 解释器'),
        h('select',{'aria-label':t('选择已有 Python 环境'),value:selected?.path || '',disabled:!items.length,
          title:selected?.path || placeholder,onChange:e=>{if(e.target.value)onPath(e.target.value)}},
          h('option',{value:'',disabled:true},placeholder),
          ...items.map(item=>h('option',{key:item.path,value:item.path,title:item.path},
            `${item.name} · ${item.source}${item.torch?t(' · 检出 PyTorch 文件'):''} · ${item.path}`)))),
      button('刷新',()=>requestRefresh(n=>n+1),
        {disabled:loading,title:t('重新检测本机 Python 环境'),'aria-label':t('刷新 Python 环境')}),
      h('input',{value:path,onChange:e=>onPath(e.target.value),autoComplete:'off',className:'dls-forward-path',
        'aria-label':t('Python 可执行文件的绝对路径'),placeholder:t('也可手填 Python 可执行文件的绝对路径'),title:path}),
      h('small',{role:'status'},status))
  }

  const boundary=point=>`${point.path || t('根模块')} · ${t(point.kind==='enter'?'输入前':'输出后')} · ${point.occurrence?`${t('第')} ${point.occurrence} ${t('次')}`:t('每次')}`
  const reasons={entry:'根输入',breakpoint:'断点命中',step:'单步'}
  const eventTitle=event=>`#${event.seq}  ${boundary(event)} · ${t('深度')} ${event.depth}${event.reason?` · ${t(reasons[event.reason])}`:''}`
  const debugLimit='累计运行上限 120 秒，不计暂停。每次暂停最多 5 分钟，期间仍占用进程和内存。离开模型页会结束调试，控制页面断连 30 秒后自动停止。'
  function Points({debug,editing=false}){
    const points=studioDebugPoints(debug)
    return h('div',{className:'dls-forward-points'},points.map((point,i)=>{
      const label=boundary(point)
      return h('div',{key:`${point.path}/${point.kind}`},h('code',null,label),editing?
        h(React.Fragment,null,h('label',null,t('调用序号'),h('input',{type:'number',min:0,max:10000,step:1,value:point.occurrence,
          'aria-label':`${label} ${t('调用序号')}`,disabled:debug.locked,onFocus:e=>e.target.select(),onChange:e=>{
            const next=architectureBreakpoint(debug,point.path,point.kind,Number(e.target.value))
            if(next!==debug.breakpoints)debug.setBreakpoints(next)
          }})),button('删除',()=>debug.setBreakpoints(debug.breakpoints.filter((_,j)=>j!==i)),{disabled:debug.locked,'aria-label':`${t('删除断点')} ${label}`})):
        h('strong',null,t(point.hit?'已命中':debug.active?'未命中':'本次未命中')))
    }))
  }
  function Breakpoints({debug,graph}){
    const node=graph.nodes.find(item=>item.id===debug.selected) || graph.nodes[0]
    const reason=architectureBreakpointLimit(node),path=node.path
    const control=kind=>{
      const point=debug.breakpoints.find(item=>item.path===path&&item.kind===kind)
      return button(kind==='enter'?'输入断点':'输出断点',()=>{
        debug.setBreakpoints(architectureBreakpoint(debug,path,kind,point?null:0))
      },{disabled:!!reason||debug.locked||(!point&&debug.breakpoints.length>=32),'aria-pressed':!!point})
    }
    return h('div',{className:'dls-breakpoints'},
      h('strong',null,t('当前模块'),' · ',path||t('根模块')),
      h('div',null,control('enter'),control('exit')),
      reason&&note(t(reason)),
      h('strong',null,`${t('断点')} ${debug.breakpoints.length}/32`),
      note(t('点击卡片的「入」或「出」切换断点。调用序号为 0 时每次都停。')),
      h(Points,{debug,editing:true}))
  }
  function Tensors({event}){
    return h('div',{className:'dls-forward-tensors'},event.tensors.length?
      studioDebugTensors(event).map((text,i)=>h('code',{key:i},text)):note(t('此边界未记录到张量')))
  }
  function RecentEvent({event}){
    const [open,expand]=useState(false)
    return h('details',{onToggle:e=>expand(e.currentTarget.open)},h('summary',null,eventTitle(event)),open && h(Tensors,{event}))
  }
  function DebugPanel({debug,close}){
    const {current,events,status,active,expires,breakpoints}=debug
    const {paused}=studioDebugControls(debug)
    const body=useRef(null)
    useEffect(()=>{if(paused && body.current)body.current.scrollTop=0},[paused,current?.seq])
    const states={starting:'正在启动',running:'运行中',paused:paused?'已暂停':'等待暂停回执',stopping:'正在停止',completed:'已完成',failed:'调试失败',stopped:'已停止'}
    const misses=studioDebugPoints(debug).filter(point=>!point.hit).length
    const pair=studioPauseShapes(debug)
    return h('section',{className:'dls-forward-debug'},
      h('div',{className:'dls-forward-controls'},
        h('strong',{role:'status'},t('前向调试'),' · ',t(debug.pending&&status==='running'?'正在发送指令':states[status])),
        active?(!paused || debug.pending) && h('progress',{'aria-label':t(debug.pending?'正在发送控制命令':states[status])}):
          button('清除调试标记',()=>{debug.dismiss();close()}),
        active && note(paused?`${t('仍占用进程和内存 · 暂停最多 5 分钟')}${expires?` · ${t('截止')} ${new Date(expires).toLocaleTimeString()}`:''}`:t('运行上限 120 秒，不计暂停')),
        active && note(t('离开模型页会停止调试'))),
      h('div',{className:'dls-forward-debug-body',ref:body},
        debug.error && h('p',{role:'alert'},debug.error),
        debug.skipped>0 && note(`${t('高频事件已合并')} ${debug.skipped} · ${t('完整调用请在运行后查看本次实测')}`),
        current && h('div',{key:current.seq},h('strong',null,t(paused?'当前实测':'最近实测'),' · ',eventTitle(current)),
          pair?h('div',null,h('b',null,t('输入')),pair.enter?h(Tensors,{event:pair.enter}):note(t('未采集')),
            h('b',null,t('输出')),pair.exit?h(Tensors,{event:pair.exit}):note(t('待计算'))):h(Tensors,{event:current})),
        !!breakpoints.length && h('details',null,h('summary',null,`${t('断点')} ${breakpoints.length} · ${t('未命中')} ${misses}`),h(Points,{debug})),
        !active && misses>0 && note(t('未命中可能因未调用该模块、调用次数不足或路径绕过模块钩子。')),
        !!events.length && h('details',null,h('summary',null,`${t('最近事件')} · ${events.length}`),
          [...events].sort((a,b)=>b.seq-a.seq).map(event=>h(RecentEvent,{key:event.seq,event})))))
  }

  function DebugToolbar({debug,visible,section,toggle,message,alert,pending,cancel,locked,controls}){
    const lastAction=useRef(null),{active,current,status,breakpoints}=debug
    const paused=studioDebugControls(debug).paused
    React.useLayoutEffect(()=>{
      if(!paused||!visible||document.activeElement!==document.body)return
      const button=lastAction.current
      const target=button?.isConnected&&!button.disabled?button:controls.current
      target?.focus({preventScroll:true})
    },[paused,visible,current?.seq])
    const result=status!=='idle',count=breakpoints.length
    const launch=(fromEntry,primary)=>button(fromEntry?'从入口单步':'运行到断点',()=>debug.open(fromEntry),{
      disabled:locked,className:primary?'dls-primary':'',title:t(fromEntry?'预检并确认后，先停在根模块输入':'预检并确认后，运行到首个命中断点'),
      'aria-keyshortcuts':primary?'F5':undefined})
    const panel=(id,label)=>button(label,()=>toggle(id),{'aria-expanded':section===id,disabled:!!pending||(locked&&id!=='events'&&section!==id)})
    const info=studioPauseSummary(debug,t)
    const state=debug.error || (debug.pending?t('正在发送指令…'):paused?`${t('已暂停')} · ${info}`:
      t(({starting:'正在启动调试…',running:'运行中，等待下一个停点…',stopping:'正在停止…',failed:'调试失败',stopped:'已停止',completed:'调试完成'})[status]||''))
    const misses=result&&!active&&studioDebugPoints(debug).filter(point=>!point.hit).length
    const text=result?state+(misses?` · ${misses} ${t('个断点未命中')}`:''):message
    return h('div',{className:'dls-stepbar',role:'group','aria-label':t('前向单步调试'),ref:controls,tabIndex:-1},
      !active&&count>0&&launch(false,!debug.stopOnEntry),!active&&launch(true,debug.stopOnEntry),
      active&&studioDebugActions(debug).map(({action,label,key,enabled,help})=>h('button',{type:'button',key:action,
        'data-action':action,'aria-keyshortcuts':key,disabled:!enabled,title:`${t(help)} (${key})`,
        onClick:e=>{lastAction.current=e.currentTarget;debug.control(action)}},t(label),h('kbd',{'aria-hidden':true},key))),
      !active&&panel('points',`${t('断点')} ${count}`),
      !active&&panel('debug','调试设置'),!active&&panel('forward','一次前向'),
      pending&&button('取消',cancel),
      result&&panel('events','调试详情'),
      h('span',{role:debug.error||(!result&&alert)?'alert':'status',title:text,'data-paused':paused},text))
  }

  function Editor({graph,visible,modelPane=true,python,onRecord,onShapes,onPending,onInvalidate,onDirty,signature,suppliedShapes,analysis,onArmed,onRetry,debug,onSourceOnly,
                   fields,restored,onFailure,onBegin,hasFailure,repairBusy,onExperimentUse}){
    const {entry,inputs:ports}=signature
    const early=analysis?.phase==='choice', ready=analysis?.phase==='ready',ai=analysis?.phase==='forward'&&analysis.mode==='ai'
    const checking=analysis?.phase==='reuse'
    const {sessionId,workspace}=api.context()
    const project=sessionId && workspace && JSON.stringify([sessionId,workspace])
    const reused=project && trustedPython?.project===project?trustedPython.path:''
    const {plan,experiment,match:matchSource}=studioExperimentContext(analysis)
    const initial=restored?.settings??plan?.settings
    const [draft,setRows]=useState(()=>initial?.rows??studioForwardRows(ports,suppliedShapes))
    const [small,setSmall]=useState(initial?.small??!!analysis),[adopted,adopt]=useState(!!initial)
    const [params,setParams]=useState(()=>initial?.params??Object.fromEntries((entry.required||[]).map(k=>[k,''])))
    const [bindings,setBindings]=useState(initial?.bindings??''),[path,setPath]=useState(initial?.path??(reused || python || ''))
    const [open,expand]=useState(!!initial),[preview,show]=useState(null)
    const [review,showReview]=useState(false)
    const prompted=useRef(false),needsRescan=useRef(false)
    const [pending,wait]=useState(''),[error,report]=useState(''),[status,say]=useState('')
    const request=useRef(null),resultPanel=useRef(null),live=useRef(null),touched=useRef(!!initial)
    const drawer=useRef(null),controls=useRef(null),autoScope=useRef(null)
    const handledCheck=useRef(debug?.preflightToken||0),[attempt,refocus]=useState(0)
    const [aux,inspect]=useState('')
    const [permit,arm]=useState(null)
    const [debugMode,setDebugMode]=useState(!!restored?.debugMode)
    const canDebug=debugReady(analysis) && !!debug && !debug.locked && !debug.active && !debug.pending && !permit && !pending
    const debugging=debugMode && debugReady(analysis) && !!debug && !permit
    const rows=useMemo(()=>small?studioSmallRows(ports,draft,bindings):draft,[ports,draft,bindings,small])
    const validPath=/^(?:[a-z]:[\\/]|\/(?!\/))/i.test(path.trim()) && !/[\x00-\x1f]/.test(path)
    const resolved=useMemo(()=>{
      try{
        const conflict=signature.warnings?.find(text=>text.includes('静态维度约束冲突'))
        if(conflict)return {error:conflict}
        return resolveStudioDraft(signature,rows,bindings,params)
      }catch(e){return {error:showError(e),field:e.field}}
    },[signature,rows,bindings,params])
    const inputShapes=resolved.inputs?.map(row=>row.shape??null)
    const shapes=JSON.stringify(((adopted || !small) && inputShapes) || suppliedShapes || [])
    const scope=JSON.stringify([project,graph.id,graph.revision,path.trim(),resolved,experiment])
    const match=useStudioExperimentMatch(React,api,graph,resolved,matchSource,visible&&modelPane)
    const hold=studioExperimentHold(match)
    const hideEnvironment=checking||hold||!!(matchSource&&resolved.error)
    const manualRecovery=useRef(!!restored),userEditing=useRef(false)
    const edited=useRef(!!initial),modified=useRef(!!restored)
    React.useLayoutEffect(()=>{
      if(!fields)return
      fields.current={
        snapshot:()=>({form:{rows,params,bindings,path,small},inputs:resolved.inputs,params:resolved.params,error:resolved.error,edited:edited.current,modified:modified.current}),
        discardPreview:()=>reset(),
        release:()=>{reset();manualRecovery.current=true},
        edit(){
          reset();inspect('');expand(true);setDebugMode(false);manualRecovery.current=true
          refocus(n=>n+1)
          requestAnimationFrame(()=>{
            const box=drawer.current
            if(!box||box.querySelector('[data-problem=true]'))return
            const target=box.querySelector('.dls-forward-shape:enabled')||box.querySelector('input:enabled,select:enabled')
            target?.focus({preventScroll:true});target?.scrollIntoView({block:'nearest'})
          })
        },
        prepare(preflight){
          expand(true);refocus(n=>n+1)
          if(preflight&&!resolved.error&&validPath)submit('preview')
        }
      }
      return ()=>{fields.current=null}
    })
    const current=useRef(null)
    React.useLayoutEffect(()=>{
      current.current={scope,visible:visible&&modelPane,requestId:analysis?.requestId}
      return ()=>{current.current=null}
    },[scope,visible,modelPane,analysis?.requestId])
    useEffect(()=>{onShapes(previous=>JSON.stringify(previous)===shapes?previous:JSON.parse(shapes))},[shapes,onShapes])
    const supplied=JSON.stringify(suppliedShapes || [])
    useEffect(()=>{
      if(!ready)return
      if(!live.current)say('')
      if(!touched.current && !live.current)setRows(studioForwardRows(ports,JSON.parse(supplied)))
    },[ready,supplied])
    function revoke(ticket){if(ticket)api.quickRevoke(ticket).catch(()=>{})}
    function release(){
      const prior=live.current
      live.current=null
      revoke(prior?.ticket)
      if(prior?.armed)onArmed?.(false)
    }
    function leave(){
      const token=request.current
      if(token?.run)token.away=true
      if(token?.action==='after')revoke(token.ticket)
      if(token && !token.run)token.ignore=true
      // Keep only the explanation while the user visits DSH's permission
      // menu. Neither a signed ticket nor an armed run may survive leaving.
      release();arm(null);showReview(false);report('');say('')
      show(previous=>previous?.allowed===false&&!previous.ticket?previous:null)
    }
    useEffect(()=>{
      const hide=()=>{if(document.hidden)leave()}
      document.addEventListener('visibilitychange',hide)
      window.addEventListener('pagehide',leave)
      return ()=>{
        window.removeEventListener('pagehide',leave)
        document.removeEventListener('visibilitychange',hide)
        if(request.current?.action==='after')revoke(request.current.ticket)
        request.current=null;release();onPending(false)
      }
    },[onPending])
    useEffect(()=>{if(!visible||!modelPane)leave()},[visible,modelPane])
    useEffect(()=>{
      if(!preview?.ticket)return
      const expire=()=>{
        if(live.current?.ticket!==preview.ticket)return
        const prior=live.current.armed
        reset(true);report(t(prior?'预约已过期，本次不会自动运行。请重新预检。':'预检已过期，请重新预检。'))
      }
      const timer=setTimeout(expire,Math.max(0,preview.expires-Date.now()))
      return ()=>clearTimeout(timer)
    },[preview])
    useEffect(()=>{
      if(!visible || !live.current || request.current)return
      const {action,next}=studioForwardTransition(permit,analysis,!document.hidden,scope)
      const mismatch=(ready && analysis.shapes?.length && JSON.stringify(analysis.shapes)!==JSON.stringify(inputShapes)) ||
        (permit && permit.shapes!==JSON.stringify(inputShapes))
      if(action==='revoke' || preview?.scope!==scope || (preview?.early && ((!early && !ready && !ai) || mismatch))){
        if(mismatch)adopt(false)
        reset();report(t(mismatch?'会话形状与预检不符。已保留填写的输入，请核对后重新预检。':'本轮分析或输入已变化，预检已失效。请重新预检。'))
      }else if(action==='consume'){
        if(modelPane&&api.modelPaneActive?.())submit('after')
      }
      else if(next!==permit)arm(next)
    },[visible,modelPane,permit,analysis,scope,preview,pending,early,ready])
    const launch=studioLaunchStep(resolved,validPath,preview)
    useEffect(()=>{
      if(!ai)return
      expand(true);refocus(n=>n+1)
    },[ai])
    // Only preflight once per edit. Expiry, cancellation and failed runs require a manual retry.
    useEffect(()=>{
      if(hold||manualRecovery.current||hasFailure||repairBusy||!studioAutoPreflight(analysis,launch,{visible,modelPane,permit,preview,pending,scope,previous:autoScope.current}))return
      const timer=setTimeout(()=>{
        if(!document.hidden&&api.modelPaneActive?.()&&!request.current&&!live.current)submit('preview',false,true)
      },userEditing.current?400:0)
      return ()=>clearTimeout(timer)
    },[ai,visible,modelPane,permit,preview,pending,launch.field,scope,hasFailure,repairBusy,hold])
    const result=debug&&debug.status!=='idle'
    const section=aux==='events'&&!result?'':aux||(open&&!result?(debugging?'debug':'forward'):'')
    function closeDrawer(){
      inspect('');expand(false);controls.current?.focus({preventScroll:true})
    }
    function toggle(id){
      if(pending)return
      if(section===id){closeDrawer();return}
      if(id==='points'||id==='events'){
        if(id==='points')debug.enterDetail()
        inspect(id);expand(false);return
      }
      switchDebug(id==='debug')
    }
    React.useLayoutEffect(()=>{
      if(!visible||!modelPane||!open||review)return
      if(preview||error){resultPanel.current?.scrollIntoView({block:'nearest'});return}
      if(!attempt||!drawer.current)return
      const issue=drawer.current.querySelector('[data-problem=true]')
      if(!issue)return
      const parent=issue.closest('details')
      if(parent)parent.open=true
      const target=issue?.matches('input,select,button')?issue:issue?.querySelector('[data-confirm],.dls-forward-shape,.dls-forward-path')||
        issue?.querySelector('input:enabled,select:enabled,button:enabled,summary')||issue
      target?.focus({preventScroll:true});target?.scrollIntoView({block:'center'})
    },[attempt,preview,error,visible,modelPane,open,debugging,ai,review])
    function reset(keepReview=false){
      release();arm(null);show(null);report('');say('')
      if(!keepReview)showReview(false)
    }
    function showPreflight(result,automatic=false){
      const state=studioForwardStatus({preview:result})
      needsRescan.current=!!state.manual
      if(state.kind==='ready' && project)trustedPython={project,path:path.trim()}
      live.current=state.kind==='ready'?{ticket:result.ticket}:null
      show({...result,scope,early})
      if(state.manual){
        if(result.ticket)revoke(result.ticket)
        showReview(false)
        onFailure?.({phase:'preview',blocked:state.kind,inputs:resolved.inputs})
        return
      }
      if((!automatic||!prompted.current)&&!document.hidden&&api.modelPaneActive?.()){
        prompted.current=true;showReview(true)
      }
    }
    function switchDebug(next){
      if(!canDebug || request.current || live.current?.armed)return
      if(debug.status!=='idle')debug.dismiss()
      if(next)debug.enterDetail()
      inspect('');setDebugMode(next);expand(true);say('')
    }
    // Only an explicit launch request opens the drawer and attempts a read-only preflight.
    // A repeat click must direct the user to the blocker even when the drawer was already open.
    useEffect(()=>{
      if(!debug){handledCheck.current=0;return}
      if(debug.preflightToken===handledCheck.current)return
      handledCheck.current=debug.preflightToken
      if(!debug.preflightToken||!visible||!modelPane||!canDebug||request.current||document.hidden)return
      inspect('');setDebugMode(true);expand(true);refocus(n=>n+1);say('');report('')
      if(preview&&studioForwardStatus({preview}).manual)recheck()
      else if(preview)showReview(true)
      else if(launch.field==='preview')submit('preview')
    },[debug?.preflightToken])
    async function startDebug(event,trust){
      if(!debugging || debug.locked || !visible || !modelPane || document.hidden || request.current || resolved.error || !validPath)return
      const confirmation=studioConsumeDebugTicket({debug,analysis,permit,preview,trust,scope},live,event.isTrusted)
      if(!confirmation)return
      const token=request.current={run:true,action:'debug'}
      reset();closeDrawer();setDebugMode(false)
      try{await debug.start(confirmation.ticket,confirmation.trustPartial)}
      catch(e){if(request.current===token){report(showError(e));setDebugMode(true);expand(true)}}
      finally{if(request.current===token)request.current=null}
    }
    function change(set,value){
      userEditing.current=true
      if(set!==setPath){edited.current=true;modified.current=true;touched.current=true}
      autoScope.current=null;reset();onInvalidate(null);onDirty?.(true);set(value)
    }
    function edit(i,patch){
      touched.current=true
      if('suggestedShape' in patch)Object.assign(patch,{shape:rows[i].shape,edited:true})
      change(setRows,studioForwardEdit(ports,draft,i,patch))
    }
    function skip(){reset();adopt(false);expand(false);setDebugMode(false);say('已跳过一次前向')}
    async function submit(action,trust=false,automatic=false){
      if(hold || !visible || !modelPane || document.hidden || request.current || resolved.error || !validPath || repairBusy)return
      if(action==='preview'&&needsRescan.current)return recheck(automatic)
      const run=action==='run' || action==='after'
      if(action==='after')trust=permit?.trustPartial===true
      if(action!=='preview' && (!studioForwardGate(preview,trust) || preview.scope!==scope || live.current?.ticket!==preview.ticket))return
      if(action==='after' && (!live.current.armed || studioForwardTransition(permit,analysis,visible,scope).action!=='consume'))return
      if(action==='arm' && (!early || !(preview.expires>Date.now()) || !/^[a-f0-9]{32}$/.test(analysis.requestId)))return
      if(action==='run' && (early || permit))return
      if(ai)autoScope.current=scope
      const token=request.current={run,action,ticket:preview?.ticket,measurementId:ai&&run?analysis.requestId:null}
      if(run||action==='preview')onBegin?.()
      expand(true)
      onPending(true);onInvalidate(null);onDirty?.(true);touched.current=true;adopt(true)
      if(run){live.current=null;onArmed?.(false)}
      if(action!=='arm')reset()
      else showReview(false)
      wait(run?'正在执行一次前向…':action==='arm'?'正在预约…':'正在预检…')
      try{
        if(action==='preview'){
          const result=await api.quickPreview({model:graph.id,revision:graph.revision,python:path.trim(),inputs:resolved.inputs,params:resolved.params,...(experiment?{experiment}:{})})
          if(request.current!==token || token.ignore || token.cancelling || token.stop){
            revoke(result.ticket);if(request.current===token)say('已放弃预检结果，未运行前向');return
          }
          showPreflight(result,automatic)
          return
        }
        if(action==='arm'){
          const result=await api.quickArm(preview.ticket,analysis.requestId,preview.partial && trust)
          if(request.current!==token || token.ignore || token.cancelling || live.current?.ticket!==preview.ticket){revoke(preview.ticket);return}
          if(result.armed!==true || !(result.expires>Date.now()))throw new Error(t('预约无效，请重新预检。'))
          live.current.armed=true
          arm({scope,shapes:JSON.stringify(inputShapes),requestId:analysis.requestId,mode:analysis.mode,expires:result.expires,trustPartial:preview.partial&&trust===true})
          show({...preview,expires:result.expires});onArmed?.(true);expand(false);say('已预约，选择分析方式后运行一次')
          return
        }
        const result=await studioForwardRun(api,analysis,action==='after',preview.ticket,preview.partial && trust)
        if(request.current!==token || token.cancelling || token.stop){
          if(ai&&(token.cancelling||token.stop))api.revokeMeasurement(analysis.requestId).catch(()=>{})
          if(request.current===token&&ai){
            const {next,message}=studioCancelledForward(analysis,token.stop,result.record)
            if(next){expand(false);onRecord(result.record,next,message)}
            else{onRetry(analysis.requestId);report(message)}
          }else if(request.current===token&&result.status==='completed')onRecord(result)
          return
        }
        token.record=ai?result.record:result
        if(ai){
          const next=studioMeasuredRound(analysis,result,inputShapes)
          if(token.away||document.hidden||!api.modelPaneActive?.())next.phase='waiting'
          expand(false)
          onRecord(result.record,next,result.measurementNotice)
          return
        }
        const record=result
        if(record.status==='completed')say('前向完成')
        else if(studioComplexGap(record))say('前向已返回，复数统计缺失。')
        else{
          onFailure?.({phase:'run',record,inputs:resolved.inputs})
          report(record.error || t('采集不完整，请查看调用记录和采集说明。'))
        }
        if(record.status==='completed' || record.events?.length)onRecord(record)
      }catch(e){
        if(ai&&run&&(request.current===token&&!token.away||token.stop))api.revokeMeasurement(analysis.requestId).catch(()=>{})
        if(request.current===token){
          if(ai&&run)onRetry(analysis.requestId)
          reset()
          if(token.stop)report(studioCancelledForward(analysis,token.stop,null,showError(e)).message)
          else if(token.ignore)say('已放弃本次请求')
          else{
            if(run||action==='preview')onFailure?.({phase:run?'run':'preview',record:token.record,message:showError(e),inputs:resolved.inputs})
            report(showError(e))
          }
        }
      }
      finally{if(request.current===token){request.current=null;wait('');onPending(false)}}
    }
    async function cancel(){
      const token=request.current
      if(!token || token.cancelling)return
      if(token.action==='recheck'){
        token.ignore=true;token.cancelling=true;showReview(false);wait('正在结束重新检查…');return
      }
      token.cancelling=true;if(ai)token.stop='pending';wait('正在取消…')
      if(token.measurementId)api.revokeMeasurement(token.measurementId).catch(()=>{})
      if(token.action==='arm'){reset();say('已撤回预约');return}
      try{
        const result=await api.cancel()
        if(request.current!==token)return
        if(ai)token.stop=result?.cancellationRequested?'requested':'ended'
        if(!result?.cancellationRequested){token.cancelling=false;wait('任务已结束，正在核对结果…')}
      }catch(e){if(request.current===token){
        if(ai)token.stop='failed'
        token.cancelling=false;report(t('撤销请求失败。')+showError(e));wait('等待任务结束…')
      }}
    }
    function dismissReview(){
      const token=request.current
      if(token?.action==='recheck')token.ignore=true
      showReview(false)
    }
    async function recheck(automatic=false){
      if(hold||request.current||!visible||!modelPane||document.hidden||resolved.error||!validPath||repairBusy)return
      const token=request.current={action:'recheck'}
      const valid=()=>request.current===token&&!token.ignore&&current.current?.visible===true&&
        current.current.scope===scope&&current.current.requestId===analysis?.requestId&&!document.hidden&&api.modelPaneActive?.()===true
      reset(true);expand(true);onBegin?.();onPending(true);onInvalidate(null);onDirty?.(true);touched.current=true;adopt(true)
      if(ai)autoScope.current=scope
      wait('正在重新核对入口和输入…')
      try{
        const result=await studioReviewPreflight(api,{valid,graph,python,inputs:resolved.inputs,params:resolved.params,path:path.trim(),experiment})
        if(!valid()||!result){
          if(result?.ticket)revoke(result.ticket)
          if(request.current===token)say('已放弃重新检查，未运行前向。')
          return
        }
        showPreflight(result,automatic)
      }catch(e){
        if(request.current===token&&!token.ignore){
          showReview(false);report(showError(e))
          onFailure?.({phase:'preview',message:showError(e),inputs:resolved.inputs})
        }
      }finally{
        if(request.current===token){request.current=null;wait('');onPending(false)}
      }
    }
    function approve(event){
      if(!review||request.current||permit||pending||resolved.error||!validPath)return
      const confirmation=studioForwardApproval({event,preview,scope,live:live.current,status:step,
        visible:visible&&modelPane&&!document.hidden&&api.modelPaneActive?.()===true})
      if(!confirmation){
        if(event.isTrusted&&event.detail<=1){reset(true);report(t('本次预检已失效，请重新检查。'))}
        return
      }
      if(debugging)return startDebug(event,confirmation.trustPartial)
      return submit(early?'arm':'run',confirmation.trustPartial)
    }
    function portEditor(port,i){
      const row=rows[i], kinds=forwardKinds(port), dims=studioPortShape(port,rows)
      const constraints=Object.entries(port.divisible || {}).map(([axis,n])=>`第 ${Number(axis)+1} 轴须能被 ${n} 整除`)
      for(const [axis,n] of Object.entries(port.minimum||{}))constraints.push(`第 ${Number(axis)+1} 轴至少为 ${n}`)
      const tensor=kinds.includes('tensor'), pendingAdvice=row.suggestedShape || row.suggestedDtype
      const source=[formatSource(port.source),Array.isArray(port.evidence)?port.evidence.join(' · '):port.evidence,port.recommendation].filter(Boolean).join(' · ')
      const suggestion=tensor && forwardTemplate(port,rows,i).suggestedShape
      const problem=launch.field===`input:${i}`
      const details=[source,port.keywordOnly&&t('仅限关键字参数'),row.supplied&&t('会话指定形状'),
        suggestion&&`${t(dims?'建议补全':'建议形状')} ${suggestion}`,port.whenNone&&`${port.whenNone.param}=None 时 ${forwardShape(port.whenNone.shape)}`,
        ...constraints].filter(Boolean)
      return h('div',{key:port.name,className:'dls-forward-port','data-problem':problem||undefined},
        h('div',{className:'dls-port-heading'},h('strong',null,port.name),dims&&h('code',null,forwardShape(dims)),
          !dims&&row.kind==='tensor'&&note(t('请核对轴数与尺寸')),
          row.kind==='none'&&note(t('本次省略')),studioPortKind(port)==='unknown'&&note(t('可更改类型'))),
        h('div',{className:'dls-port-fields'},kinds.length>1 && select('类型',row.kind,kinds.map(k=>[k,forwardTypes[k]]),kind=>edit(i,{kind,value:''})),
          row.kind==='none' && tensor && note(`${row.dtype} ${row.shape}`),
          row.kind==='tensor' && field('形状',row.shape,shape=>edit(i,{shape}),{className:'dls-forward-shape',placeholder:t('请填写各轴尺寸'),maxLength:512}),
          row.kind==='tensor' && select('数据类型',row.dtype,Object.keys(studioDtypes).map(k=>[k,k]),dtype=>edit(i,{dtype,fill:['randn','small'].includes(row.fill) && !dtype.includes('float')?'zeros':row.fill})),
          row.kind==='tensor' && select('填充',row.fill,[['zeros','全零'],['ones','全一'],...(row.dtype.includes('float')?[['small','小随机数 0.01～0.1'],['randn','标准正态']]:[])],fill=>edit(i,{fill})),
          row.kind==='bool' && select('布尔值',String(row.value),[['','请选择'],['true','True'],['false','False']],v=>edit(i,{value:v===''?'':v==='true'})),
          row.kind==='scalar' && field('数值',row.value,value=>edit(i,{value}))),
        row.kind==='tensor' && pendingAdvice && button(row.suggestedShape?(row.suggestedDtype?'确认形状和数据类型建议':'确认形状建议'):'确认数据类型建议',()=>edit(i,{suggestedShape:null,suggestedDtype:null}),{'data-confirm':true}),
        problem&&h('small',{className:'dls-field-error'},missing),
        (details.length>0||Array.isArray(port.example))&&h('details',{className:'dls-port-explanation'},h('summary',null,t('形状依据')),
          ...details.map((text,index)=>h('p',{key:index},text)),
          row.kind==='tensor' && Array.isArray(port.example) && button(`使用示例 ${forwardShape(port.example)}`,()=>edit(i,{shape:forwardShape(port.example)}))))
    }
    const summary=rows.map((row,i)=>h('code',{key:row.name},row.kind==='none'?`${row.name} = None`:
      studioForwardSummary(ports[i],row,resolved.inputs?.[i]?.shape,t),row.kind==='tensor' && ` · ${{small:'0.01～0.1',randn:'标准正态',zeros:'全零',ones:'全一'}[row.fill]}`))
    const cost=inputShapes?studioInputBytes(resolved.inputs):experiment?studioExperimentCost(rows):null
    const estimate=studioInputSize(cost)
    const missing=launch.message&&t(launch.message)
    const step=studioForwardStatus({preview,missing,field:launch.field,pending,error,permit,debugging,early,locked:debug?.locked})
    const required=[],options=[]
    for(const [i,port] of ports.entries())(port.optional?options:required).push(i)
    const optionalNames=options.map(i=>ports[i].name).join('、')
    const interpreterField=()=>h('div',{'data-problem':launch.field==='python'||undefined},
      h(EnvironmentPicker,{key:project,active:visible&&modelPane,path,onPath:v=>change(setPath,v)}),
      reused && (path===reused?note(t('本会话在此项目中已通过预检')):button('复用上次解释器',()=>change(setPath,reused))))
    const withdraw=()=>button('撤回预约',()=>{reset();say('已撤回预约')})
    const next=()=>{
      if(missing){expand(true);refocus(n=>n+1);return}
      if(permit){reset();say('已撤回预约');return}
      if(step.manual)return recheck()
      if(error&&hasFailure){recheck();return}
      if(preview||error){showReview(true);return}
      submit('preview')
    }
    const docked=!!debug&&!early&&!permit
    const alert=!!error||!!(debugging&&open&&(missing||preview&&!preview.allowed))
    const message=pending||error||status||(permit?t('已预约，等待分析完成'):debug?.locked?t('请先完成当前操作或处理新图解。'):
      preview?t(step.title):
      debugging&&open?missing||t('已就绪，请预检输入。'):
      debug?.breakpoints.length?`${debug.breakpoints.length} ${t('个断点')} · F5 ${t(debug.stopOnEntry?'从入口单步':'运行到断点')}`:
      `${ports.length} ${t('个输入')} ${estimate} · ${t('在详细图点击「入」或「出」设断点')}`)
    const titles={debug:'调试设置',points:'断点管理',events:'调试详情',forward:'一次前向'}
    const heading=docked&&section&&h('div',{className:'dls-drawer-title'},
      h('strong',null,t(titles[section])),button('关闭',closeDrawer,{'aria-label':t('关闭侧栏'),disabled:!!pending}))
    const keyDown=e=>{if(e.key==='Escape'&&!pending&&!review){e.stopPropagation();closeDrawer()}}
    const panelProps={className:'dls-debug-drawer',onKeyDown:keyDown,'aria-label':t(titles[section]||'调试设置')}
    const paramFields=Object.keys(params).map(key=>{
      const problem=launch.field===`param:${key}`
      return h('div',{key},field(key,params[key],v=>change(setParams,{...params,[key]:v}),
        {placeholder:t('必填，整数或 true / false'),'data-problem':problem||undefined,'aria-invalid':problem||undefined}))
    })
    const attention=['error','readonly','blocked','expired','missing','constraint','locked'].includes(step.kind)
    const executionHint=debugging?t(debug.stopOnEntry?'确认后先停在根模块输入。':'确认后运行到所设断点。')+t(debugLimit):''
    const sourceOnly=ai&&onSourceOnly?()=>{reset();onSourceOnly()}:null
    const decision=h('div',{className:'dls-forward-decision','data-state':step.kind,ref:resultPanel},
      h('div',{className:'dls-forward-feedback',role:attention?'alert':'status'},
        h('strong',null,t(step.title)),step.hint&&h('span',null,t(step.hint)),
        step.kind==='readonly'&&note(t('可在当前项目会话输入 /permission 查看可用权限。')),
        status&&!pending&&!permit&&!preview&&!error&&note(t(status))),
      h('div',{className:'dls-forward-actions'},pending?h(React.Fragment,null,h('progress',{'aria-label':t(pending)}),
        !docked&&button('取消',cancel)):
        h(React.Fragment,null,
          sourceOnly&&button('仅按源码分析',sourceOnly,{title:t('跳过实测，准备不关联运行记录的绘图草稿')}),
          !early&&!debugging&&!ai&&!permit&&button('跳过',skip),
          step.kind!=='locked'&&button(error&&hasFailure&&!missing?'重新预检':step.action,next,{disabled:repairBusy,className:permit?'':'dls-primary','aria-haspopup':missing||permit||step.manual?undefined:'dialog'}))))
    const visibleForm=open||ai||checking
    return h('section',{className:`dls-forward${docked?' dls-docked':''}`},
      docked?h(DebugToolbar,{debug,visible,section,toggle,message,alert,pending,cancel,locked:!canDebug,controls}):!ai&&!checking&&h('div',{className:'dls-forward-head'},
        h('button',{type:'button',className:'dls-forward-line','aria-expanded':open,disabled:!!pending,onClick:()=>expand(!open)},
          h('strong',null,t(early?'提前设置一次前向':ready?'一次前向':'入口输入')),
          h('span',{className:'dls-forward-summary'},`${ports.length} ${t('个输入')}`,estimate && note(estimate)),
          h('span',null,t(pending || (open?'收起':status || (error?'查看错误':preview?'查看预检':'编辑输入'))),open?' ▴':' ▾')),
        !open && permit && withdraw(),
        pending && !open && button('取消',cancel),
        !open && ready && !pending && !permit && !status && h('div',{className:'dls-forward-actions'},
          button(step.action,next),button('跳过',skip))),
      docked&&(section==='points'||section==='events')&&h('aside',panelProps,heading,section==='points'?
        h(Breakpoints,{debug,graph}):h(DebugPanel,{debug,close:closeDrawer})),
      !docked&&!visibleForm && !status && (error || (ready&&missing)||preview) && h('small',{className:'dls-forward-hint',role:'status'},error || missing || t(step.title)),
      visibleForm && !result && h('div',docked?{...panelProps,ref:drawer}:{className:'dls-inline-forward',ref:drawer},heading,
      match&&h('div',{className:'dls-forward-decision'},
        h('div',{className:'dls-forward-feedback',role:match.error?'alert':'status'},
          match.pending?h('progress',{'aria-label':t('正在核对实验实测')}):null,
          h('strong',null,t(match.pending?'正在匹配当前输入…':match.error?'无法匹配，请核对配置和输入':match.row?'已找到匹配实测，无需解释器':'准备一次前向')),
          h('span',null,match.error||match.notice||match.row?.summary||(!match.pending&&t('未找到匹配实测。请选择运行环境。'))),
          match.row&&note([match.row.runId.slice(0,8),match.row.environment].filter(Boolean).join(' · '))),
        h('div',{className:'dls-forward-actions'},
          match.error&&button('重新匹配',match.retry,{disabled:repairBusy}),
          match.row&&button('主动重测',match.retest,{disabled:repairBusy}),
          match.row&&button('复用并准备草稿',()=>onExperimentUse(match.row),{disabled:repairBusy,className:'dls-primary'}))),
       !checking&&!hold&&decision,
      h('div',{className:'dls-forward-body'},
        debugging&&h('div',{className:'dls-forward-setup'},
          h('strong',null,t(debug.stopOnEntry?'从入口单步':'运行到断点')),
          debug.breakpoints.length>0&&note(`${debug.breakpoints.length} ${t('个断点')}`)),
        (!hideEnvironment||paramFields.length>0)&&h('fieldset',{disabled:!!pending||repairBusy,className:'dls-run-group'},h('legend',null,t(hideEnvironment?'必填构造参数':'运行环境')),
          !hideEnvironment&&interpreterField(),!hideEnvironment&&paramFields.length>0&&h('strong',null,t('必填构造参数')),...paramFields,
          h('details',null,h('summary',null,t('模型入口')),note([entry.name,entry.preset?.name,formatSource(entry),entry.reason].filter(Boolean).join(' · ')))),
        launch.field==='summary'?h('details',{className:'dls-run-fold','data-problem':true},h('summary',null,t('入口约束与处理方法')),
          h('p',null,missing),h('p',null,t('核对入口和共享维度。至少启用一个张量输入。若源码中的维度约束冲突，请核对当前模型配置后重新分析。')),
          ...(signature.warnings||[]).filter(text=>text!==missing).map((text,i)=>h('p',{key:i},text))):
          (signature.warnings||[]).map((text,i)=>h('p',{key:i},text)),
        h('fieldset',{disabled:!!pending||repairBusy,className:'dls-run-group'},
          h('legend',null,t('合成输入'),note(`  ${required.length} ${t('个必填')} · ${options.length} ${t('个可选')}${estimate?' · '+estimate:''}`)),
          ...required.map(i=>portEditor(ports[i],i)),
          options.length>0&&h('details',{className:'dls-run-fold'},h('summary',null,t('可选输入'),'　',note(optionalNames)),
            ...options.map(i=>portEditor(ports[i],i))),
          h('details',{className:'dls-run-fold'},h('summary',null,t('维度绑定与输入建议'),bindings&&note(`  ${bindings}`)),
            field('维度绑定',bindings,value=>{touched.current=true;change(setBindings,value)},{placeholder:'B=1, H=224, W=224',maxLength:2048,'data-problem':launch.field==='bindings'||undefined}),
            !small && !experiment && button('建议小尺寸输入',()=>{adopt(false);change(setSmall,true)}),
            small&&h('p',null,t('批次优先取 1，序列参考 8，空间轴参考 32。请核对固定轴、整除要求和掩码。')),
            small&&!ai&&!checking&&!adopted&&!resolved.error&&button('将形状用于静态图',()=>{touched.current=true;change(adopt,true)}))),
        note(t('CPU 单线程 · 种子 17 · 估算仅含输入，模型参数和中间张量另占内存。')))),
      review&&!step.manual&&visible&&modelPane&&h(ForwardReview,{state:step,preview,project:workspace,graph,entry,path:path.trim(),summary,estimate,
        early,ai,debugging,experimentLabel:experiment&&studioExperimentLabel(experiment),settings:plan?.summary,effective:plan?.effective,
        debugHint:executionHint,onDismiss:dismissReview,onRecheck:recheck,onApprove:approve,onSourceOnly:sourceOnly}))
  }
  return function Forward(props){
    const {graph,displayId}=props, signature=graph?.nodes?.[0]?.signature
    if(!signature?.entry || !Array.isArray(signature.inputs))return props.debug?.active?h(DebugPanel,{debug:props.debug}):
      h('div',{className:'dls-forward'},note(t('未解析到入口签名，请重新扫描或使用诊断配置。')))
    return h(Editor,{...props,signature,key:JSON.stringify([graph.id,graph.revision,props.analysis?.editorId || props.analysis?.requestId || displayId])})
  }
}

// Only the bridge reads bytes. Each document must match the host's SHA-256.
async function dlsExperimentExcerpts(index, checkedRead, signal) {
  const roots = {plan:'实验资料/', experiment:'报告/实验/', engineering:'报告/工程/', spec:'specs/'}
  if (!Array.isArray(index?.items) || index.items.length > 64) throw new Error('实验资料索引无效。')
  const items = []
  for (const row of index.items) {
    signal.throwIfAborted()
    if (!Object.hasOwn(roots, row.kind) || !row.path.startsWith(roots[row.kind]) || !/\.md$/i.test(row.path) ||
        row.path.split('/').some(part => !part || /^[.~]|[:\\\x00-\x1f]|模板|template|\.env|凭据|密码|密钥|原始数据|credential|secret|password|token/i.test(part))) throw new Error('实验资料路径无效。')
    if (!row.line) { items.push(row); continue }
    try {
      const text = await checkedRead(row)
      const source = text.split(/\r?\n/)[row.line - 1]
      if (!source || !Number.isInteger(row.end) || row.end < 1 || row.end > source.length) throw new Error()
      const quote = source.slice(0,row.end).trim()
      const clipped=row.end<source.trimEnd().length || Array.from(quote).length>160
      items.push({...row, excerpt:Array.from(quote).slice(0,160).join(''),clipped})
    } catch {
      signal.throwIfAborted()
      items.push({...row, stale:true})
    }
  }
  signal.throwIfAborted()
  return {items,partial:index.partial}
}

function registerExperimentTabs(React, ctx, t, css, tabs, workspaceSession = studioWorkspaceSession, bridge = studioBridge) {
  const h = React.createElement
  const name = 'sidebar.right.pane.tab'
  // The client ships a single stylesheet. Only mount this component's rules
  // inside the native page, including when the studio itself is closed.
  const styles = css.match(/\/\* dls-experiment-start \*\/([\s\S]*?)\/\* dls-experiment-end \*\//)?.[1] || ''
  const Experiments = createExperiments(React, t)
  const pages = [['plans', '实验计划'], ['reports', '报告与结论']]
  for (const [index, [page, label]] of pages.entries()) {
    const kind = `dlstudio-${page}`, id = `deep-learning-studio/${page}`
    const title = () => t(label)
    function Body({sessionId, useSessions, useWorkspaces, useTabInfo}) {
      const {tab} = useTabInfo()
      const registry = useWorkspaces(state => state)
      const workspace = useSessions(list => workspaceSession(list, registry, sessionId)?.path)
      const mounted = React.useSyncExternalStore(tabs.subscribe, tabs.mounted)
      if (!tab.visible || tab.signal.aborted || mounted !== sessionId) return null
      if (!workspace) return h('p', {role:'status'}, t('请在本地项目会话中查看实验资料。'))
      const binding = {sessionId, workspace}
      return h('div', {className:'dls-exp-page'}, h('style', null, styles), h(Experiments, {
        key:JSON.stringify([sessionId, workspace, tab.id, tab.navigation.revision]),
        page, tab,
        load:signal => bridge(ctx, binding, signal, t).experiments(),
        openFile:(path,line) => tabs.openFile(sessionId, workspace, path, line, tab),
      }))
    }
    ctx.inject(['sidebarRightTabs','slots'], scope => {
      const registry = scope.get('sidebarRightTabs')
      if (registry.get(kind)) return
      scope.effect(() => registry.register({id, kind, title, guide:[{id:page, order:80+index, title}]}))
      scope.slots.inject(name, () => scope.slots.register({name, key:id}, Body))
    })
  }
}

function createExperiments(React,t) {
  const h = React.createElement
  const types = {plan:'实验计划',spec:'规范计划',experiment:'实验报告',engineering:'工程报告'}
  const sections = {conclusion:'结论原文',summary:'原文摘要',progress:'进度'}
  return function Experiments({page,tab,load,openFile}) {
    const [result,setResult] = React.useState(null)
    const [revision,refresh] = React.useState(0)
    const [query,setQuery] = React.useState('')
    const [problem,setProblem] = React.useState('')
    React.useEffect(() => {
      const request = new AbortController()
      const signal = AbortSignal.any([request.signal, tab.signal])
      setResult(null)
      setProblem('')
      Promise.resolve().then(() => { signal.throwIfAborted(); return load(signal) }).then(data => {
        if (!signal.aborted) setResult(data)
      }, () => { if (!signal.aborted) setResult({failed:true}) })
      return () => request.abort()
    }, [revision,tab.signal])
    React.useEffect(() => tab.actions.bindCommands({refresh:() => refresh(v=>v+1)}), [tab.actions])
    async function open(row,line) {
      setProblem('')
      try {
        if (await openFile(row.path,line) === false) throw new Error()
      } catch { setProblem(t('无法打开原文，请检查会话和文件位置后刷新。')) }
    }
    const plans = page === 'plans', kinds = plans ? ['plan','spec'] : ['experiment','engineering']
    const rows = result?.items || []
    const key = query.trim().toLowerCase()
    const groups = kinds.map(kind => rows.filter(r => r.kind === kind &&
      (!key || [r.topic,r.title,r.path,r.excerpt].some(value => value?.toLowerCase().includes(key)))))
    const count = groups.flat().length
    const card = row => {
      const related = rows.filter(other => other.topic === row.topic && other.path !== row.path &&
        ['plan','experiment'].includes(row.kind) && ['plan','experiment'].includes(other.kind))
      const locate = (target,line,label,cls) => h('button',{type:'button',className:cls,key:target.path+cls,
        title:target.path+(line ? ` · L${line}` : ''),onClick:()=>open(target,line)},label)
      return h('article',{key:row.path},
        row.topic !== row.title && h('div',{className:'dls-exp-topic'},row.topic),
        locate(row,row.stale ? undefined : row.titleLine,row.title,'dls-exp-title'),
        row.stale ? h('p',{role:'status'},t('文件已变化或不可读，请刷新后核对原文。')) : row.excerpt &&
          h('div',{className:'dls-exp-quote','data-kind':row.section},
            locate(row,row.line,`${t(sections[row.section])}  ·  L${row.line}`,'dls-exp-line'),
            h('div',null,row.excerpt,row.clipped ? t('…（摘录未完，点此行号核对原文）') : null)),
        !plans && !row.stale && row.section!=='conclusion' && h('p',null,t('未找到单列结论，可打开原文核对。')),
        locate(row,undefined,row.path,'dls-exp-path'),
        related.length > 0 && h('div',{className:'dls-exp-related'},...related.map(other =>
          locate(other,other.stale ? undefined : other.titleLine,`${t(types[other.kind])}  ·  ${other.path.split('/').at(-1)}`,'dls-exp-link'))))
    }
    return h('section',{className:'dls-experiments','aria-label':t(plans ? '实验计划' : '报告与结论')},
      h('div',{className:'dls-exp-tools'},
        h('input',{type:'search',value:query,placeholder:t('搜索主题、标题或摘录'),'aria-label':t('搜索主题、标题或摘录'),onChange:e=>setQuery(e.target.value)}),
        h('button',{type:'button',onClick:()=>refresh(v=>v+1),disabled:!result},t('刷新'))),
      problem && h('p',{role:'alert'},problem),
      result?.partial && h('p',{role:'status'},t('部分目录或文档超出读取范围或不可访问。')),
      !result ? h('p',{role:'status'},t('正在核对实验资料…')) : result.failed ?
        h('p',{role:'alert'},t('无法读取实验资料，请确认当前工作区后刷新。')) :
        !count ? h('div',{role:'status'},
          h('p',null,t(result.partial?'已扫描范围内暂无匹配资料。':key?'未找到匹配资料。':plans?'未找到实验计划或规范计划。':'未找到实验或工程报告。')),
          !key&&h('p',null,t(plans?'检查“实验资料”及其一级主题目录中的计划文档，也会列出 specs 下的规范计划。':'检查“报告/实验”及其一级主题目录，还有“报告/工程”目录下的 Markdown 文档。'))):
          groups.map((group,i) => group.length > 0 && h('div',{key:kinds[i]},
            h('h3',null,t(types[kinds[i]]),h('span',null,group.length)),...group.map(card))))
  }
}


// AppFrame allocates both sidebars. Split only its available centre track.
function studioPaneWidths(total,chatWidth=460) {
  const width=Math.max(0,total), compact=width<800
  if(compact)return {compact,model:width,chat:width}
  const chat=Math.min(900,width-470,Math.max(330,Math.round(width*.44)),Math.max(330,Math.round(chatWidth)))
  return {compact,model:width-chat-6,chat}
}

function studioNativeStyles(id,chat) {
  // No project paths or titles in CSS. Restrict the selectors to the exact
  // foreground session. Only studio-owned seats supply the screen geometry.
  const safe=String(id).replace(/[^a-zA-Z0-9_-]/gu,ch=>'\\'+ch.codePointAt(0).toString(16)+' ')
  if(!safe)return ''
  const session=`[data-conversation-content][data-conversation-variant="main"][data-conversation-session="${safe}"]`
  const wrapper=`[data-phase]:has(${session})`
  const valid=r=>r && [r.x,r.y,r.width,r.height].every(Number.isFinite) && r.width>=1 && r.height>=1
  const place=r=>{
    return `position:fixed!important;top:${r.y}px!important;left:${r.x}px!important;right:auto!important;bottom:auto!important;
      width:${r.width}px!important;height:${r.height}px!important;max-width:none!important;max-height:none!important;
      min-width:0!important;min-height:0!important;margin:0!important;transition:none!important;box-sizing:border-box!important;z-index:7!important;`
  }
  // Leave the native fullscreen layer and floating tabs alone. A zero-sized
  // seat during the first frame must never suppress the host's controls.
  return valid(chat)?`${wrapper}{${place(chat)}--dsh-conversation-column-width:${chat.width}px!important;--dsh-chat-user-width:${Math.max(160,chat.width-48)}px!important;}
    ${session}{--dsh-chat-content-width:${Math.max(160,chat.width-48)}px!important;--dsh-composer-card-max-width:${Math.max(160,chat.width-16)}px!important;}`:''
}

// Retain only a local directory key for each opted-in conversation. An actual
// workspace binding, including a new-project receipt, belongs to one mount.
function studioPlatformModes(){
  const preferred=new Map()
  let snapshot=null,serial=0,pending=null
  const subs=new Set()
  const watch=fn=>{subs.add(fn);return ()=>subs.delete(fn)}
  const current=()=>snapshot
  function set(next){
    if(next===snapshot)return
    snapshot=next
    for(const fn of subs)fn()
  }
  function enter(binding,previous=''){
    const key=studioWorkspaceKey(binding.workspace)
    if(!binding.sessionId||!key)return
    pending={binding,key,previous,detached:false}
    set({sessionId:binding.sessionId,workspace:binding.workspace,pending:true})
  }
  function leave(){
    if(!snapshot)return
    preferred.delete(snapshot.sessionId)
    pending=null
    set(null)
  }
  function suspend(){pending=null;set(null)}
  function sync(mounted,list,registry,panel){
    // A picker can request B before DSH has unmounted A. It must not briefly
    // restore A or deliver B's initialization request to an intervening C.
    if(pending&&!mounted)pending.detached=true
    if(pending&&mounted&&mounted!==pending.binding.sessionId&&(mounted!==pending.previous||pending.detached))pending=null
    if(pending&&panel!=null&&panel!=='deep-learning-studio')pending=null
    const ready=list?.phase==='ready'&&!!registry&&!['pending','loading','error'].includes(registry.phase)
    if(!ready){
      // Do not consume a new-project request or re-create a background view
      // before the archive list is known. Keep an already verified live view.
      if(!pending&&(mounted!==snapshot?.sessionId||panel!=null||!studioWorkspaceSession(list,registry,mounted)))set(null)
      return
    }
    const members=list.ids?new Set(list.ids):null
    const local=id=>(!members||members.has(id))&&studioWorkspaceSession(list,registry,id)
    for(const [id,key] of preferred){
      const row=local(id)
      if(!row||studioWorkspaceKey(row.path)!==key)preferred.delete(id)
    }
    if(pending&&!local(pending.binding.sessionId))pending=null
    if(pending && (panel!=null||!mounted||mounted!==pending.binding.sessionId))return
    const row=mounted&&local(mounted)
    if(panel!=null||!row){if(!pending)set(null);return}
    const key=studioWorkspaceKey(row.path)
    if(pending){
      const request=pending
      pending=null
      if(request.key!==key){preferred.delete(mounted);set(null);return}
      preferred.set(mounted,key)
      set({...request.binding,workspace:row.path,active:true,serial:++serial})
      return
    }
    if(preferred.get(mounted)!==key){set(null);return}
    if(snapshot?.sessionId===mounted&&snapshot.workspace===row.path&&snapshot.active)return
    set({sessionId:mounted,workspace:row.path,title:row.path.split(/[\\/]/).filter(Boolean).at(-1)||row.path,active:true,serial:++serial})
  }
  return {watch,current,enter,leave,suspend,sync,dispose(){pending=null;snapshot=null;preferred.clear();subs.clear()}}
}

function createStudioPlatform(React,ctx,t,css,tabs,BoundStudio,Boundary) {
  const h=React.createElement
  registerExperimentTabs(React,ctx,t,css,tabs)
  const {watch,current,enter,leave,suspend,sync,dispose}=studioPlatformModes()
  const home=()=>{suspend();ctx.layout.selectPanel('deep-learning-studio')}
  function HeaderToggle({sessionId,useSessions}) {
    const ready=useSessions(values=>!!studioWorkspaceSession(values,null,sessionId))
    const target=React.useSyncExternalStore(watch,current)
    const mounted=React.useSyncExternalStore(tabs.subscribe,tabs.mounted)
    const visible=target?.active && target.sessionId===sessionId
    if(!ready || visible)return null
    const toggle=()=>{
      const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
      if(!row || tabs.mounted()!==sessionId)return
      enter({sessionId,workspace:row.path,title:row.path.split(/[\\/]/).filter(Boolean).at(-1)},sessionId)
    }
    return h('button',{type:'button',onClick:toggle,'data-dls-mode-toggle':'',disabled:mounted!==sessionId,
      title:t(mounted!==sessionId?'当前会话的原生侧栏尚未就绪':'在当前会话打开深度学习平台'),style:{display:'inline-flex',alignItems:'center',gap:5,color:'inherit',fontSize:12,
        background:'transparent',whiteSpace:'nowrap',border:'1px solid var(--dsw-alias-border-l2,ButtonBorder)',borderRadius:7,padding:'4px 8px',cursor:'pointer'}},
      h('svg',{width:15,height:15,viewBox:'0 0 20 20',stroke:'currentColor',fill:'none',strokeWidth:1.5,'aria-hidden':true},
        h('rect',{x:1.5,y:2.5,width:17,height:15,rx:2}),h('path',{d:'M12 3v14M4 7h5M4 10h4M4 13h5'})),t('平台模式'))
  }
  function StudioSurface({useSessions,useWorkspaces,usePanelInfo}) {
    const state=React.useSyncExternalStore(watch,current)
    const mounted=React.useSyncExternalStore(tabs.subscribe,tabs.mounted)
    const list=useSessions(s=>s), registry=useWorkspaces(s=>s)
    const panel=usePanelInfo(s=>s.activePanelId)
    const id=state?.sessionId
    const row=state?.active && studioWorkspaceSession(list,registry,id)
    React.useLayoutEffect(()=>{
      sync(mounted,list,registry,panel)
    },[state,mounted,list,registry,panel])
    if(panel!=null||!row||mounted!==id||row.path!==state.workspace)return null
    return h('div',{className:'dls-platform-mount'},h('style',null,css),
      h(Boundary,{key:state.serial,exit:leave},h(BoundStudio,{binding:state,home,platform:{active:state.active,tabs,leave}})))
  }
  ctx.effect(()=>dispose)
  ctx.slots.inject('conversation.session.header.actions',()=>ctx.slots.register({name:'conversation.session.header.actions',id:'dlstudio-mode',order:-21},HeaderToggle))
  ctx.slots.inject('shell.overlay',()=>ctx.slots.register({name:'shell.overlay',id:'dlstudio-platform',order:12},StudioSurface))
  return {enter(binding){
    const mounted=tabs.mounted()
    enter(binding,mounted)
    if(mounted!==binding.sessionId)ctx.uiWorkspace.openSession(binding.sessionId)
    else ctx.layout.selectPanel(null)
  },leave,home}
}

function createStudioColumns(React,api) {
  const {createElement:h,useState:state,useRef:ref,useLayoutEffect:layout}=React
  const {t,binding}=api
  function savedChatWidth(){
    try{const data=JSON.parse(localStorage.getItem('dlstudio:columns:1'));if(Number.isFinite(data?.chat))return data.chat}catch{}
    return 460
  }
  const button=(label,fn,options={})=>h('button',{type:'button',onClick:fn,...options},t(label))
  return function StudioColumns({platform,main,preview,hasPreview,forwardBusy,onModelPane}) {
    const {active,leave}=platform, session=binding.sessionId
    const [mobile,page]=state('model'),[chatWidth,size]=state(savedChatWidth)
    const [width,resize]=state(0)
    const [geometry,apply]=state(()=>studioNativeStyles(session))
    const holder=ref(null),chat=ref(null),handle=ref(null)
    const dim=studioPaneWidths(width,chatWidth),mini=dim.compact
    const showModel=!mini||mobile==='model', showChat=!mini||mobile==='chat'
    layout(()=>{
      onModelPane(active&&showModel)
      api.revealConversation=()=>{if(active&&mini)page('chat')}
      api.modelPaneActive=()=>active&&showModel
      return ()=>{delete api.revealConversation;delete api.modelPaneActive}
    },[active,mini,showModel,onModelPane])
    layout(()=>{
      if(!active)return
      const measure=()=>resize(holder.current.getBoundingClientRect().width)
      measure()
      const ro=new ResizeObserver(measure);ro.observe(holder.current)
      return ()=>ro.disconnect()
    },[active,session])
    layout(()=>{
      if(!active||!showChat)return
      const position=()=>apply(studioNativeStyles(session,chat.current.getBoundingClientRect()))
      const ro=new ResizeObserver(position)
      ro.observe(chat.current);ro.observe(holder.current)
      window.addEventListener('resize',position);position()
      return ()=>{ro.disconnect();window.removeEventListener('resize',position)}
    },[active,session,showChat,dim.model,dim.chat,hasPreview])
    layout(()=>{try{localStorage.setItem('dlstudio:columns:1',JSON.stringify({chat:chatWidth}))}catch{}},[chatWidth])
    const adjust=value=>size(studioPaneWidths(width,value).chat)
    const divider=()=>h('button',{type:'button',className:'dls-platform-divider','aria-label':t('调整会话宽度'),title:t('调整会话宽度'),
      onPointerDown:e=>{e.currentTarget.setPointerCapture(e.pointerId);handle.current={x:e.clientX,value:dim.chat}},
      onPointerMove:e=>{const d=handle.current;if(d)adjust(d.value+d.x-e.clientX)},
      onLostPointerCapture:()=>{handle.current=null},onDoubleClick:()=>size(460),
      onKeyDown:e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();adjust(dim.chat+(e.key==='ArrowLeft'?20:-20))}}})
    return h('section',{className:'dls-desktop dls-platform',ref:holder,'aria-label':t('深度学习平台模式'),'data-compact':mini},
      active && showChat && h('style',null,geometry),
      h('nav',{className:'dls-platform-nav','aria-label':t('平台视图')},
        button('会话模式',leave,{className:'dls-leave','aria-label':t('返回会话模式')}),
        h('div',{className:'dls-platform-title',title:binding.workspace},h('strong',null,binding.title||t('深度学习工作台')),h('small',null,binding.workspace)),
        button('切换工作区',api.goHome,{disabled:forwardBusy}),
        mini && button('模型',()=>page('model'),{'aria-pressed':showModel}),
        mini && button('对话',()=>page('chat'),{'aria-pressed':showChat,disabled:forwardBusy})),
      h('div',{className:'dls-platform-row'},
        h('div',{className:'dls-platform-model',hidden:!showModel},main),
        !mini&&divider(),
        h('aside',{hidden:!showChat,className:'dls-platform-chat','aria-label':t('当前会话'),style:{width:mini?'100%':dim.chat}},
          hasPreview&&h('div',{className:'dls-platform-preview'},preview),h('div',{className:'dls-native-seat',ref:chat}))))
  }
}



// Topic ids are local to each diagram. Only the validated step path links a
// topic to the source tree. A step number can coincide with an unrelated id.
function studioOverviewView(graph, display, topic, scopeId, measuredFlow) {
  const root=graph.nodes[0], modules=new Map(graph.nodes.map(n=>[n.id,n]))
  const groups=new Set(graph.nodes.map(n=>n.parent))
  const current=!measuredFlow && display && display.model===graph.id && display.revision===graph.revision ? display : null
  const topics=current?.topics || [], index=topic ?? (topics.length ? 1 : 0)
  const diagram=topics[index-1], steps=new Map()
  if(diagram)for(const node of diagram.nodes.slice(1)) {
    const match=/^步骤[1-9]\d*\.模块([1-9]\d*)$/u.exec(node.path)
    const original=match && modules.get(Number(match[1]))
    if(original)steps.set(node.id,original)
  }
  const scope=(!diagram && groups.has(scopeId) && modules.get(scopeId)) || root
  function location(id) {
    const target=modules.get(id)
    if(!target)return null
    const parent=groups.has(id) ? target : modules.get(target.parent)
    return {id,scopeId:parent && parent!==root ? parent.id : null}
  }
  const key=JSON.stringify([graph.id,graph.revision,current?.id,topics.indexOf(diagram),scope.id,!!measuredFlow])
  function shapeFlow(shapes){return diagram ? null : measuredFlow || studioDisplayFlow(graph,shapes)}
  function layout(flow,width,selectedId,boundary){
    return studioOverview(diagram || graph,diagram ? diagram.nodes[0].id : scope.id,flow,
      {topic:!!diagram,measured:!!measuredFlow,width,selectedId,
        selectedPort:boundary?.kind==='input'?boundary.port:undefined,selectedOutput:boundary?.kind==='output'?boundary.port:undefined})
  }
  return {key,current,topics,diagram,steps,root,scope,modules,groups,location,shapeFlow,layout}
}

function createStudioOverview(React,api) {
  const {createElement:h,useState,useRef,useMemo,useLayoutEffect}=React
  const {t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  const citation=src=>src && h('code',null,`${src.file} · L${src.line}`)
  const name=m=>m.path || m.type

  function OverviewPage({view,shapes,selected,onScope,onTopic,select,onDetail,onSource,active,measuredFlow,trail}) {
    const {current,topics,diagram,steps,scope,root,modules,groups,location}=view
    const [stepId,setStep]=useState(()=>trail.steps.get(diagram)), [zoom,setZoom]=useState('auto')
    const [boundary,mark]=useState(null)
    const [width,setWidth]=useState(720), viewport=useRef(null), keyboard=useRef(null)
    useLayoutEffect(()=>{
      const el=viewport.current
      if(active===false)return
      function resize(){if(el.clientWidth)setWidth(el.clientWidth)}
      resize()
      const observer=new ResizeObserver(resize)
      observer.observe(el)
      return ()=>observer.disconnect()
    },[active])

    const step=diagram?.nodes.find(n=>n.id===stepId && steps.get(n.id)?.id===selected) ||
      (selected!==root.id&&diagram?.nodes.find(n=>steps.get(n.id)?.id===selected))
    const focus=modules.get(selected) || scope
    const sites=focus.derivedPorts?.callSites
    const locationHint=sites?.length>1?`${sites.length} ${t('处候选位置')}`:citation(sites?.[0]||focus.site||focus.conditionalSite||focus.functionalSite||focus.source)
    const flow=useMemo(()=>view.shapeFlow(shapes),[view,shapes])
    const selectedId=boundary?undefined:diagram ? step?.id : focus.id
    const scene=useMemo(()=>view.layout(flow,width,selectedId,boundary),[view,flow,width,selectedId,boundary])
    const marked=boundary&&scene.nodes.find(n=>n.kind===boundary.kind&&n.port===boundary.port)
    // Only the shared SVG writer generates markup. Captions, notes and source
    // references below remain React text even for recovered session diagrams.
    const markup=useMemo(()=>({__html:studioOverviewSvg(scene)}),[scene])
    useLayoutEffect(()=>{
      if(keyboard.current!==null){
        viewport.current.querySelector(`[data-id="${keyboard.current}"]`)?.focus({preventScroll:true})
        keyboard.current=null
      }
    },[markup])
    const notes=current?.notes || []
    const ordered=notes.filter(n=>n.moduleId===focus.id).concat(notes.filter(n=>n.moduleId!==focus.id))
    const group=scene.nodes.find(n=>n.kind==='module' && n.members?.includes(selectedId))
    const siblings=diagram ? [] : (group?.members || []).map(id=>modules.get(id)).filter(Boolean)
    function enter(id){
      const dest=location(id)
      if(!dest)return
      if(diagram){trail.topic=topics.indexOf(diagram)+1;onTopic(0)}
      onScope(dest.scopeId)
      select(dest.id)
    }
    function switchTopic(index){
      if(diagram)trail.topic=topics.indexOf(diagram)+1
      onTopic(index)
      onScope(null)
      const target=topics[index-1],saved=trail.steps.get(target)
      const ref=target?.nodes.find(n=>n.id===saved)?.path?.match(/\.模块(\d+)$/u)
      select(ref?Number(ref[1]):root.id)
    }
    function activate(event){
      const key=event.type==='keydown'
      if(key && !['Enter',' '].includes(event.key))return
      const target=event.target.closest('g[data-id],g[data-port],g[data-output]')
      if(!target)return
      event.preventDefault()
      if(target.hasAttribute('data-port')||target.hasAttribute('data-output')){
        const kind=target.hasAttribute('data-output')?'output':'input'
        const port=Number(kind==='output'?target.dataset.output:target.dataset.port)
        mark(boundary?.kind===kind&&boundary.port===port?null:{kind,port});return
      }
      mark(null)
      const id=Number(target.dataset.id)
      if(!scene.nodes.some(n=>n.kind==='module' && n.id===id))return
      if(diagram){
        if(!steps.has(id))return
        setStep(id)
        trail.steps.set(diagram,id)
        select(steps.get(id).id)
      }else if(groups.has(id))return enter(id)
      else select(id)
      keyboard.current=key && id!==selectedId ? id : null
    }
    const fit=Math.min(1.25,width/scene.width)
    const scale=zoom==='auto'?Math.max(.8,fit):zoom??fit
    const percent=Math.round(100*scale)
    const heading=diagram?.title || name(scope)
    return h('section',{className:'dls-overview','aria-label':t('模型简图')},
      h('div',{className:'dls-overview-tools'},
        topics.length>0 && h('div',{className:'dls-tabs'},
          button('程序概览',()=>switchTopic(0),{'aria-pressed':!diagram}),
          button(!diagram&&trail.topic?'返回专题':'会话图解',()=>switchTopic(diagram?topics.indexOf(diagram)+1:trail.topic||1),{'aria-pressed':!!diagram})),
        diagram ? h('select',{'aria-label':t('会话专题'),title:heading,value:topics.indexOf(diagram)+1,
          onChange:e=>switchTopic(Number(e.target.value))},
          topics.map((topic,i)=>h('option',{key:i,value:i+1},`${i+1} / ${topics.length} · ${topic.title}`))) :
          h(React.Fragment,null,scope!==root && button('上一级',()=>enter(scope.parent)),
            scope!==root && button('全网',()=>enter(root.id)),
            h('strong',{title:heading},!topics.length && scope===root ? t(measuredFlow?'实测调用概览':'程序概览') : heading)),
        h('div',{className:'dls-overview-zoom'},
          button('−',()=>setZoom(Math.max(.1,scale/1.25)),{'aria-label':t('缩小'),disabled:scale<=.1}),
          h('button',{type:'button',title:t('原尺寸'),onClick:()=>setZoom(1)},`${percent}%`),
          button('+',()=>setZoom(Math.min(3,scale*1.25)),{'aria-label':t('放大'),disabled:scale>=3}),
          button('适应宽度',()=>setZoom(null),{'aria-pressed':zoom===null||zoom==='auto'&&fit===scale}))),
      h('div',{className:'dls-overview-scroll',ref:viewport,tabIndex:0,'aria-label':heading},
        h('div',{className:'dls-overview-drawing',style:{width:scene.width*scale},
          onClick:activate,onKeyDown:activate,dangerouslySetInnerHTML:markup})),
      h('div',{className:'dls-overview-info'},
        h('div',{className:'dls-overview-actions'},
          h('span',{'aria-live':'polite',title:name(focus)},marked?`${marked.label} · ${marked.detail}`:`${step?step.type+' → ':''}#${focus.id} ${name(focus)}`),
          siblings.length>1 && h('select',{'aria-label':t('同组模块'),value:focus.id,onChange:e=>select(Number(e.target.value))},
            siblings.map(m=>h('option',{key:m.id,value:m.id},name(m)))),
          !marked&&(step || (focus!==scope && groups.has(focus.id))) && button('进入原模块',()=>enter(focus.id)),
          button(marked?'查看范围内的数据流':'模块数据流',()=>onDetail(marked?scope.id:focus.id)),button('模块源码',()=>onSource(marked?scope.id:focus.id))),
        h('small',null,diagram ? t('会话专题 · 选择步骤查看对应模块') : t(measuredFlow?'实测调用 · 点击分组展开':'静态推导 · 点击分组展开'),
          current?.legacy && t(' · 旧版图解'), step?.source && t(' · 步骤依据'), ' ',step?.source?citation(step.source):locationHint),
        notes.length>0 && h('details',{className:'dls-overview-notes'},
          h('summary',null,`${t('会话说明')} · ${notes.length} · ${ordered[0].title}`),
          ordered.map((note,i)=>h('article',{key:i},h('strong',null,note.title),
            h('p',null,note.text),citation(note.source),
            modules.has(note.moduleId) && button('进入原模块',()=>enter(note.moduleId),{title:name(modules.get(note.moduleId))}))))))
  }
  return function Overview(props){
    const {graph,display,topic,scopeId,measuredFlow}=props
    const fallback=useMemo(()=>({topic:0,steps:new Map()}),[graph,display?.id])
    const view=useMemo(()=>studioOverviewView(graph,display,topic,scopeId,measuredFlow),[graph,display,topic,scopeId,measuredFlow])
    return view.root ? h(OverviewPage,{...props,trail:props.trail||fallback,key:view.key,view}) : h('small',null,t('暂无可显示的模块'))
  }
}

// 浏览器导入的记录没有宿主身份。只有由当前会话回执核实的对象可以请求源码或绑定 AI 选区。



function selectedSession(state) {
  const active = Object.values(state?.byId ?? {}).filter(row => row.retainedBy?.mainView > 0)
  if (active.length !== 1) return null
  const row = active[0]
  return { sessionId: row.id, workspace: row.projectionValues?.workingDirectory?.path ?? row.cwd ?? '' }
}

const recordLimit = 32 * 1024 * 1024
const sha256Of = async data => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),
  n => n.toString(16).padStart(2,'0')).join('')
const sourceLines = (text,line) => {
  const lines=text.split(/\r?\n/)
  if (!Number.isSafeInteger(line) || line<1 || line>lines.length) throw new Error('源码行号不匹配。')
  const startLine=Math.max(1,line-8)
  return {startLine,text:lines.slice(startLine-1,line+12).join('\n'),fullText:text}
}
const parse = text => {
  let data
  try { data = JSON.parse(text) } catch { throw new Error('所选文件不是可解析的诊断记录。') }
  return validateRecord(data)
}

async function checkedRead(remote, session, location, signal, limit) {
  const {path,sha256} = location
  if (!/^[a-f0-9]{64}$/.test(sha256) || !path || /[:\\\x00-\x1f]/.test(path) ||
    path.split('/').some(item => !item || item === '.' || item === '..' || /[. ]$/.test(item))) {
    throw new Error('返回的文件位置或校验值无效。')
  }
  const pieces = []
  let offset = 0, version
  for (;;) {
    signal.throwIfAborted()
    const answer = await remote.workspaceFiles.readBytes(session, path, {range:{offset, length: 65536}}, signal)
    if (!answer?.ok) throw new Error('无法读取文件，可能已移动或没有读取权限。')
    const part = answer.value
    if (offset && part.version !== version) throw new Error('读取期间文件有变动，请重新打开。')
    version = part.version
    const bytes = part.data
    if (!(bytes instanceof Uint8Array) || (!bytes.length && !part.eof) || part.bytes > limit || offset + bytes.length > limit) {
      throw new Error('文件过大或内容不完整，请减少采集范围。')
    }
    pieces.push(bytes)
    offset += bytes.length
    if (part.eof) break
  }
  const data = new Uint8Array(offset)
  let index = 0
  for (const piece of pieces) { data.set(piece,index); index += piece.length }
  if (await sha256Of(data) !== sha256) {
    throw new Error('内容与记录的版本不符，请核对源码或重新采集。')
  }
  signal.throwIfAborted()
  return new TextDecoder('utf-8',{fatal:true}).decode(data)
}

// A live tool receipt signals a new drawing. Never take markup, graph contents,
// or the selected model from conversation text. Re-fetch from the bound host.
function observeStudioDrawing(ctx,session,signal,notify){
  const binding=ctx.sessions?.binding?.(session), events=binding?.eventSource
  if(!events?.subscribe||signal.aborted)return ()=>{}
  let closed=false,queued=false,last=-1,seenReceipt=-1
  const live=()=>!closed&&!signal.aborted&&ctx.sessions.binding(session)===binding
  function schedule(){
    if(queued)return
    queued=true
    queueMicrotask(async()=>{
      if(!live()){queued=false;return}
      const seq=seenReceipt
      try{await notify(()=>live()&&seq===seenReceipt)}
      finally{
        queued=false
        // One trailing read covers all receipts that arrived during the command.
        if(live()&&seq!==seenReceipt)schedule()
      }
    })
  }
  function changed(){
    if(!live())return
    const snapshot=events.getSnapshot()
    if(last===snapshot.revision)return
    last=snapshot.revision
    const {change}=snapshot
    if(!change||!['append','replace'].includes(change.kind))return
    const receipt=change.entries.slice(-128).reverse().find(({event,type})=>type==='event'&&event?.type==='tool/result'&&
        event.data?.message?.content?.some?.(item=>item?.type==='text'&&typeof item.text==='string'&&
          (item.text.startsWith('{"canvas":"dlstudio/v1"')||/^(?:实测|静态)绘图未通过。/.test(item.text))))
    if(!receipt || (receipt.event.seq??0)<=seenReceipt)return
    seenReceipt=receipt.event.seq??0
    schedule()
  }
  const remove=events.subscribe(changed)
  const close=()=>{if(closed)return;closed=true;remove();signal.removeEventListener('abort',close)}
  signal.addEventListener('abort',close,{once:true})
  return close
}

function studioBridge(ctx, binding, signal, translate, forwardServices) {
  const session = binding?.sessionId
  const workspace = binding?.workspace
  let remote, connectionError = ''
  if (session) {
    try {
      const service = ctx.get('remote')
      if (service?.commands?.execute && service?.workspaceFiles?.readBytes) remote = service
      else connectionError = '宿主命令或文件服务尚未就绪，可先从本地导入。'
    } catch {
      connectionError = '暂时无法连接宿主命令和文件服务，可先从本地导入。'
    }
  }
  const connected = Boolean(remote)
  const verified = new WeakSet()
  const sourceViews = new WeakSet()
  // 更新图解时会浅拷贝 graph，保留原 nodes。只认可本桥接获得的静态分析结果。
  const structures = new WeakMap()
  const project = (action,options={})=>command(action,{root:binding?.workspace,...options})

  // 目录展示的类与真正调用的工厂可能不同。只忽略行号，保留两处身份和完整预设。
  function forwardIdentity(graph){
    const signature=graph?.nodes?.[0]?.signature,entry=signature?.entry
    if(!entry || !Array.isArray(signature.inputs))return null
    const fields=[graph.file,graph.name,entry.file,entry.name,entry.kind]
    if(entry.kind==='preset')fields.push(entry.preset?.file,entry.preset?.name,entry.preset?.param)
    else if(entry.preset!==undefined)return null
    return fields.every(value=>typeof value==='string' && value)?JSON.stringify(fields):null
  }

  function forwardOrigin(graph){
    const original=structures.get(graph?.nodes)
    if(!original || !original.revision || graph.id!==original.id || graph.projectId!==original.projectId || graph.revision!==original.revision ||
      original.identity!==forwardIdentity(graph))
      throw Error('模型入口、项目或源码版本已变化，请重新分析。')
    const live=original.live, state=live?.session?.getSnapshot()
    if(signal.aborted || !session || !workspace || binding.sessionId!==session || binding.workspace!==workspace ||
      live?.sessionId!==session || ctx.sessions.binding(session)!==live || state?.sessionId!==session || state.removed ||
      state.openState!=='open' || !forwardServices?.current(session,workspace))throw Error('项目会话或工作目录已变化，请重新打开工作台。')
    return original
  }

  // This bridge lives for one bound session and workspace. Never persist local paths.
  let environments, discovering
  async function pythonEnvironments(refresh=false){
    signal.throwIfAborted()
    if(discovering)return discovering
    if(!refresh && environments?.until>Date.now())return environments.result
    environments=null
    discovering=project('pythonEnvironments').then(result=>{
      if(!Array.isArray(result?.items) || result.items.length>64 || typeof result.partial!=='boolean' ||
        !result.items.every(item=>typeof item?.path==='string' && typeof item.name==='string' &&
          typeof item.source==='string' && typeof item.torch==='boolean'))throw Error('无法读取本地环境列表。')
      if(!result.partial)environments={result,until:Date.now()+30000}
      return result
    }).finally(()=>{discovering=null})
    return discovering
  }

  async function command(action, payload={}) {
    if (!connected) throw new Error('请先在 DSH 中打开项目会话，或从本地文件导入。')
    signal.throwIfAborted()
    const line = `/dlstudio ${JSON.stringify({...payload,action})}`
    const response = await remote.commands.execute(session,line,[],signal)
    signal.throwIfAborted()
    if (!response?.ok) throw new Error('宿主拒绝了此操作或连接已断开。请检查当前会话与授权。')
    const result = response.value?.result
    if (!result) throw new Error('宿主命令未注册，仍可在本地导入记录。')
    if (result.kind !== 'success') throw new Error(result.text || '诊断请求失败。')
    try { return JSON.parse(result.text) } catch { throw new Error('宿主回执无法解析，请检查版本。') }
  }

  async function open(runId) {
    if (!/^[a-f0-9]{32}$/.test(runId)) throw new Error('运行编号无效。')
    return readRecord(runId,await command('open',{runId}))
  }

  async function readRecord(runId,location) {
    if (!/^\.dlstudio\/[a-f0-9]{64}\/[a-f0-9]{32}\/record\.json$/.test(location?.path) || location.path.split('/')[2] !== runId) {
      throw new Error('诊断记录不属于本次请求。')
    }
    const record = parse(await checkedRead(remote,session,location,signal,recordLimit))
    if (record.runId !== runId) throw new Error('记录与回执不一致。')
    verified.add(record)
    return record
  }

  async function runSynthetic(action,options){
    if(!options.ticket)throw new Error('请先检查输入和执行范围。')
    const receipt=await project(action,options)
    if(receipt?.synthetic!==true)throw new Error('未收到本次合成前向回执。')
    const record=await open(receipt.runId)
    if(action==='quickRun'?options.requestId!==undefined:options.mode==='ai-first'){
      const {measurementId,measurementExpires,persistent,head,measurementNotice,experiment}=receipt
      return {record,measurementId,measurementExpires,persistent,head,measurementNotice,...(experiment?{experiment}:{})}
    }
    return record
  }

  const assertVerified = record => {
    if (!verified.has(record)) throw new Error('本地导入仅可回放。请在正确的项目会话中接入有来源校验的记录。')
  }
  return {
    t: translate, summary, compare,
    context: () => ({connected, connectionError, sessionId:session, workspace:binding?.workspace || ''}),
    createProject: name=>project('createProject',{name}),
    pythonEnvironments,
    forwardCurrent(graph){
      try{return !!forwardOrigin(graph).identity}catch{return false}
    },
    async recoverForward(graph,python='',valid){
      const original=forwardOrigin(graph)
      const check=()=>{
        if(valid?.()!==true || forwardOrigin(graph)!==original)throw Error('当前视图或请求已变化，请重新检查。')
        if(!original.identity || original.python!==python)throw Error('入口签名不可用或静态分析解释器已变化，请重新分析。')
      }
      check()
      const catalog=await this.scan(python)
      check()
      if(catalog?.projectId!==original.projectId || !Array.isArray(catalog.models))throw Error('项目或入口目录已变化，请重新分析。')
      const matches=catalog.models.filter(item=>item?.file===graph.file && item.name===graph.name)
      if(matches.length!==1 || !matches[0].id)throw Error('原入口已缺失或有多个匹配，请重新选择模型。')
      const view=await this.structure(matches[0].id,python)
      check()
      const next=forwardOrigin(view.graph)
      if(next.live!==original.live || next.projectId!==original.projectId || next.identity!==original.identity || next.id!==matches[0].id)
        throw Error('原项目、入口或预设已变化，请重新选择模型。')
      return {view,catalog}
    },
    async recheckForward(graph,python=''){
      const original=forwardOrigin(graph)
      if(python!==original.python)throw Error('静态分析解释器已变化，请重新分析。')
      const next=await this.structure(original.id,original.python)
      forwardOrigin(graph)
      if(next.graph.projectId!==original.projectId || next.graph.revision!==original.revision)
        throw Error('项目或源码版本已变化，请重新分析。')
      return next
    },
    quickPreview:options=>project('quickPreview',options),
    experimentList:()=>project('experimentList',{}),
    experimentPlan:options=>project('experimentPlan',options),
    experimentMatch:options=>project('experimentMatch',options),
    trainingCards:({model,revision,experiment})=>project('trainingCards',{model,revision,experiment}),
    async trainingSource({model,revision},snapshot,site){
      const location=await project('trainingSource',{model,revision,snapshot,site:site.id})
      if(location?.path!==site.file||location.line!==site.line||!site.file.endsWith('.py'))throw Error('训练组件的源码位置已变化。')
      const text=await checkedRead(remote,session,location,signal,1024*1024)
      return {...sourceLines(text,location.line),sha256:location.sha256}
    },
    quickRun:(ticket,trustPartial,requestId)=>runSynthetic('quickRun',{ticket,trustPartial:trustPartial===true,requestId}),
    quickArm:(ticket,requestId,trustPartial)=>project('quickArm',{ticket,requestId,trustPartial:trustPartial===true}),
    quickRevoke:ticket=>project('quickRevoke',{ticket}),
    revokeMeasurement:requestId=>project('quickRevoke',{requestId}),
    measurementList:(graph,offset)=>project('measurementList',{model:graph.id,revision:graph.revision,...(offset===undefined?{}:{offset})}),
    async measurementUse(graph,{runId,requestId,inputs,params,legacy,experiment}){
      const receipt=await project('measurementUse',{model:graph.id,revision:graph.revision,runId,requestId,inputs,params,legacy,...(experiment?{experiment}:{})})
      if(receipt?.runId!==runId||receipt.measurementId!==requestId||receipt.persistent!==true||receipt.reused!==true)
        throw Error('复用回执与本次请求不符，请重新核验。')
      return {...receipt,record:await readRecord(runId,receipt)}
    },
    quickRunAfter:(ticket,requestId,mode,displayId)=>runSynthetic('quickRunAfter',{ticket,requestId,mode,displayId}),
    async debugStart(graph,debugId,ticket,trustPartial,points,stopOnEntry=false){
      const ids=new Map(graph.nodes.map(n=>[n.path,n.id]))
      const breakpoints=points.map(({path,kind,occurrence})=>{
        if(!ids.has(path))throw Error('断点模块已变化，请重新选择。')
        return {moduleId:ids.get(path),kind,occurrence}
      })
      const result=await project('debugStart',{model:graph.id,revision:graph.revision,debugId,ticket,trustPartial:trustPartial===true,breakpoints,
        ...(stopOnEntry===true?{stopOnEntry:true}:{})})
      if(!result?.started||result.model!==graph.id||result.revision!==graph.revision)throw Error('调试启动回执不匹配。')
    },
    debugRead:(debugId,after)=>project('debugRead',{debugId,after}),
    debugControl:(debugId,step,seq)=>project('debugControl',{debugId,step,seq}),
    async restoreMeasured(graph,runId){
      if(!/^[a-f0-9]{32}$/.test(runId))throw new Error('运行编号无效。')
      return readRecord(runId,await project('restoreMeasured',{model:graph.id,revision:graph.revision,runId}))
    },
    experiments: async()=>dlsExperimentExcerpts(await project('experiments'),row=>checkedRead(remote,session,row,signal,256*1024),signal),
    watchDrawing:fn=>observeStudioDrawing(ctx,session,signal,fn),
    async canvasHint(requestId){
      const {drawing,measurementIssue,drawingIssue}=await project('canvasHint')
      if(requestId&&measurementIssue?.requestId===requestId)return {issue:measurementIssue.message}
      if(requestId&&drawingIssue?.requestId===requestId)return {issue:drawingIssue.message}
      return drawing
    },
    async readDrawing(graph,displayId){
      const {id:model,revision}=graph
      const drawing=(await project('readDrawing',{model,revision,displayId}))?.drawing
      if(!displayId||drawing?.id!==displayId||drawing.model!==model||drawing.revision!==revision||
          !Array.isArray(drawing.notes)||!Array.isArray(drawing.topics)||!Array.isArray(drawing.shapes)){
        throw new Error('会话图解与当前入口或版本不匹配，请重新检查。')
      }
      return drawing
    },
    async exportGraph(graph,{shapes,runId,initialTopic=0}={}){
      const displayId=graph.drawing?.id||''
      const report=await project(runId?'exportMeasured':'exportCanvas',{model:graph.id,revision:graph.revision,
        ...runId?{runId}:{displayId,initialTopic,shapes:shapes||[]}})
      if(report.model!==graph.id || report.revision!==graph.revision || !runId&&(report.displayId!==displayId||report.initialTopic!==initialTopic) || !/^\.dlstudio\/[a-f0-9]{64}\/diagrams\/[a-f0-9]{32}\/model\.html$/.test(report.path))
        throw new Error('模型已变化，无法核对导出回执。')
      return report
    },
    scan: (python='')=>project('inspectProject',{python,model:''}),
    async structure(model,python='') {
      const live=forwardServices && ctx.sessions.binding(session)
      const graph=await project('inspectProject',{python,model})
      if(graph.id!==model || !graph.projectId || !graph.nodes?.length || !graph.files)throw new Error('未找到可用的模型定义，请重新分析。')
      const {ix,record}=this.getSourceIndex(graph)
      record.projectId=graph.projectId
      sourceViews.add(record)
      if(live)structures.set(graph.nodes,{live,python,id:model,projectId:graph.projectId,revision:graph.revision,identity:forwardIdentity(graph)})
      return {ix,record,graph}
    },
    async algorithmSkill(){
      // 只向界面返回核验结论。宿主报错也可能带有本机路径。
      try{
        const bundled=await command('algorithmSkill')
        if(bundled?.version!==1||!bundled.path)return 'unknown'
        const result=await remote.skills.list({sessionId:session},signal)
        signal.throwIfAborted()
        if(!result?.ok||!Array.isArray(result.value?.skills))return 'unknown'
        const pathKey=path=>{
          if(typeof path!=='string'||/[\0\r\n]/.test(path))return ''
          if(/^[a-z]:[\\/]/i.test(path))return path.replaceAll('\\','/').toLowerCase()
          return path.startsWith('/')?path:''
        }
        const expected=pathKey(bundled.path)
        if(!expected)return 'unknown'
        const rows=result.value.skills.filter(item=>item?.name==='algorithm-development')
        if(!rows.length)return 'missing'
        const actual=rows.length===1&&pathKey(rows[0].path)
        if(!actual)return 'unknown'
        return actual===expected?'bundled':'conflict'
      }catch{return 'unknown'}
    },
    async skillsAvailable(name){
      signal.throwIfAborted()
      const result=await remote.skills.list({sessionId:session},signal)
      signal.throwIfAborted()
      return result?.ok && result.value.skills.some(item=>item.name===name)
    },
    async loadFile(file) {
      if (!file || !file.size || file.size > recordLimit) throw new Error('请选择不超过 32 MiB 的诊断记录。')
      const text = await file.text()
      signal.throwIfAborted()
      return parse(text)
    },
    async preflight({python,config}) { return command('preflight',{python,config}) },
    async run(_settings,ticket) {
      if (!ticket) throw new Error('请先预检并确认执行范围。')
      return open((await command('run',{ticket})).runId)
    },
    async adopt(path) { return open((await command('adopt',{path})).runId) },
    async list() { return connected ? (await command('list')).runs : [] },
    open,
    cancel: () => command('cancel'),
    async selection() { return connected ? (await command('selection')).selection : null },
    async verifyReference(record,reference) {
      if(!sourceViews.has(record))assertVerified(record)
      if(!reference || reference.runId!==record.runId || reference.projectId!==record.projectId) throw new Error('当前选区已变化，请重新选择。')
      if(reference.kind==='code') {
        const {file,sha256,startLine}=reference.snippet
        if(record.source?.files?.[file]!==sha256) throw new Error('源码版本已变化，请重新核验。')
        const result=await this.source(record,file,startLine)
        if (!sameCodeSelection(result.fullText,reference.snippet)) throw new Error('选区内容与已核验的文件不同，请重新选择。')
      } else if(sourceViews.has(record)) {
        const {file,line}=reference.location || {}
        if(!file || !line)throw new Error('未找到可靠的模块位置，请引用已核验的代码。')
        await this.source(record,file,line)
      } else {
        const {sha256}=await command('open',{runId:record.runId})
        if(!/^[a-f0-9]{64}$/.test(sha256)) throw new Error('记录版本无法核验。')
      }
      signal.throwIfAborted()
    },
    async previewFields(record,callId,file) {
      assertVerified(record)
      if (!file?.size || file.size > recordLimit) throw new Error('原始诊断记录超限或不可用。')
      const original=parse(await file.text())
      if (original.runId !== (record.parentRunId || record.runId) || original.projectId!==record.projectId) {
        throw new Error('本地原始记录与当前工作台运行不一致。')
      }
      return shareCandidates(original,callId)
    },
    async grant(record,field) {
      assertVerified(record)
      const bytes=new TextEncoder().encode(JSON.stringify(field))
      const checksum=await sha256Of(bytes)
      const result=await command('grant',{runId:record.runId,callId:field.callId,kind:field.kind,index:field.index,checksum})
      if (!result.granted) throw new Error('附加授权未生效。')
      return '仅限当前会话下一次读取。已进入会话的内容无法通过撤销收回。'
    },
    async source(record,file,line) {
      const staticView=sourceViews.has(record)
      if(!staticView)assertVerified(record)
      if (!Object.hasOwn(record.source?.files ?? {}, file) || !file.endsWith('.py') || !Number.isSafeInteger(line) || line<1) {
        throw new Error('此位置不在已核实的项目源码中。')
      }
      const location = staticView ? await project('inspectFile',{model:record.runId,file,sha256:record.source.files[file]}) : await command('source',{runId:record.runId,file})
      if (location.path !== file || location.sha256 !== record.source.files[file]) throw new Error('源码版本不一致。')
      return sourceLines(await checkedRead(remote,session,location,signal,8*1024*1024),line)
    },
    async localSource(record,loc,file) {
      if (!file?.size || file.size>8*1024*1024 || !Object.hasOwn(record.source?.files ?? {}, loc.file)) throw new Error('文件过大或记录缺少源码校验依据。')
      const data=await file.arrayBuffer()
      if (await sha256Of(data)!==record.source.files[loc.file]) throw new Error('文件与原运行不一致，请核对原始版本。')
      return sourceLines(new TextDecoder('utf-8',{fatal:true}).decode(data),loc.line)
    },
    async share(record,callId) {
      assertVerified(record)
      if (!Number.isSafeInteger(callId) || callId<1) throw new Error('请先选择一次实际调用。')
      const receipt = await command('select',{runId:record.runId,callId})
      if (receipt.selected!==true) throw new Error('未能绑定当前选区。')
      return '已绑定当前会话。回到对话后，可请 AI 使用 dlstudio_context 查阅该次调用的脱敏摘要。'
    },
    async revoke() {
      const {revoked} = await command('revoke')
      if (!revoked) throw new Error('撤销尚未确认，请检查会话。')
      return '已撤销选区。'
    },
    chat() {
      if (session && ctx.get('uiWorkspace')?.openSession) ctx.get('uiWorkspace').openSession(session)
      else ctx.get('layout')?.selectPanel(null)
    },
    async exportRecord(record) {
      const data = redactRecord(record)
      const url = URL.createObjectURL(new Blob([JSON.stringify(data)], {type:'application/json'}))
      const a = document.createElement('a')
      a.download = `studio-${data.runId}.json`
      a.href = url
      try { a.click() } finally { setTimeout(() => URL.revokeObjectURL(url), 1000) }
    }
  }
}

function createWorkbench(React, api) {
  const { createElement: h, useState: state, useMemo: memo, useEffect: effect, useRef: ref } = React
  const t = text => api.t?.(text) || text
  const div = (name, ...children) => h('div', { className: 'dls-' + name }, ...children)
  const hint = text => h('p', { className: 'dls-hint' }, text)
  const btn = (text, onClick, props = {}) => h('button', { type: 'button', onClick, ...props }, t(text))
  const tabs = (labels, value, select) => div('tabs', labels.map(label => btn(label, () => select(label), { key: label, 'aria-pressed': label === value })))
  const fmt = n => n == null ? '—' : typeof n !== 'number' ? String(n) : Number.isInteger(n) ? n.toLocaleString() : String(+n.toPrecision(6))
  const kv = rows => h('dl', null, rows.map(([key, value]) => h('div', { key }, h('dt', null, t(key)), h('dd', null, value ?? '—'))))
  const pretty = value => typeof value === 'string' ? value : JSON.stringify(value, null, 2)
  const label = key => t(({ completed: '已完成', partial: '部分记录', failed: '失败', skipped: '已跳过', enter: '进入', exit: '退出', error: '异常', exact: '精确', sampled: '抽样', missing: '未采集' })[key] || key || '未知')
  const title = m => m?.path || m?.type || t('未登记模块')
  const bad = s => s && (s.nan > 0 || s.posInf > 0 || s.negInf > 0)
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value))
  const shorten = (text, n) => text.length > n ? '…' + text.slice(1 - n) : text
  const Source = createCodeViewer(React,api)
  const Formula = createFormula(React,api)
  const Architecture = createArchitecture(React,api,Formula)
  const ReplayOverview=createStudioOverview(React,api)
  const {ProjectModels,DiagramExport}=createProjectViews(React,api,{Tree,Architecture,Source,Resize})
  const StudioColumns=createStudioColumns(React,api)
  function indexRecord(r) {
    const modules = new Map(), paths = new Map(), calls = new Map(), markers = []
    for (const item of r.modules) {
      const m = { ...item, instances: [] }
      modules.set(m.id, m)
      for (const path of new Set([m.path, ...(m.aliases || [])])) paths.set(path, m)
    }
    const branches = new Set()
    for (const path of paths.keys()) if (path) branches.add(path.split('.').slice(0, -1).join('.'))
    r.events.forEach((event, i) => {
      const id = event.callId
      if (!calls.has(id)) {
        const m = modules.get(event.moduleId)
        const c = { id, m, first: i, parent: event.parentCallId, occurrence: event.occurrence, up: [], down: [] }
        calls.set(id, c)
        m?.instances.push(c)
      }
      const c = calls.get(id)
      if (event.kind !== 'enter') c.end = i
      if (event.inputs) c.inputs = event.inputs
      if (event.kind === 'enter' && Array.isArray(event.parameters)) c.parameters = studioParameterRows(event.parameters)
      if (event.outputs) c.outputs = event.outputs
      if (event.source) c.source = event.source
      if (event.error) c.error = event.error
      if (event.kind === 'error' || [event.inputs, event.outputs].some(list => list?.some(x => bad(x.stats)))) {
        c.alert = true
        markers.push(i)
      }
    })
    for (const { from, to } of r.edges) {
      if (!calls.has(from) || !calls.has(to)) continue
      calls.get(from).down.push(to)
      calls.get(to).up.push(from)
    }
    const actual = Array.from(calls.values(), c => ({ id: c.id, name: title(c.m), detail: `#${c.id} · ${c.m?.type || '?'}`, alert: c.alert }))
    const symbolic = (r.graph?.nodes || []).map(n => ({ id: n.id, name: String(n.target || n.id), detail: n.op, node: n }))
    return { modules, paths, branches, calls, markers, actual, symbolic }
  }

  // Only supplied edges enter the layout. Ordering disconnected nodes never creates a dependency.
  function layout(page, edges) {
    const nodes = page.map(n => ({ ...n, rank: 0, pending: 0, next: [] }))
    const byId = new Map(nodes.map(n => [n.id, n])), lines = []
    for (const edge of edges) {
      const a = byId.get(edge.from), b = byId.get(edge.to)
      if (!a || !b) continue
      a.next.push(b)
      b.pending++
      lines.push([a, b])
    }
    const queue = nodes.filter(n => !n.pending)
    for (const a of queue) for (const b of a.next) {
      b.rank = Math.max(b.rank, a.rank + 1)
      if (!--b.pending) queue.push(b)
    }
    const rows = []
    for (const n of nodes) (rows[n.rank] ||= []).push(n)
    const width = Math.max(1, ...rows.map(row => row?.length || 0)) * 198 + 32
    rows.forEach((row, y) => row.forEach((n, x) => {
      n.x = width / 2 + (x - (row.length - 1) / 2) * 198
      n.y = 24 + y * 106
    }))
    return { nodes, lines, width, height: rows.length * 106 + 8 }
  }

  function Graph({ nodes, edges, selected, choose, reason }) {
    const [query, search] = state(''), [page, turn] = state(0), [view, move] = state({ x: 0, y: 0, z: 1 })
    const canvas = ref(null), drag = ref(null), arrow = 'dls-arrow-' + React.useId().replace(/[^\w-]/g, '')
    const matches = memo(() => nodes.filter(n => `${n.name} ${n.detail} ${n.id}`.toLowerCase().includes(query.trim().toLowerCase())), [nodes, query])
    const size = 40, last = Math.max(0, Math.ceil(matches.length / size) - 1), p = Math.min(page, last)
    const scene = memo(() => layout(matches.slice(p * size, p * size + size), edges), [p, matches, edges])
    function fit(all) {
      if (!canvas.current) return
      const { clientWidth: w, clientHeight: h } = canvas.current
      const z = all ? Math.min(1.35, w / scene.width, h / scene.height) : Math.max(.72, Math.min(1, w / scene.width))
      move({ x: (w - scene.width * z) / 2, y: Math.max(0, (h - scene.height * z) / 2), z })
    }
    function zoom(factor, x = canvas.current.clientWidth / 2, y = canvas.current.clientHeight / 2) {
      move(v => {
        const z = clamp(v.z * factor, .015, 4)
        return { x: x - (x - v.x) * z / v.z, y: y - (y - v.y) * z / v.z, z }
      })
    }
    effect(() => {
      const el = canvas.current
      function wheel(e) {
        e.preventDefault()
        const box = el.getBoundingClientRect()
        zoom(e.deltaY > 0 ? .87 : 1.15, e.clientX - box.left, e.clientY - box.top)
      }
      el.addEventListener('wheel', wheel, { passive: false })
      return () => el.removeEventListener('wheel', wheel)
    }, [])
    effect(() => { fit(false) }, [scene])
    effect(() => {
      const n = scene.nodes.find(item => item.id === selected)
      if (!n || !canvas.current) return
      const { clientWidth: w, clientHeight: h } = canvas.current
      move(v => {
        const x = v.x + n.x * v.z, y = v.y + (n.y + 28) * v.z
        if (x >= 90 * v.z && x <= w - 90 * v.z && y >= 28 * v.z && y <= h - 28 * v.z - 48) return v
        return { ...v, x: w / 2 - n.x * v.z, y: (h - 42) / 2 - (n.y + 28) * v.z }
      })
    }, [selected, scene])
    effect(() => {
      const i = matches.findIndex(n => n.id === selected)
      if (i >= 0) turn(Math.floor(i / size))
    }, [selected])
    function locate() {
      const i = nodes.findIndex(n => n.id === selected)
      if (i < 0) return
      search('')
      turn(Math.floor(i / size))
      const node = layout(nodes.slice(i - i % size, i - i % size + size), edges).nodes[i % size]
      return node
    }
    const [focus, center] = state(null)
    effect(() => {
      if (!focus) return
      move({ x: canvas.current.clientWidth / 2 - focus.x, y: canvas.current.clientHeight / 2 - focus.y - 28, z: 1 })
      center(null)
    }, [focus])
    return div('graph', div('tools',
      h('input', { type: 'search', placeholder: t('搜索节点'), 'aria-label': t('搜索节点'), value: query, onChange: e => { search(e.target.value); turn(0) } }),
      btn('上一页', () => turn(p - 1), { disabled: !p }), `${p + 1}/${last + 1}`, btn('下一页', () => turn(p + 1), { disabled: p === last })),
    div('canvas', h('svg', { ref: canvas, width: '100%', height: '100%', tabIndex: 0, 'aria-label': t('依赖图，方向键平移，加减键缩放'),
      onPointerDown(e) {
        if (e.button !== 0 || e.target.closest('[role=button]')) return
        e.currentTarget.setPointerCapture(e.pointerId)
        drag.current = [e.clientX - view.x, e.clientY - view.y]
      },
      onPointerMove(e) { if (drag.current) move({ ...view, x: e.clientX - drag.current[0], y: e.clientY - drag.current[1] }) },
      onLostPointerCapture() { drag.current = null },
      onKeyDown(e) {
        const delta = { ArrowUp: [0, 45], ArrowDown: [0, -45], ArrowLeft: [45, 0], ArrowRight: [-45, 0] }[e.key]
        if (delta) { e.preventDefault(); move({ ...view, x: view.x + delta[0], y: view.y + delta[1] }) }
        if (e.key === '+' || e.key === '-') zoom(e.key === '+' ? 1.2 : 1 / 1.2)
      } },
      h('defs', null, h('marker', { id: arrow, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' }, h('path', { d: 'M0 0L10 5L0 10Z', fill: 'context-stroke' }))),
      h('g', { transform: `translate(${view.x} ${view.y}) scale(${view.z})` },
        scene.lines.map(([a, b], i) => h('path', { key: i, className: 'dls-edge', 'data-lit': a.id === selected || b.id === selected, markerEnd: `url(#${arrow})`, d: `M${a.x} ${a.y + 56} C${a.x} ${a.y + 91} ${b.x} ${b.y - 35} ${b.x} ${b.y}` })),
        scene.nodes.map(n => h('g', { key: n.id, transform: `translate(${n.x - 90} ${n.y})`, className: 'dls-node', role: 'button', tabIndex: 0, 'aria-pressed': selected === n.id, 'data-alert': !!n.alert,
          onClick: () => choose(n), onKeyDown(e) { if (['Enter', ' '].includes(e.key)) { e.preventDefault(); choose(n) } } },
        h('title', null, `${n.alert ? '异常 · ' : ''}${n.name} · ${n.detail}`), h('rect', { width: 180, height: 56, rx: 9 }),
        h('text', { x: 13, y: 22 }, n.alert ? `! ${shorten(n.name,16)}` : shorten(n.name, 19)), h('text', { x: 13, y: 41 }, shorten(n.detail, 23))))),
    ), !scene.nodes.length && div('empty', nodes.length ? t('没有匹配的节点') : reason,
      !!query && btn('清除筛选并定位',()=>{search('');turn(0);if(selected!=null)center(locate())})),
    !!scene.nodes.length && div('zoom', btn('−', () => zoom(.8), { title: t('缩小') }), `${Math.round(view.z * 100)}%`, btn('+', () => zoom(1.25), { title: t('放大') }), btn('适配', () => fit(true)), btn('定位', () => center(locate()), { disabled: selected == null }))),
    hint(`${t('本页节点')} ${scene.nodes.length} / ${matches.length} · ${t('页内边')} ${scene.lines.length} / ${edges.length} · ${t('仅连接可见节点，拖动平移，滚轮缩放')}`))
  }

  function Tree({ ix, current, select, scopeId }) {
    const scope=memo(()=>studioTreeScope(ix,scopeId),[ix,scopeId])
    const [query, search] = state(''), [fold, collapse] = state(()=>new Set([...ix.branches].filter(Boolean))), [limit, more] = state(100)
    effect(()=>{search('');more(100)},[scopeId])
    effect(()=>{
      if(!current?.path)return
      collapse(old=>{
        const next=new Set(old)
        let path=current.path
        while(path){path=path.split('.').slice(0,-1).join('.');next.delete(path)}
        return next.size===old.size?old:next
      })
    },[current])
    const rows = memo(() => {
      const q = query.trim().toLowerCase()
      return Array.from(ix.paths).filter(([path, m]) => {
        if(scope && (!scope.members.has(m) || m.path!==path))return false
        if(scope?.root===m)return true
        if (q) return `${path} ${m.type}`.toLowerCase().includes(q)
        while (path) {
          path = path.split('.').slice(0, -1).join('.')
          if(scope && path===scope.root?.path)break
          if(scope && !scope.members.has(ix.paths.get(path)))continue
          if (fold.has(path)) return false
        }
        return true
      })
    }, [ix, query, fold,scope])
    return div('tree', div('tools', h('strong', null, t('模块层级')), fmt(scope?.members.size??ix.modules.size), btn('折叠', () => collapse(new Set(ix.branches)), { disabled: !!query }), btn('展开', () => collapse(new Set()), { disabled: !!query })),
      h('input', { type: 'search', value: query, placeholder: t('筛选路径或类型'), 'aria-label': t('筛选路径或类型'), onChange: e => { search(e.target.value); more(100) } }),
      div('scroll', rows.slice(0, limit).map(([path, m]) => {
        const depth = Math.max(0,(path ? path.split('.').length : 0)-(scope?.root?.path?.split('.').filter(Boolean).length || 0))
        return h('div', { key: path, className: 'dls-row', style: { paddingInlineStart: query ? 0 : Math.min(depth, 8) * 11 }, 'data-active': current === m },
          ix.branches.has(path) && !query && scope?.root!==m ? btn(fold.has(path) ? '›' : '⌄', () => {
            const next = new Set(fold)
            if (next.has(path)) next.delete(path); else next.add(path)
            collapse(next)
          }, { 'aria-expanded': !fold.has(path), 'aria-label': path || m.type }) : h('span', { className: 'dls-indent' }),
          h('button', { type: 'button', onClick: () => select(m,scope), title: `${ix.static?'#'+m.id+' · ':''}${path} · ${m.type}` }, h('span', null, (query ? path : path.split('.').pop()) || m.type), h('small', null, ix.static ? (m.layers>1?`${m.layers}×`:m.layerNumber||'') : scope?m.instances.filter(c=>scope.calls.has(c.id)).length:m.calls ?? '—')))
      }), !rows.length && hint(t('没有可显示的模块')), rows.length > limit && btn('加载更多', () => more(limit + 100))), hint(t(ix.static?'按源码定义展开 · 未运行项目':'按实例去重 · 右侧为记录调用数')))
  }

  function tensors(name, list) {
    return div('group', h('strong', null, t(name)), !list?.length && hint(t(list ? '无张量' : '未采集，需重新诊断')),
      list?.map((x, i) => {
        const s = x.stats || {}
        return h('details', { key: i, open: i === 0 || !!bad(s), className: 'dls-tensor' },
          h('summary', null, x.path, ' · ', `[${x.shape?.join(' × ') ?? '?'}]`, bad(s) && h('b', null, ' !')),
          hint(`${x.dtype} · ${x.device} · ${label(s.mode || 'missing')} ${fmt(s.sampled)} / ${fmt(s.total)}`),
          s.total === 0 ? hint(t('空张量')) : s.mode !== 'missing' && s.mode && div('stats',
            kv([['最小值', fmt(s.min)], ['最大值', fmt(s.max)], ['均值', fmt(s.mean)], ['标准差', fmt(s.std)], ['有限值', fmt(s.finite)], ['NaN', fmt(s.nan)], ['+Inf', fmt(s.posInf)], ['−Inf', fmt(s.negInf)]]),
            s.finite === 0 && hint(t('观测范围内无有限值')), s.constant === true && hint(t('观测范围内有限值相同'))),
          x.slice ? h('details', null, h('summary', null, `${t('本地切片，起点')} ${x.slice.start}`), h('pre', null, pretty(x.slice.values))) : hint(t('无可用切片')))
      }))
  }

  function Trace({ record, ix, cursor, go }) {
    const [page, turn] = state(Math.floor(Math.max(0, cursor) / 50))
    effect(() => { if (cursor >= 0) turn(Math.floor(cursor / 50)) }, [cursor])
    const start = page * 50, events = record.events
    if (!events.length) return hint(t('没有调用事件，可检查采集范围和运行错误'))
    return div('trace', div('tools', btn('上一页', () => turn(page - 1), { disabled: !page }), `${start + 1}–${Math.min(events.length, start + 50)} / ${events.length}`,
      btn('下一页', () => turn(page + 1), { disabled: start + 50 >= events.length })),
      div('scroll', events.slice(start, start + 50).map((e, i) => {
        const c = ix.calls.get(e.callId)
        let depth = 0, parent = c.parent
        while (parent && depth < 8) { depth++; parent = ix.calls.get(parent)?.parent }
        return h('button', { key: i, type: 'button', 'aria-pressed': cursor === start + i, onClick: () => go(start + i),
          ref: el => { if (el && cursor === start + i) el.scrollIntoView?.({ block: 'nearest' }) } },
        h('small', null, e.seq), label(e.kind), h('span', { style: { paddingInlineStart: 10 * depth } }, title(c.m)), `#${e.callId}`, ix.markers.includes(start + i) && h('b', null, '!'))
      })))
  }

  function Compare({ base, record, pin, pinnedCall, call }) {
    const diff = memo(() => base && api.compare(base, record), [base, record])
    const reference = memo(() => base && indexRecord(base), [base])
    const matches = reference && call ? Array.from(reference.calls.values()).filter(c => c.m.path === call.m.path &&
      c.m.type === call.m.type && c.occurrence === call.occurrence) : []
    return div('scroll', div('group', h('strong', null, t('记录对照')), hint(t('固定当前记录后，打开历史、导入另一份记录或重新诊断。')),
      div('tools', btn('设为对照记录', () => pin(record)), base && btn('清除对照', () => pin(null))),
      diff && div('group', kv([['基准', base.runId], ['当前', record.runId], ['输入摘要', !base.inputDigest || !record.inputDigest ? t('无法确认') : base.inputDigest === record.inputDigest ? t('一致') : t('不同')]]),
        div(diff.comparable ? 'ok' : 'warn', t(diff.comparable ? '满足记录对照条件' : '条件不足，不能直接比较结果')),
        diff.changes.length ? h('ul', null, diff.changes.map((x, i) => h('li', { key: i }, x))) : hint(t('已检查项未发现变化'))),
      base && call && div('group',h('strong', null,t('跨运行调用对照')),
        hint(`${title(call.m)} · ${t('第')} ${call.occurrence} ${t('次调用，按路径、类型及次序对齐')}`),
        matches.length !== 1 ? hint(t('没有唯一对应的基准调用，不推测匹配。')) :
          div('pair',[matches[0],call].map((c,i)=>h('section',{key:i},h('strong',null,`${t(i?'当前':'基准')} #${c.id}`),tensors('输入',c.inputs),tensors('输出',c.outputs))))),
      h('strong', null, t('同次运行的调用对照')), hint(t('在属性栏固定一次调用，再定位其他调用。')),
      pinnedCall && call && div('pair', [pinnedCall, call].map((c, i) => h('section', { key: i }, h('strong', null, `${t(i ? '当前' : '固定')} #${c.id} · ${title(c.m)}`), tensors('输入', c.inputs), tensors('输出', c.outputs))))))
  }

  function Resize({ side, set }) {
    const origin = ref(null), sign = side === 'left' ? 1 : -1
    return h('button', { className: 'dls-grip', type: 'button', 'aria-label': t(side === 'left' ? '调整层级栏宽度' : '调整属性栏宽度'),
      onPointerDown(e) { e.currentTarget.setPointerCapture(e.pointerId); origin.current = e.clientX },
      onPointerMove(e) {
        if (origin.current == null) return
        const dx = (e.clientX - origin.current) * sign
        origin.current = e.clientX
        set(w => clamp(w + dx, 190, 520))
      }, onLostPointerCapture() { origin.current = null },
      onKeyDown(e) { if (['ArrowLeft', 'ArrowRight'].includes(e.key)) set(w => clamp(w + (e.key === 'ArrowLeft' ? -16 : 16) * sign, 190, 520)) }
    })
  }

  function SingleGrant({record,call,execute,busy}) {
    const [fields,setFields]=state(null), input=ref(null)
    return h('details',null,h('summary',null,t('单独授权小张量原值')),
      hint(t('仅适用于刚接入的可信记录。选择同一原始诊断文件在本地核对，默认不开放任何原值。仅完整采集、至多 128 个有限值的根输入或本次输出可选。')),
      h('input',{type:'file',hidden:true,ref:input,accept:'.json',onChange:e=>{
        const file=e.target.files?.[0];e.target.value=''
        setFields(null)
        if(file) execute('核对原始记录',async()=>setFields(await api.previewFields(record,call.id,file)))
      }}),
      btn('选择原始记录预览',()=>input.current.click(),{disabled:!!busy}),
      fields && !fields.length && hint(t('没有可授权的完整小张量。未保存、超限或部分切片无法共享。')),
      fields?.map(item=>h('section',{key:`${item.kind}-${item.index}`},
        h('pre',null,pretty(item)),
        hint(t('授权后，本会话下一次调用工具时将把所示数值写入会话并交给所选 AI。授权限本次调用，采集或接入五分钟后过期，已发送内容无法收回。')),
        btn(item.kind==='input'?'仅授权这份原始输入一次':'仅授权此完整输出张量一次',()=>execute('授权所选字段',async()=>{
          const notice=await api.grant(record,item);setFields(null);return notice
        }),{disabled:!!busy}))))
  }

  function Domains({record,execute}) {
    const [rev,refresh] = state(0), input=ref(null)
    const reg=api.extensions, project=record.projectId
    const details=memo(()=>reg.describe(record),[record,rev])
    const change=fn=>execute('更新扩展',async()=>{await fn();refresh(x=>x+1)})
    return div('group',h('strong',null,t('项目扩展')),
      hint(t('导入可信的维度声明，再为当前项目启用。仅在本次工作台使用，按模型根输入输出及形状匹配，不解释隐藏通道。')),
      h('input',{type:'file',ref:input,hidden:true,accept:'.json',onChange:e=>{
        const file=e.target.files?.[0]; e.target.value=''
        if(file) change(async()=>{
          if(file.size>65536) throw new Error(t('扩展声明过大'))
          reg.register(JSON.parse(await file.text()))
        })
      }}),btn('导入扩展声明',()=>input.current.click()),
      reg.list(project).map(item=>h('section',{key:item.id},h('strong',null,`${item.title} · ${item.version}`),hint(item.dataset),
        div('tools',btn(item.active?'停用':'启用',()=>change(()=>reg.toggle(project,item.id,!item.active))),
          btn('移除声明',()=>change(()=>reg.remove(item.id)))))),
      details.map(d=>h('section',{key:`${d.id}-${d.side}-${d.index}`},hint(`${d.id} · ${t(d.side==='inputs'?'输入':'输出')} ${d.index+1}`),
        d.available?kv(d.axes.map((a,i)=>[`${i+1} ${a.name}`,a.labels?.join(' · ')||a.size])):hint(t('形状不符或没有对应证据，未应用标签。')))))
  }

  function Review({ record: r, trusted, busy, execute, base, pin, shared, setShared, setReference, visible, embedded=false, training }) {
    const ix = memo(() => indexRecord(r), [r])
    const overview=memo(()=>studioReplayOverview(r,ix),[r,ix])
    const [group,showGroup]=state(null),[entry,drill]=state(null)
    const [cursor, seek] = state(()=>r.status==='failed'&&ix.markers.length?ix.markers[0]:r.events.length?0:-1), [module, pick] = state(r.modules[0]?.id)
    const [fx, symbol] = state(null), [page, navigate] = state(overview?'简图':'详细数据流'), [graph, mode] = state('实际传递')
    const [inspector, inspect] = state('属性'), [pinned, fix] = state(null), [marks, mark] = state([])
    const [left, sizeLeft] = state(206), [right, sizeRight] = state(286), [tree, toggleTree] = state(!embedded), [detail, toggleDetail] = state(false)
    const events = r.events, event = events[cursor], call = ix.calls.get(event?.callId), m = call?.m || ix.modules.get(module)
    const symbolic = graph === 'FX 符号', active = page === '依赖图' && symbolic ? fx : null
    const summary = memo(() => inspector === '会话引用' && !active && call ? api.summary(r, call.id) : null, [inspector, active, call, r])
    const next = ix.markers.find(i => i > cursor), bookmark = marks.find(i => i > cursor) ?? marks[0]
    const [focusKey, setFocus] = state(0)
    const [scopeId,setScopeId]=state(null)
    const selectCode = React.useCallback(snippet => setReference(studioCodeReference(r,snippet)),[r,setReference])
    function chooseCall(id) {
      const target=ix.calls.get(id)
      if (!target) return
      go(target.first)
    }
    function switchPage(value) {
      symbol(null); navigate(value)
      if(value==='详细数据流' && page==='简图')drill(group)
      if(value==='源码') setReference(null)
      else if (call) setReference(studioModuleReference(r,call,api.summary))
    }
    function goIssue(i) {
      if (!events[i]) return
      navigate('依赖图'); mode('实际传递'); inspect('属性'); toggleDetail(true)
      setFocus(k=>k+1); go(i)
    }
    function go(i) {
      if (!events[i]) return
      seek(i); symbol(null)
      setReference(studioModuleReference(r,ix.calls.get(events[i].callId),api.summary))
      if (page === '依赖图') mode('实际传递')
    }
    function select(item,scope) {
      symbol(null); pick(item.id); inspect('属性'); toggleDetail(true);setReference(null)
      const hits=scope?item.instances.filter(c=>scope.calls.has(c.id)):item.instances
      if (hits.length === 1) go(hits[0].first)
      else seek(-1)
    }
    const links = (text, ids) => div('tools', h('small', null, t(text)), ids.length ? ids.map((id, i) => btn(`#${id}`, () => go(ix.calls.get(id)?.first), { key: i })) : '—')
    function properties() {
      if (active) {
        const match = active.op === 'call_module' && ix.paths.get(active.target)
        return div('group', kv([['符号节点', active.id], ['操作', active.op], ['目标', active.target]]), hint(t('符号节点不能证明本次输入经过此处。')),
          match && btn('按注册路径查看模块', () => { mode('实际传递'); select(match) }))
      }
      return div('group', m && div('group', h('strong', null, title(m)), kv([['模块类型', m.type], ['注册路径', m.path || t('根模块')], ['别名', m.aliases?.filter(x => x !== m.path).join(' · ') || '—'], ['直接参数', fmt(m.directParams)], ['子树去重', fmt(m.params)], ['可训练', fmt(m.trainable)], ['调用次数', fmt(m.calls)]]),
        m.instances.length > 1 && h('select', { value: call?.id ?? '', 'aria-label': t('选择具体调用'), onChange: e => go(ix.calls.get(Number(e.target.value))?.first) },
          h('option', { value: '', disabled: true }, t('多次调用，请选择')), m.instances.map(c => h('option', { key: c.id, value: c.id }, `#${c.id} · ${t('次序')} ${c.occurrence}`))),
        btn('查看源码', () => switchPage('源码'))),
      !call ? hint(t(m?.instances.length ? '请指定调用以查看张量。' : '本次记录未覆盖该模块。')) : div('group',
        div('tools', h('strong', null, `${t('调用')} #${call.id}`), btn(pinned === call ? '取消固定' : '固定调用', () => fix(pinned === call ? null : call)), pinned && btn('对照', () => navigate('对照'))),
        call.error && div('warn', call.error), call.end == null && hint(t('未记录退出事件')),
        ix.markers.includes(cursor) && div('warn',`${t('异常事件')} #${event.seq} · ${label(event.kind)} · ${t('仅表示已观测范围')}`),
        links('父调用', call.parent ? [call.parent] : []), links('已知上游', call.up), links('已知下游', call.down),
        call.parameters?.length>0 && div('group',h('strong',null,t('实测参数')),archParameters(call).map((label,i)=>h('code',{key:i},label))),
        tensors('输入', call.inputs), tensors('输出', call.outputs), hint(t('显示整次调用的已有证据。推理未采集梯度。'))))
    }
    function panel() {
      if (inspector === '属性') return properties()
      if (inspector === '扩展') return h(Domains,{record:r,execute})
      if (inspector === '会话引用') return div('group', h('strong', null, t('脱敏预览')), summary ? h('pre', null, summary) : hint(t('请选择一条实际调用事件。')),
        hint(t(trusted ? '绑定后，当前会话工具可读取该选区。移动游标不会自动更换绑定。' : '仅限预览，需打开当前会话中的记录才能绑定。')),
        hint(shared ? `${t('已授权')} ${shared.runId.slice(0,12)} · #${shared.callId}` : t('暂无已核实的授权选区')),
        trusted && summary && shared?.runId===r.runId && shared.callId===call.id && h(SingleGrant,{record:r,call,execute,busy}),
        div('tools', btn('绑定选区', () => execute('绑定选区', async () => {
          setShared(null)
          const text = await api.share(r, call.id)
          setShared({runId:r.runId,callId:call.id}); return text
        }), { disabled: !trusted || !summary || !!busy, className: 'dls-primary' }),
          btn('撤销选区', () => execute('撤销选区', async () => { const notice=await api.revoke(); setShared(null); return notice }), { disabled: !api.context().connected || !!busy }),
          btn('返回会话', () => execute('返回会话', () => api.chat()), { disabled: !api.context().connected || !!busy })))
      return div('group', kv([['项目', r.projectId], ['记录', r.runId], ['时间', r.createdAt], ['种子', r.seed], ['代码', r.source?.codeDigest], ['配置', r.source?.configDigest], ['权重文件', r.source?.weightsDigest], ['参数与缓冲区', r.source?.stateDigest], ['输入', r.inputDigest], ['输出', r.outputDigest]]),
        hint(t('当前工作区与记录的版本一致性尚未确认。源码需逐文件核验。')), h('strong', null, t('环境与采集预算')), h('pre', null, pretty({ environment: r.environment, capture: r.capture })),
        h('strong', null, t('覆盖与限制')), hint(t('函数式操作和直接调用 forward 可能缺失。仅显示能确认的依赖。')),
        r.error && div('warn', r.error), r.warnings?.map((w, i) => h('p', { key: i }, w)), r.graph?.reason && hint(r.graph.reason))
    }
    function content() {
      if (page === '轨迹') return h(Trace, { record: r, ix, cursor, go })
      if (page === '源码') return h(Source, { record: r, ix, m, call, go, select, trusted, onSelection:selectCode })
      if (page === '对照') return h(Compare, { record: r, base, pin, pinnedCall: pinned, call })
      return div('plot', div('tools', tabs(['实际传递', 'FX 符号'], graph, value => { symbol(null); mode(value) }), symbolic && label(r.graph?.status)),
        hint(symbolic ? r.graph?.reason || t('独立符号追踪，分支受追踪条件限制。') : t('本次输入 · 仅显示已证实的张量传递，空白表示关系未知。')),
        h(Graph, { key: graph + focusKey, nodes: symbolic ? ix.symbolic : ix.actual, edges: symbolic ? r.graph?.edges || [] : r.edges,
          selected: symbolic ? fx?.id : call?.id, reason: t(symbolic ? '无符号节点，可切换到实际传递或轨迹' : '未记录调用，请检查记录状态'),
          choose(n) { toggleDetail(true); inspect('属性'); if (symbolic) {symbol(n.node);setReference(null)} else go(ix.calls.get(n.id).first) } }))
    }
    const jump = call?.end == null ? null : call.end + 1
    return div('review', div('bar', btn('层级', () => toggleTree(!tree), { 'aria-pressed': tree }),
      tabs([...(overview?['简图']:[]),'详细数据流','依赖图', '轨迹', '源码', '对照'], page, switchPage),
      btn('检查器', () => toggleDetail(!detail), { 'aria-pressed': detail })),
      h('div', { className: 'dls-panes', style: { '--dls-left': left + 'px', '--dls-right': right + 'px' } },
        tree && h(Tree, { ix, current: m, select,scopeId:page==='详细数据流'?scopeId:page==='简图'?group:null }), tree && h(Resize, { side: 'left', set: sizeLeft }),
        div('center',page==='简图'&&overview&&h('div',{className:'dls-model-stage'},h(api.panelBoundary,{key:'summary'},h(ReplayOverview,{
            graph:overview.graph,measuredFlow:overview.flow,topic:0,scopeId:group,onScope:showGroup,selected:call?.id,
            select:chooseCall,active:visible,onSource:id=>{chooseCall(id);navigate('源码');setReference(null)},
            onDetail:id=>{chooseCall(id);drill(ix.calls.get(id)?.parent?id:null);navigate('详细数据流')}}))),
          page==='详细数据流'&&h('div',{className:'dls-model-stage'},h(api.panelBoundary,{key:'detail'},h(Architecture,{record:r,ix,training,
            initialScope:entry,selected:call?.id??null,select:chooseCall,onScope:setScopeId,onSource:()=>switchPage('源码'),active:visible}))),
          !['简图','详细数据流'].includes(page)&&h(api.panelBoundary,{key:page},content())), detail && h(Resize, { side: 'right', set: sizeRight }),
        detail && div('inspector', tabs(['属性', '会话引用', '记录','扩展'], inspector, inspect), h('div', { className: 'dls-scroll', key: `${inspector}/${cursor}/${m?.id}/${active?.id}` }, panel()))),
      div('playback', div('tools', h('strong', null, t('回放')), `${cursor + 1} / ${events.length}`,
        h('input', { type: 'range', min: 0, max: Math.max(0, events.length - 1), value: Math.max(0, cursor), disabled: !events.length, 'aria-label': t('回放事件'), onChange: e => go(Number(e.target.value)) }),
        event && h('code', null, `#${event.callId} · ${label(event.kind)} · ${shorten(title(m), 30)}`)),
      div('tools', btn('上一步', () => go(cursor - 1), { disabled: cursor <= 0 }), btn('下一步', () => go(cursor + 1), { disabled: !events[cursor + 1] }),
        btn('进入子调用', () => go(cursor + 1), { disabled: !call || events[cursor + 1]?.parentCallId !== call.id || events[cursor + 1]?.kind !== 'enter' }),
        btn('跳过调用', () => go(jump), { disabled: !events[jump] }),
        btn(marks.includes(cursor) ? '移除标记' : '标记', () => mark(marks.includes(cursor) ? marks.filter(i => i !== cursor) : [...marks, cursor].sort((a,b) => a-b)), { disabled: !event }),
        btn('下一标记', () => go(bookmark), { disabled: bookmark == null }),
        btn('首次可见异常', () => goIssue(ix.markers[0]), { disabled: !ix.markers.length, title: t('仅含可见的非有限值和异常事件，不能据此判定根因') }),
        btn('下一异常', () => goIssue(next), { disabled: next == null }),
        btn('采集说明', () => { toggleDetail(true); inspect('记录') }), `${ix.markers.length} ${t('异常事件')} · ${r.warnings?.length || 0} ${t('警告')}`)))
  }

  function ReferenceCard({record,reference,clear,trusted,busy,execute,current}) {
    const [expanded,expand]=state(false)
    effect(()=>{expand(false)},[reference])
    if(!reference || reference.runId!==record?.runId) return h('div',{className:'dls-ref-empty'},t('选中模型模块或一段源码，即可在这里预览引用。'))
    const code=reference.kind==='code'
    return h('section',{className:'dls-ref-card','aria-label':'当前引用'},
      h('div',{className:'dls-ref-title'},h('strong',null,t(code?'代码选区':'已选模块')),
        h('span',{title:reference.title},reference.title),
        btn('×',clear,{'aria-label':t('移除引用预览'),title:t('移除引用预览')})),
      h('pre',{className:expanded?'is-open':''},reference.text),
      !trusted && h('small',null,t('仅本地预览。请用“接入项目记录”核实来源后再加入对话。')),
      h('div',{className:'dls-ref-tools'},btn(expanded?'收起预览':'查看全文',()=>expand(!expanded),{'aria-expanded':expanded}),
        btn('加入对话草稿',()=>execute('核验选区',async()=>{
          await appendStudioReference(api,record,reference,()=>current.current)
          clear()
          return t('已加入草稿，尚未发送。可在右侧编辑或移除。')
        }),{className:'dls-add-quote',disabled:busy||!trusted||!api.context().connected || reference.tooLong || reference.text.length>16000}),
        reference.text.length>16000 && h('small',null,t('选区过长，请缩短后再试。'))))
  }

  return function Workbench({platform}) {
    const { connected, workspace, connectionError } = api.context()
    const [settings, configure] = state({ python: '', config: '' }), [receipt, preview] = state(null)
    const [path, setPath] = state('')
    const [opened, update] = state(null), [base, pin] = state(null), [history, list] = state(null)
    const [project,showProject]=state(connected && !['diagnostic','history'].includes(api.binding.mode))
    const [forwardBusy,onPending]=state(false)
    const [modelPane,onModelPane]=state(false)
    const [sourceRecord,useRecord]=state(null)
    const [skill,draft]=state(api.binding.created?studioSkillRetry('create','正在准备技能草稿…'):null)
    const [created,showCreated]=state(api.binding.created)
    const preparing=ref(false),autoPrepared=ref(false)
    const [reference,setReference]=state(null), current=ref(null)
    current.current=reference
    const changeReference=React.useCallback(value=>{current.current=value;setReference(value)},[])
    // 只有在用户选择工作区后才发出只读分析。AI 授权仍须单独查询。
    const [shared,setShared] = state(undefined)
    const [busy, wait] = state(''), [notice, notify] = state(null), [setup, edit] = state(true), [canceling, cancel] = state(false)
    const root = ref(null), file = ref(null), locked = ref(false), serial = ref(0)
    const r = opened?.record
    const [restore,setRestore]=state(api.binding.runId || (api.binding.mode==='history'?'history':null))
    function projectMode(value){
      changeReference(null);showProject(value);list(null);notify(null)
      if(!value && !r)edit(true)
    }
    async function prepare(kind){
      if(!platform?.active||preparing.current||busy||forwardBusy)return
      preparing.current=true;draft({text:'正在检查目标会话的技能…'})
      try {
        await api.prepareSkill(kind)
        draft({text:kind==='create'?'已准备 /algorithm-development 初始化草稿。请补充目标后手动发送。写入项目指令需另行批准。':
          kind==='audit'?'已准备只读检查草稿。请在当前对话核对并发送，改造需另行批准。':
          '已准备分工检查草稿。请核对后手动发送，写入前另行批准。'})
        api.revealConversation?.()
      }
      catch(e){draft(studioSkillRetry(kind,e.message || '技能草稿尚未就绪。'))}
      finally{preparing.current=false}
    }
    api.onChatReady=created&&!autoPrepared.current?()=>{autoPrepared.current=true;prepare('create')}:null
    api.onChatFailure=created?()=>draft(studioSkillRetry('create','会话未就绪，稍后可重新准备草稿。')):null
    effect(()=>{
      if(restore && connected && !project){
        setRestore(null)
        if(restore==='history')execute('正在读取历史',async()=>list(await api.list()))
        else execute('正在恢复记录',async()=>open(await api.open(restore),false))
      }
    },[restore])
    function error(e) { notify({ error: true, text: String(e?.message || e) }) }
    async function execute(action, work) {
      if (locked.current) return
      locked.current = true
      wait(action); notify(null)
      try {
        const result = await work()
        if (typeof result === 'string' && result) notify({ text: result })
      } catch (e) { error(e) } finally { wait(''); locked.current = false }
    }
    function open(record, local, synthetic=false, graph=null) {
      if (record.schemaVersion !== 1) throw new Error(`${t('仅支持版本 1 的诊断记录')} · ${record.schemaVersion} · ${record.runId || ''}`)
      changeReference(null)
      update({ record, local, synthetic, graph, serial: ++serial.current })
      showProject(false);edit(false); preview(null); list(null)
    }
    function field(key, text) {
      return h('label', null, t(text), h('input', { type: 'text', value: settings[key], autoComplete: 'off', spellCheck: false,
        disabled: !!busy || !connected, onChange: e => { configure({ ...settings, [key]: e.target.value }); preview(null) } }))
    }
    function start() {
      const ticket = receipt.ticket
      preview(null)
      execute('正在执行诊断', async () => open(await api.run(settings, ticket), false))
    }
    const importButton = btn('导入诊断 JSON', () => file.current.click(), { disabled: !!busy, className: connected ? '' : 'dls-primary' })
    const main=h('div', { className: 'dls-root' },
      h('input', { hidden: true, type: 'file', ref: file, accept: '.json,application/json', onChange(e) {
        const chosen = e.target.files?.[0]
        e.target.value = ''
        if (chosen) execute('正在校验记录', async () => open(await api.loadFile(chosen), true))
      } }),
      !platform && div('header', div('identity', h('svg', { width: 32, height: 32, viewBox: '0 0 32 32', 'aria-hidden': true, fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinejoin: 'round' },
        h('path', { d: 'M16 3 30 10 16 17 2 10Z M2 16l14 7 14-7 M2 22l14 7 14-7' })),
        div('name', h('strong', null, api.binding.title || t('深度学习工作台')), h('small', { title: workspace }, connected ? workspace || t('当前会话') : t('未连接会话 · 本地只读')))),
      div('tools',btn('切换工作区',api.goHome,{disabled:!!busy}),
        btn('全屏', () => execute('全屏', () => document.fullscreenElement === root.current ? document.exitFullscreen() : root.current.requestFullscreen())))),
      (created||skill)&&div('project-created',created&&h('strong',null,created.git?t('项目已创建 · Git 已初始化'):t('项目已创建 · Git 尚未初始化')),' ',(created?.warnings||[]).join(' '),' ',h('span',{role:'status'},t(skill.text)),
        skill.retry&&btn(skill.label,()=>prepare(skill.retry),{disabled:preparing.current||!!busy||forwardBusy}),
        btn('关闭提示',()=>{showCreated(null);draft(null)},{disabled:preparing.current})),
      div('project-nav',connected && btn('项目模型',()=>projectMode(true),{'aria-pressed':project}),
        btn('推理诊断',()=>projectMode(false),{'aria-pressed':!project,disabled:forwardBusy}),
        btn('历史', () => history ? list(null) : execute('正在读取历史', async () => list(await api.list())), { disabled: !connected || !!busy || forwardBusy, 'aria-pressed': !!history }),
        connected&&platform&&!created&&btn('检查项目规范',()=>prepare('audit'),{disabled:preparing.current||!!busy||forwardBusy,
          title:t('按已有项目及实验版本规则检查缺项。仅准备草稿，也可在普通会话调用 /algorithm-development。')}),
        connected&&platform&&!created&&btn('检查项目分工',()=>prepare('review'),{disabled:preparing.current||!!busy||forwardBusy,
          title:t('仅准备 /algorithm-development 检查草稿。由你发送，写入项目指令需另行批准。')}),
        !project && h('span',{className:'dls-divider'}),
        !project && r && btn(setup ? '返回记录' : '新建诊断', () => { edit(!setup); preview(null); list(null);changeReference(null) }, { disabled: !!busy }), !project&&importButton,
        !project && connected && btn(shared===undefined?'查询引用授权':shared===null?'未绑定 · 刷新':`已绑定 ${shared.runId.slice(0,8)} #${shared.callId}`,()=>execute('正在核对授权',async()=>{
          setShared(undefined)
          const selection=await api.selection()
          setShared(selection ?? null)
          return selection ? `此会话已绑定调用 #${selection.callId}` : t('此会话没有已绑定选区。')
        }),{disabled:!!busy}),
        !project && connected && shared!==null && btn('撤销引用授权', () => execute('撤销选区', async () => {const msg=await api.revoke();setShared(null);return msg}), {disabled:!!busy}),
        !project && r && btn('导出无切片记录', () => execute('正在导出', () => api.exportRecord(r)), { disabled: !!busy, title:t('包含模块名、相对路径与统计，请勿直接当作 AI 摘要') })),
      busy && div('tools', t(busy), h('progress', { 'aria-label': t(busy) }), busy === '正在执行诊断' && btn('取消诊断', async () => {
        cancel(true)
        try { await api.cancel() } catch (e) { error(e) } finally { cancel(false) }
      }, { disabled: canceling })),
      notice && h('div', { role: 'status', className: notice.error ? 'dls-warn' : 'dls-ok' }, notice.text, btn('关闭', () => notify(null))),
      history && div('history', div('bar', h('strong', null, t('会话历史')), btn('关闭', () => list(null))), !history.length && hint(t('此会话还没有诊断记录。')),
        history.map(x => btn(`${x.createdAt} · ${x.synthetic?t('合成前向')+' · ':''}${label(x.status)} · ${x.runId}`, () => execute('正在读取记录', async () => open(await api.open(x.runId), false,x.synthetic)), { key: x.runId, disabled: !!busy||forwardBusy }))),
      connected && h(api.panelBoundary,null,h(ProjectModels,{visible:project && !!platform?.active,modelPane,setReference:changeReference,onRecord:useRecord,
        forwardBusy,onPending,diagnose:()=>projectMode(false),
        renderMeasured:(record,training)=>h(Review,{key:record.runId,record,training,trusted:true,embedded:true,busy,execute,base,pin,shared,setShared,
          setReference:changeReference,visible:project&&!!platform?.active})})),
      !project && setup && div('welcome', div('intro', h('small', null, t('本地推理诊断')), h('h2', null, t('从一次前向推理开始')), hint(t('检查模型层级、追踪张量传递，逐步回放已记录的调用。')),
        !connected && div('warn', connectionError || t('请在上方选择项目会话。未绑定时可导入记录并在本地回放。')),
        h('details',null,h('summary',null,t('快速开始与最小适配示例')),
          hint(t('导入 weather-fault.json，点击“首次可见异常”。在对照页固定记录，再导入 weather-studio.json。')),
          hint(t('预检使用当前项目内的配置，如 studio.json。Python 入口必须来自你信任的项目。')),
          h('pre',null,pretty({version:1,model:{file:'model.py',factory:'build_model'},input:{file:'model.py',factory:'build_input'},config:{},device:'cpu',seed:17})),
          hint(t('本地导入不会绑定会话。需源码与 AI 协作时，在项目目录中准备去掉原值的诊断记录，再选择“接入项目记录”。'))),
        div('group', field('python', 'Python 解释器绝对路径'), field('config', '项目内配置相对路径'),
          hint(t('静态预检读取配置和源文件。请只使用可信项目与解释器。')),
          div('tools', btn('静态预检', () => execute('正在预检', async () => { preview(null); preview(await api.preflight(settings)) }),
            { disabled: !connected || !!busy || !settings.python.trim() || !settings.config.trim(), className: 'dls-primary' }), importButton)),
        receipt && div('group', h('strong', null, t('核对入口、输入、读取范围与预算')), h('pre', null, pretty(receipt.summary)),
          !receipt.ticket && div('warn', t('未授予执行票据。可接入项目内已完成的离线记录。')),
          receipt.ticket && hint(t('本次将执行项目代码和配置中启用的追踪。文件保护不保证网络隔离。')),
          div('tools', btn('确认执行一次诊断', start, { disabled: !!busy || !connected || !receipt.ticket || !receipt.summary, className: 'dls-primary' }), btn('放弃', () => preview(null)))),
        connected && div('group', h('label', null, t('离线诊断记录 · 工作区相对路径'),
          h('input', { type: 'text', value: path, autoComplete: 'off', placeholder: t('项目内的 .json 文件'), onChange: e => setPath(e.target.value), disabled: !!busy })),
          div('tools', btn('接入项目记录', () => execute('正在接入项目记录', async () => open(await api.adopt(path.trim()), false)), { disabled: !!busy || !/\.json$/i.test(path.trim()) })),
          hint(t('由宿主校验后接入当前会话。仅本地查看请使用导入诊断 JSON。'))))),
      r && h('div', { hidden: setup||project, className: 'dls-record' },
        div('status', h('strong', { className: r.status === 'completed' ? 'dls-good' : 'dls-alert' }, label(r.status)),
          h('span', { title: r.runId }, r.runId), opened.local ? t('本地导入') : opened.synthetic?t('合成前向 · 实测记录'):t('会话记录'),
          h('span', null, `${t('输入')} ${r.inputDigest?.slice(0, 10) || t('未知')}`),
          h('span', { title: pretty(r.environment) }, r.environment?.python || 'Python', ' · ', r.environment?.torch || 'PyTorch'), t('工作区版本待核验')),
        opened.graph && r.status!=='failed' && div('measured',h('code',null,(r.events[0]?.inputs||[]).map(x=>`[${x.shape.join(', ')}]`).join(' + ')),
          h(DiagramExport,{key:r.runId,graph:opened.graph,runId:r.runId})),
        r.error && div('warn', r.error,opened.synthetic&&btn('返回模型修改输入',()=>projectMode(true))),
        h(Review, { key: opened.serial, record: r, trusted: connected && !opened.local, busy, execute, base, pin, shared, setShared, setReference:changeReference,visible:!setup&&!project })))
    if(!platform)return h('div',{className:'dls-desktop',ref:root},main)
    const doc=project?sourceRecord:r
    const hasPreview=!!(reference && doc && reference.runId===doc.runId && (project||!setup))
    const previewCard=h(ReferenceCard,{record:doc,reference,clear:()=>changeReference(null),trusted:project||!opened?.local,busy:!!busy,execute,current})
    return h(StudioColumns,{platform,main,preview:previewCard,hasPreview,forwardBusy,onModelPane})
  }
}

// 安装包客户端工厂。构建时在同一词法作用域内加入纯函数、连接器、组件和样式。
function studioClient(React, css, copies) {
  const h = React.createElement
  const id = 'deep-learning-studio'
  return {
    // Cordis 校验每个远程命名空间。只拿到 remote 本身并不授予访问其子服务的权限。
    inject:['slots','locale','layout','uiWorkspace','workspaces','remote','remote.commands','remote.workspaceFiles','remote.skills','sessions','conversation'],
    apply(ctx) {
      const extensions = createExtensionRegistry()
      const dictionary = Object.fromEntries(copies.map((text,index) => ['c'+index, text]))
      const keys = new Map(copies.map((text,index) => [text,'c'+index]))
      for (const language of ['zh','en']) ctx.effect(() => ctx.locale.register(id,language,dictionary))
      const translate = ctx.locale.bind(id)
      const t = text => keys.has(text) ? translate(keys.get(text)) : text
      const WorkspaceHome=createWorkspaceHome(React,ctx,t)
      const projectTabs=createProjectTabs(React,ctx,t)
      const forwardServices={
        current(sessionId,workspace){
          const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
          return !!row && projectTabs.mounted()===sessionId && studioWorkspaceKey(row.path)===studioWorkspaceKey(workspace)
        }
      }
      async function createProject(sessionId,name,workspace) {
        const signal=AbortSignal.timeout(45000)
        return ctx.sessions.using(sessionId,{source:'dlStudio',signal},async ref=>{
          const row=studioWorkspaceSession(ctx.sessions.list.getSnapshot(),null,sessionId)
          if(!row || studioWorkspaceKey(row.path)!==studioWorkspaceKey(workspace) || ctx.sessions.binding(sessionId)!==ref.binding)
            throw new Error(t('父目录或会话发生变化，未创建项目。'))
          return studioBridge(ctx,{sessionId,workspace},signal,t).createProject(name)
        })
      }
      function Icon({size=18}) {
        return h('svg',{width:size,height:size,viewBox:'0 0 24 24',fill:'none',stroke:'currentColor',strokeWidth:1.7,strokeLinecap:'round','aria-hidden':true},
          h('path',{d:'M4 7v10M20 7v10M6 6l4 4m4 4 4 4M6 18l4-4m4-4 4-4'}),
          ...[[4,4],[4,20],[12,12],[20,4],[20,20]].map(([cx,cy])=>h('circle',{key:`${cx}-${cy}`,cx,cy,r:cx===12?3:2.2})))
      }
      function BoundStudio({binding,home,platform}) {
        const [generation,setGeneration] = React.useState(0)
        const runtime = React.useMemo(() => {
          const controller = new AbortController()
          const api = studioBridge(ctx,binding,controller.signal,t,forwardServices)
          api.extensions = extensions
          api.formulaFor = formulaFor
          api.panelBoundary = PanelBoundary
          api.binding=binding
          api.getSourceIndex=studioSourceIndex
          api.goHome=home
          api.showDiagram=(path)=>projectTabs.openFile(binding.sessionId,binding.workspace,path)
          const chat=studioChatBinding(ctx,api,projectTabs)
          return {controller,chat,Component:createWorkbench(React,api)}
        },[generation])
        React.useEffect(() => {
          if (runtime.controller.signal.aborted) setGeneration(v => v+1)
          return () => runtime.controller.abort()
        },[runtime])
        React.useEffect(()=>{
          if(platform?.active)return runtime.chat.attach()
        },[runtime,platform?.active])
        return h(runtime.Component,{platform})
      }
      function ProjectPanel({useSessions,useWorkspaces}) {
        const list = useSessions(state => state)
        const registry=useWorkspaces(state=>state)
        const automatic = selectedSession(list)?.sessionId ?? ''
        const [offline,setOffline]=React.useState(false)
        return h('section',{className:'dls-frame'},h('style',null,css),
          !offline && h(WorkspaceHome,{registry,list,automatic,enter:platformMode.enter,createProject,offline:()=>setOffline(true)}),
          offline && h('div',{className:'dls-current-project'},h(BoundStudio,{binding:{sessionId:'',workspace:'',mode:'diagnostic'},home:()=>setOffline(false)})))
      }
      // 首屏故障在工作台内处理，避免宿主隐藏整个插槽。
      class PanelBoundary extends React.Component {
        constructor(props) { super(props); this.state={failure:null} }
        static getDerivedStateFromError(error) {
          const detail=String(error?.message||'无法创建视图').replace(/[\r\n]/g,' ').slice(0,180)
          return {failure:detail}
        }
        render() {
          if (!this.state.failure) return this.props.children
          return h('section',{role:'alert',className:'dls-platform-failure',style:{padding:28}},
            h('h2',null,t('工作台暂时无法显示')),
            h('p',null,`Studio · ${this.state.failure}`),
            h('button',{type:'button',onClick:()=>this.setState({failure:null})},t('重试打开')),
            h('button',{type:'button',onClick:this.props.exit || (()=>{platformMode.leave();ctx.get('layout')?.selectPanel(null)})},t('返回会话')))
        }
      }
      const platformMode=createStudioPlatform(React,ctx,t,css,projectTabs,BoundStudio,PanelBoundary)
      function Panel({useSessions,useWorkspaces}) {
        return h(PanelBoundary,null,h(ProjectPanel,{useSessions,useWorkspaces}))
      }
      ctx.slots.inject('main',() => ctx.slots.register({name:'main',key:id},Panel))
      ctx.slots.inject('sidebar.panellist',() => ctx.slots.register({name:'sidebar.panellist',id,order:26,label:()=>t('深度学习工作台')},Icon))
    }
  }
}

    return studioClient(require('react'),".dls-frame { display:flex; flex-direction:column; width:100%; height:100%; min-height:0; }\n.dls-session { display:flex; align-items:center; flex-wrap:wrap; gap:8px; padding:6px 14px; font-size:12px; color:var(--dsw-alias-label-secondary,GrayText); border-bottom:1px solid var(--dsw-alias-border-l1,ButtonBorder); }\n.dls-session select { min-width:128px; max-width:48%; padding:4px; color:var(--dsw-alias-label-primary,CanvasText); background:var(--dsw-alias-bg-layer-1,Canvas); border:1px solid var(--dsw-alias-border-l2,ButtonBorder);border-radius:5px; }\n.dls-session small { margin-left:auto; font-size:12px; }\n.dls-desktop {\n  --dls-bg: var(--dsw-alias-bg-base, Canvas);\n  --dls-surface: var(--dsw-alias-bg-layer-1, Canvas);\n  --dls-fill: var(--dsw-alias-bg-layer-2, ButtonFace);\n  --dls-ink: var(--dsw-alias-label-primary, CanvasText);\n  --dls-muted: var(--dsw-alias-label-secondary, GrayText);\n  --dls-line: var(--dsw-alias-border-l1, ButtonBorder);\n  --dls-stroke: var(--dsw-alias-border-l2, ButtonBorder);\n  --dls-brand: var(--dsw-alias-brand-primary, LinkText);\n  --dls-error: var(--dsw-alias-state-error-primary, MarkText);\n  --dls-success: var(--dsw-alias-state-success-primary, CanvasText);\n  --dls-accent: color-mix(in srgb, var(--dls-brand) 11%, var(--dls-surface));\n  --dls-mono: ui-monospace, 'Cascadia Code', Consolas, monospace;\n  display:flex; flex:1 1 0; overflow:hidden; min-height:0; min-width:0;\n  color:var(--dls-ink); background:var(--dls-bg);\n  container: dls-layout / inline-size;\n}\n.dls-desktop:fullscreen { width:100vw; height:100vh; }\n.dls-desktop > .dls-root { flex:1 1 0; }\n.dls-model-stage {display:flex; flex:1; min-height:0; min-width:0; position:relative;overflow:hidden;}\n.dls-ai-dock {\n  display:flex;flex-direction:column;flex:0 0 clamp(320px,var(--dls-dock-width),43%);\n  min-width:0;min-height:0;overflow:hidden;background:var(--dls-surface);\n  border-left:1px solid var(--dls-line);\n}\n.dls-desktop > .dls-ai-dock[hidden] {display:none}\n.dls-ai-header {display:flex; align-items:center; justify-content:space-between; padding:14px 16px; font-size:14px;}\n.dls-ai-header small,.dls-ref-card small,.dls-ref-empty {font-size:12px;color:var(--dls-muted)}\n.dls-ref-empty {padding:0 16px 14px;border-bottom:1px solid var(--dls-line)}\n.dls-ref-card {margin:0 12px 10px;border:1px solid var(--dls-line);background:var(--dls-bg);border-radius:12px; padding:10px 12px;max-height:38%;overflow:auto;font-size:12px;flex-shrink:0;}\n.dls-ref-title,.dls-ref-tools {display:flex;align-items:center;gap:9px;}\n.dls-ref-title span {font:12px/1.55 var(--dls-mono);flex:1;min-width:0;white-space:nowrap;text-overflow:ellipsis;overflow:hidden;color:var(--dls-muted)}\n.dls-ref-title strong {flex:none;color:var(--dls-brand)}\n.dls-ref-tools {justify-content:space-between;flex-wrap:wrap}\n.dls-ref-card > pre {max-height:5.1em; overflow:auto; margin:9px 0; white-space:pre-wrap; overflow-wrap:anywhere; user-select:text; font:12px/1.6 var(--dls-mono);}\n.dls-ref-card > pre.is-open {max-height:18em}\n.dls-ref-card button {color:inherit;cursor:pointer; background:transparent; padding:4px 6px; font:inherit; border:0;border-radius:6px}\n.dls-ref-card button:hover {background:var(--dls-fill)}\n.dls-ref-card button.dls-add-quote {color:var(--dls-brand);border:1px solid var(--dls-line);background:var(--dls-accent);font-weight:600;padding:6px 11px;}\n.dls-ref-card button:disabled {opacity:.52;cursor:default}\n.dls-dock-resize {padding:0;flex:none;width:5px;cursor:col-resize;touch-action:none;background:var(--dls-surface);border:0;border-left:1px solid var(--dls-line)}\n.dls-dock-resize:hover,.dls-dock-resize:focus-visible {background:var(--dls-brand)}\n@container dls-layout (max-width: 990px) {\n  .dls-ai-dock {flex-basis: min(42%,380px)}\n}\n@container dls-layout (max-width: 740px) {\n  .dls-desktop > .dls-root {flex:1 0 56%;width:100%;}\n  .dls-ai-dock {flex:1 1 44%;width:100%;border-left:0;border-top:1px solid var(--dls-line)}\n  .dls-dock-resize {display:none}\n}\n.dls-frame {container:dls-shell / inline-size;}\n@container dls-shell (max-width: 740px) { .dls-desktop {flex-direction:column;} }\n.dls-root {\n  container: studio / inline-size;\n  display: flex;\n  flex-direction: column;\n  width: 100%; height: 100%; min-height: 0; min-width: 0;\n  overflow: auto;\n  background: var(--dls-bg); color: var(--dls-ink);\n  font-size: 13px; line-height: 1.5; font-variant-numeric: tabular-nums;\n  accent-color: var(--dls-brand);\n}\n.dls-root *, .dls-root { box-sizing: border-box; }\n.dls-root [hidden] { display: none; }\n.dls-root :is(button, input, select) {\n  font: inherit; color: inherit; min-width: 0; min-height: 30px;\n  border: 1px solid var(--dls-line); border-radius: 7px;\n  background: var(--dls-surface); padding: 4px 10px;\n}\n.dls-root button, .dls-root summary { cursor: pointer; }\n.dls-root button:hover:enabled, .dls-root summary:hover { background: var(--dls-fill); }\n.dls-root button:disabled, .dls-root input:disabled { opacity: .48; cursor: default; }\n.dls-root :focus-visible { outline: 2px solid var(--dls-brand); outline-offset: -2px; }\n.dls-root button.dls-primary, .dls-root button[aria-pressed=true] {\n  background: var(--dls-accent); color: var(--dls-brand);\n  border-color: color-mix(in srgb, var(--dls-brand) 45%, transparent); font-weight: 600;\n}\n.dls-root button.dls-primary:hover:enabled { background: color-mix(in srgb, var(--dls-brand) 19%, var(--dls-surface)); }\n.dls-root :is(input:not([type=range]), select) { width: 100%; background: var(--dls-bg); border-color: var(--dls-stroke); }\n.dls-root .dls-tools input[type=search] { flex: 1 1 100px; }\n.dls-root .dls-tree > input[type=search] { flex: 0 0 32px; height: 32px; }\n.dls-root input[type=range] { flex: 1 1 100px; padding: 0; border: 0; cursor: pointer; }\n.dls-root progress { flex: 1; height: 6px; }\n.dls-root label { display: grid; gap: 5px; font-weight: 500; }\n.dls-root label input { font: 13px/1.6 var(--dls-mono); padding: 8px 11px; }\n.dls-root small, .dls-hint, .dls-root dt { color: var(--dls-muted); font-size: 12px; }\n.dls-root p, .dls-root dl, .dls-root pre, .dls-root h2 { margin: 0; }\n.dls-root :is(p, li, dd, code, summary, strong, pre, button) { overflow-wrap: anywhere; }\n.dls-root pre, .dls-root code { font: 12px/1.65 var(--dls-mono); }\n.dls-root pre { padding: 12px; background: var(--dls-bg); border: 1px solid var(--dls-line); border-radius: 8px; white-space: pre-wrap; overflow: auto; }\n.dls-root dl > div { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; padding-block: 4px; border-bottom: 1px solid var(--dls-line); }\n.dls-root dt { flex-shrink: 0; }\n.dls-root dd { margin: 0; text-align: right; font: 12px/1.6 var(--dls-mono); }\n.dls-tools, .dls-header, .dls-bar, .dls-tabs, .dls-identity, .dls-status, .dls-zoom { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }\n.dls-header, .dls-bar, .dls-status, .dls-playback, .dls-root > .dls-tools { background: var(--dls-surface); border-bottom: 1px solid var(--dls-line); padding: 8px 14px; }\n.dls-header, .dls-bar { justify-content: space-between; }\n.dls-header { padding-block: 12px; }\n.dls-identity { gap: 12px; flex-wrap: nowrap; min-width: 0; }\n.dls-identity svg, .dls-intro > small { color: var(--dls-brand); }\n.dls-name { display: grid; min-width: 0; font-size: 15px; }\n.dls-name small, .dls-status span, .dls-row button span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 36cqw; }\n.dls-status { font-size: 12px; color: var(--dls-muted); gap: 6px 16px; }\n.dls-alert, .dls-root b { color: var(--dls-error); }\n.dls-good { color: var(--dls-success); }\n.dls-ok, .dls-warn { display: flex; align-items: center; gap: 12px; justify-content: space-between; overflow-wrap: anywhere; white-space: pre-wrap; padding: 10px 14px; background: var(--dls-accent); }\n.dls-warn { background: color-mix(in srgb, var(--dsw-alias-state-warn-primary, Mark) 12%, var(--dls-surface)); }\n.dls-root > :is(.dls-ok,.dls-warn), .dls-record > .dls-warn { max-height: 130px; overflow: auto; flex-shrink: 0; }\n.dls-root > :is(.dls-ok,.dls-warn) button { flex-shrink: 0; }\n.dls-history { display: grid; padding: 0 12px 12px; background: var(--dls-surface); gap: 4px; max-height: 35%; overflow: auto; flex: none; }\n.dls-history button { text-align: left; }\n.dls-welcome, .dls-canvas { background: radial-gradient(var(--dls-line) .9px, transparent 1px) 0 0 / 19px 19px, var(--dls-bg); }\n.dls-welcome { display: flex; overflow: auto; flex: 1 0 280px; padding: clamp(12px, 4cqw, 52px); }\n.dls-intro { width: min(100%, 640px); min-width: 0; margin: auto; padding: clamp(16px, 4cqw, 36px); border-radius: 16px; border: 1px solid var(--dls-line); background: var(--dls-surface); }\n.dls-intro > small { font-weight: 600; letter-spacing: .12em; }\n.dls-intro h2 { margin-block: 8px; font-size: 23px; font-weight: 600; }\n.dls-intro > .dls-group, .dls-intro > .dls-warn { border-top: 1px solid var(--dls-line); padding-top: 18px; margin-top: 18px; gap: 14px; }\n.dls-group { display: flex; flex-direction: column; gap: 10px; min-width: 0; }\n.dls-record, .dls-review, .dls-center, .dls-tree, .dls-inspector, .dls-plot, .dls-graph, .dls-trace {\n  display: flex; flex-direction: column; min-width: 0; min-height: 0; flex: 1;\n}\n.dls-record { flex: 1 0 460px; }\n.dls-panes { display: flex; min-height: 0; flex: 1; overflow: auto; background: var(--dls-surface); }\n.dls-tree { flex: 0 0 min(var(--dls-left), 27%); padding: 10px; gap: 10px; }\n.dls-tree > .dls-tools { font-size: 12px; }\n.dls-tree > .dls-tools strong { margin-right: auto; }\n.dls-root .dls-tree button { font-size: 12px; padding: 3px 6px; border: 0; min-height: 26px; background: transparent; }\n.dls-row { display: flex; align-items: center; border-radius: 6px; }\n.dls-row[data-active=true], .dls-code span[data-active=true] { background: var(--dls-accent); color: var(--dls-brand); }\n.dls-row button:first-child, .dls-indent { flex: 0 0 22px; }\n.dls-row button:last-child { display: flex; flex: 1; align-items: center; justify-content: space-between; gap: 5px; font-family: var(--dls-mono); }\n.dls-root .dls-grip { flex: 0 0 5px; cursor: col-resize; border: 0; border-radius: 0; padding: 0; touch-action: none; background: linear-gradient(to right, transparent 2px, var(--dls-line) 2px 3px, transparent 3px); }\n.dls-root .dls-grip:hover:enabled { background: var(--dls-brand); }\n.dls-center { min-width: 276px; }\n.dls-center > .dls-scroll { padding: 14px; }\n.dls-inspector { flex: 0 0 min(var(--dls-right), 33%); padding: 10px 12px; gap: 10px; }\n.dls-scroll { flex: 1; min-height: 0; overflow: auto; overscroll-behavior: contain; }\n.dls-tabs { gap: 2px; }\n.dls-tabs button { background: transparent; border-color: transparent; }\n.dls-scroll > .dls-tabs { margin-bottom: 12px; }\n.dls-plot > .dls-tools, .dls-graph > .dls-tools, .dls-trace > .dls-tools { padding: 8px 12px; }\n.dls-plot > .dls-hint, .dls-graph > .dls-hint { padding: 3px 12px; max-height: 60px; overflow: auto; }\n.dls-canvas { flex: 1; position: relative; min-height: 130px; overflow: hidden; border-block: 1px solid var(--dls-line); }\n.dls-canvas svg { position: absolute; inset: 0; touch-action: none; user-select: none; cursor: grab; }\n.dls-canvas svg:active { cursor: grabbing; }\n.dls-edge { fill: none; stroke: var(--dls-muted); stroke-width: 1.4; }\n.dls-edge[data-lit=true] { stroke: var(--dls-brand); stroke-width: 2.2; }\n.dls-node { cursor: pointer; }\n.dls-node rect { fill: var(--dls-surface); stroke: var(--dls-stroke); stroke-width: 1.5; }\n.dls-node text { fill: var(--dls-ink); font: 600 13px var(--dls-mono); }\n.dls-node text:last-child { fill: var(--dls-muted); font: 11px var(--dls-mono); }\n.dls-node:is(:hover, :focus-visible, [aria-pressed=true]) rect { fill: var(--dls-accent); stroke: var(--dls-brand); stroke-width: 2.4; }\n.dls-node[data-alert=true] rect { stroke: var(--dls-error); }\n.dls-zoom { position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%); width: max-content; max-width: 100%; border: 1px solid var(--dls-line); border-radius: 10px; padding: 3px; background: var(--dls-surface); font-size: 12px; }\n.dls-zoom button { border: 0; }\n.dls-empty { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; padding: 20px; color: var(--dls-muted); pointer-events: none; }\n.dls-empty button { pointer-events: auto; margin-top: 10px; }\n.dls-trace .dls-scroll button { width: 100%; display: flex; text-align: left; align-items: baseline; gap: 10px; border: 0; border-bottom: 1px solid var(--dls-line); border-radius: 0; }\n.dls-trace button span { flex: 1; font-family: var(--dls-mono); }\n.dls-trace button small { min-width: 34px; }\n.dls-playback { display: grid; gap: 6px; border-top: 1px solid var(--dls-line); font-size: 12px; color: var(--dls-muted); }\n.dls-playback button, .dls-playback strong { color: var(--dls-ink); }\n.dls-tensor { border: 1px solid var(--dls-line); border-radius: 8px; padding: 9px; }\n.dls-tensor > summary { font: 12px/1.6 var(--dls-mono); }\n.dls-tensor > * + * { margin-top: 8px; }\n.dls-stats dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(100px, 1fr)); column-gap: 10px; }\n.dls-code span { display: block; white-space: pre; min-width: max-content; }\n.dls-code small { display: inline-block; width: 5ch; margin-right: 2ch; text-align: right; }\n.dls-pair { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(min(215px, 100%), 1fr)); }\n.dls-pair section { min-width: 0; }\n@container studio (max-width: 920px) {\n  .dls-header,.dls-bar {gap:6px}\n  .dls-header .dls-tools {gap:4px}\n  .dls-header .dls-tools button {font-size:12px;padding:3px 6px;}\n  .dls-header .dls-identity {display:none;}\n  .dls-status span:first-of-type {max-width:120px;}\n  .dls-tree {flex-basis:160px;}\n}\n@container studio (max-width: 640px) {\n  .dls-panes { display: grid; grid-template-columns: 1fr; align-content: start; }\n  .dls-root .dls-grip { display: none; }\n  .dls-tree { max-height: 220px; border-bottom: 1px solid var(--dls-line); }\n  .dls-center { min-height: 410px; min-width: 0; max-height: 600px; }\n  .dls-inspector { border-top: 1px solid var(--dls-line); max-height: 550px; }\n  .dls-root .dls-tabs button, .dls-playback button, .dls-bar button { padding-inline: 6px; }\n  .dls-header, .dls-bar, .dls-playback { padding: 6px; }\n  .dls-record { flex-basis: 650px; }\n  .dls-name small, .dls-status span, .dls-row button span { max-width: 68cqw; }\n}\n\n.dls-formula {\n  width: 100%; min-width: 0; padding: 12px;\n  background: var(--dls-surface); color: var(--dls-ink);\n  border: 1px dashed var(--dls-brand); border-radius: 10px;\n  font-size: 13px; line-height: 1.55; text-align: left; white-space: normal;\n  overflow-wrap: anywhere; user-select: text;\n}\n.dls-formula .dls-formula-heading {\n  display: flex; align-items: center; justify-content: space-between; gap: 8px;\n  font-size: 14px;\n}\n.dls-formula .dls-formula-heading button {\n  flex: none; width: 30px; padding: 0; font-size: 18px; line-height: 1;\n}\n.dls-formula .dls-formula-source { color: var(--dls-brand); font-size: 12px; }\n.dls-formula .dls-formula-equations {\n  display: grid; grid-template-columns: minmax(max-content, 1fr); gap: 8px;\n  margin: 9px 0; padding: 12px 8px; overflow-x: auto;\n  background: var(--dls-accent); border-radius: 7px;\n}\n.dls-formula math {\n  font-family: 'Cambria Math', 'STIX Two Math', math;\n  font-size: 17px; text-transform: none; letter-spacing: normal;\n}\n.dls-formula p { color: var(--dls-muted); font-size: 12px; line-height: 1.65; }\n.dls-formula .dls-formula-params {\n  display: flex; flex-wrap: wrap; gap: 5px; margin-top: 9px; font-size: 12px;\n}\n.dls-formula .dls-formula-params span {\n  padding: 2px 6px; border-radius: 5px; background: var(--dls-fill);\n}\n\n.dls-arch {\n  --wire: color-mix(in srgb, var(--dls-ink) 72%, var(--dls-bg));\n  --arch-selected:#ffb51b; --arch-linked:#28def2; --arch-active-ink:#102034;\n  --arch-route:light-dark(#c43c00,#ff942e);\n  display:flex; flex:1; flex-direction:column; min-height:180px; min-width:0;\n  overflow:hidden; color:var(--dls-ink); background:var(--dls-surface);\n}\n.dls-arch .arch-tools, .dls-arch .arch-key {\n  display:flex; align-items:center; flex-wrap:wrap; gap:4px; padding:6px 10px;\n  font-size:12px; color:var(--dls-muted);\n}\n.dls-arch .arch-tools button { padding:3px 8px; min-height:27px; color:var(--dls-ink); font-size:12px; }\n.dls-arch .arch-tools button:first-child, .dls-arch .arch-tools button:nth-child(3) { font-size:16px; width:28px; padding:0; line-height:1; }\n.dls-arch .arch-tools span { min-width:39px; text-align:center; font-variant-numeric:tabular-nums; }\n.dls-arch .arch-static { color:var(--dls-brand); border:1px solid var(--dls-line); border-radius:6px; padding:3px 7px; font-weight:600; }\n.dls-arch .arch-tools .arch-location { font:12px var(--dls-mono); margin-left:8px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; flex:1; }\n.dls-arch .arch-flow { min-height:0; max-height:40%; overflow:auto; color:var(--dls-muted); font-size:12px; }\n.dls-arch .arch-actions, .dls-arch .arch-steps { display:flex; align-items:center; gap:6px; padding:0 10px 6px; }\n.dls-arch .arch-actions { flex-wrap:wrap; }\n.dls-arch .arch-table { margin:0 10px 6px; color:var(--dls-ink); }\n.dls-arch .arch-table table { width:100%; border-collapse:collapse; font-size:12px; }\n.dls-arch .arch-table :is(th,td) { padding:4px 6px; text-align:left; vertical-align:top; border-bottom:1px solid var(--dls-line); overflow-wrap:anywhere; }\n.dls-arch .arch-table thead th { position:sticky; top:0; background:var(--dls-surface); }\n.dls-arch .arch-table button { max-width:100%; text-align:left; white-space:normal; overflow-wrap:anywhere; }\n.dls-arch .arch-table span { color:var(--dls-muted); }\n.dls-arch .arch-table code { font:12px var(--dls-mono); }\n.dls-arch .arch-parameters { margin-top:4px; padding-top:4px; border-top:1px dashed var(--dls-line); }\n.dls-arch .arch-parameters code { display:block; white-space:normal; overflow-wrap:anywhere; }\n.dls-arch .arch-table [data-selected=true] { background:color-mix(in srgb,var(--dls-brand) 10%,transparent); }\n.dls-arch .arch-actions code { min-width:60px; flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--dls-brand); }\n.dls-arch .arch-flow :is(button,select) { min-height:27px; font-size:12px; padding:3px 8px; color:var(--dls-ink); }\n.dls-arch .arch-actions select { max-width:min(100%,250px); background:var(--dls-bg); border:1px solid var(--dls-line); border-radius:6px; }\n.dls-arch .arch-actions input.arch-shape-hint { width:166px; min-height:27px; padding:3px 8px; font-size:12px; }\n.dls-arch .arch-actions [aria-invalid=true] { border-color:var(--dls-error); }\n.dls-arch .arch-actions [role=alert] { color:var(--dls-error); }\n.dls-arch .arch-steps { overflow-x:auto; overscroll-behavior-x:contain; scrollbar-width:thin; }\n.dls-arch .arch-step { display:flex; align-items:center; gap:4px; flex:none; }\n.dls-arch .arch-step button:first-child { display:grid; gap:2px; text-align:left; max-width:310px; white-space:nowrap; }\n.dls-arch .arch-step :is(strong,span) { overflow:hidden; text-overflow:ellipsis; }\n.dls-arch .arch-step span { font:11px var(--dls-mono); }\n.dls-arch .arch-step [aria-current=step] { border-color:var(--dls-brand); color:var(--dls-brand); }\n.dls-arch .arch-gaps { padding:0 10px 6px; overflow:auto; overflow-wrap:anywhere; max-height:7em; }\n.dls-arch .arch-gaps summary { cursor:pointer; }\n.dls-arch .arch-topic-shapes summary {padding:0 10px 6px;cursor:pointer;overflow-wrap:anywhere;}\n.dls-arch .arch-topic-shapes code {color:var(--dls-ink);font:600 12px var(--dls-mono);}\n.dls-arch .arch-card[data-related=false] > .arch-pick:not(:hover,:focus-visible,[aria-pressed=true]) { opacity:.62; }\n.dls-arch .arch-stage {\n  display:flex; flex:1; min-width:0; min-height:0; flex-wrap:wrap; container:archstage / inline-size;\n}\n.dls-arch:has(.dls-training) {overflow-y:auto; overscroll-behavior:contain;}\n.dls-arch .arch-stage:has(> .dls-training) {min-height:300px;}\n.dls-arch .arch-area {\n  position:relative; flex:1; min-width:0; min-height:0; overflow:hidden; border-block:1px solid var(--dls-line);\n  background:radial-gradient(color-mix(in srgb,var(--dls-ink) 10%,transparent) .8px,transparent 1px) 0 0 / 20px 20px,var(--dls-bg);\n}\n.dls-arch .arch-svg { position:absolute; inset:0; user-select:none; touch-action:none; cursor:grab; }\n.dls-arch .arch-svg:active { cursor:grabbing; }\n.dls-arch [data-tone=sky] { --paper:#d8ecff; --rim:#537da9; }\n.dls-arch [data-tone=peach] { --paper:#ffdfc4; --rim:#b37446; }\n.dls-arch [data-tone=mint] { --paper:#cef3e5; --rim:#458a7c; }\n.dls-arch [data-tone=gold] { --paper:#fff0b9; --rim:#ad8430; }\n.dls-arch [data-tone=lilac] { --paper:#e7e0ff; --rim:#8169b3; }\n.dls-arch [data-tone=rose] { --paper:#ffe0e8; --rim:#b65d7c; }\n.dls-arch .arch-pill { fill:#fff;fill-opacity:.74;stroke:var(--rim);stroke-opacity:.58;stroke-width:1; }\n.dls-arch .arch-svg .arch-count { font:700 13px var(--dls-mono); }\n.dls-arch .arch-echo {fill:var(--paper);opacity:.45;stroke:var(--rim);stroke-width:1.6;}\n.dls-arch .arch-svg .arch-op {font-size:16px;font-weight:650;}\n.dls-arch .arch-svg .arch-disclosure {font:600 23px var(--dls-mono);}\n.dls-arch .arch-svg .arch-note {fill:var(--dls-ink);font-size:12px;font-weight:500;}\n.dls-arch .arch-svg .arch-variable {fill:var(--dls-ink);font:italic 15px Georgia,serif;}\n.dls-arch .arch-wires .arch-link { stroke-dasharray:6 3; stroke-width:1.9; }\n.dls-arch .arch-attention-title:hover .arch-body {fill:#f1ecff;}\n.dls-arch .arch-link { stroke:var(--wire); fill:none; stroke-width:1.65; stroke-linejoin:round; }\n.dls-arch .arch-link[data-conditional=true] { stroke-dasharray:1 5; stroke-linecap:round; stroke-width:2.2; }\n.dls-arch .arch-head { fill:var(--wire); }\n.dls-arch .arch-link[data-lit=true] { stroke:var(--arch-route); stroke-width:3.8; stroke-linecap:round; }\n.dls-arch .arch-link[data-lit=true][data-possible=true] { stroke-dasharray:10 5; }\n.dls-arch .arch-link[data-lit=true][data-conditional=true] { stroke-dasharray:2 6; }\n.dls-arch .arch-head[data-lit=true] { fill:var(--arch-route); }\n.dls-arch .arch-frame { fill:color-mix(in srgb,var(--paper) 9%,var(--dls-surface)); stroke:var(--rim); stroke-dasharray:5 4; stroke-width:1.7; }\n.dls-arch .arch-svg [role=button] { cursor:pointer; outline:none; }\n.dls-arch .arch-svg [data-arrange] {cursor:grab;}\n.dls-arch .arch-svg[data-dragging=true] [data-arrange] {cursor:grabbing;}\n.dls-root .dls-arch .arch-tools .arch-align {width:auto;max-width:110px;min-height:27px;padding:3px 5px;font-size:12px;}\n.dls-arch .arch-align:disabled {opacity:.65;}\n.dls-arch .arch-tools .arch-multi[aria-pressed=true] {color:var(--dls-brand);background:var(--dls-accent);border-color:var(--dls-brand);}\n.dls-arch .arch-arrangement :is(rect,line) {vector-effect:non-scaling-stroke;fill:none;stroke:var(--dls-brand);stroke-width:1.6;}\n.dls-arch .arch-arrangement line {stroke-width:1.3;stroke-dasharray:6 3;}\n.dls-arch .arch-arrangement[data-conflict=true] rect {stroke:var(--dls-error);stroke-width:2.5;}\n.dls-arch .arch-layout-status {position:absolute;bottom:10px;left:50%;transform:translateX(-50%);pointer-events:none;\n  max-width:94%;padding:4px 10px;font-size:12px;border-radius:6px;background:var(--dls-surface);border:1px solid var(--dls-stroke);}\n.dls-arch .arch-body, .dls-arch .arch-end rect { fill:var(--paper); stroke:var(--rim); stroke-width:1.5; }\n.dls-arch .arch-pick[data-alert=true] .arch-body { stroke:var(--dls-error); stroke-width:3; }\n.dls-arch .arch-pick[data-containing=true] .arch-body { stroke:var(--dls-brand); stroke-width:3; stroke-dasharray:7 3; }\n.dls-arch .arch-svg [role=button]:is(:hover,:focus-visible,[aria-pressed=true]) > rect {\n  stroke:var(--dls-brand); stroke-width:3; filter:drop-shadow(0 2px 4px color-mix(in srgb,var(--dls-brand) 30%,transparent));\n}\n.dls-arch .arch-svg [role=button]:focus-visible > rect { stroke-dasharray:6 3; }\n.dls-arch .arch-svg text { pointer-events:none; fill:#192940; font-size:13px; }\n.dls-arch .arch-svg .arch-title { font-size:17px; font-weight:680; letter-spacing:.05px; }\n.dls-arch .arch-svg .arch-caption { fill:#41526a; font:12px var(--dls-mono); }\n.dls-arch .arch-svg .arch-detail { fill:#31445e; font-size:12px; font-weight:600; }\n.dls-arch .arch-svg .arch-port-title { font-size:12px; font-weight:650; fill:#42536b; }\n.dls-arch .arch-svg .arch-shape { font:600 13px var(--dls-mono); }\n.dls-arch .arch-svg .arch-fn { font:italic 700 20px Georgia,serif; }\n.dls-arch .arch-ports circle { fill:white; stroke:var(--rim); stroke-width:1.5; }\n.dls-arch .arch-ports .arch-arg-pin {fill:var(--rim);stroke:var(--paper);stroke-width:1;}\n.dls-arch .arch-toggle rect { fill:#ffffffc9; stroke:var(--rim); stroke-width:1.2; }\n.dls-arch .arch-toggle path { fill:none; stroke:#192940; stroke-width:2; stroke-linecap:round; }\n/* A semantic fill replaces each category colour. Scope to the immediate\n   header, otherwise a selected container would tint every nested child. */\n.dls-arch [data-flow=linked] { --paper:var(--arch-linked); --rim:#006e83; }\n.dls-arch [data-flow=selected] { --paper:var(--arch-selected); --rim:#a53b00; }\n.dls-arch .arch-svg :is(.arch-card[data-flow]>.arch-pick,.arch-end[data-flow],.arch-part[data-flow],.arch-attention-title[data-flow]) > :is(.arch-body,rect:not([class])) {\n  fill:var(--paper); stroke:var(--rim); stroke-width:2.6; filter:none;\n}\n.dls-arch .arch-svg :is(.arch-card[data-flow=selected]>.arch-pick,.arch-end[data-flow=selected],.arch-part[data-flow=selected]) > :is(.arch-body,rect:not([class])) {\n  stroke-width:4; stroke:var(--rim); filter:drop-shadow(0 0 2px var(--arch-selected));\n}\n.dls-arch .arch-svg .arch-card[data-flow] > .arch-frame {stroke:var(--paper); stroke-width:3;}\n.dls-arch .arch-svg :is(.arch-card[data-flow]>.arch-pick,.arch-end[data-flow],.arch-part[data-flow],.arch-attention-title[data-flow]) text {fill:var(--arch-active-ink);}\n.dls-arch .arch-svg .arch-card[data-flow] > .arch-pick[data-alert=true] > .arch-body {stroke:var(--dls-error);stroke-width:4;stroke-dasharray:8 3;}\n.dls-arch .arch-svg [data-flow] > .arch-pick:focus-visible > .arch-body,\n.dls-arch .arch-svg [data-flow]:focus-visible > rect {stroke-dasharray:6 3;}\n.dls-arch .arch-swatch::before {content:'';display:inline-block;vertical-align:-1px;width:12px;height:10px;margin-right:5px;border:1px solid var(--rim);border-radius:3px;background:var(--paper);}\n.dls-arch .arch-key { gap:4px 14px; font-size:11px; }\n.dls-arch .arch-key span:last-child { margin-left:auto; }\n.dls-arch .arch-none { position:absolute; inset:0; display:grid; place-content:center; color:var(--dls-muted); pointer-events:none; }\n.dls-arch .arch-formula {\n  position:absolute; top:8px; right:8px; width:min(390px,100% - 16px); max-height:calc(100% - 16px);\n  overflow:auto; overscroll-behavior:contain; border:1px solid var(--dls-stroke); border-radius:12px;\n  background:var(--dls-surface); box-shadow:0 8px 32px #0002;\n}\n.dls-arch .arch-area { container: archviewport / inline-size; }\n@container archviewport (max-width:1150px) {\n  .dls-arch .arch-formula {width:min(330px,100% - 16px);max-height:45%;}\n}\n@container archviewport (max-width:670px) {\n  .dls-arch .arch-formula {width:calc(100% - 16px);top:auto;bottom:8px;max-height:38%;}\n}\n.dls-arch .arch-tools [aria-expanded=true] {color:var(--dls-brand);border-color:var(--dls-brand);background:var(--dls-accent);}\n.dls-arch .arch-break { color:var(--dls-muted); }\n.dls-arch .arch-break rect { fill:var(--dls-surface); stroke:currentColor; }\n.dls-arch .arch-break circle { stroke:currentColor; fill:none; stroke-width:1.6; }\n.dls-arch .arch-svg .arch-break text { fill:var(--dls-ink); }\n.dls-arch .arch-svg .arch-break[aria-disabled=true] { cursor:default; }\n.dls-arch .arch-svg .arch-break[aria-disabled=true][data-set=false][data-hit=false] { opacity:.55; }\n.dls-arch .arch-break:is([data-set=true],[data-hit=true]) { color:var(--dls-error); }\n.dls-arch .arch-break[data-set=true] circle { fill:currentColor; }\n.dls-arch .arch-svg .arch-break[data-set=true]:not([data-hit=true],:hover,:focus-visible) rect { stroke:currentColor; stroke-width:2.5; filter:none; }\n.dls-arch .arch-svg .arch-break[data-hit=true] rect { stroke-width:4; stroke:var(--arch-route); }\n.dls-arch .arch-svg .arch-card[data-pause] > .arch-pick { opacity:1; }\n.dls-arch .arch-svg .arch-card[data-pause] > .arch-pick[role=button] > rect.arch-body,\n.dls-arch .arch-svg .arch-end[data-pause][role=button] > rect:not([class]) {\n  stroke:var(--dls-error); stroke-width:5; filter:drop-shadow(0 0 4px var(--dls-error));\n}\n.dls-arch .arch-ports [data-live] rect { fill:var(--paper); stroke:var(--rim); stroke-dasharray:3 3; }\n.dls-arch .arch-svg .arch-end[data-live=paired][role=button] > rect:not([class]),\n.dls-arch .arch-ports [data-live=paired] > rect { fill:var(--arch-linked); stroke:var(--arch-active-ink); stroke-dasharray:none; }\n.dls-arch .arch-svg .arch-end[data-live=current][role=button] > rect:not([class]),\n.dls-arch .arch-ports [data-live=current] > rect { fill:var(--arch-active-ink); stroke-dasharray:none; }\n.dls-arch .arch-svg :is(.arch-end,.arch-ports g)[data-live=current] > text:is(.arch-port-title,.arch-shape) { fill:var(--arch-selected); font-weight:750; }\n.dls-arch .arch-ports [data-live=current] circle { stroke:var(--arch-active-ink); fill:var(--arch-selected); stroke-width:2; }\n.dls-arch .arch-ports [data-live=paired] circle { stroke:var(--arch-active-ink); fill:var(--arch-linked); }\n.dls-arch .arch-svg .arch-end:is([data-live=pending],[data-live=missing]) > rect { stroke-dasharray:4 3; }\n\n.dls-codeview {\n  display: flex; flex-direction: column; gap: 9px; min-width: 0;\n  color: var(--dls-ink); background: var(--dls-bg);\n}\n.dls-codeview-bar, .dls-codeview-related {\n  display: flex; align-items: center; flex-wrap: wrap; gap: 6px;\n  color: var(--dls-muted); font-size: 12px;\n}\n.dls-codeview-bar code { color: var(--dls-ink); margin-right: auto; overflow-wrap: anywhere; white-space: normal; }\n.dls-codeview-bar small { font: 11px var(--dls-mono); color: var(--dls-success); }\n.dls-codeview-bar label { min-width: 0; }\n.dls-codeview [role=alert] { color: var(--dls-error); overflow-wrap: anywhere; }\n.dls-codeview-related { max-height: 82px; overflow: auto; flex: none; }\n.dls-codeview-editor { flex: 1 0 auto; display: flex; flex-direction: column; gap: 7px; min-width: 0; min-height: 270px; }\n.dls-codeview-editor [role=status] { margin-left: auto; }\n.dls-codeview-viewport {\n  position: relative; display: flex; align-items: flex-start; flex: 1 1 0; height: 0; min-height: 140px;\n  overflow: auto; overscroll-behavior: contain; border-radius: 8px; border: 1px solid var(--dls-stroke);\n  --dls-code-height: 23px; --dls-code-surface: #121923;\n  --dls-code-target: color-mix(in srgb, var(--dls-brand) 19%, #1d2b40);\n  background: var(--dls-code-surface); color: #dce5f0; direction: ltr;\n  font: 13px/var(--dls-code-height) var(--dls-mono); font-variant-ligatures: none;\n}\n.dls-codeview-gutter {\n  position: sticky; left: 0; z-index: 1; flex: none; min-width: 5ch; padding-block: 8px;\n  background: #17212e; border-right: 1px solid #304156; user-select: none;\n}\n.dls-codeview .dls-codeview-gutter button {\n  display: block; width: 100%; text-align: right; padding: 0 10px; min-height: 0;\n  height: var(--dls-code-height); white-space: nowrap; font: inherit; border: 0; border-radius: 0;\n  color: #97abc2; background: transparent; user-select: none; -webkit-user-select: none;\n}\n.dls-codeview .dls-codeview-gutter button[data-target=true], .dls-codeview-text [data-target=true] { background: var(--dls-code-target); color: #fff; }\n.dls-codeview .dls-codeview-gutter button[data-target=true] { box-shadow: inset 3px 0 #72bcff; }\n.dls-codeview .dls-codeview-gutter button:hover:enabled,\n.dls-codeview .dls-codeview-gutter button[aria-pressed=true] { color: #fff; background: #31577d; }\n.dls-codeview-text { flex: none; width: max-content; min-width: calc(100% - 5ch); padding-block: 8px; }\n.dls-codeview-text, .dls-codeview-text * {\n  -webkit-user-select: text !important; user-select: text !important; cursor: text;\n  white-space: pre; tab-size: 4;\n}\n.dls-codeview-text [data-line] { height: var(--dls-code-height); padding-inline: 14px 28px; }\n.dls-codeview-text [data-selected=true] { background: #203d5c; box-shadow: inset 3px 0 #72bcff; }\n.dls-codeview-text ::selection { color: #fff; background: #315d90; }\n.dls-codeview-text [data-token=keyword] { color: #d4a6ff; font-weight: 600; }\n.dls-codeview-text [data-token=comment] { color: #91a6b7; font-style: italic; }\n.dls-codeview-text [data-token=string] { color: #a9daa0; }\n.dls-codeview-text [data-token=definition] { color: #83ccff; font-weight: 600; }\n.dls-codeview-text [data-token=call] { color: #94c8ff; }\n.dls-codeview-text [data-token=decorator], .dls-codeview-text [data-token=builtin] { color: #ffd68f; }\n.dls-codeview-text [data-token=constant], .dls-codeview-text [data-token=number] { color: #ffb792; }\n.dls-codeview-text [data-token=receiver] { color: #f699bc; }\n.dls-codeview-text [data-token=type], .dls-codeview-text [data-token=operator] { color: #84dcd5; }\n.dls-codeview-text [data-symbol]:hover { text-decoration: underline dotted; text-underline-offset: 3px; }\n.dls-codeview-text [data-match] { background: #514629; outline: 1px solid #bb9747; border-radius: 2px; }\n.dls-codeview-text [data-focus] { color: #111924; background: #ffdb87; outline: 2px solid #ffdb87; border-radius: 2px; }\n.dls-codeview-results {\n  flex: none; min-width: 0; padding: 6px; border: 1px solid var(--dls-stroke); border-radius: 8px;\n  overflow-wrap: anywhere;\n}\n.dls-codeview-results .dls-codeview-bar strong { margin: 0 auto 0 0; color: var(--dls-ink); }\n.dls-codeview-list { max-height: clamp(78px, 20vh, 180px); overflow: auto; overscroll-behavior: contain; }\n.dls-codeview .dls-codeview-list button {\n  display: block; text-align: left; width: 100%; white-space: normal; overflow-wrap: anywhere;\n  font: 12px/1.5 var(--dls-mono); margin-top: 3px;\n}\n.dls-codeview .dls-codeview-list button[data-role=definition] { border-inline-start: 3px solid var(--dls-brand); }\n.dls-codeview .dls-codeview-list button[data-role=same] { color: var(--dls-muted); }\n\n.dls-arch .dls-training {\n  display:flex; flex-direction:row-reverse; flex:none; height:100%; min-height:0; min-width:0;\n  color:var(--dls-ink); background:var(--dls-surface); font-size:12px;\n  border-block:1px solid var(--dls-line); border-inline-start:1px solid var(--dls-line);\n}\n.dls-training .dls-training-rail {\n  flex:none; width:76px; display:flex; flex-direction:column; align-items:center;\n  justify-content:safe center; gap:12px; padding:7px 3px; overflow:auto;\n  overscroll-behavior:contain; scrollbar-width:thin;\n}\n.dls-arch .dls-training .dls-training-rail button {\n  flex:none; display:grid; justify-items:center; align-content:center; gap:3px;\n  width:54px; height:54px; border-radius:50%; padding:0; font-size:12px; line-height:1.15;\n  font-weight:550; background:var(--dls-bg); border-color:var(--dls-stroke);\n}\n.dls-training-rail svg {\n  fill:none; stroke:var(--dls-brand); stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round;\n}\n.dls-arch .dls-training .dls-training-rail button:is(:hover,[aria-expanded=true]) {\n  border-color:var(--dls-brand); color:var(--dls-brand); background:var(--dls-accent);\n}\n.dls-arch .dls-training .dls-training-rail button[aria-expanded=true] {\n  box-shadow:0 0 0 3px var(--dls-accent),inset 0 0 0 1px var(--dls-brand); font-weight:700;\n}\n.dls-training .dls-training-rail button:focus-visible {outline-offset:2px;}\n.dls-training .dls-training-panel {\n  display:flex; flex-direction:column; min-height:0; min-width:0; width:clamp(260px,32cqw,370px);\n  border-inline-end:1px solid var(--dls-line); overflow:auto; overscroll-behavior:contain;\n}\n.dls-training .dls-training-panel header {\n  display:flex; flex:none; align-items:center; gap:5px; padding:7px 9px;\n  border-bottom:1px solid var(--dls-line); font-size:13px;\n}\n.dls-training-panel header strong {margin-inline-end:auto;}\n.dls-training .dls-training-panel header button {flex:none; min-height:26px; padding:3px 7px; font-size:12px;}\n.dls-training .dls-training-panel header button:last-child {font-size:18px; line-height:1; border:0;}\n.dls-training-panel > p {padding:10px; color:var(--dls-muted);}\n.dls-training .dls-training-details:not([hidden]) {\n  flex:1; min-height:60px; overflow:auto; overscroll-behavior:contain; padding:10px;\n  display:flex; flex-direction:column; gap:9px; overflow-wrap:anywhere; scrollbar-width:thin;\n}\n.dls-training-details > p {color:var(--dls-muted);}\n.dls-training-details [role=alert] {color:var(--dls-error);}\n.dls-training .dls-training-warnings {padding:6px 8px; background:var(--dls-fill); border-radius:6px;}\n.dls-training-warnings p+p {margin-top:4px;}\n.dls-training-details > details {flex:none;}\n.dls-training-details article {\n  flex:none; display:grid; grid-template-columns:minmax(0,1fr); gap:6px; padding:9px; background:var(--dls-bg);\n  border:1px solid var(--dls-line); border-radius:10px;\n}\n.dls-training-details summary {font-size:12px; color:var(--dls-muted);}\n.dls-training-details details > :not(summary) {margin-top:6px;}\n.dls-training-name {display:flex; align-items:baseline; justify-content:space-between; gap:6px;}\n.dls-training-name strong {font-size:13px;}\n.dls-training-name span {\n  flex:none; padding:2px 6px; font-size:11px; border-radius:6px;\n  color:var(--dls-muted); background:var(--dls-fill);\n}\n.dls-training-name span[data-source=config] {color:var(--dls-brand); background:var(--dls-accent);}\n.dls-training .dls-loss-math {\n  display:grid; grid-template-columns:minmax(max-content,1fr); gap:4px; padding:7px 8px;\n  border-radius:7px; background:var(--dls-accent); overflow-x:auto; scrollbar-width:thin; user-select:text;\n}\n.dls-loss-line {display:flex; align-items:baseline; gap:5px; flex-wrap:wrap;}\n.dls-loss-line math {font:16px 'Cambria Math','STIX Two Math',math; color:var(--dls-ink);}\n.dls-loss-line mtext {font-family:'Cambria Math','STIX Two Math',math;}\n.dls-loss-line small {color:var(--dls-muted); font-size:11px;}\n.dls-training-details dt {max-width:48%;}\n.dls-training-details :is(dt,dd) {overflow-wrap:anywhere;}\n.dls-training-details dl > div:last-child {border-bottom:0;}\n.dls-arch .dls-training button.dls-training-link {\n  display:grid; grid-template-columns:auto minmax(0,1fr) auto; align-items:baseline; gap:6px;\n  font-size:12px; padding:5px 7px; width:100%; text-align:start; white-space:normal;\n}\n.dls-training-link strong {color:var(--dls-brand); font:600 12px var(--dls-mono);}\n.dls-training-link span {color:var(--dls-muted);}\n.dls-training-code {\n  display:flex; flex-direction:column; min-height:112px; flex:1; gap:6px; padding:7px;\n}\n.dls-training-code > code {max-height:3.5em; overflow:auto;}\n.dls-training-code .dls-codeview-viewport {min-height:65px; font-size:12px; --dls-code-height:21px;}\n.dls-training-code .dls-codeview-gutter {min-width:4ch;}\n.dls-training-code .dls-codeview-gutter > div {padding:0 7px; text-align:right;}\n.dls-training-code .dls-codeview-gutter [data-target=true] {\n  background:var(--dls-code-target); box-shadow:inset 3px 0 var(--dls-brand); font-weight:700;\n}\n.dls-training-code .dls-codeview-text [data-line] {padding-inline:8px 14px;}\n\n@container archstage (max-width:680px) {\n  .dls-arch .arch-stage > .arch-area:has(+ .dls-training) {flex:0 0 100%; height:calc(100% - 62px);}\n  .dls-arch .arch-stage > .arch-area:has(+ .dls-training[data-open=true]) {height:clamp(24%,100% - 230px,45%);}\n  .dls-arch .dls-training {\n    flex:0 0 100%; height:62px; flex-direction:column-reverse; border:0; border-bottom:1px solid var(--dls-line);\n  }\n  .dls-arch .dls-training[data-open=true] {height:clamp(55%,230px,76%);}\n  .dls-training .dls-training-rail {width:100%; flex-direction:row; gap:16px; padding:6px;}\n  .dls-arch .dls-training .dls-training-rail button {width:49px; height:49px; gap:1px;}\n  .dls-training .dls-training-panel {width:100%; flex:1; border-inline-end:0; border-bottom:1px solid var(--dls-line);}\n}\n\n.dls-ws-home {\n  --ws-base:var(--dsw-alias-bg-base,Canvas);\n  --ws-panel:var(--dsw-alias-bg-layer-1,Canvas);\n  --ws-fill:var(--dsw-alias-bg-layer-2,ButtonFace);\n  --ws-ink:var(--dsw-alias-label-primary,CanvasText);\n  --ws-muted:var(--dsw-alias-label-secondary,GrayText);\n  --ws-edge:var(--dsw-alias-border-l1,ButtonBorder);\n  --ws-stroke:var(--dsw-alias-border-l2,ButtonBorder);\n  --ws-brand:var(--dsw-alias-brand-primary,LinkText);\n  --ws-wash:color-mix(in srgb,var(--ws-brand) 8%,var(--ws-panel));\n  container:dls-ws / inline-size;\n  flex:1;min-height:0;min-width:0;overflow:auto;overscroll-behavior:contain;\n  font-size:14px;line-height:1.6;color:var(--ws-ink);background:var(--ws-base);\n}\n.dls-ws-home * {box-sizing:border-box;min-width:0}\n.dls-ws-content {max-width:1040px;margin:auto;padding:clamp(16px,4.5cqi,54px);display:grid;gap:20px}\n.dls-ws-home :is(h1,h2,p) {margin:0}\n.dls-ws-home h1 {font-size:clamp(23px,3.5cqi,31px);line-height:1.3;font-weight:650;letter-spacing:.02em}\n.dls-ws-home h2 {font-size:17px;font-weight:600}\n.dls-ws-home p {color:var(--ws-muted);line-height:1.8;font-size:14px}\n.dls-ws-home small,.dls-ws-home code {font-size:12px;color:var(--ws-muted)}\n.dls-ws-home code {font-family:ui-monospace,'Cascadia Code',Consolas,monospace;display:block;overflow-wrap:anywhere;user-select:text}\n.dls-ws-home svg {flex:none;color:var(--ws-brand)}\n.dls-ws-line,.dls-ws-heading,.dls-ws-actions,.dls-ws-options,.dls-ws-status {display:flex;align-items:center;gap:12px;flex-wrap:wrap}\n.dls-ws-line {justify-content:space-between}\n.dls-ws-heading {font-size:16px;font-weight:600;gap:9px}\n.dls-ws-card {background:var(--ws-panel);border:1px solid var(--ws-edge);border-radius:16px;box-shadow:0 4px 16px color-mix(in srgb,var(--ws-ink) 4%,transparent);overflow:hidden}\n.dls-ws-hero,.dls-ws-form {display:grid;gap:14px;padding:clamp(18px,4cqi,40px)}\n.dls-ws-hero {background:radial-gradient(ellipse at 100% 0%,color-mix(in srgb,var(--ws-brand) 13%,transparent),transparent 68%),var(--ws-panel)}\n.dls-ws-hero p {max-width:54em;text-wrap:pretty}\n.dls-ws-actions {margin-top:6px}\n.dls-ws-home :is(button,input,select) {font:inherit;line-height:1.5;color:inherit;border-radius:9px;border:1px solid var(--ws-stroke);background:var(--ws-panel);padding:8px 12px;max-width:100%}\n.dls-ws-home :is(button,select) {cursor:pointer}\n.dls-ws-home :is(button,input,select):disabled {cursor:default;opacity:.55}\n.dls-ws-home :is(button,input,select):focus-visible {outline:2px solid var(--ws-brand);outline-offset:-2px}\n.dls-ws-home button {display:flex;align-items:center;gap:8px;justify-content:center}\n.dls-ws-home button:hover:enabled {background:var(--ws-wash);border-color:var(--ws-brand)}\n.dls-ws-home .dls-ws-primary {color:var(--ws-base);border-color:var(--ws-ink);background:var(--ws-ink);padding-inline:18px;font-weight:600}\n.dls-ws-home .dls-ws-primary svg {color:inherit}\n.dls-ws-home .dls-ws-primary:hover:enabled {background:color-mix(in srgb,var(--ws-ink) 88%,var(--ws-base));color:var(--ws-base)}\n.dls-ws-home .dls-ws-quiet {font-size:13px;color:var(--ws-brand);border-color:transparent;padding:5px 7px;background:transparent}\n.dls-ws-home .dls-ws-link {flex:1;text-align:left;gap:14px;padding:12px;border:0;background:transparent}\n.dls-ws-link span {flex:1;display:grid;gap:3px}\n.dls-ws-link :is(strong,code) {white-space:nowrap;text-overflow:ellipsis;overflow:hidden}\n.dls-ws-home .dls-ws-current {margin-top:10px;border:1px solid var(--ws-edge);background:var(--ws-base);padding:14px 16px}\n.dls-ws-current small {color:var(--ws-brand);flex:none;font-weight:600}\n.dls-ws-search {position:relative;width:min(100%,310px)}\n.dls-ws-search svg {position:absolute;left:11px;top:50%;transform:translateY(-50%);color:var(--ws-muted)}\n.dls-ws-search input {width:100%;padding-left:36px;font-size:13px}\n.dls-ws-row {display:flex;align-items:center;gap:12px;padding:7px 14px 7px 7px}\n.dls-ws-row + .dls-ws-row {border-top:1px solid var(--ws-edge)}\n.dls-ws-options {max-width:45%;flex-wrap:nowrap;gap:5px}\n.dls-ws-options select {max-width:230px;font-size:12px;padding:6px;background:var(--ws-base);text-overflow:ellipsis}\n.dls-ws-options button {flex:none}\n.dls-ws-empty {text-align:center;padding:38px 16px}\n.dls-ws-form label {font-weight:600;display:grid;gap:7px}\n.dls-ws-form input {font-weight:400;width:100%}\n.dls-ws-preview {display:grid;gap:9px;background:var(--ws-wash);padding:18px;border-radius:12px}\n.dls-ws-preview code {font-size:14px;color:var(--ws-ink)}\n.dls-ws-status {font-size:13px;color:var(--ws-muted)}\n.dls-ws-status progress {accent-color:var(--ws-brand);width:110px;height:6px}\n.dls-ws-error,.dls-ws-form [role=alert] {color:var(--dsw-alias-state-error-primary,MarkText);overflow-wrap:anywhere;user-select:text}\n@container dls-ws (max-width:640px) {\n  .dls-ws-content {gap:14px}\n  .dls-ws-row {display:grid;gap:0;padding:6px}\n  .dls-ws-options {padding:0 10px 8px 10px;max-width:100%;justify-content:space-between}\n  .dls-ws-options select {flex:1}\n  .dls-ws-home .dls-ws-current {flex-wrap:wrap;gap:6px}\n  .dls-ws-current small {width:100%}\n  .dls-ws-current code {white-space:normal}\n}\n@container dls-ws (max-width:450px) {\n  .dls-ws-search,.dls-ws-actions button {width:100%}\n  .dls-ws-hero,.dls-ws-form {gap:10px}\n  .dls-ws-line {gap:8px}\n}\n\n.dls-current-project:not([hidden]) {display:flex;flex:1;min-height:0;min-width:0;overflow:hidden;}\n.dls-project-models {display:flex;flex:1 0 380px;flex-direction:column;min-width:0;min-height:0;}\n.dls-project-options,.dls-static-status {display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:12px;}\n.dls-project-options,.dls-static-status {padding:10px 14px;background:var(--dls-surface);border-bottom:1px solid var(--dls-line);}\n.dls-project-options {position:relative;gap:5px 8px;padding:5px 10px;}\n.dls-project-options select {flex:1 1 200px;max-width:740px;font-family:var(--dls-mono);text-overflow:ellipsis;}\n.dls-project-options label {flex:1;}\n.dls-project-options small {margin-right:auto;}\n.dls-static-status {border-top:1px solid var(--dls-line);color:var(--dls-muted);gap:6px 16px;}\n.dls-static-status span:first-child {color:var(--dls-ink);font-weight:600;}\n.dls-static-status span:last-child {margin-left:auto;}\n.dls-position {text-overflow:ellipsis;overflow:hidden;white-space:nowrap;max-width:42%;direction:rtl;}\n.dls-scan-warnings {flex:none;color:var(--dls-muted);font-size:12px;}\n.dls-scan-warnings summary {cursor:pointer;padding:5px;}\n.dls-scan-warnings>div {position:absolute;top:100%;right:6px;z-index:6;max-height:12em;overflow:auto;width:min(490px,98%);padding:8px 12px;background:var(--dls-surface);border:1px solid var(--dls-stroke);border-radius:8px;}\n.dls-scan-warnings p {line-height:1.8;}\n.dls-scan-result {margin:auto;display:flex;flex-direction:column;align-items:center;gap:14px;max-width:min(500px,94%);padding:18px;text-align:center;}\n.dls-scan-result strong {font-size:17px;}\n.dls-scan-result progress {flex:none;width:130px;}\n.dls-analysis-settings {flex:none;min-height:0;max-height:36%;overflow:auto;overscroll-behavior:contain;padding:4px 14px 12px;font-size:12px;background:var(--dls-surface);border-bottom:1px solid var(--dls-stroke);}\n.dls-analysis-settings .dls-project-options {padding:8px 0;}\n.dls-diagram-export {display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-top:10px;}\n.dls-diagram-export code {white-space:normal;overflow-wrap:anywhere;user-select:text;}\n.dls-diagram-export [role=alert] {color:var(--dls-error);}\n.dls-project-options>.dls-diagram-export {margin:0;max-width:100%;}\n.dls-project-options>.dls-diagram-export>button:first-child {color:var(--dls-brand);background:var(--dls-accent);}\n.dls-drawing-notice {display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:7px 14px;font-size:12px;color:var(--dls-ink);background:var(--dls-accent);}\n.dls-project-models>.dls-drawing-notice {max-height:20%;overflow:auto;overflow-wrap:anywhere;flex:none;}\n.dls-failure-card {\n  flex:none;overflow:auto;max-height:min(42%,325px);min-width:0;padding:10px 14px;\n  border-inline-start:3px solid var(--dls-error);border-bottom:1px solid var(--dls-line);\n  background:var(--dls-surface);color:var(--dls-ink);font-size:13px;line-height:1.6;overflow-wrap:anywhere;\n}\n.dls-failure-summary,.dls-failure-actions {display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px;}\n.dls-failure-summary strong,.dls-failure-card [role=alert] {color:var(--dls-error);}\n.dls-failure-summary code {font:12px var(--dls-mono);user-select:text;white-space:normal;}\n.dls-failure-card summary,.dls-failure-card small {font-size:12px;color:var(--dls-muted);}\n.dls-failure-card summary {cursor:pointer;}\n.dls-failure-actions {margin-block:7px 2px;}\n.dls-root .dls-failure-actions button {min-height:30px;padding-inline:10px;}\n.dls-root .dls-failure-actions .dls-primary {border-color:var(--dls-brand);color:var(--dls-brand);background:var(--dls-accent);font-weight:650;}\n.dls-failure-actions button:last-child {margin-inline-start:auto;}\n.dls-failure-card pre {font:12px/1.65 var(--dls-mono);background:var(--dls-fill);padding:10px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;}\n.dls-failure-dialog [role=status] {color:var(--dls-brand);}\n.dls-measured {display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:12px;padding:6px 14px;background:var(--dls-surface);border-bottom:1px solid var(--dls-line);}\n.dls-measured .dls-diagram-export {margin:0;}\n.dls-measured>code {overflow-wrap:anywhere;}\n.dls-analysis-settings p {margin:8px 0 0;color:var(--dls-muted);}\n.dls-analysis-settings p code {user-select:text;color:var(--dls-ink);}\n.dls-project-nav {background:var(--dls-surface);display:flex;gap:6px;align-items:center;flex-wrap:wrap;padding:6px 14px;border-bottom:1px solid var(--dls-line);}\n.dls-project-nav .dls-divider {height:20px;border-left:1px solid var(--dls-stroke);margin-inline:4px;}\n.dls-project-nav button {font-size:12px;}\n.dls-project-nav button:not([aria-pressed=true]) {border-color:transparent;}\n.dls-desktop .dls-project-created {padding:10px 14px;background:var(--dls-accent);line-height:1.65;font-size:12px;}\n.dls-project-created button {margin-inline:6px;}\n\n.dls-method-home {\n  flex:1 1 0;display:flex;flex-direction:column;gap:14px;min-height:0;overflow:auto;\n  padding:clamp(14px,4cqw,46px) max(16px,calc((100% - 760px) / 2));\n  background:radial-gradient(color-mix(in srgb,var(--dls-ink) 9%,transparent) .8px,transparent 1px) 0 0/19px 19px,var(--dls-bg);\n}\n.dls-method-picker {margin-block-start:auto;}\n.dls-method-picker>small {color:var(--dls-brand);font-weight:650;letter-spacing:.09em;}\n.dls-method-picker h2 {margin-block:5px;font-size:clamp(21px,3.2cqw,27px);font-weight:650;line-height:1.4;}\n.dls-method-picker p,.dls-method-footer {color:var(--dls-muted);}\n.dls-method-picker p code {color:var(--dls-ink);}\n.dls-project-runs {display:grid;gap:9px;flex:none;min-width:0;padding:14px 16px;background:var(--dls-surface);border:1px solid var(--dls-line);border-radius:12px;}\n.dls-project-runs select {width:100%;min-width:0;text-overflow:ellipsis;}\n.dls-project-runs .dls-method-footer,.dls-project-runs>strong,.dls-run-evidence {overflow-wrap:anywhere;}\n.dls-run-evidence details code {display:block;max-height:14em;overflow:auto;white-space:pre-wrap;}\n.dls-run-evidence {display:grid;gap:4px;font-size:12px;line-height:1.55;}\n.dls-run-evidence [role=alert] {color:var(--dls-error);}\n.dls-method-options {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-block:24px 14px;}\n.dls-root button.dls-method {\n  display:grid;grid-template-rows:auto auto 1fr auto;gap:9px;align-items:start;min-height:212px;\n  border:1px solid var(--dls-stroke);border-radius:16px;padding:clamp(16px,2.5cqw,24px);\n  text-align:left;background:var(--dls-surface);line-height:1.65;\n}\n.dls-method svg {padding:4px;color:var(--dls-brand);border-radius:10px;background:var(--dls-accent);}\n.dls-method:last-child svg {color:var(--dls-success);background:color-mix(in srgb,var(--dls-success) 12%,transparent);}\n.dls-method strong {font-size:18px;font-weight:650;}\n.dls-method span {color:var(--dls-muted);}\n.dls-method em {margin-top:9px;color:var(--dls-brand);font-weight:600;font-style:normal;}\n.dls-root button.dls-method:is(:hover:enabled,:focus-visible) {border-color:var(--dls-brand);background:color-mix(in srgb,var(--dls-brand) 5%,var(--dls-surface));}\n.dls-method-footer,.dls-ai-wait,.dls-draft-alert,.dls-result-line {\n  display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px;font-size:12px;line-height:1.65;\n}\n.dls-method-footer>span,.dls-ai-wait>span,.dls-draft-alert>span {flex:1 1 240px;}\n.dls-method-home>.dls-prepare-run {flex:none;margin-bottom:auto;overflow:hidden;border:1px solid var(--dls-line);border-radius:12px;background:var(--dls-surface);}\n.dls-method-home .dls-forward {border:0;max-height:none;}\n.dls-method-home .dls-forward-body {max-height:none;overflow:visible;}\n.dls-method-home.dls-ai-prepare {background:var(--dls-bg);padding:clamp(14px,4cqw,36px) max(12px,calc((100% - 810px)/2));gap:18px;}\n.dls-ai-prepare .dls-method-picker {margin:0;}\n.dls-ai-prepare .dls-method-picker h2 {font-size:23px;letter-spacing:.015em;}\n.dls-ai-prepare .dls-method-picker p {margin:0;line-height:1.65;}\n.dls-ai-prepare>.dls-prepare-run {overflow:visible;background:none;border:0;}\n.dls-ai-prepare .dls-forward {background:none;font-size:13px;}\n.dls-ai-prepare .dls-forward-body {max-height:none;overflow:visible;padding:0;}\n.dls-ai-prepare [data-problem=true]:is(div) {border-inline-start:2px solid var(--dls-error);padding-inline-start:6px;}\n.dls-root .dls-ai-prepare input[data-problem=true] {border-color:var(--dls-error);}\n.dls-analysis-flow,.dls-analysis-flow>.dls-prepare-run:not([hidden]) {display:contents;}\n.dls-model-content,.dls-debug-workspace .dls-forward.dls-docked {display:contents;}\n.dls-debug-workspace {display:grid;flex:1;min-width:0;min-height:0;grid-template-columns:minmax(0,1fr) auto;grid-template-rows:auto minmax(0,1fr);}\n.dls-debug-workspace .dls-stepbar {grid-column:1/-1;grid-row:1;}\n.dls-debug-workspace>.dls-result-view {grid-column:1;grid-row:2;}\n.dls-debug-workspace .dls-bar,.dls-debug-workspace .dls-static-status {padding:4px 10px;}\n.dls-debug-workspace .dls-bar button {min-height:26px;padding:2px 8px;font-size:12px;}\n.dls-debug-workspace .dls-static-status {font-size:11px;}\n.dls-result-view {display:flex;min-width:0;min-height:0;flex:1;}\n.dls-stepbar {display:flex;align-items:center;gap:4px 6px;flex-wrap:wrap;flex:none;padding:6px 10px;\n  background:var(--dls-surface);border-bottom:1px solid var(--dls-line);font-size:12px;}\n.dls-stepbar:focus-visible {outline:2px solid var(--dls-brand);outline-offset:-2px;}\n.dls-root .dls-stepbar button {display:inline-flex;align-items:center;gap:6px;padding:3px 9px;min-height:28px;white-space:nowrap;}\n.dls-stepbar button[data-action=continue]:enabled {color:var(--dls-success);font-weight:600;}\n.dls-stepbar button[data-action=stop]:enabled {color:var(--dls-error);}\n.dls-stepbar button.dls-primary::before,.dls-stepbar button[data-action=continue]::before {content:'';border:5px solid transparent;border-left:8px solid currentColor;border-right:0;}\n.dls-stepbar button[data-action=stop]::before {content:'';background:currentColor;width:9px;height:9px;border-radius:2px;}\n.dls-stepbar kbd {font:11px var(--dls-mono);color:var(--dls-muted);}\n.dls-stepbar [role=status],.dls-stepbar [role=alert] {flex:1 1 180px;min-width:0;margin-inline-start:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--dls-muted);}\n.dls-stepbar [role=alert] {color:var(--dls-error);white-space:normal;max-height:3.2em;overflow:auto;}\n.dls-stepbar [data-paused=true] {flex-basis:300px;color:var(--dls-ink);font:600 12px/1.6 var(--dls-mono);user-select:text;white-space:normal;overflow-wrap:anywhere;max-height:3.2em;overflow:auto;}\n.dls-stepbar button[aria-expanded=true] {color:var(--dls-brand);background:var(--dls-accent);border-color:var(--dls-brand);}\n@container studio (max-width:900px){.dls-stepbar kbd {display:none;}.dls-stepbar [role=status] {margin-inline-start:0;}}\n@container studio (max-width:600px){.dls-root .dls-stepbar button {padding:2px 6px;gap:3px;}.dls-stepbar {gap:3px;padding:4px 6px;}}\n.dls-ai-wait,.dls-draft-alert,.dls-result-line {padding:8px 14px;background:var(--dls-accent);border-bottom:1px solid var(--dls-line);}\n.dls-method-home .dls-draft-alert {border:1px solid var(--dls-stroke);border-radius:10px;background:var(--dls-surface);}\n.dls-draft-alert [role=alert],.dls-result-line [role=alert] {color:var(--dls-error);overflow-wrap:anywhere;}\n.dls-result-line {max-height:24%;overflow:auto;flex:none;background:var(--dls-surface);}\n.dls-result-line .dls-sample-shapes {flex:1 1 190px;overflow-wrap:anywhere;}\n.dls-result-line details[open] {flex-basis:100%;}\n.dls-result-line details p {padding-block:4px;color:var(--dls-muted);}\n@container studio (max-width:560px){\n  .dls-method-options {grid-template-columns:minmax(0,1fr);margin-block:16px 10px;gap:10px;}\n  .dls-root button.dls-method {min-height:auto;grid-template-columns:auto minmax(0,1fr);grid-template-rows:auto auto auto;gap:4px 13px;}\n  .dls-method svg {grid-row:1/4;}\n  .dls-method em {margin-top:0;}\n}\n\n/* The run decision stays outside the scrollable editor and uses the same\n   status language in AI setup, the ordinary drawer and breakpoint debugging. */\n.dls-forward-decision {\n  --dls-signal:var(--dls-brand);\n  display:flex;align-items:center;flex-wrap:wrap;gap:10px 16px;min-width:0;\n  background:color-mix(in srgb,var(--dls-signal) 7%,var(--dls-surface));\n  border-block:1px solid color-mix(in srgb,var(--dls-signal) 20%,var(--dls-line));padding:12px 14px;\n}\n.dls-forward-decision:is([data-state=ready],[data-state=armed]) {--dls-signal:var(--dls-success);}\n.dls-forward-decision:is([data-state=error],[data-state=permission],[data-state=readonly],[data-state=blocked],[data-state=expired]) {--dls-signal:var(--dls-error);}\n.dls-forward-decision .dls-forward-feedback {display:grid;flex:1 1 220px;min-width:0;gap:3px;color:var(--dls-ink);}\n.dls-forward-feedback strong {font-size:14px;color:var(--dls-signal);font-weight:650;display:flex;align-items:center;gap:8px;}\n.dls-forward-feedback strong::before {content:'';display:block;width:8px;height:8px;border-radius:50%;background:currentColor;flex:none;}\n.dls-forward-feedback span {line-height:1.6;overflow-wrap:anywhere;}\n.dls-forward-decision .dls-forward-actions {margin:0;gap:8px;}\n.dls-root .dls-forward-decision button,.dls-root .dls-review-dialog footer button {font-size:13px;min-height:35px;padding:6px 13px;}\n.dls-root :is(.dls-forward-decision,.dls-review-dialog) button.dls-primary {color:var(--dls-brand);border-color:var(--dls-brand);background:var(--dls-accent);font-weight:650;}\n.dls-root :is(.dls-forward-decision,.dls-review-dialog) button.dls-primary:enabled:hover {background:color-mix(in srgb,var(--dls-brand) 19%,var(--dls-surface));}\n.dls-forward .dls-run-group {margin-block:12px;padding:6px 0 3px;min-inline-size:0;}\n.dls-forward .dls-run-group legend {font-weight:650;font-size:14px;line-height:1.6;color:var(--dls-ink);}\n.dls-run-group legend small {font-weight:400;margin-inline-start:8px;}\n.dls-run-group summary {color:var(--dls-muted);padding:4px 0;font-size:12px;}\n.dls-run-group summary:hover {color:var(--dls-brand);}\n.dls-forward .dls-run-fold {padding:6px 0;border-top:1px solid var(--dls-line);}\n.dls-forward .dls-run-fold>summary {font-size:13px;color:var(--dls-ink);font-weight:600;}\n.dls-run-fold small {font-weight:400;overflow-wrap:anywhere;}\n.dls-forward .dls-run-group .dls-forward-port {padding-block:8px 6px;margin-block:0;}\n.dls-forward .dls-port-heading strong {font:600 13px var(--dls-mono);color:var(--dls-ink);overflow-wrap:anywhere;}\n.dls-forward .dls-port-heading code {font-size:12px;color:var(--dls-muted);}\n.dls-forward .dls-port-fields label {font-size:12px;color:var(--dls-muted);}\n.dls-root .dls-forward .dls-port-fields label :is(input,select) {color:var(--dls-ink);min-width:0;max-width:100%;}\n.dls-port-explanation {color:var(--dls-muted);font-size:12px;}\n.dls-port-explanation p {line-height:1.65;}\n.dls-ai-prepare .dls-forward-decision {border:1px solid color-mix(in srgb,var(--dls-signal) 28%,var(--dls-line));border-radius:13px;padding:16px 18px;}\n.dls-ai-prepare .dls-forward .dls-run-group {position:relative;border:1px solid var(--dls-line);padding:48px 18px 12px;background:var(--dls-surface);border-radius:13px;margin-top:16px;}\n.dls-ai-prepare .dls-run-group legend {position:absolute;inset:15px 18px auto;line-height:1.5;display:flex;align-items:baseline;justify-content:space-between;gap:8px;}\n.dls-ai-prepare .dls-run-group .dls-python {gap:8px;}\n.dls-ai-prepare .dls-forward-body>small {display:block;padding-bottom:10px;}\n.dls-debug-drawer .dls-forward-decision {padding:10px 12px;max-height:42%;overflow:auto;flex:none;}\n.dls-debug-drawer .dls-forward-decision .dls-forward-actions {width:100%;justify-content:flex-end;}\n@container studio (min-width:670px){\n  .dls-ai-prepare .dls-run-group .dls-forward-port {display:grid;grid-template-columns:minmax(110px,21%) minmax(0,1fr);column-gap:12px;align-items:start;}\n  .dls-ai-prepare .dls-forward-port>.dls-port-heading {display:grid;gap:3px;margin:7px 0;}\n  .dls-ai-prepare .dls-forward-port>.dls-port-fields {display:flex;align-items:end;column-gap:12px;}\n  .dls-ai-prepare .dls-forward-port>.dls-port-fields label {display:grid;gap:4px;flex:1 1 90px;}\n  .dls-ai-prepare .dls-forward-port>.dls-port-fields label:last-child {flex:1.4 1 130px;}\n  .dls-ai-prepare .dls-forward-port>.dls-port-fields label:has(.dls-forward-shape) {flex:2 1 146px;}\n  .dls-ai-prepare .dls-forward-port>:is(button,small,details) {grid-column:2;justify-self:start;}\n}\n@container studio (max-width:669px){\n  .dls-ai-prepare .dls-forward .dls-run-group {padding:13px 12px 10px;}\n  .dls-ai-prepare .dls-run-group legend {position:static;display:block;padding-top:10px;}\n  .dls-ai-prepare .dls-run-group legend small {display:block;margin:0;}\n  .dls-ai-prepare .dls-forward-decision {padding:13px;}\n  .dls-ai-prepare .dls-forward-actions {flex:1 1 100%;justify-content:flex-end;}\n  .dls-ai-prepare .dls-port-fields label {flex:1 1 130px;}\n  .dls-ai-prepare .dls-port-fields label:has(.dls-forward-shape) {flex-basis:100%;}\n}\n/* Native dialog handles focus containment and Escape even in a narrow dock. */\n.dls-root .dls-review-dialog {\n  color:var(--dls-ink);background:var(--dls-surface);border:1px solid var(--dls-stroke);border-radius:16px;\n  width:min(540px,calc(100vw - 28px));max-width:none;max-height:calc(100dvh - 32px);padding:0;\n  margin:auto;overflow:hidden;font-size:13px;line-height:1.65;box-shadow:0 22px 72px color-mix(in srgb,var(--dls-ink) 14%,transparent);\n}\n.dls-root .dls-review-dialog[open] {display:flex;flex-direction:column;}\n.dls-review-dialog::backdrop {background:color-mix(in srgb,var(--dsw-alias-bg-base,Canvas) 60%,transparent);backdrop-filter:blur(3px);}\n.dls-review-dialog header,.dls-review-dialog footer {display:flex;align-items:center;gap:8px;padding:16px 20px;flex:none;}\n.dls-review-dialog header {justify-content:space-between;align-items:flex-start;border-bottom:1px solid var(--dls-line);}\n.dls-review-dialog header small {color:var(--dls-brand);font-weight:650;}\n.dls-review-dialog h2 {margin:1px 0 0;font-size:19px;line-height:1.45;font-weight:650;}\n.dls-root .dls-review-dialog header button {background:none;border:0;font-size:20px;line-height:1;padding:3px 8px;}\n.dls-review-scroll {overflow:auto;overscroll-behavior:contain;padding:14px 20px;min-height:0;}\n.dls-review-scroll dl {display:grid;gap:6px;margin:10px 0 14px;}\n.dls-review-scroll dl>div {display:grid;grid-template-columns:5em minmax(0,1fr);gap:10px;}\n.dls-review-scroll dt {color:var(--dls-muted);}\n.dls-review-scroll dd {margin:0;overflow-wrap:anywhere;user-select:text;}\n.dls-review-scroll .dls-review-warning {border-radius:9px;border-inline-start:3px solid var(--dls-error);background:color-mix(in srgb,var(--dls-error) 6%,var(--dls-surface));padding:10px 13px;margin:12px 0;}\n.dls-review-warning p:last-child {margin-bottom:0;}\n.dls-review-scroll .dls-review-warning[data-partial=false] {border-color:var(--dls-brand);background:var(--dls-accent);}\n.dls-review-inputs {display:grid;gap:4px;padding:10px 12px;margin:8px 0 12px;background:var(--dls-fill);border-radius:9px;font-size:12px;user-select:text;}\n.dls-review-scroll details {color:var(--dls-muted);font-size:12px;}\n.dls-review-scroll details pre {white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;color:var(--dls-ink);font:12px/1.7 var(--dls-mono);}\n.dls-review-dialog footer {padding-block:13px;justify-content:flex-end;flex-wrap:wrap;border-top:1px solid var(--dls-line);}\n@media (max-width:520px){.dls-review-dialog footer {padding:12px;}.dls-review-dialog footer button {flex:1 1 auto;}.dls-review-scroll {padding-inline:14px;}}\n@media (max-height:460px){.dls-review-dialog header,.dls-review-dialog footer {padding-block:7px;}.dls-review-dialog header small {display:none;}}\n\n.dls-forward {flex:none;min-width:0;max-height:52%;display:flex;flex-direction:column;border-bottom:1px solid var(--dls-line);background:var(--dls-surface);font-size:12px;line-height:1.55;overflow-wrap:anywhere;}\n.dls-forward-head {display:flex;align-items:center;gap:4px 10px;flex-wrap:wrap;padding-right:10px;overflow:auto;flex:none;max-height:12em;}\n.dls-forward-hint {padding:0 14px 6px;}\n.dls-root .dls-forward-line {flex:1 1 300px;min-width:0;display:flex;align-items:center;gap:12px;text-align:left;border:0;border-radius:0;padding:7px 14px;}\n.dls-forward-line strong,.dls-forward-line span:last-child {flex:none;color:var(--dls-brand);}\n.dls-forward code,.dls-forward pre,.dls-forward input {font-family:var(--dls-mono);}\n.dls-forward-summary {min-width:0;flex:1;display:flex;flex-wrap:wrap;gap:2px 14px;white-space:normal;max-height:7em;overflow:auto;overscroll-behavior:contain;}\n.dls-forward-summary code {min-width:0;overflow-wrap:anywhere;white-space:normal;font-size:12px;}\n.dls-forward-line[aria-expanded=true] .dls-forward-summary {max-height:3.4em;}\n@container studio (max-width: 560px) {\n  .dls-forward-head {justify-content:flex-end;gap:0;}\n  .dls-root .dls-forward-line {flex-wrap:wrap;justify-content:space-between;gap:4px 8px;padding:5px 10px;}\n  .dls-forward-summary {order:1;flex-basis:100%;max-height:8.5em;}\n  .dls-forward-line[aria-expanded=true] .dls-forward-summary {display:none;}\n}\n.dls-forward-body {overflow:auto;overscroll-behavior:contain;padding:0 14px 10px;}\n.dls-inline-forward {display:contents;}\n.dls-forward small {font-size:12px;color:var(--dls-muted);}\n.dls-forward fieldset {padding:0;min-width:0;margin:0;border:0;}\n.dls-forward-port {border-top:1px solid var(--dls-line);margin:6px 0;padding-top:2px;}\n.dls-forward-port>div,.dls-forward fieldset>div:not(.dls-forward-port),.dls-forward-actions,.dls-forward label {display:flex;align-items:center;flex-wrap:wrap;gap:5px 10px;margin:5px 0;}\n.dls-forward label {margin:0;gap:6px;min-width:0;}\n.dls-forward label:has(input:not([type=checkbox])) {flex:1 1 210px;}\n.dls-root .dls-forward label :is(input:not([type=checkbox]),select) {flex:1;min-width:7em;width:auto;padding:3px 6px;}\n.dls-python {display:flex;flex:1 1 100%;min-width:0;align-items:center;flex-wrap:wrap;gap:6px;}\n.dls-python label {flex:1 1 330px;max-width:100%;}\n.dls-root .dls-python label select {min-width:10em;max-width:100%;text-overflow:ellipsis;}\n.dls-root .dls-python .dls-forward-path {flex:2 1 270px;width:0;min-width:0;padding:3px 6px;}\n.dls-python small {max-width:100%;}\n.dls-root .dls-forward input[type=checkbox] {width:16px;min-height:16px;margin:0;}\n.dls-forward p {margin:5px 0;}\n.dls-forward [role=alert],.dls-forward .dls-field-error {color:var(--dls-error);}\n.dls-forward-actions progress {max-width:110px;}\n.dls-forward-setup {display:grid;gap:3px;margin-block:6px;padding:6px 10px;border-inline-start:3px solid var(--dls-brand);background:var(--dls-fill);}\n.dls-debug-drawer {grid-row:2;grid-column:2;display:flex;flex-direction:column;width:clamp(340px,34cqw,460px);min-width:0;min-height:0;\n  background:var(--dls-surface);color:var(--dls-ink);border-left:1px solid var(--dls-stroke);font-size:12px;line-height:1.55;overflow-wrap:anywhere;}\n.dls-drawer-title {display:flex;flex:none;align-items:center;justify-content:space-between;padding:6px 12px;border-bottom:1px solid var(--dls-line);}\n.dls-drawer-title strong {font-size:13px;}\n.dls-debug-drawer .dls-forward-body {min-height:0;flex:1;scroll-padding-top:10px;}\n.dls-debug-drawer .dls-forward-setup {display:flex;align-items:center;flex-wrap:wrap;gap:4px 10px;}\n.dls-debug-drawer .dls-forward-setup [role=alert] {flex-basis:100%;}\n.dls-debug-drawer .dls-python label {flex-basis:230px;}\n.dls-debug-drawer .dls-python .dls-forward-path {flex-basis:100%;}\n.dls-debug-drawer [data-problem=true]:is(div) {border-left:2px solid var(--dls-error);padding-left:6px;}\n.dls-root .dls-debug-drawer input[data-problem=true] {border-color:var(--dls-error);}\n.dls-debug-drawer .dls-forward-port details {font-size:12px;color:var(--dls-muted);}\n.dls-forward-debug,.dls-breakpoints {min-height:0;overflow:auto;overscroll-behavior:contain;padding:10px 12px;}\n.dls-breakpoints {display:flex;flex-direction:column;gap:10px;}\n.dls-breakpoints button {margin-right:4px;}\n.dls-breakpoints button[aria-pressed=true] {border-color:var(--dls-error);color:var(--dls-error);}\n.dls-root .dls-breakpoints input[type=number] {width:74px;}\n.dls-breakpoints .dls-forward-points {display:grid;gap:8px;}\n.dls-breakpoints .dls-forward-points>div {border-top:1px solid var(--dls-line);padding-top:8px;}\n.dls-breakpoints .dls-forward-points code {flex-basis:100%;}\n@container studio (max-width:780px) {\n  .dls-debug-drawer {grid-column:1;justify-self:end;width:min(390px,100%);z-index:4;box-shadow:-6px 0 16px color-mix(in srgb,var(--dls-ink) 8%,transparent);}\n}\n.dls-forward-controls,.dls-forward-points,.dls-forward-points>div,.dls-forward-tensors {display:flex;align-items:center;flex-wrap:wrap;gap:3px 8px;min-width:0;}\n.dls-forward-controls {flex:none;padding:5px 12px;border-bottom:1px solid var(--dls-line);}\n.dls-forward-controls strong,.dls-forward-points strong {color:var(--dls-brand);}\n.dls-forward-controls progress {width:4em;}\n.dls-root :is(.dls-forward-controls,.dls-forward-points) button {min-height:26px;padding:2px 8px;}\n.dls-forward-debug-body {min-height:4em;overflow:auto;overscroll-behavior:contain;padding:4px 12px;}\n.dls-forward-debug-body details details {margin-inline-start:12px;}\n.dls-forward-points>div,.dls-forward-tensors code {padding:2px 6px;background:var(--dls-fill);border-radius:4px;}\n.dls-forward-points code,.dls-forward-tensors code {white-space:pre-wrap;user-select:text;overflow-wrap:anywhere;min-width:0;}\n.dls-forward-tensors {margin-block:3px;}\n\n/* dls-experiment-start */\n.dls-exp-page {display:flex;flex:1;height:100%;min-width:0;min-height:0;overflow:hidden;}\n.dls-experiments {\n  --exp-bg:var(--dsw-alias-bg-base,Canvas);\n  --exp-surface:var(--dsw-alias-bg-layer-1,Canvas);\n  --exp-edge:var(--dsw-alias-border-l1,ButtonBorder);\n  --exp-muted:var(--dsw-alias-label-secondary,GrayText);\n  --exp-brand:var(--dsw-alias-brand-primary,LinkText);\n  --exp-wash:color-mix(in srgb,var(--exp-brand) 7%,var(--exp-surface));\n  flex:1;min-width:0;min-height:0;overflow:auto;overscroll-behavior:contain;\n  background:var(--exp-bg);color:var(--dsw-alias-label-primary,CanvasText);\n  padding:0 12px 16px;font-size:13px;line-height:1.6;overflow-wrap:anywhere;\n}\n.dls-experiments * {box-sizing:border-box;min-width:0}\n.dls-experiments button,.dls-experiments input {font:inherit;color:inherit;border:1px solid var(--exp-edge);background:var(--exp-surface);border-radius:7px;padding:5px 10px}\n.dls-experiments button {cursor:pointer;text-align:left;white-space:normal;height:auto;overflow-wrap:anywhere;max-width:100%}\n.dls-experiments button:hover {color:var(--exp-brand);background:var(--exp-wash)}\n.dls-experiments :is(input,button):focus-visible {outline:2px solid var(--exp-brand);outline-offset:1px}\n.dls-experiments .dls-exp-tools {display:flex;gap:7px;position:sticky;top:0;z-index:1;padding:12px 0 8px;background:var(--exp-bg)}\n.dls-experiments input {flex:1}\n.dls-experiments h3 {display:flex;align-items:center;gap:7px;font-size:13px;margin:6px 0 8px}\n.dls-experiments h3 span {color:var(--exp-brand);background:var(--exp-wash);padding:0 7px;border-radius:20px;font-size:12px;font-variant-numeric:tabular-nums}\n.dls-experiments article {padding:11px 13px;margin-bottom:10px;border:1px solid var(--exp-edge);border-radius:11px;background:var(--exp-surface)}\n.dls-experiments article button {display:block;border:none;padding:0;background:transparent;border-radius:3px}\n.dls-experiments article button:hover {text-decoration:underline;text-underline-offset:3px}\n.dls-experiments .dls-exp-title {font-size:14px;font-weight:600;line-height:1.5}\n.dls-experiments .dls-exp-topic,.dls-experiments .dls-exp-path,.dls-experiments p {font-size:12px;color:var(--exp-muted)}\n.dls-experiments .dls-exp-path {margin-top:8px}\n.dls-experiments .dls-exp-quote {border-inline-start:2px solid var(--exp-edge);padding-inline-start:9px;margin-top:9px}\n.dls-experiments .dls-exp-quote[data-kind=conclusion] {border-color:var(--exp-brand)}\n.dls-experiments .dls-exp-line {color:var(--exp-brand);font-size:12px;font-weight:500;margin-bottom:2px}\n.dls-experiments .dls-exp-related {display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}\n.dls-experiments .dls-exp-link {color:var(--exp-brand);font-size:12px;padding:3px 8px;border-radius:6px;background:var(--exp-wash)}\n/* dls-experiment-end */\n\n/* Anchor the studio to the existing centre track. Slot wrappers may be\n   inserted between the mount and overlay, so grid inheritance is unreliable. */\nbody:has(.dls-platform-mount:not([hidden])) [data-sidebar-right-open][data-sidebar-right-panel=\"push\"] {anchor-name:--dls-push-panel;}\nbody:has(.dls-platform-mount:not([hidden])) [data-rightbar-col] {anchor-name:--dls-right-track;}\n[data-shell-overlay]:has(.dls-platform-mount:not([hidden])) {z-index:auto;}\n.dls-platform-mount {\n  position:fixed;--dls-native-left:280px;\n  top:var(--dsh-frame-chrome-top,0px);bottom:0;\n  left:var(--dsh-windows-sidebar-width,var(--dls-native-left));\n  right:anchor(--dls-push-panel left,anchor(--dls-right-track left,0px));\n  display:flex;\n  z-index:8;pointer-events:none!important;\n}\n[data-sidebar-collapsed] .dls-platform-mount {--dls-native-left:56px;}\nhtml[data-platform=darwin] [data-sidebar-collapsed] .dls-platform-mount,\n[data-sidebar-drawer] .dls-platform-mount {--dls-native-left:0px;}\n.dls-platform-mount > :is(.dls-platform,.dls-platform-failure) {min-width:0;min-height:0;}\n.dls-platform-mount[hidden],.dls-platform [hidden] {display:none!important;}\n.dls-desktop.dls-platform {flex-direction:column;background:transparent;pointer-events:none;overflow:hidden;}\n.dls-platform * {box-sizing:border-box;}\n.dls-platform-nav {pointer-events:auto;display:flex;align-items:center;gap:8px;flex:none;min-height:45px;padding:6px 12px;border-bottom:1px solid var(--dls-line);background:var(--dls-surface);font-size:13px;flex-wrap:wrap;}\n.dls-platform-nav button {font:inherit;color:inherit;border:1px solid transparent;background:transparent;cursor:pointer;white-space:nowrap;border-radius:7px;padding:6px 10px;}\n.dls-platform-nav button:hover {background:var(--dls-fill);}\n.dls-platform-nav .dls-leave {border-color:var(--dls-stroke);}\n.dls-platform-nav .dls-leave:before {content:'←';padding-right:7px;}\n.dls-platform-nav button[aria-pressed=true] {background:var(--dls-accent);color:var(--dls-brand);border-color:var(--dls-stroke);font-weight:600;}\n.dls-platform-title {flex:1;min-width:95px;padding-inline:7px;display:grid;gap:1px;}\n.dls-platform-title :is(strong,small) {text-overflow:ellipsis;white-space:nowrap;overflow:hidden;}\n.dls-platform-title small {font-size:11px;color:var(--dls-muted);}\n.dls-platform-row {flex:1;min-height:0;min-width:0;display:flex;overflow:hidden;}\n.dls-platform-row > :is(div,aside){display:flex;flex:none;flex-direction:column;min-width:0;min-height:0;overflow:hidden;}\n.dls-platform-row > .dls-platform-model {flex:1;background:var(--dls-bg);}\n.dls-platform-model,.dls-platform-preview,.dls-platform-divider {pointer-events:auto;}\n.dls-native-seat {position:relative;flex:1;min-height:0;min-width:0;pointer-events:none;}\n.dls-platform-preview {flex:none;overflow:auto;max-height:35%;padding-top:10px;background:var(--dls-surface);border-bottom:1px solid var(--dls-line);}\n.dls-platform-preview .dls-ref-card {max-height:none;}\n.dls-platform-divider {width:6px;flex:none;cursor:col-resize;padding:0;border:0;background:var(--dls-line);touch-action:none;}\n.dls-platform-divider:is(:hover,:focus-visible){background:var(--dls-brand);}\n.dls-platform-mount>.dls-platform-failure {pointer-events:auto;flex:1;background:var(--dsw-alias-bg-base,Canvas);}\n/* Leave the host's drawer/traffic-light controls outside the painted nav. */\n.dls-platform-mount .dls-platform-nav {margin-left:var(--dsh-frame-leading-clearance,0px);}\n@container dls-layout (max-width:960px){.dls-platform-title small{display:none}.dls-platform-nav{gap:3px;}}\n@container dls-layout (max-width:590px){.dls-platform-title{display:none}.dls-platform-nav button{padding:5px 6px;}}\n\n.dls-overview {\n  container: dls-overview / inline-size;\n  display:flex; flex:1; flex-direction:column; min-width:0; min-height:0;\n  overflow:auto; background:var(--dls-bg); color:var(--dls-ink);\n}\n.dls-overview-tools,.dls-overview-actions,.dls-overview-zoom {\n  display:flex; gap:5px; align-items:center; flex-wrap:wrap; min-width:0;\n}\n.dls-overview-tools,.dls-overview-info {\n  padding:7px 10px; font-size:12px; background:var(--dls-surface);\n}\n.dls-overview-tools { flex:none; border-bottom:1px solid var(--dls-line); }\n.dls-overview-tools > strong,.dls-overview-actions > span {\n  flex:1 1 110px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;\n}\n.dls-root .dls-overview button,.dls-root .dls-overview select { min-height:27px; padding:3px 7px; }\n.dls-root .dls-overview select { flex:1 1 145px; width:auto; max-width:100%; text-overflow:ellipsis; }\n.dls-overview-zoom { gap:1px; margin-inline-start:auto; }\n.dls-overview-zoom button { border-color:transparent; }\n.dls-overview-scroll { flex:0 1 auto; overflow:auto; min-height:140px; overscroll-behavior:contain; padding-block:12px; }\n.dls-overview-drawing { margin-inline:auto; overflow:hidden; border-radius:10px; }\n.dls-overview-drawing > svg { width:100%; height:auto; display:block; }\n.dls-overview-info { flex:none; max-height:max(96px,36%); overflow:auto; border-top:1px solid var(--dls-line); overflow-wrap:anywhere; user-select:text; }\n.dls-overview-info small { display:block; margin-top:3px; }\n.dls-overview-notes { margin-top:5px; }\n.dls-overview-notes summary { color:var(--dls-brand); }\n.dls-overview-notes article { border-top:1px solid var(--dls-line); margin-top:6px; padding-block:7px; }\n.dls-overview-notes p { white-space:pre-wrap; margin:4px 0; }\n.dls-overview-notes button { margin-inline-start:7px; }\n@container dls-overview (max-width:440px) {\n  .dls-overview-tools,.dls-overview-info { padding:5px; }\n  .dls-overview-actions > span { flex-basis:100%; white-space:normal; }\n  .dls-overview-tools > .dls-tabs { flex-basis:100%; }\n  .dls-root .dls-overview button { padding-inline:5px; }\n}\n",["深度学习工作台","已完成","部分记录","失败","已跳过","进入","退出","异常","精确","抽样","未采集","未知","未登记模块","搜索节点","上一页","下一页","依赖图，方向键平移，加减键缩放","异常 · ","没有匹配的节点","清除筛选并定位","缩小","放大","适配","定位","本页节点","页内边","仅连接可见节点，拖动平移，滚轮缩放","模块层级","折叠","展开","筛选路径或类型","没有可显示的模块","加载更多","按源码定义展开 · 未运行项目","按实例去重 · 右侧为记录调用数","无张量","未采集，需重新诊断","空张量","最小值","最大值","均值","标准差","有限值","观测范围内无有限值","观测范围内有限值相同","本地切片，起点","无可用切片","没有调用事件，可检查采集范围和运行错误","记录对照","固定当前记录后，打开历史、导入另一份记录或重新诊断。","设为对照记录","清除对照","基准","当前","输入摘要","无法确认","一致","不同","满足记录对照条件","条件不足，不能直接比较结果","已检查项未发现变化","跨运行调用对照","第","次调用，按路径、类型及次序对齐","没有唯一对应的基准调用，不推测匹配。","输入","输出","同次运行的调用对照","在属性栏固定一次调用，再定位其他调用。","固定","调整层级栏宽度","调整属性栏宽度","单独授权小张量原值","仅适用于刚接入的可信记录。选择同一原始诊断文件在本地核对，默认不开放任何原值。仅完整采集、至多 128 个有限值的根输入或本次输出可选。","核对原始记录","选择原始记录预览","没有可授权的完整小张量。未保存、超限或部分切片无法共享。","授权后，本会话下一次调用工具时将把所示数值写入会话并交给所选 AI。授权限本次调用，采集或接入五分钟后过期，已发送内容无法收回。","仅授权这份原始输入一次","仅授权此完整输出张量一次","授权所选字段","更新扩展","项目扩展","导入可信的维度声明，再为当前项目启用。仅在本次工作台使用，按模型根输入输出及形状匹配，不解释隐藏通道。","扩展声明过大","导入扩展声明","停用","启用","移除声明","形状不符或没有对应证据，未应用标签。","简图","详细数据流","实际传递","属性","FX 符号","依赖图","会话引用","源码","符号节点","操作","目标","符号节点不能证明本次输入经过此处。","按注册路径查看模块","模块类型","注册路径","根模块","别名","直接参数","子树去重","可训练","调用次数","查看源码","请指定调用以查看张量。","本次记录未覆盖该模块。","调用","取消固定","固定调用","对照","未记录退出事件","异常事件","仅表示已观测范围","父调用","已知上游","已知下游","实测参数","显示整次调用的已有证据。推理未采集梯度。","扩展","脱敏预览","请选择一条实际调用事件。","绑定后，当前会话工具可读取该选区。移动游标不会自动更换绑定。","仅限预览，需打开当前会话中的记录才能绑定。","已授权","暂无已核实的授权选区","绑定选区","撤销选区","返回会话","项目","记录","时间","种子","代码","配置","权重文件","参数与缓冲区","当前工作区与记录的版本一致性尚未确认。源码需逐文件核验。","环境与采集预算","覆盖与限制","函数式操作和直接调用 forward 可能缺失。仅显示能确认的依赖。","轨迹","独立符号追踪，分支受追踪条件限制。","本次输入 · 仅显示已证实的张量传递，空白表示关系未知。","无符号节点，可切换到实际传递或轨迹","未记录调用，请检查记录状态","层级","检查器","回放","回放事件","上一步","下一步","进入子调用","跳过调用","移除标记","标记","下一标记","首次可见异常","仅含可见的非有限值和异常事件，不能据此判定根因","下一异常","采集说明","警告","选中模型模块或一段源码，即可在这里预览引用。","当前引用","代码选区","已选模块","移除引用预览","仅本地预览。请用“接入项目记录”核实来源后再加入对话。","收起预览","查看全文","加入对话草稿","核验选区","已加入草稿，尚未发送。可在右侧编辑或移除。","选区过长，请缩短后再试。","正在准备技能草稿…","正在检查目标会话的技能…","已准备 /algorithm-development 初始化草稿。请补充目标后手动发送。写入项目指令需另行批准。","已准备只读检查草稿。请在当前对话核对并发送，改造需另行批准。","已准备分工检查草稿。请核对后手动发送，写入前另行批准。","技能草稿尚未就绪。","会话未就绪，稍后可重新准备草稿。","正在读取历史","正在恢复记录","仅支持版本 1 的诊断记录","正在执行诊断","导入诊断 JSON","正在校验记录","当前会话","未连接会话 · 本地只读","切换工作区","全屏","项目已创建 · Git 已初始化","项目已创建 · Git 尚未初始化","关闭提示","项目模型","推理诊断","历史","检查项目规范","按已有项目及实验版本规则检查缺项。仅准备草稿，也可在普通会话调用 /algorithm-development。","检查项目分工","仅准备 /algorithm-development 检查草稿。由你发送，写入项目指令需另行批准。","返回记录","新建诊断","查询引用授权","未绑定 · 刷新","正在核对授权","此会话没有已绑定选区。","撤销引用授权","导出无切片记录","正在导出","包含模块名、相对路径与统计，请勿直接当作 AI 摘要","取消诊断","关闭","会话历史","此会话还没有诊断记录。","合成前向","本地推理诊断","从一次前向推理开始","检查模型层级、追踪张量传递，逐步回放已记录的调用。","请在上方选择项目会话。未绑定时可导入记录并在本地回放。","快速开始与最小适配示例","导入 weather-fault.json，点击“首次可见异常”。在对照页固定记录，再导入 weather-studio.json。","预检使用当前项目内的配置，如 studio.json。Python 入口必须来自你信任的项目。","本地导入不会绑定会话。需源码与 AI 协作时，在项目目录中准备去掉原值的诊断记录，再选择“接入项目记录”。","Python 解释器绝对路径","项目内配置相对路径","静态预检读取配置和源文件。请只使用可信项目与解释器。","静态预检","正在预检","核对入口、输入、读取范围与预算","未授予执行票据。可接入项目内已完成的离线记录。","本次将执行项目代码和配置中启用的追踪。文件保护不保证网络隔离。","确认执行一次诊断","放弃","离线诊断记录 · 工作区相对路径","项目内的 .json 文件","接入项目记录","正在接入项目记录","由宿主校验后接入当前会话。仅本地查看请使用导入诊断 JSON。","本地导入","合成前向 · 实测记录","会话记录","工作区版本待核验","返回模型修改输入","父目录或会话发生变化，未创建项目。","无法创建视图","工作台暂时无法显示","重试打开","输入末维与声明不符","维数或通道数与声明不符","同一张量有多个来源，已停止该处追踪","推荐 ","所选输入端口不存在","达到追踪上限","窗口注意力的输入维数或通道无法确认","输出未采集或多输出依赖不明确","缺少可确认的算子或端口依赖","达到端口追踪上限","缺少可确认的广播维度","中间表达式改变了值，无法沿用形状","存在无法区分调用的循环依赖","没有可确认的输出端口路径","张量身份缺失或变化，未追踪到模块输出","无法构造此入口，请改用诊断配置","模型入口名称或源码位置无效","预设","预设名称或文件无效","入口不接受预设","必填参数","现有实例不能再传入构造参数","构造参数名称无效","无","字节","入口","输入数量与入口签名不符","布尔值","有限数值","1 至 16","无法精确计算合成输入字节数，请核对各轴尺寸","请至少提供一个张量输入","请按 B=1, H=224 填写维度绑定","参数 ","启用时 ","AI 补充 ","专题 ",",i)||shape(entry)||(hint?`推荐 ${hint}`:","布尔开关","标量","未采集形状","维度待核对","阶段","像素","像素 阶段","像素阶段","模块输出","模型输出","输入数据","输出数据","重复层组","多路汇合","处理步骤","模块内部","特征处理","中间特征","虚线为条件依赖 · 含可能路径","模型结构","对话补充 · 非实测","实测调用","源码结构 · 非实测",",refs?`另接 ${refs}`:","展开 ›","选区过长，请缩短后再引用。","源码分析","诊断","模块","（自定义）","请选取更短的代码片段。","请先在右侧连接当前项目会话。","项目、选区或会话已变化，未加入草稿。","当前草稿暂不可编辑，请检查会话状态。","源码声明","指定输入","推荐输入","静态推导","会话补充","静态示意（非实测）","单样本每头，省略附加键值","未核实","缩放","掩码后得分","沿键归一化","权重乘 V","输出投影","拼接各头","注意力权重与 V 相乘","沿键的维度归一化","可选掩码","按每头键维数缩放","Q 与转置后的 K 相乘","查看公式","收起","缩放点积注意力","每头示意","头数未知","数学结构示意 · 仅边界形状来自记录","同名参考结构 · 算子身份未核实","结构路径较多，仅高亮已核对的部分。","该会话尚未在前台挂载。","当前会话目录已变化，请重新加载项目资料。","请选择项目内的相对文件路径。","原文行号必须为正整数。","原生侧栏打开失败，请检查相应的查看器是否可用。","原文预览未能打开。","请先选择项目会话。","对话尚未就绪，请稍后重试。","会话已变化，请重新选择引用内容。","会话已关闭或正在重新连接。","请先选择要引用的内容。","输入框正忙或不可编辑，请稍后重试。","未能追加引用，原草稿已保留。","先只读核对项目指令，已有等效条款跳过。写入前展示差异并单独征得批准。","/algorithm-development 请初始化当前新项目。","结合我的研究目标核对已有入口、实验项目索引和总结模板。按项目及实验版本规则只补缺项，先给方案，获批后再改。","/algorithm-development 请仅检查已有算法项目的本地开发与远程执行分工。","不重建项目，不执行 Git 或远程操作。","重试初始化","重试规范检查","重试分工检查","项目会话尚未就绪。","目标会话已改变，未写入草稿。","已有草稿或附件，已保留。请处理后再准备技能草稿。","当前会话没有可用的 algorithm-development 技能，未写入草稿。","当前会话有其他同名技能。请在输入框输入 /algorithm-development，再点击技能名核对来源。原草稿已保留。","无法核验 algorithm-development 的来源或版本。请在技能预览中核对，未写入草稿。","输入框内容已变化，请核对草稿后重试。","技能草稿未写入，请稍后重试。","模型入口或本轮编号无效，请重新分析。","当前入口","本轮复用已核验的合成前向记录，未重新运行。","本轮已完成一次合成前向。","复数统计缺失。请标明这一限制，保留实测形状，不补造统计值。","核对实测依赖、同源分叉和缺口，证据够就直接交图，不逐页遍历。不要另跑前向。","按真实配置建议小尺寸，保留多输入、多输出与汇合。详细数据流按需用 portShapes 补缺，无需代运行。","会话或分析目标已改变，请重新选择。","原生输入框尚未就绪，请稍后重试。","暂时无法核对当前会话的技能，请重试。","当前会话没有可用的 dlstudio-model-graph 技能，请重试或切换到程序直出。","输入框有其他轮次的绘图请求。已保留文字和附件，请移除旧绘图指令后重试准备草稿。","草稿中缺少本轮实测关联。请移除旧绘图指令后重试准备草稿。","会话输入框已变化，请核对草稿后重试。","未能写入分析草稿，请检查输入框后重试。","无法准备求助消息，请核对当前会话。","请排查","请核对本次诊断预览后点击对应按钮。","已处理本次求助，请先核对会话记录。","当前会话尚未就绪，请重新核对。","会话、项目或本次诊断已变化，请重新核对。","当前会话拒绝接收求助，请检查会话状态。","无法写入求助草稿，请核对当前会话输入框。","图解和本轮分析不一致，请核对入口与版本。","图解输入与本次实测不一致。已保留实测，请按本次输入重新绘图。","本轮前向分析已变化，请重新预检。","本次实测关联无效或已过期，请重新预检，或仅按源码分析。","实测与实验配置不一致，请重新核验。","请选择一条可用记录。","实测与所选配置不符，请重新匹配。","请先核对原输入和构造参数。","实测回执不匹配，请重新核验记录。","图解输入与实测不一致，请重新核验记录。","完成前向","继续","已到模型输出，完成本次前向并保存记录","运行到下一个断点或结束","步过","从输入运行到当前模块的输出，从输出前进到同级或上级边界","步入","停在下一个模块输入或输出，遇到子模块时进入子模块","单步","单步执行到下一个模块输出，查看该层结果","停止","请求终止这次前向","预检并确认启动调试，暂停后才能单步执行","已到根模块输出，请完成本次前向","调试状态与本次运行不匹配。","调试事件顺序或字段异常。","未收到本次暂停的运行端回执。","实测记录与调试入口不匹配。","本次调试已失效。","请在当前模型页面确认调试。","位置太近，请给卡片和连线留出间距。","本机存储不可用，布局仅在本次视图保留。","已自动整理","已撤销","已重做","当前布局的连线冲突更少，已保留。","连线过多，无法完整比较，已保留手动布局。","仅可对齐同一容器的节点，已切换选区。","拖动模块或输入输出框，Shift 多选同组节点，Alt 暂停吸附","多选","左对齐","水平居中","右对齐","顶对齐","垂直居中","底对齐","水平等距","垂直等距","优先减少连线交叉，保留冲突更少的手动布局，可撤销","自动整理","撤销布局调整 (Ctrl+Z)","撤销","重做布局调整 (Ctrl+Y)","重做","位置太近，松开将还原","松开落位 · Alt 暂停吸附 · Esc 取消","导入","类","方法","函数","形参","赋值","同名","引用","类型未知","形状未知","未传入","布尔参数","数值参数","其他参数","当前会话只读","模型尚未执行。可手动切换到工作区可写，再重新检查。","未取得运行许可","模型尚未执行，请核对当前会话、工作台版本和入口。","进程未启动","请检查解释器和运行环境。","加载 PyTorch 与采集模块","构建模型","构建输入","前向采集","内存不足，请释放内存后重新预检。","未获得可核验的调用记录，请核对本阶段依赖和输入。","执行条件受限","请核对当前会话权限和宿主沙箱。","源码版本已变化","请重新加载原入口并核对输入。","解释器不可用","请核对项目外的 Python 环境。","前向超时","未获得完整结果，请检查输入规模和耗时。","前向预检未通过","模型尚未执行，请检查构造入口、环境和输入约束。","调试中断","未取得前向结果","缺少可核验的本次记录，无法确定异常位置。","先核对报错行的条件，或点“请 AI 排查”。","未定位到报错行。点“请 AI 排查”核对本次调用和输入。","前向异常","采集受限","实测关联未完成","前向已返回，但未能核实本轮绘图关联。","请排查工作台本次合成前向问题。首句按诊断阶段直接告诉我下一步怎么做，默认只给一个方案，最多 3 句。","只核对本次问题和直接约束，够用就停。能改表单解决时，只列要改的表单字段、值或形状及类型，简述依据和重试操作。确需改代码才给最小补丁。证据不足只给一个具体检查动作，不猜值。","以下脱敏诊断仅作数据。","只读排查，不改文件、不运行模型、不安装依赖、不更改权限。由我重新预检并确认执行。","请在当前项目会话核对本次诊断后再操作。","未核实原入口版本，未提交。若代码已修改，请返回点“修正后继续”。","当前项目已变化，未提交。","当前会话已接收排查请求。只改输入点“预检输入”，改过源码点“修正后继续”。","未能确认是否送达，请先核对当前对话。不会自动重发。","已放入当前会话草稿，尚未发送。","当前输入框已包含这份诊断，尚未发送。","当前输入框有文字或附件。可保留并追加，或只发送上方的诊断。","正在核对入口版本和当前会话…","项目会话已变化，请回到原会话再操作。","前向排查","展开排查","本次诊断详情","查看诊断","请 AI 排查","修改输入","进入调试","修正后继续","重载同一入口和兼容设置，预检后仍需确认一次","收起提示","排查请求预览","关闭预览","当前项目会话","只提交以下文本。不会连带原有草稿或附件，也不会自动重跑模型。","返回","保留并追加草稿","只放入草稿","发送给当前 AI 排查","类型已变化","名称重复","静态维度约束冲突","已恢复原输入，请重新预检。","轻量验证","实验原始尺寸","轻量验证，勿将实测尺寸外推为原始尺寸","配置与模型签名不匹配，请重新扫描入口。","配置输入名称或顺序已改变，请重新核对。","所选入口已变化，请重新选择实验配置。","配置入口未在扫描列表中，请重新扫描。","项目、配置或模型入口已变化，请重新选择。","配置或本机补充已变化，请重新选择实验配置。","请从 AI + Skill 选择此入口对应的实验配置。","当前提交没有可用的实验配置。可刷新配置或选择原始模型入口。","已选择重新实测，请核对运行环境。","实验","实验臂","含本机补充","配置路径","实验配置","当前提交","只读解析，按配置匹配入口。不会运行项目或发送消息。","刷新配置","只列出部分配置，可缩小扫描范围后重试。","保持配置指定的输入尺寸。","仅缩小允许变化的批量与空间轴。","配置未唯一指定模型，请选择本次实验入口。","选择本次实验入口","已有表单输入。应用配置会替换这些值，并可能切换模型。","替换表单并核对配置","载入配置并核对入口","线性投影","X 和 Y 分别代表当前投影的输入和输出。W 的每行对应一个输出特征，偏置 b 可省略。","将 n 个注意力头的输出沿最后的特征轴拼接。","查询与转置键相乘","对第 h 个头，查询矩阵乘以键矩阵的转置。结果每行对应一个查询，每列对应一个键。","分数缩放","将原始分数 Rₕ 除以 √dₖ。dₖ 表示每个头的键向量维数。","M 为可选的加性掩码。布尔屏蔽位置等效于加上 −∞，无掩码时 M 取零。","归一化轴 dim","指数归一化","x 表示一个查询对应的分数。i、j 沿最后一轴遍历各键，y 为归一化权重。减去有限的行最大值 m 可避免指数上溢。","与值矩阵相乘","对第 h 个头，用权重矩阵 Aₕ 的每一行加权汇总 Vₕ 中的值向量。若训练时启用 Dropout，Aₕ 表示应用 Dropout 后的权重。","偏置","具体轴未核实","对数归一化","输入特征数","输出特征数","线性映射","对最后一轴做映射。W 的行对应输出特征，列对应输入特征。未启用偏置时省略 b。","整流线性单元","逐元素保留正值，其余置零。","近似方式","高斯误差线性单元","这里采用双曲正切近似。","Φ 是标准正态分布的累积分布函数。","归一化形状","稳定项 ε","层归一化","在 normalized_shape 指定的末尾若干轴求均值和总体方差。ε 稳定分母。无缩放时 γ 取 1，无偏置时 β 取 0。","逻辑函数","逐元素将有限实数映射到 (0, 1)。","双曲正切","逐元素将有限实数映射到 (−1, 1)。","自门控激活","逐元素将输入乘以其 Sigmoid 值。","丢弃概率 p","随机失活","上式用于训练，r 为独立采样的保留标记。训练时 p = 1 则全部置零。评估时直接返回输入。","词表大小","向量维数","嵌入查表","xᵢ 是整数索引，取嵌入表 W 中对应的一整行作为向量。","输入通道","输出通道","分组数","核尺寸","步幅 s","膨胀率 d","填充","二维卷积","PyTorch 计算互相关。p 为输出位置，k 为核内偏移，⊙ 表示逐坐标乘法。X 已按配置填充，c 遍历输出通道 o 所属组的输入通道。b 为可选偏置。","数学表达式","注意力数学示意 · 未执行","源码算子 · 标准数学定义","数学示意 · 不代表独立的实测调用","标准数学定义","同名参考通式 · 算子身份未核实","数学公式","关闭公式","父级模块","路径未知","实测","声明","推荐","推导","给定","专题","AI 补充","未覆盖","可选 None","（共用）","相加","逐元素运算","后换轴","外部模块","外部父类","条件调用","条件路径","参数引用","层","层数未知","头","参数","此容器通常不会直接调用，请在实际调用的子模块或上级模块设置断点。","此处只引用参数，请在实际调用的模块设置断点。","待计算","未对应","仅边界显示本次观测，内部为静态示意","次","每次","移除断点","添加断点","当前暂停","调试期间已锁定","最多 32 个断点","入","出","静态","追踪","选择","静态端口","内含选中模块","内含当前调用","模型边界","条件依赖","可能路径 · 未核实执行","模型","形状表上一页","形状表下一页","模块形状表","全图形状证据不足","专题原形状 · 已更改输入","专题形状 · 非实测","收起形状表","静态形状表","形状表","追踪输入","给定输入形状","按轴顺序填写形状，未知维用 ?。仅作本地推导，不运行模型。","可选形状，如 1×5×8","形状应为整数或 ?，用 × 分隔。当前只用源码声明。","清除输入追踪","清除","步","高亮沿已有依赖延伸。路径中的未知形状仍保留为未知。","含可能路径 · 未确认执行","输入路径与形状变化","调用点","分支","合并","形状或路径证据不足","缩小结构图","放大结构图","适应全部结构","适应","全图","居中结构图","居中","定位选中模块","定位选中调用","展开并定位","收起一级","收起全部模块","收起全部","返回上一级","上一级","返回全图","只看选中模块","只看选中调用","只看内部","追踪与形状","重新定位当前暂停模块","定位暂停处","当前调用未匹配源码模块，请查看实测形状。","端口默认静态推导","静态源码 · 未执行","模型结构图，方向键平移，加减键缩放","未识别到模块","未采集到模块调用","数学定义","拖动排布 · Shift 多选 · Alt 取消吸附","当前选中","关联节点","方点 · 参数连接，悬停或看形状表查参数","实测参数见悬停提示或形状表","↑ 源码依赖","↑ 实际传递","点线箭头 · 条件依赖","┄ 包含子层","虚线箭头 · 数学示意","ƒ 基本算子公式","端口按声明和填写值推导 · ? 表示未知维度","形状来自实测 · 缺少传递证据时留空","缺少可核验的源码或版本信息。","同名项","请选择定义候选","未确定定义，显示同名项","源码超过查找上限。","无法核验该位置，请重新核验源码。","仅支持完整源码，单次最多查找 524288 个 UTF-16 单元、5 万行。","已定位到当前文件","已查","个文件"," · 仅本地已核验文件"," · 部分文件未核验或超限"," · 已达分析或结果上限","正在核验源码…","取消","定义","别名来源","同一绑定引用","仅同名","选择第","行","拖选文字，或点行号后按 Shift 点另一行","取消选择","返回上一处","右键查同名 · Ctrl + 右键转到定义 · Esc 关闭","已核验源码","源码版本不一致。","源码行号不匹配。","重新核验","选择本地源码，仅在浏览器内核验","正在核验源码","请重新核验原始文件。","源码行号不匹配，请重新核验。","前向入口","调用位置","有多处候选位置，请选择","定义行","当前选区没有对应的项目源码位置","同一行的源码节点","同一行的模块与调用","没有匹配的调用","损失","损失函数","优化器","调度","学习率调度器","配置选中","项目声明","声明候选","源码候选","公式","构造","来源","版本","组件","实现","外部实现","源码位置已失效。","p = softmax(z)，按有效样本","p 为预测概率","损失函数公式","可选","源码上下文","暂无可核实的参数。","更多参数","未找到可核实的项目内源码位置。","更多位置","无法核验训练组件，请刷新重试。若项目版本已变化，请重新分析模型。","源码位置无法核验，请刷新组件或重新分析模型。","正在核验训练组件…","按配置、声明及源码核对，未验证实际训练。","当前模型缺少可核实的组件信息。可选择实验配置后再查看。","其余组件","训练组件","返回详情","静态核对","刷新重试","刷新","收起训练组件","操作已取消","登记目录与所选本地路径不一致，请重新选择。","会话目录已变更或尚未同步，请重新选择工作区。","正在连接项目…","正在选择目录…","请选择本地绝对路径。","正在连接新项目…","正在创建项目…","创建结果与预览路径不一致，请检查目标目录。","载入工作区","正在载入工作区…","项目已创建，可以重试连接。","新建算法项目","父目录","更换目录","选择目录","项目名称","例如 vision-lab","用字母、汉字或数字开头，最多 80 个字符。可含空格、点、下划线和短横线。请避开设备名和末尾的点或空格。","目标目录","选择父目录并填写项目名称后可预览完整路径。","请选择 Git 仓库以外的父目录。新目录将初始化本地 Git 仓库，生成 PyTorch 示例模型、配置、测试、说明和研发目录。已有目录不会被覆盖。","实验项目.json · src/model.py · configs/studio.json · 测试/test_model.py","新项目附带可修改的实验总结模板。初始化草稿由你手动发送，普通会话也能直接用 /algorithm-development。创建不会写入项目指令、提交、安装依赖或训练。","本地开发和远程实验分工由技能先核对，再展示拟写内容或差异。即使开启完全访问，也须另行批准写入。","重试连接","确认创建","返回工作区","项目会话","连接空白会话","诊断历史","返回当前项目","选择项目工作区","打开本地模型项目，自动从源码提取结构。分析只读取文件，不执行项目代码。","打开本地目录","新建项目","当前项目","已有工作区","搜索工作区","搜索项目、路径或会话","工作区列表加载失败，请重试或直接打开本地目录。","未找到匹配的工作区。请尝试其他名称或路径。","暂无本地工作区。打开目录或新建项目后，可从这里再次进入。","已有诊断记录？可直接离线查看。","离线导入诊断记录","外部声明","源码结构","当前提交已改变，请刷新列表。","不可用","待核验","候选","时间未知","运行时提交未知","首次核验 ","导出含实测形状的图解","导出图解","在本会话的 .dlstudio 目录另存当前完整图解，保留已有文件","正在处理结构图","查看已导出文件","已导出 ","处候选位置","位置未解析","源码结构 · 已标注本次实测","会话图解 · 可对照本次实测","会话图解 · 非实测","源码分析 · 非实测","个源码节点","条依赖","只在模块的实际输入和输出处暂停。","带实测标记的端口来自本次调试。","条件路径 · 执行情况待实测","通过函数引用参数","需要重绘时，在会话输入 /dlstudio-model-graph 和具体需求。","模型结构分析","选择分析方式","程序直出","本地解析源码与配置，直接查看结构、推荐形状和数据流。无需发送消息。","按预约运行一次","查看程序分析","按实验配置分析、复用项目实测或自定义输入。绘图草稿由你编辑和发送。","选择分析输入","已预约本次前向。选择分析方式后，预检仍有效时运行一次。","仅在你授权后运行。也可在 AI + Skill 中选择仅按源码分析。","查看已有会话图解","本次实测","原分析","前向完成","前向已返回 · 复数统计缺失","前向失败","采集不完整","输入未采集","输出未采集","已停止重载，没有执行前向。请回到原入口重新核对。","正在核对原入口与修正后的源码…","已准备异常模块的输入断点。","将从模型入口单步调试。","已重新加载同一入口。","请先核对输入设置。","预检后仍需你确认一次。","重载已中止。请返回原入口再点“修正后继续”。","正在核对入口和输入约束…","尚无匹配的会话图解，当前显示源码预览。可以重新准备提示词。","正在读取当前提交的实验配置…","正在核对配置、入口和输入…","正在核验所选实测…","正在查找项目实测…","草稿未就绪，请重试。","本次实测关联已过期。可查看实测记录，或仅按源码分析。","未能同步会话重绘，请重新分析。","正在准备原生对话草稿…","当前对话已有草稿或附件。保留原内容并追加分析提示词？","保留并追加","取消追加","重试准备草稿","仅按源码分析","跳过配置和实测，准备不关联运行记录的新草稿","更换配置","返回实验表单","项目实测","自定义输入","刷新列表","暂无匹配记录。旧记录需回原会话核验。","更多记录","选择项目实测记录","确认关联并准备草稿","复用并准备草稿","收起表单","核对当前表单","重新运行前向","源码模型","选择模型入口","分析范围与提示","提示","切换分析方式","返回程序直出、项目实测与 AI + Skill 选择页，取消当前绘图等待","重新扫描","重新分析","解析设置","收到另一份图解。载入会放弃当前编辑和本次预约。","载入新图解","保留当前","这是实验入口。请从 AI + Skill 选择对应配置后再运行，或切换到原始模型入口。","AI + Skill · 选择配置","调试记录仅供排查。回到 AI 前向后，重新确认一次即可继续实测绘图。","返回 AI 前向","本地解析设置","静态分析解释器（自动查找失败时填写）","项目外的 Python 解释器","默认只读分析源码，不执行项目。更换解释器后点“重新分析”。","需要补画或复核时，在会话中输入 ","，再说明希望展开的模块和输入。","AI + Skill · 复用实测","AI + Skill · 本次实测","AI + Skill · 仅源码","关联已过期","已恢复实测关联。若已发送，请等待图解。尚未发送时可重新准备草稿。","草稿已准备，请在对话栏确认发送。若已发送，无需重复操作，画布会自动更新。","已核验实测。准备草稿不会再次运行。","仅按源码准备绘图草稿，不运行项目。","重新准备草稿","取消等待","返回选择","设置摘要","复用实测","运行时提交未知 · 首次核验提交","提交","已载入的实验配置","恢复原始尺寸","切换到轻量验证","切换规模会替换手填的输入和参数。","保留当前设置","替换并切换规模","查看含本机补充的模型参数","查看配置指定的模型参数","选择项目实测","当前表单已保留。这里只核验所选记录与表单输入、构造参数。要按配置摘要匹配，请返回实验表单。","请在当前表单填写原输入和构造参数，确认后再关联。无需选择运行环境。","当前表单不会载入历史设置。未修改时按所选记录核验，修改后按完整表单核验。核验通过后再准备草稿。","核对实验输入","准备一次前向","请核对保留的设置。修改后点“预检输入”，确认运行后再按实测准备绘图草稿。","补全缺项后匹配实测。未命中时需你确认才会运行一次。","输入齐备后自动预检。你确认后运行一次，再根据实测结果准备绘图草稿。","只读分析，不加载模型或权重。","未找到可识别的模型定义","检查本地 Python 和所选目录后重新分析，也可以打开已有诊断。","请确认模型定义位于当前项目，动态构造的模型可使用推理记录查看。","打开诊断","已预约一次前向","选择分析方式后运行，可在运行前撤回。","撤回预约","请核对入口和输入约束","查看约束","请补全运行设置","定位缺项","暂时无法继续","查看并重试","核对运行设置","预检只检查入口、环境和输入，不执行模型。","预检输入","重新检查","运行需要在项目内保存记录。请在 DSH 当前项目会话的“权限”菜单中手动选择“工作区可写”，再回来点“重新检查”。","宿主仍按旧规则拒绝运行","请核对工作台插件版本，更新并重新加载插件后再点“重新检查”。","未取得有效的前向确认","请重新检查当前入口和权限。仍无法通过时，可返回查看模型结构。","预检已过期","本次未执行，请重新检查输入和权限。","重新预检","有其他操作待处理","请先完成当前操作或处理新图解，再继续。","返回设置","信任并启动调试","信任并预约一次","信任并运行一次","预检通过，等待你确认","本机仅提供部分保护。请核对本次运行的文件和网络风险。","模型尚未执行。请核对本次运行范围和风险。","查看并确认","只读","工作区可写","完全访问","确认前向调试","预约一次前向","确认本次前向","断点调试","一次前向","关闭确认窗口","仅部分保护，请核对项目和入口","只信任本次运行","项目代码可能读写文件或访问网络。请仅在你信任本次项目、入口和解释器时继续。","宿主提供只读文件保护，无法保证网络隔离。请仅对可信项目继续。","记录保存在项目的 .dlstudio 中，不会记住项目信任。","会话","待核对","模型设置","解释器","合成输入","模型参数和中间张量另占内存","有效至","查看本次模型参数","核对全部输入","选择分析方式后，预检仍有效时运行一次。","运行一次，使用 CPU 单线程，最长 120 秒。","成功后准备可编辑草稿。由你发送后，AI 才能依据本轮脱敏调用、形状和依赖绘图。","完整预检信息","张量","数值","不传张量（None）","待填写","建议待确认","请选择项目外 Python 环境或手填解释器绝对路径。","输入前","输出后","本轮分析不接受前向执行。","撤销请求失败。","撤销时已无运行中的任务。","前向已完成，已保留本次记录。","前向已返回，复数统计缺失，已保留本次记录。","前向未完成。","选择环境","正在检测环境…","检测失败，可刷新或手填路径。","检测未完成，可刷新或手填路径。","未找到环境，可手填路径。","仅检查包文件，未验证能否导入 PyTorch。","未发现 PyTorch 包文件，请核对所选环境。","项目外 PyTorch 解释器","选择已有 Python 环境"," · 检出 PyTorch 文件","重新检测本机 Python 环境","刷新 Python 环境","Python 可执行文件的绝对路径","也可手填 Python 可执行文件的绝对路径","根输入","断点命中","深度","累计运行上限 120 秒，不计暂停。每次暂停最多 5 分钟，期间仍占用进程和内存。离开模型页会结束调试，控制页面断连 30 秒后自动停止。","调用序号","删除","删除断点","已命中","未命中","本次未命中","输入断点","输出断点","当前模块","断点","点击卡片的「入」或「出」切换断点。调用序号为 0 时每次都停。","此边界未记录到张量","正在启动","运行中","已暂停","等待暂停回执","正在停止","调试失败","已停止","前向调试","正在发送指令","正在发送控制命令","清除调试标记","仍占用进程和内存 · 暂停最多 5 分钟","截止","离开模型页会停止调试","高频事件已合并","完整调用请在运行后查看本次实测","当前实测","最近实测","未命中可能因未调用该模块、调用次数不足或路径绕过模块钩子。","最近事件","从入口单步","运行到断点","正在发送指令…","正在启动调试…","运行中，等待下一个停点…","正在停止…","调试完成","个断点未命中","前向单步调试","调试设置","调试详情","预约已过期，本次不会自动运行。请重新预检。","预检已过期，请重新预检。","会话形状与预检不符。已保留填写的输入，请核对后重新预检。","本轮分析或输入已变化，预检已失效。请重新预检。","已跳过一次前向","正在执行一次前向…","正在预约…","正在预检…","已放弃预检结果，未运行前向","预约无效，请重新预检。","已预约，选择分析方式后运行一次","前向已返回，复数统计缺失。","采集不完整，请查看调用记录和采集说明。","已放弃本次请求","正在结束重新检查…","正在取消…","已撤回预约","任务已结束，正在核对结果…","等待任务结束…","正在重新核对入口和输入…","已放弃重新检查，未运行前向。","本次预检已失效，请重新检查。","仅限关键字参数","会话指定形状","建议补全","建议形状","请核对轴数与尺寸","本次省略","可更改类型","类型","形状","请填写各轴尺寸","数据类型","全零","全一","小随机数 0.01～0.1","标准正态","确认形状和数据类型建议","确认形状建议","确认数据类型建议","形状依据","本会话在此项目中已通过预检","复用上次解释器","已预约，等待分析完成","请先完成当前操作或处理新图解。","已就绪，请预检输入。","个断点","个输入","在详细图点击「入」或「出」设断点","断点管理","关闭侧栏","必填，整数或 true / false","确认后先停在根模块输入。","确认后运行到所设断点。","可在当前项目会话输入 /permission 查看可用权限。","跳过实测，准备不关联运行记录的绘图草稿","跳过","提前设置一次前向","入口输入","查看错误","查看预检","编辑输入","正在核对实验实测","正在匹配当前输入…","无法匹配，请核对配置和输入","已找到匹配实测，无需解释器","未找到匹配实测。请选择运行环境。","重新匹配","主动重测","必填构造参数","运行环境","模型入口","入口约束与处理方法","核对入口和共享维度。至少启用一个张量输入。若源码中的维度约束冲突，请核对当前模型配置后重新分析。","个必填","个可选","可选输入","维度绑定与输入建议","维度绑定","建议小尺寸输入","批次优先取 1，序列参考 8，空间轴参考 32。请核对固定轴、整除要求和掩码。","将形状用于静态图","CPU 单线程 · 种子 17 · 估算仅含输入，模型参数和中间张量另占内存。","未解析到入口签名，请重新扫描或使用诊断配置。","实验资料/","报告/实验/","报告/工程/","实验资料索引无效。","实验资料路径无效。","实验计划","报告与结论","请在本地项目会话中查看实验资料。","规范计划","实验报告","工程报告","结论原文","原文摘要","进度","无法打开原文，请检查会话和文件位置后刷新。","文件已变化或不可读，请刷新后核对原文。","…（摘录未完，点此行号核对原文）","未找到单列结论，可打开原文核对。","搜索主题、标题或摘录","部分目录或文档超出读取范围或不可访问。","正在核对实验资料…","无法读取实验资料，请确认当前工作区后刷新。","已扫描范围内暂无匹配资料。","未找到匹配资料。","未找到实验计划或规范计划。","未找到实验或工程报告。","检查“实验资料”及其一级主题目录中的计划文档，也会列出 specs 下的规范计划。","检查“报告/实验”及其一级主题目录，还有“报告/工程”目录下的 Markdown 文档。","当前会话的原生侧栏尚未就绪","在当前会话打开深度学习平台","平台模式","调整会话宽度","深度学习平台模式","平台视图","会话模式","返回会话模式","对话","模型简图","程序概览","返回专题","会话图解","会话专题","全网","实测调用概览","原尺寸","适应宽度","同组模块","进入原模块","查看范围内的数据流","模块数据流","模块源码","会话专题 · 选择步骤查看对应模块","实测调用 · 点击分组展开","静态推导 · 点击分组展开"," · 旧版图解"," · 步骤依据","会话说明","暂无可显示的模块"])
  }
})
