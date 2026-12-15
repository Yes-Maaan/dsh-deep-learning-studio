import { createHash } from 'node:crypto'
import { parseExperiment } from './experiment-parser.js'
import { gitConfiguration } from './inspect-project.js'
import { projectStamp } from './project-index.js'
import { check, hash, Notice, readLocal, relative } from './storage.js'

const maxFiles = 128
const maxBytes = 256 * 1024
const maxPreviews = 24
const previewBytes = 1024 * 1024
const unavailable = '请选择当前提交内的实验配置，或刷新列表后重试。'
const changed = '配置含未提交改动或与当前提交不一致，请核对暂存区和工作副本后重试。'
const invalid = '配置必须是有效的 UTF-8 文本，请检查编码和内容。'
const excluded = /(?:^|[._ -])(?:data(?:sets?)?|raw|outputs?|build|dist|target|node_modules|vendor|venv|cache|runs?|logs?|results?|artifacts?|checkpoints?|weights?|secrets?|credentials?|tokens?|keys?|passwords?|auth|private|env|local|certs?|kubeconfig|service[-_ ]?account|api[-_ ]?key|access[-_ ]?key|package(?:-lock)?|tsconfig|pyproject|composer|metrics|manifest)(?:[._ -]|$)|数据集|原始数据|产物|输出|日志|结果|密钥|密码|凭据|令牌|机密/i
const evidence = /(?:^|[._ -])(?:archives?|history|frozen|freeze|checks?|deployments?|deploy|receipts?|reports?|records?|index(?:es)?|manifests?|traces?|snapshots?|scores?|summaries|summary|ckpt|predictions?|proofs?|passwd|cookies?|sensitive)(?:[._ -]|$)|冻结|归档|历史|部署|回执|记录|指标|清单|索引|报告|数据资料|检查点|权重|预测结果|凭证|口令/i
const evidenceDir = /^(?:validation|verification|hardware|evaluations?|eval)$|硬件|验证|运行|评价|评估/i
const evidenceFile = /^(?:validation|verification|hardware|evaluations?|eval|硬件|验证|运行|评价|评估)\./i
const directory = /^(?:configs?|实验配置|配置)$/i
const example = /^(?:examples?|samples?|demos?|示例)$/i
const plan = /^(?:(?:实验)?计划(?:配置)?|模型(?:配置)?|plan|experiment[-_ ]plan)(?:[._ -]|$)/i
const studio = /^(?:dlstudio|studio)(?:[._ -]|$)/i
const common = /^(?:configs?|experiments?|train(?:ing)?|model|params|hparams|hyperparameters|baseline|default|配置|实验配置)(?:[._ -]|$)|[._ -](?:config|studio|dlstudio)$/i

function priority(file) {
  if (typeof file !== 'string' || file.length > 256 || /[\\\x7f-\x9f\u2028-\u202e\u2066-\u2069\ufffd]/.test(file) ||
      !/\.(?:json|toml|ya?ml)$/i.test(file)) return 0
  const parts = file.split('/')
  if (parts.length > 12 || parts.some(part => /^[. ]/.test(part) || evidence.test(part))) return 0
  try { relative(file, '') } catch { return 0 }
  const leaf = parts.pop()
  if (parts.some(part => excluded.test(part) || evidenceDir.test(part)) || evidenceFile.test(leaf)) return 0
  if (excluded.test(leaf) && !(/^local\.json$/i.test(leaf) && directory.test(parts.at(-1)))) return 0
  const name = leaf.replace(/\.[^.]+$/, '')
  const explicit = studio.test(name) || /[._ -](?:dlstudio|studio)$/i.test(name)
  const materials = parts.lastIndexOf('实验资料')
  const config = parts.findIndex((part, i) => i > materials && directory.test(part))
  if (materials >= 0) return config >= 0 || explicit || plan.test(name) || common.test(name) ? 2 : 0
  if (config >= 0 && parts.some(part => example.test(part))) return 1
  if (config === 0) return 5
  if (config > 0) return 4
  if (!parts.length && (explicit || common.test(name))) return 3
  if (explicit) return 1
  return parts.some(part => /^(?:experiments?|实验)$/i.test(part)) ? 2 : 0
}

export function experimentMeta(doc) {
  check(doc && typeof doc === 'object' && !Array.isArray(doc), '实验配置顶层须为对象。')
  const meta = {}
  for (const [key, label] of [['experiment_id', 'experimentId'], ['arm_id', 'armId'], ['profile', 'profile']]) {
    if (!Object.hasOwn(doc, key)) continue
    const value = doc[key]
    check(typeof value === 'string' && /^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,95}$/u.test(value),
      `请核对 ${key}，仅支持 1 至 96 位简短标识。`)
    meta[label] = value
  }
  return meta
}

async function verified(ctx, binding, signal, action, start) {
  const limited = AbortSignal.any([signal, AbortSignal.timeout(15000)])
  try {
    // Only the caller's opening check can be shared. Always sample again after all reads.
    start ??= await projectStamp(ctx, binding, limited)
    const git = options => gitConfiguration(ctx, binding, limited, { ...options, head: start.head })
    const value = await action(git)
    const end = await projectStamp(ctx, binding, limited)
    check(start.head === end.head && start.workspace === end.workspace, '项目或提交已变化，请刷新配置列表。')
    return { head: start.head, ...value }
  } catch (error) {
    signal.throwIfAborted()
    check(!limited.aborted, '配置核验超时，请缩小项目范围后重试。')
    throw error instanceof Notice ? error : new Notice(unavailable)
  }
}

function *entries(text) {
  check(!text || text.endsWith('\0'), unavailable)
  for (let start = 0; start < text.length;) {
    const end = text.indexOf('\0', start)
    const row = text.slice(start, end)
    start = end + 1
    const match = /^(\d{6}) (blob|commit) ([a-f0-9]{40}|[a-f0-9]{64}) +(-|\d+)\t/.exec(row)
    check(match, unavailable)
    const [, mode, type, blob, size] = match
    const file = row.slice(match[0].length)
    const rank = priority(file)
    if (!rank) continue
    const reason = type !== 'blob' || !/^100(?:644|755)$/.test(mode) ? '只支持普通配置文件，请避开链接和子模块。' :
      !(Number(size) <= maxBytes) ? '配置超过 256 KiB，请使用较小的配置。' : ''
    yield { file, rank, reason, blob, mode }
  }
}

export function experimentFiles(ctx, binding, signal) {
  return verified(ctx, binding, signal, async git => {
    const groups = Array.from({ length: 6 }, () => [])
    let total = 0
    for (const { file, rank, reason, blob } of entries(await git({}))) {
      total++
      if (groups[rank].length < maxFiles) groups[rank].push({ file, reason, blob })
    }
    const files = []
    let remaining = previewBytes, previews = 0
    for (const { file, reason, blob } of groups.reverse().flat().slice(0, maxFiles)) {
      const row = reason ? { file, reason } : { file }
      files.push(row)
      if (reason || previews >= maxPreviews || remaining < maxBytes) continue
      signal.throwIfAborted()
      binding.guard()
      previews++
      try {
        const data = await readCopy(binding.root, file)
        remaining -= data.length
        const text = await checkedText(data, blob)
        Object.assign(row, experimentMeta(parseExperiment(file, text)))
      } catch (error) {
        row.reason = error instanceof Notice ? error.message : unavailable
      }
    }
    return { files, partial: total > maxFiles }
  })
}

function matches(blob, data) {
  const hash = createHash(blob.length === 40 ? 'sha1' : 'sha256')
  return hash.update(`blob ${data.length}\0`).update(data).digest('hex') === blob
}

async function readCopy(root, file) {
  try { return await readLocal(root, file, maxBytes) } catch {
    throw new Notice('无法读取配置，请排查未提交的删除、链接、读取权限或超过 256 KiB 的文件。')
  }
}

async function checkedText(data, blob, git) {
  let raw
  try { raw = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(data) } catch { throw new Notice(invalid) }
  check(!raw.includes('\0'), invalid)
  const normalized = raw.replaceAll('\r\n', '\n')
  // Only a selected file may fetch a blob to check mixed line endings.
  if (!matches(blob, data) && !matches(blob, Buffer.from(normalized)) &&
      !matches(blob, Buffer.from(normalized.replaceAll('\n', '\r\n')))) {
    check(git, changed)
    const source = await git({ blob })
    check(matches(blob, Buffer.from(source)) && source.replaceAll('\r\n', '\n') === normalized, changed)
  }
  return normalized.replace(/^\uFEFF/, '')
}

export async function readExperimentFile(ctx, binding, file, signal, start, mapSource) {
  check(priority(file), unavailable)
  return verified(ctx, binding, signal, async git => {
    const [tree, index] = await Promise.all([git({ file }), git({ file, index: true })])
    const row = [...entries(tree)].find(item => item.file === file)
    check(row, unavailable)
    check(!row.reason, row.reason)
    const { mode, blob } = row
    check(index === `${mode} ${blob} 0\t${file}\0`, changed)
    binding.guard()
    const text = await checkedText(await readCopy(binding.root, file), blob, git)
    const source = { file, digest: hash(text), text }
    return mapSource ? mapSource(binding, source) : source
  }, start)
}

// The component index belongs to the same checkout, but must not become a
// selectable experiment or be passed to the model factory.
export async function checkTrainingIndex(ctx, binding, signal, head, data) {
  const file = '实验项目.json'
  const git = options => gitConfiguration(ctx, binding, signal, { head, file, ...options })
  const row = /^(100644|100755) blob ([a-f0-9]{40}|[a-f0-9]{64}) +\d+\t实验项目\.json\0$/u.exec(await git({}))
  check(row && await git({ index: true }) === `${row[1]} ${row[2]} 0\t${file}\0`, changed)
  await checkedText(data, row[2], git)
  binding.guard()
}
