import { createHash } from 'node:crypto'
import { gitConfiguration } from './inspect-project.js'
import { projectStamp } from './project-index.js'
import { check, hash, Notice, readLocal, relative } from './storage.js'

const maxFiles = 128
const maxBytes = 256 * 1024
const unavailable = '请选择当前提交内的实验配置，或刷新列表后重试。'
const changed = '配置含未提交改动或与当前提交不一致，请核对暂存区和工作副本后重试。'
const invalid = '配置必须是有效的 UTF-8 文本，请检查编码和内容。'
const excluded = /(?:^|[._ -])(?:data(?:sets?)?|raw|outputs?|build|dist|target|node_modules|vendor|venv|cache|runs?|logs?|results?|artifacts?|checkpoints?|weights?|secrets?|credentials?|tokens?|keys?|passwords?|auth|private|env|local|certs?|kubeconfig|service[-_ ]?account|api[-_ ]?key|access[-_ ]?key|package(?:-lock)?|tsconfig|pyproject|composer|metrics|manifest)(?:[._ -]|$)|数据集|原始数据|产物|输出|日志|结果|密钥|密码|凭据|令牌|机密/i
const directory = /^(?:configs?|experiments?|实验资料|实验配置|实验|配置)$/i
const studio = /^(?:dlstudio|studio)(?:[._ -]|$)/i
const common = /^(?:configs?|experiments?|train(?:ing)?|model|params|hparams|hyperparameters|baseline|default|配置|实验配置)(?:[._ -]|$)|[._ -](?:config|studio|dlstudio)$/i

function priority(file) {
  if (typeof file !== 'string' || file.length > 256 || /[\\\x7f-\x9f\u2028-\u202e\u2066-\u2069\ufffd]/.test(file) ||
      !/\.(?:json|toml|ya?ml)$/i.test(file)) return 0
  const parts = file.split('/')
  if (parts.length > 12 || parts.some(part => /^[. ]/.test(part) || excluded.test(part))) return 0
  try { relative(file, '') } catch { return 0 }
  const name = parts.pop().replace(/\.[^.]+$/, '')
  if (studio.test(name) || /[._ -](?:dlstudio|studio)$/i.test(name)) return 3
  if (parts.some(part => directory.test(part))) return 2
  return !parts.length && common.test(name) ? 1 : 0
}

async function verified(ctx, binding, signal, action) {
  const limited = AbortSignal.any([signal, AbortSignal.timeout(15000)])
  try {
    const start = await projectStamp(ctx, binding, limited)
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
    const groups = [[], [], [], []]
    let total = 0
    for (const { file, rank, reason } of entries(await git({}))) {
      total++
      if (groups[rank].length < maxFiles) groups[rank].push(reason ? { file, reason } : { file })
    }
    return { files: groups.reverse().flat().slice(0, maxFiles), partial: total > maxFiles }
  })
}

function matches(blob, data) {
  const hash = createHash(blob.length === 40 ? 'sha1' : 'sha256')
  return hash.update(`blob ${data.length}\0`).update(data).digest('hex') === blob
}

export async function readExperimentFile(ctx, binding, file, signal) {
  check(priority(file), unavailable)
  return verified(ctx, binding, signal, async git => {
    const row = [...entries(await git({ file }))].find(item => item.file === file)
    check(row, unavailable)
    check(!row.reason, row.reason)
    const { mode, blob } = row
    check(await git({ file, index: true }) === `${mode} ${blob} 0\t${file}\0`, changed)
    binding.guard()
    let data
    try { data = await readLocal(binding.root, file, maxBytes) } catch {
      throw new Notice('无法读取配置，请排查未提交的删除、链接、读取权限或超过 256 KiB 的文件。')
    }
    let raw
    try { raw = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(data) } catch { throw new Notice(invalid) }
    check(!raw.includes('\0'), invalid)
    const normalized = raw.replaceAll('\r\n', '\n')
    // Only consult the raw blob for mixed or reverse line-ending conversions. Rehash
    // the collected UTF-8 bytes to detect lossy decoding in the host process service.
    if (!matches(blob, data) && !matches(blob, Buffer.from(normalized))) {
      const source = await git({ blob })
      check(matches(blob, Buffer.from(source)) && source.replaceAll('\r\n', '\n') === normalized, changed)
    }
    const text = normalized.replace(/^\uFEFF/, '')
    return { file, digest: hash(text), text }
  })
}
