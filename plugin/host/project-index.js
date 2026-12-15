import { lstat, realpath } from 'node:fs/promises'
import { isDeepStrictEqual } from 'node:util'
import { studioRepository } from './inspect-project.js'
import { check, digest, hash, Notice, runId } from './storage.js'

async function directoryIdentity(path) {
  const root = await realpath(path)
  const info = await lstat(root, { bigint: true })
  check(info.isDirectory(), '项目或工作树目录已变化，请重新扫描。')
  return [root, String(info.dev), String(info.ino), String(info.birthtimeNs)]
}

export async function projectStamp(ctx, binding, signal = new AbortController().signal) {
  try {
    const repo = await studioRepository(ctx, binding, signal)
    check(repo.git, `${repo.reason}请检查本机 Git 和项目目录后重试。`)
    const tree = repo.worktrees.find(item => item.current)
    check(tree, '无法识别当前 Git 工作树，请重新扫描。')
    check(tree.head, '当前 Git 工作树尚无提交，请在有提交后重新核验。')
    const identities = await Promise.all([directoryIdentity(binding.root), directoryIdentity(tree.path)])
    signal.throwIfAborted()
    binding.guard()
    return { workspace: hash(JSON.stringify(identities)), head: tree.head }
  } catch (error) {
    signal.throwIfAborted()
    if (error instanceof Notice) throw error
    throw new Notice('无法核实项目或工作树目录身份，请检查目录和读取权限后重试。')
  }
}

const boolean = value => typeof value === 'boolean'
const hex = size => value => typeof value === 'string' && value.length === size && /^[a-f0-9]+$/.test(value)
const text = limit => value => typeof value === 'string' && value.length <= limit &&
  !/[/\\\x00-\x1f\x7f-\x9f\u2028\u2029]/.test(value)
const array = (value, max, valid) => Array.isArray(value) && value.length > 0 && value.length <= max &&
  Object.keys(value).length === value.length && Array.from(value).every(valid)
const shape = value => value === null || array(value, 16, n => Number.isSafeInteger(n) && n > 0)
const record = fields => value => value !== null && typeof value === 'object' && !Array.isArray(value) &&
  Object.keys(value).length === Object.keys(fields).length &&
  Object.entries(fields).every(([key, valid]) => Object.hasOwn(value, key) && valid(value[key]))
const reference = { scope: digest, workspace: digest, runId }
// Python receipts include microseconds and an explicit UTC offset.
function timestamp(value) {
  return typeof value === 'string' &&
    /^\d{4}-\d\d-\d\dT(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,9})?(?:Z|[+-]\d\d:\d\d)$/.test(value) &&
    Number.isFinite(Date.parse(value)) && new Date(value.slice(0, 10)).toISOString().startsWith(value.slice(0, 10))
}
const fraction = value => Number((/\.(\d+)/.exec(value)?.[1] ?? '').padEnd(9, '0'))
const commit = value => hex(40)(value) || digest(value)
const experiment = record({
  head: commit, digest, mode: value => value === 'light' || value === 'original',
  file: value => typeof value === 'string' && value.length <= 256 && /\.(?:json|ya?ml|toml)$/i.test(value) &&
    !/[:\\\x00-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069]/.test(value) && value.split('/').every(s => s && !/^[. ]|[. ]$/.test(s)),
})
const fields = {
  ...reference, head: commit, model: hex(16), modelVersion: digest,
  sha256: digest, config: digest, shapes: value => array(value, 128, shape),
  createdAt: timestamp,
  summary: text(512), environment: text(128), adopted: boolean,
}
const ordinaryRow = record(fields), experimentRow = record({ ...fields, experiment })
const validRow = value => ordinaryRow(value) || (experimentRow(value) && !value.adopted && value.experiment.head === value.head)
const inactive = status => status === 'revoked' || status === 'replaced'
const validRequest = record({ ...reference, id: runId, status: value => value === 'active' || inactive(value), reused: boolean })
const validHistory = items => array(items, Infinity, validRequest) &&
  items.every((item, i) => item.scope === items[0].scope && (inactive(item.status) || i === items.length - 1)) &&
  new Set(items.map(item => item.id)).size === items.length

// The facility calls parse on load, but writes go straight to the backend.
function schema(valid, message) {
  function parse(value) {
    let data
    try { data = structuredClone(value) } catch { throw new Notice(message) }
    check(valid(data), message)
    return data
  }
  return { parse, safeParse(value) {
    try { return { success: true, data: parse(value) } } catch (error) { return { success: false, error } }
  } }
}
const rows = schema(validRow, '实测索引字段无效，请重新核验原记录。')
const requests = schema(validHistory, '绘图请求历史损坏，请检查宿主存储。')
const spec = { name: 'dlstudio_project_index', version: 1, tables: {
  runs: { valueSchema: rows }, requests: { valueSchema: requests },
} }
const rowKey = row => `${row.workspace}-${row.runId}`
const invalidKey = '实测索引标识无效，请重新选择记录。'
const corrupt = '实测索引键与内容不符或请求号重复，请检查宿主存储。'

function storageError(error, action) {
  if (error instanceof Notice) return error
  const reasons = {
    'already-open': '另一实例正使用索引，请稍后重试。',
    'invalid-record': '已保存的记录损坏，请检查宿主存储。',
    'malformed-medium': '存储文件损坏，请检查宿主存储。',
    'version-mismatch': '索引版本不兼容，请检查插件版本。',
    'unknown-state': '写入结果未知，请重新核验。',
    'backend-not-found': '缺少存储后端，请检查宿主配置。',
    'facet-unsupported': '存储后端不支持键值记录，请检查宿主配置。',
    ENOSPC: '磁盘空间不足，请清理空间后重试。',
    EACCES: '没有存储访问权限，请检查权限。',
  }
  return new Notice(`实测索引${action}失败。${Object.hasOwn(reasons, error?.code) ? reasons[error.code] : '请检查宿主存储后重试。'}`)
}

export function createProjectIndex(ctx) {
  let service
  try { service = typeof ctx.get === 'function' ? ctx.get('storageDomain') : ctx.storageDomain } catch { return null }
  if (typeof service?.open !== 'function') return null
  let domain, closing
  let tail = Promise.resolve()
  const scopes = new Map()

  async function open() {
    const handle = await service.open(spec)
    try {
      scopes.clear()
      for (const [key, history] of handle.table('requests').entries()) {
        for (const req of requests.parse(history)) {
          check(key === req.scope && !scopes.has(req.id), corrupt)
          scopes.set(req.id, key)
        }
      }
      for (const [key, row] of handle.table('runs').entries()) check(key === rowKey(rows.parse(row)), corrupt)
      domain = handle
    } catch (error) {
      await handle.close()
      throw error
    }
  }

  // Serialize the entire read/modify/write operation, including lazy open and teardown.
  function enqueue(action, job) {
    if (closing) return Promise.reject(new Notice('实测索引已关闭，请重新打开工作台。'))
    const result = tail.then(async () => {
      try {
        if (!domain) await open()
        return await job(domain)
      } catch (error) {
        if (domain && ['unknown-state', 'closed'].includes(error?.code)) {
          const stale = domain
          domain = undefined
          await stale.close().catch(() => {})
        }
        throw storageError(error, domain ? action : '打开或访问')
      }
    })
    tail = result.catch(() => {})
    return result
  }

  return {
    async put(value) {
      const row = rows.parse(value)
      return enqueue('登记', async db => {
        const table = db.table('runs')
        const key = rowKey(row)
        const existing = table.get(key)
        if (existing === undefined) await table.put(key, row)
        else check(isDeepStrictEqual(existing, row), '该运行号已有不同的实测记录，请核验原回执。')
      })
    },
    list(workspace) {
      return enqueue('查询', db => {
        check(digest(workspace), invalidKey)
        const matches = []
        for (const [, row] of db.table('runs').entries()) if (row.workspace === workspace) matches.push(rows.parse(row))
        return matches.sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt) || fraction(b.createdAt) - fraction(a.createdAt))
      })
    },
    get(workspace, id) {
      return enqueue('读取', db => {
        check(digest(workspace) && runId(id), invalidKey)
        return structuredClone(db.table('runs').get(rowKey({ workspace, runId: id })))
      })
    },
    async bind(value) {
      const [req] = requests.parse([value])
      check(req.status === 'active', '仅可关联有效的绘图请求。')
      return enqueue('关联', async db => {
        check(!scopes.has(req.id), '绘图请求号已使用，请重新发起请求。')
        const table = db.table('requests')
        // Keep replacements and their tombstones in one durable write per scope.
        const history = structuredClone(table.get(req.scope) ?? [])
        const previous = history.at(-1)
        if (previous?.status === 'active') previous.status = 'replaced'
        await table.put(req.scope, [...history, req])
        scopes.set(req.id, req.scope)
      })
    },
    active(scope) {
      return enqueue('查询关联', db => {
        check(digest(scope), invalidKey)
        const last = db.table('requests').get(scope)?.at(-1)
        if (last?.status === 'active') return structuredClone(last)
      })
    },
    request(id) {
      return enqueue('读取关联', db => {
        check(runId(id), invalidKey)
        const scope = scopes.get(id)
        if (scope) return structuredClone(db.table('requests').get(scope).find(item => item.id === id))
      })
    },
    revoke(scope, id, reason = 'revoked') {
      return enqueue('撤销关联', async db => {
        check(digest(scope) && runId(id) && inactive(reason), invalidKey)
        const table = db.table('requests')
        const history = table.get(scope)
        const last = history?.at(-1)
        if (last?.status !== 'active' || last.id !== id) return false
        await table.put(scope, [...history.slice(0, -1), { ...last, status: reason }])
        return true
      })
    },
    close() {
      return closing ??= tail.then(async () => {
        try { await domain?.close() } catch (error) { throw storageError(error, '关闭') }
      })
    },
  }
}
