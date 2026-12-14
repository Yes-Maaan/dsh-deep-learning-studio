import { createHash } from 'node:crypto'
import { lstat, mkdir, open, realpath } from 'node:fs/promises'
import path from 'node:path'
import { redactRecord, validateRecord } from '../core/records.js'

export const LIMIT = 32 * 1024 * 1024
export const hash = data => createHash('sha256').update(data).digest('hex')
export const digest = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)
export const runId = value => typeof value === 'string' && /^[a-f0-9]{32}$/.test(value)
export class Notice extends Error {}
export function check(ok, message = '记录缺失、已变化或不属于本会话。') {
  if (!ok) throw new Notice(message)
}

export function relative(file, suffix) {
  check(typeof file === 'string' && file.length < 1024 && file.endsWith(suffix) &&
    file.split(/[\\/]/).every(part => part && !/[:\x00-\x1f<>"|?*]|[. ]$/.test(part) &&
      !/^(?:\.dlstudio|con|prn|aux|nul|com\d|lpt\d)(?:\.|$)/i.test(part)), '文件必须是项目内有效的相对路径。')
  return file.replaceAll('\\', '/')
}

// Validate every component, including pre-existing junctions. Never use recursive mkdir
// or overwrite a path supplied by the project.
async function directory(root, parts, create, guard) {
  let current = root
  for (const part of parts) {
    current = path.join(current, part)
    if (create) {
      guard()
      try { await mkdir(current, { mode: 0o700 }) } catch (err) {
        if (err.code !== 'EEXIST' || part === parts.at(-1)) throw err
      }
    }
    check((await lstat(current)).isDirectory() && await realpath(current) === current, '目录不存在或含链接，已停止。')
  }
  return current
}

export async function readLocal(root, file, limit) {
  const parts = file.split('/')
  const leaf = parts.pop()
  const target = path.join(await directory(root, parts), leaf)
  const info = await lstat(target)
  check(info.isFile() && info.nlink === 1 && info.size <= limit && await realpath(target) === target)
  const handle = await open(target, 'r')
  try {
    const stat = await handle.stat()
    check(stat.dev === info.dev && stat.ino === info.ino && stat.size === info.size)
    const data = Buffer.alloc(stat.size)
    for (let i = 0; i < data.length;) {
      const { bytesRead } = await handle.read(data, i, data.length - i, i)
      check(bytesRead > 0)
      i += bytesRead
    }
    check((await handle.stat()).size === info.size)
    return data
  } finally { await handle.close() }
}

const pageSize = 256 * 1024
function manifest(scope, id, bytes) {
  const pages = []
  for (let i = 0; i < bytes.length; i += pageSize) pages.push(hash(bytes.subarray(i, i + pageSize)))
  return { schemaVersion: 1, scope, runId: id, sha256: hash(bytes), pageSize, pages }
}

async function writeNew(target, bytes, guard) {
  guard()
  const handle = await open(target, 'wx', 0o600)
  try {
    for (let i = 0; i < bytes.length; i += pageSize) {
      guard()
      await handle.writeFile(bytes.subarray(i, i + pageSize))
    }
    await handle.sync()
  } finally { await handle.close() }
}

// Diagrams are independent artifacts, never signed diagnostic receipts.
export async function publishDiagram({root,scope,guard,mode},id,html){
  check(mode==='workspace-write'||mode==='danger-full-access','当前工作区不可写。')
  check(digest(scope)&&runId(id)&&typeof html==='string'&&html.length>0,'结构图内容无效。')
  const bytes=Buffer.from(html,'utf8')
  check(bytes.length<=LIMIT,'结构图过大，请缩小分析范围。')
  const parts=['.dlstudio',scope,'diagrams',id]
  const dir=await directory(root,parts,true,guard)
  await writeNew(path.join(dir,'model.html'),bytes,guard)
  await directory(root,parts)
  guard()
  return {path:[...parts,'model.html'].join('/'),sha256:hash(bytes),bytes:bytes.length}
}

export async function publish({ root, scope, guard }, result, options) {
  const record = validateRecord(redactRecord(validateRecord(result),options))
  const { runId: id, status, createdAt } = record
  check(runId(id) && typeof createdAt === 'string' && /^\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:\d\d)$/.test(createdAt) && Number.isFinite(Date.parse(createdAt)))
  const bytes = Buffer.from(JSON.stringify(record))
  check(bytes.length <= LIMIT, '记录超过 32 MiB，未发布。')
  const meta = manifest(scope, id, bytes)
  const parts = ['.dlstudio', scope, id]
  const target = await directory(root, parts, true, guard)
  await writeNew(path.join(target, 'record.json'), bytes, guard)
  await directory(root, parts)
  await writeNew(path.join(target, 'manifest.json'), Buffer.from(JSON.stringify(meta)), guard)
  guard()
  return { runId: id, createdAt, status, scope, sha256: meta.sha256 }
}

// The paired host receipts, outside the writable project, anchor ownership and
// integrity. Replaying only this session's own suffix excludes forked grants.
export async function receipts(session, cache, signal) {
  const end = session.seq
  while (cache.offset < end) {
    signal.throwIfAborted()
    const start = cache.offset
    const stop = Math.min(end, start + 256)
    const events = await session.readEvents(start, stop)
    if (start !== cache.offset) continue
    for (const { type, data } of events) {
      if (type === 'command/run' && data.name === 'dlstudio' && data.source?.kind === 'user') cache.started.add(data.commandId)
      if (type !== 'command/done' || !cache.started.delete(data.commandId) || data.kind !== 'success') continue
      let row
      try { row = JSON.parse(data.text) } catch { continue }
      if (runId(row?.runId) && digest(row.scope) && digest(row.sha256)) cache.runs.set(`${row.scope}/${row.runId}`, row)
    }
    cache.offset = stop
  }
  return cache.runs
}

export async function load({ scope, root, guard }, row) {
  check(row && row.scope === scope && runId(row.runId))
  const dir = `.dlstudio/${scope}/${row.runId}`
  const file = `${dir}/record.json`
  const bytes = await readLocal(root, file, LIMIT)
  const meta = await readLocal(root, `${dir}/manifest.json`, 65536)
  check(hash(bytes) === row.sha256 && meta.toString() === JSON.stringify(manifest(scope, row.runId, bytes)))
  const record = validateRecord(JSON.parse(bytes))
  check(record.runId === row.runId)
  guard()
  return { record, path: file, sha256: row.sha256 }
}

export async function locateSource({ root, guard }, record, file) {
  const target = relative(file, '.py')
  const files = record.source?.files
  check(files && Object.hasOwn(files, file) && digest(files[file]), '源码没有属于这次诊断的校验依据。')
  check(hash(await readLocal(root, target, 8 * 1024 * 1024)) === files[file], '源码版本已经变化，请重新诊断。')
  guard()
  return { path: target, sha256: files[file] }
}
