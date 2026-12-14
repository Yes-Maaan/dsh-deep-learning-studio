import { lstat, opendir, realpath } from 'node:fs/promises'
import path from 'node:path'
import { hash, readLocal, relative } from './storage.js'

const sensitive = /(?:\.env|密码|密钥|令牌|凭据|私钥|口令|secret|password|passwd|credential|private[ _-]?key|api[ _-]?key|token|authorization|bearer |ssh-|sk-[\w-]{12}|[a-z0-9_-]{40,}|[\u0000-\u001f\u202a-\u202e\u2066-\u2069])/i
const excluded = /^(?:\.|~)|模板|template|原始数据|原始资料|数据集|(?:^|[ _.-])(?:raw|data|dataset|datasets|rawdata|credentials?|keys?|secrets?|auth|id_rsa)(?:[ _.-]|$)/i
const unsafeText = /(?:https?:|file:|[\\/]{2}|[a-z]:[\\/]|(?:^|[ `（(])(?:~?\/|\.\.\/)|[<>]|\b\d{1,3}(?:\.\d{1,3}){3}\b|\S+@\S+)/i
const conclusion = /^(?:第?[一二三四五六七八九十\d.]+[章节、.)．\s]+)?(?:(?:实验问题与|实验|主要|最终|配对|初步|阶段性|当前|核心|研究|验证|结果与)?结论(?:与复核依据|与建议|与讨论|及建议)?|conclusions?)[：:]?$/i
const inlineConclusion = /^(?:实验|最终|当前|主要|初步|阶段性)?结论\s*[：:]\s*\S|^conclusions?\s*:\s*\S/i

// Only return positions. The command receipt must not contain paragraphs.
function describe(text, kind, fallback) {
  let title = '', titleLine = 1, fence = '', comment = false, section = '', first, progress, explicit
  const report = kind === 'experiment' || kind === 'engineering'
  const lines = text.split(/\r?\n/)
  let front = lines[0]?.trim() === '---'
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i], line = i + 1
    if (front) {
      if (i && /^(?:---|\.\.\.)\s*$/.test(raw)) front = false
      continue
    }
    if (fence) {
      const end = raw.trim()
      if (end.startsWith(fence) && /^(?:`+|~+)$/.test(end)) fence = ''
      continue
    }
    if (comment) { comment = !raw.includes('-->'); continue }
    const start = /^ {0,3}(`{3,}|~{3,})/.exec(raw)
    if (start) { fence = start[1]; continue }
    if (raw.includes('<!--')) { comment = raw.lastIndexOf('-->') < raw.lastIndexOf('<!--'); continue }
    if (!raw.trim() || /^(?: {4}|\t)/.test(raw)) continue
    const heading = /^ {0,3}(#{1,6})[ \t]+(.+)/.exec(raw)
    const underline = !heading && /^ {0,3}(?:=+|-+)\s*$/.test(lines[i + 1] || '')
    if (heading || underline) {
      if (underline) i++
      const name = (heading?.[2] || raw).trim().replace(/\s+#+$/, '').replace(/^\*\*|\*\*$/g, '').trim()
      section = name.length < 80 && conclusion.test(name) ? 'conclusion' : ''
      if (inlineConclusion.test(name)) {
        if (report && !sensitive.test(name) && !unsafeText.test(name) && !name.includes('[')) explicit ??= {line, end:raw.length}
        continue
      }
      if (!title && (heading?.[1] === '#' || underline) && name.length <= 100 && !sensitive.test(name) && !unsafeText.test(name) && !/[\[\]]/.test(name)) {
        if (/模板|template/i.test(name)) return null
        title = name
        titleLine = line
      }
      continue
    }
    if (raw.length > 4096 || /^\s*(?:[|>#!\[]|[-=*]{3,}|```)/.test(raw)) continue
    const content = raw.split(/!?\[/, 1)[0].trimEnd()
    if (!content.trim() || sensitive.test(content) || unsafeText.test(content)) continue
    const body = content.trimStart().replace(/^[-*+]\s+/, '').replaceAll('**', '')
    const pos = { line, end: content.length }
    first ??= pos
    if (/^(?:当前)?(?:进度|状态|阶段|status)\s*[:：]|待执行|待验证|尚未|进行中/i.test(body)) progress ??= pos
    if (report && (inlineConclusion.test(body) || section)) explicit ??= pos
  }
  const entry = explicit || first
  return { title: title || fallback, titleLine, ...entry, section: explicit ? 'conclusion' : entry && entry === progress ? 'progress' : 'summary' }
}

export async function experimentIndex({ root, guard }, signal) {
  const items = []
  let partial = false, dirs = 0, entries = 0, attempts = 0, remaining = 4 * 1024 * 1024
  function active() { signal.throwIfAborted(); guard() }
  async function list(dir) {
    active()
    if (++dirs > 128 || entries >= 2048) { partial = true; return [] }
    const names = []
    try {
      let absolute = root
      for (const part of dir.split('/')) {
        absolute = path.join(absolute, part)
        if (!(await lstat(absolute)).isDirectory() || await realpath(absolute) !== absolute) { partial = true; return [] }
      }
      const stream = await opendir(absolute)
      for await (const file of stream) {
        if (++entries > 2048) { partial = true; break }
        const name = file.name
        if (name.length > 140 || excluded.test(name) || sensitive.test(name) || unsafeText.test(name) || name.includes('\\')) continue
        try { relative(name, '') } catch { continue }
        if (file.isDirectory() || file.isFile()) names.push({ name, folder: file.isDirectory() })
      }
    } catch (error) { if (error.code !== 'ENOENT') partial = true }
    active()
    return names.sort((a,b) => a.name.localeCompare(b.name, 'zh-CN'))
  }
  async function scan(dir, kind, topic) {
    for (const {name, folder} of await list(dir)) {
      if (folder) {
        if (!topic && kind !== 'engineering') await scan(`${dir}/${name}`, kind, name)
        continue
      }
      if (!/\.md$/i.test(name) || (kind === 'spec' && !/^(?:plan|计划)\.md$/i.test(name)) ||
          (kind === 'plan' && !/计划|(?:^|[-_. ])plan[-_. ]/i.test(name))) continue
      if (++attempts > 96 || items.length >= 64 || remaining <= 0) { partial = true; return }
      active()
      const file = `${dir}/${name}`, base = name.slice(0, -3)
      try {
        const data = await readLocal(root, file, Math.min(remaining, 256 * 1024))
        remaining -= data.length
        const text = new TextDecoder('utf-8', {fatal:true}).decode(data)
        if (!text.trim() || text.includes('\0')) continue
        const meta = describe(text, kind, base)
        if (meta) items.push({ path:file, sha256:hash(data), kind, topic:topic || base, ...meta })
      } catch { partial = true }
    }
  }
  await scan('实验资料', 'plan')
  await scan('报告/实验', 'experiment')
  await scan('报告/工程', 'engineering')
  await scan('specs', 'spec')
  active()
  return { items, partial }
}
