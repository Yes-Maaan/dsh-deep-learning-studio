import { LIMIT, Notice, check } from './storage.js'

const EVENT = 'DLSTUDIO_DEBUG_V1 ', FINAL = 'DLSTUDIO_V1 '
const MiB = 1024 * 1024, eventBudget = 40 * MiB, recordBudget = LIMIT + 65536
const invalid = '调试通信中断、格式异常或超限，未发布记录。'
const valid = condition => check(condition, invalid)
const natural = n => Number.isSafeInteger(n) && n >= 0
const pathText = s => typeof s === 'string' && s.length <= 1024 && !/[\x00-\x1f\x7f\ud800-\udfff]/u.test(s)
const kind = s => s === 'enter' || s === 'exit'
const fields = (item, names) => item && typeof item === 'object' && !Array.isArray(item) &&
  Object.keys(item).length === names.length && names.every(name => Object.hasOwn(item, name))

function configuration(breakpoints,stopOnEntry=false) {
  valid(typeof stopOnEntry==='boolean')
  valid(Array.isArray(breakpoints) && breakpoints.length <= 32)
  const points = Array.from(breakpoints, point => {
    valid(fields(point, ['path', 'kind', 'occurrence']) && pathText(point.path) && kind(point.kind) &&
      natural(point.occurrence) && point.occurrence <= 10000)
    return { path: point.path, kind: point.kind, occurrence: point.occurrence }
  })
  const line = JSON.stringify({ breakpoints: points, ...(stopOnEntry ? { stopOnEntry } : {}) }) + '\n'
  valid(Buffer.byteLength(line) <= 256 * 1024)
  return line
}

function tensor(t) {
  return fields(t, ['path', 'shape', 'dtype', 'device']) && pathText(t.path) && t.path &&
    Array.isArray(t.shape) && t.shape.length <= 64 && t.shape.every(natural) &&
    typeof t.dtype === 'string' && /^torch\.[a-zA-Z0-9_]{1,74}$/.test(t.dtype) &&
    t.device === 'cpu'
}

function trace() {
  const calls = [], stack = [], counts = new Map(), sequence = []
  function accept(e) {
    valid(fields(e, ['seq','kind','path','callId','parentCallId','occurrence','depth','tensors','paused','reason']) &&
      sequence.length < 20000 && e.seq === sequence.length + 1 && kind(e.kind) && pathText(e.path) &&
      natural(e.depth) && e.depth <= stack.length && natural(e.callId) && e.callId > 0 && e.callId <= 10000 &&
      Array.isArray(e.tensors) && e.tensors.length <= 256 && e.tensors.every(tensor) &&
      typeof e.paused === 'boolean' && (e.paused ? ['entry','breakpoint','step'].includes(e.reason) : e.reason === ''))
    // A caught exception unwinds frames without a live exit. The final record
    // contains the error events, so a subsequent sibling can resume at this depth.
    valid(e.parentCallId === (stack[e.depth - 1] ?? null) && (e.depth > 0 || (e.path === '' && e.callId === 1)))
    if (e.kind === 'enter') {
      valid(e.callId === calls.length + 1 && e.occurrence === (counts.get(e.path) ?? 0) + 1)
      counts.set(e.path, e.occurrence)
      calls.push({ path: e.path, occurrence: e.occurrence })
      stack.length = e.depth
      stack.push(e.callId)
      sequence.push(e.callId)
    } else {
      valid(stack[e.depth] === e.callId && calls[e.callId - 1].path === e.path && calls[e.callId - 1].occurrence === e.occurrence)
      stack.length = e.depth
      sequence.push(-e.callId)
    }
  }
  function finish(record) {
    valid(Array.isArray(record?.events) && Array.isArray(record.modules) && ['completed','partial','failed'].includes(record.status))
    const paths = new Map(record.modules.map(m => [m.id, m.path]))
    let index = 0
    const open = []
    for (const e of record.events) {
      valid(natural(e.callId) && e.callId > 0 && e.callId <= calls.length && calls[e.callId - 1].path === paths.get(e.moduleId))
      if (e.kind === 'enter') open.push(e.callId)
      else valid(open.pop() === e.callId)
      if (e.kind === 'error') continue
      valid(kind(e.kind) && index < sequence.length && sequence[index++] === (e.kind === 'enter' ? e.callId : -e.callId))
    }
    valid(index === sequence.length && (record.status === 'failed' || (index > 0 && !open.length)))
  }
  return { accept, finish }
}

// Split bytes before decoding. Cap an unterminated event even if stdout never
// reaches EOF. Only the final record may use the larger existing capture limit.
async function* lines(stdout) {
  const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
  let bytes = 0, total = 0, text = '', final
  for await (const chunk of stdout) {
    valid(Buffer.isBuffer(chunk))
    let start = 0
    while (start < chunk.length) {
      const lf = chunk.indexOf(10, start), end = lf < 0 ? chunk.length : lf
      const piece = chunk.subarray(start, end)
      bytes += piece.length
      valid(bytes <= recordBudget)
      text += decoder.decode(piece, { stream: lf < 0 })
      if (final === undefined) {
        if (text.startsWith(FINAL)) final = true
        else if (text.startsWith(EVENT)) final = false
        else valid(FINAL.startsWith(text) || EVENT.startsWith(text))
      }
      valid(final || (bytes <= MiB + 1 && total + bytes <= eventBudget))
      if (lf < 0) break
      if (text.endsWith('\r')) text = text.slice(0, -1)
      valid(!text.includes('\r'))
      if (final) valid(bytes + 1 <= recordBudget)
      else {
        total += bytes + 1
        valid(total <= eventBudget && Buffer.byteLength(text) <= MiB)
      }
      yield text
      bytes = 0
      text = ''
      final = undefined
      start = lf + 1
    }
  }
  if (bytes) {
    text += decoder.decode()
    valid(final && !text.includes('\r'))
    yield text
  }
}

export async function collectDebug(handle, debug, signal) {
  const { stdin, stdout } = handle
  let paused = 0, closed = false, fail
  const failure = new Promise((_, reject) => { fail = () => { closed = true; reject(new Notice(invalid)) } })
  function write(line) {
    try {
      valid(!closed && !signal?.aborted && !stdin.destroyed && !stdin.writableEnded)
      stdin.write(line, error => { if (error) fail() })
    }
    catch { fail(); throw new Notice(invalid) }
  }
  function send(command) {
    valid(fields(command, ['seq','action']) && paused && command.seq === paused && ['into','over','next','continue'].includes(command.action))
    paused = 0
    write(JSON.stringify({ seq: command.seq, action: command.action }) + '\n')
  }
  async function read() {
    valid(stdin && stdout && !signal?.aborted)
    stdin.on('error', fail)
    stdout.on('error', fail)
    write(configuration(debug.breakpoints,debug.stopOnEntry))
    await debug.onReady(send)
    const live = trace()
    let value
    for await (const line of lines(stdout)) {
      valid(!closed && !paused && value === undefined)
      if (line.startsWith(EVENT)) {
        const event = JSON.parse(line.slice(EVENT.length))
        live.accept(event)
        if (event.paused) paused = event.seq
        await debug.onEvent(event)
      } else {
        valid(line.startsWith(FINAL))
        value = JSON.parse(line.slice(FINAL.length))
        live.finish(value)
      }
    }
    valid(value !== undefined)
    return value
  }
  signal?.addEventListener('abort', fail, { once: true })
  try {
    const [outcome, value] = await Promise.race([Promise.all([handle.done, read()]), failure])
    valid(!closed)
    return { outcome, value }
  } catch {
    // A parser or stream error can contain raw project output.
    throw new Notice(invalid)
  } finally {
    closed = true
    signal?.removeEventListener('abort', fail)
    stdin?.destroy?.()
    stdout?.destroy?.()
  }
}
