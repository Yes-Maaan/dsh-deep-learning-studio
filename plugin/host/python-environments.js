import * as files from 'node:fs/promises'
import { homedir } from 'node:os'
import path from 'node:path'

const windows = process.platform === 'win32'
const key = file => windows ? file.toLowerCase() : file
const names = windows ? ['python.exe'] : ['python3', 'python']

// Suggestions only. Never run a launcher, interpreter, activation script or package import here.
// The command accepts no paths to probe. Options are host-side test inputs only.
export async function discoverPython(root, signal, {
  env = process.env, home = homedir(), fs = files, budgetMs = 400,
} = {}) {
  signal.throwIfAborted()
  const rows = new Map(), directories = new Map()
  let stopped = false, partial = false
  function local(file) {
    if (!file || !path.isAbsolute(file) || file.length > 1800 ||
        /^[\\/]{2}|[\x00-\x1f]|[\\/]WindowsApps(?:[\\/]|$)/i.test(file)) return false
    if (windows && (!/^[A-Za-z]:[\\/]/.test(file) || file.slice(2).includes(':'))) return false
    const rel = path.relative(root, file)
    return path.isAbsolute(rel) || rel === '..' || rel.startsWith(`..${path.sep}`)
  }
  // Check components before descending, including junctions above a candidate or the Conda index.
  async function directory(dir) {
    if (stopped || !local(dir)) return false
    const parent = path.dirname(dir)
    if (parent === dir) return true
    if (!directories.has(key(dir))) directories.set(key(dir), (async () => {
      if (!await directory(parent) || stopped) return false
      return (await fs.lstat(dir)).isDirectory()
    })().catch(() => false))
    return directories.get(key(dir))
  }
  async function regular(file) {
    if (!local(file) || !await directory(path.dirname(file)) || stopped) return
    const info = await fs.lstat(file).catch(() => null)
    if (info?.isFile()) return info
  }
  async function children(dir) {
    const result = []
    if (!await directory(dir) || stopped) return result
    const stream = await fs.opendir(dir)
    let count = 0
    for await (const item of stream) {
      if (stopped || ++count > 64) { partial = true; break }
      if (item.isDirectory()) result.push(path.join(dir, item.name))
    }
    return result
  }
  async function registered() {
    const index = path.join(home, '.conda', 'environments.txt')
    const info = await regular(index)
    if (!info || stopped) return []
    if (info.size > 65536) { partial = true; return [] }
    const text = await fs.readFile(index, 'utf8')
    const entries = text.split(/\r?\n/).map(line => line.trim()).filter(local)
    if (entries.length > 64) partial = true
    return entries.slice(0, 64)
  }
  async function torchFile(prefix) {
    const libs = windows ? [path.join(prefix, 'Lib')] :
      (await children(path.join(prefix, 'lib'))).filter(dir => /^python3\.\d+$/.test(path.basename(dir)))
    for (const lib of libs) {
      if (await regular(path.join(lib, 'site-packages', 'torch', '__init__.py'))) return true
    }
    return false
  }
  async function inspect({ dir, source, rank }) {
    const leaf = path.basename(dir)
    const prefix = /^(?:bin|scripts)$/i.test(leaf) ? path.dirname(dir) : dir
    for (const name of names) {
      const file = path.join(dir, name)
      const info = await regular(file)
      if (!info?.size || (!windows && !(info.mode & 0o111)) || stopped) continue
      const exe = await fs.realpath(file)
      if (stopped || path.relative(file, exe) || !local(exe)) continue
      const id = key(exe)
      if (rows.get(id)?.rank <= rank) return
      const row = { path: exe, name: path.basename(prefix) || name, source, torch: false, rank }
      rows.set(id, row)
      row.torch = await torchFile(prefix)
      return
    }
  }
  async function scan() {
    const queue = new Map(), paths = new Map()
    function add(dir, source, rank) {
      if (!local(dir)) return
      dir = path.normalize(dir)
      const target = source === 'PATH' ? paths : queue
      if (!target.has(key(dir)) || target.get(key(dir)).rank > rank) target.set(key(dir), { dir, source, rank })
    }
    function environment(prefix, source, rank) {
      if (local(prefix)) add(windows && source !== 'venv' ? prefix :
        path.join(prefix, windows ? 'Scripts' : 'bin'), source, rank)
    }
    environment(env.VIRTUAL_ENV, 'venv', 0)
    environment(env.CONDA_PREFIX, 'Conda', 0)
    const sources = [registered().then(list => list.forEach(dir => environment(dir, 'Conda', 1)))]
    const bases = ['miniconda3', 'anaconda3', 'miniforge3'].map(name => path.join(home, name))
    for (const base of bases) environment(base, 'Conda', 2)
    for (const parent of [path.join(home, '.conda'), ...bases]) {
      sources.push(children(path.join(parent, 'envs')).then(list => list.forEach(dir => environment(dir, 'Conda', 2))))
    }
    if (windows && local(env.LOCALAPPDATA)) {
      sources.push(children(path.join(env.LOCALAPPDATA, 'Programs', 'Python')).then(list => list.forEach(dir => add(dir, 'Python', 2))))
    }
    const parts = (env.PATH || '').split(path.delimiter)
    if (parts.length > 96) partial = true
    for (const dir of parts.slice(0, 96)) add(dir.replace(/^"(.*)"$/, '$1'), 'PATH', 3)
    async function worker() {
      while (!stopped && (queue.size || paths.size)) {
        const next = queue.size ? queue : paths
        const id = next.keys().next().value, candidate = next.get(id)
        next.delete(id)
        paths.delete(id)
        await inspect(candidate).catch(() => {}) // A missing or inaccessible environment must not hide the others.
      }
    }
    // Start probing immediately. An unavailable secondary directory must not delay the registered environments.
    const pending = Array.from({ length: 6 }, worker)
    await Promise.allSettled(sources.map(async source => { await source; await worker() }))
    await Promise.all(pending)
  }

  // A filesystem call can outlive the budget. Stop scheduling and return a snapshot even in that case.
  let timer, interrupt
  const deadline = new Promise(resolve => {
    interrupt = () => { partial = true; resolve() }
    timer = setTimeout(interrupt, budgetMs)
    signal.addEventListener('abort', interrupt, { once: true })
  })
  try {
    await Promise.race([scan(), deadline])
    signal.throwIfAborted()
    const sorted = [...rows.values()].sort((a, b) => b.torch - a.torch || a.rank - b.rank || a.path.localeCompare(b.path))
    return { items: sorted.slice(0, 64).map(({ rank, ...item }) => item), partial: partial || sorted.length > 64 }
  } finally {
    stopped = true
    clearTimeout(timer)
    signal.removeEventListener('abort', interrupt)
  }
}
