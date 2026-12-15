import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, execFileSync } from 'node:child_process'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { mkdtemp, mkdir, realpath, rm, writeFile, readdir, symlink } from 'node:fs/promises'
import { scanStudioProject, studioRepository } from '../plugin/host/inspect-project.js'
import { apply } from '../plugin/host/index.js'
import { studioOverviewView } from '../client/overview.mjs'
import { studioSourceIndex } from '../client/source-index.mjs'
import { architectureLayout, architectureSelection } from '../client/architecture.mjs'
import { studioForwardRows } from '../client/forward.mjs'

const signal = new AbortController().signal
const id = '0123456789abcdef'
const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^GIT_/i.test(name)))
Object.assign(env, { GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null' })

async function fixture(t) {
  const tmp = await realpath(tmpdir())
  const dir = await mkdtemp(path.join(tmp, 'dlstudio-inspect-'))
  t.after(async () => {
    assert.equal(await realpath(dir), dir)
    assert.equal(path.dirname(dir), tmp)
    assert.match(path.basename(dir), /^dlstudio-inspect-\w{6}$/)
    await rm(dir, { recursive: true })
  })
  const root = path.join(dir, '模型 项目')
  await mkdir(root)
  const binding = { root, session: { id: 'session' }, mode: 'read-only', guard() {} }
  const specs = []
  const ctx = {
    sandbox: { async confine(argv, policy) {
      assert.deepEqual(policy, { workspaceRoot: binding.root, sessionId: 'session', mode: 'read-only' })
      return { argv: ['test-wrapper', ...argv], enforcement: 'partial' }
    } },
    subprocess: {
      async resolveExecutable(name) {
        if (path.isAbsolute(name)) return realpath(name)
        if (process.platform === 'win32') return realpath(execFileSync('where.exe', [name], { encoding: 'utf8' }).split(/\r?\n/)[0])
        for (const part of env.PATH.split(path.delimiter)) {
          try { return await realpath(path.join(part, name)) } catch {}
        }
        throw new Error('missing executable')
      },
      spawn(spec) {
        specs.push(spec)
        const [wrapper, exe, ...args] = spec.argv
        assert.equal(wrapper, 'test-wrapper')
        const child = spawn(exe, args, { cwd: spec.cwd, env: { ...env, ...spec.env }, stdio: ['ignore', 'pipe', 'pipe'] })
        const collected = {}
        for (const key of ['stdout', 'stderr']) {
          let text = ''
          child[key].setEncoding('utf8').on('data', chunk => { text += chunk })
          collected[key] = { readFrom: () => ({ text, lossy: Buffer.byteLength(text) > spec.stdio[key].maxBytes }) }
        }
        const done = new Promise((resolve, reject) => {
          child.once('error', reject)
          child.once('close', (exitCode, signal) => resolve({ exitCode, signal }))
        })
        const terminate = () => child.kill()
        spec.signal.addEventListener('abort', terminate, { once: true })
        return { collected, done, terminate, waitForExit: async () => child.exitCode !== null || child.signalCode !== null }
      },
    },
  }
  return { dir, root, ctx, binding, specs }
}

test('real Git distinguishes non-repository, unborn branch, commits and linked checkouts', async t => {
  const { ctx, binding, root, dir, specs } = await fixture(t)
  const git = (...args) => execFileSync('git', ['-C', root, ...args], { env, encoding: 'utf8' }).trim()
  const inspect = () => studioRepository(ctx, binding, signal)
  assert.match((await inspect()).reason, /不是 Git 仓库/)
  git('init', '-q', '-b', 'main')
  const empty = await inspect()
  assert.equal(empty.git, true)
  assert.equal(empty.hasCommit, false)
  assert.equal(empty.branch, 'main')
  git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-q', '--allow-empty', '-m', 'test')
  const linked = path.join(dir, '工作 树')
  git('worktree', 'add', '-q', '-b', 'experiment', linked)
  const head = git('rev-parse', 'HEAD')
  const result = await inspect()
  assert.deepEqual(result, { git: true, branch: 'main', hasCommit: true, worktrees: [
    { path: root, branch: 'main', head, current: true },
    { path: linked, branch: 'experiment', head, current: false },
  ] })
  assert.deepEqual(specs.at(-1).argv.slice(-4), ['worktree', 'list', '--porcelain', '-z'])
  binding.root = linked
  assert.equal((await inspect()).branch, 'experiment')
  git('-C', linked, 'switch', '-q', '--detach')
  const detached = await inspect()
  assert.equal(detached.branch, '')
  assert.equal(detached.hasCommit, true)
  ctx.subprocess.resolveExecutable = async () => { throw new Error('private') }
  assert.match((await inspect()).reason, /未找到.*Git/)
})

test('real isolated Python scans without executing project or importing torch', async t => {
  const { ctx, binding, root, specs } = await fixture(t)
  await writeFile(path.join(root, 'model.py'), `raise Exception('never imported')
from torch import nn
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 1)
    def forward(self, x):
        return self.layer(x)
`)
  const list = await scanStudioProject(ctx, binding, { python: '', model: '' }, signal)
  assert.equal(list.models.length, 1)
  assert.equal(list.models[0].name, 'Net')
  assert.deepEqual(specs[0].argv.slice(2, 5), ['-I', '-B', '-S'])
  assert.deepEqual(specs[0].argv.slice(-2), ['--project', root])
  const model = list.models[0].id
  const graph = await scanStudioProject(ctx, binding, { python: specs[0].argv[1], model }, signal)
  assert.equal(graph.id, model)
  assert.ok(graph.nodes.some(node => node.type.endsWith('Linear')))
  assert.deepEqual(specs[1].argv.slice(-2), ['--model', model])
  assert.doesNotMatch(JSON.stringify(graph), /never imported/)
  assert.deepEqual(await readdir(root), ['model.py'])
})

test('同一技能跨同名入口工作区重新取配置、画布与详细端口，旧回执不可复用', async t => {
  const {ctx,binding,dir,root}=await fixture(t)
  const session={id:'session',inheritedEventCount:0},agent={session,id:session.id}
  const tools=new Map(),commands=new Map(),skills=[],events=new Map(),cleanups=[]
  Object.assign(ctx,{
    sessions:new Map([[session.id,session]]), workingDirectory:{get:()=>binding.root,host:()=>undefined},
    sandboxPolicy:{resolve:()=>({workspaceRoot:binding.root,mode:'read-only',sessionId:session.id})},
    commands:{register:c=>commands.set(c.name,c)},skills:{register:s=>skills.push(s)},tools:{register:v=>tools.set(v.name,v)},
    on:(name,fn)=>events.set(name,fn),effect:f=>cleanups.push(f())
  })
  apply(ctx)
  t.after(async()=>{for(const fn of cleanups.reverse())await fn()})
  const execute=(tool,body)=>tools.get(tool).execute(body,{agent,signal})
  const command=async action=>{
    const r=await commands.get('dlstudio').handler({agent,signal,rawInput:JSON.stringify({...action,root:binding.root})})
    assert.equal(r.kind,'success',r.text)
    return JSON.parse(r.text)
  }
  const header=`raise RuntimeError('do not import')
from torch import nn
class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
`
  const signalModel=header+`        self.filter = nn.Conv1d(7, 11, 1)
        self.activate = nn.ReLU()
    def forward(self, samples):
        return self.activate(self.filter(samples))
`
  const tableModel=header+`        self.first = nn.Linear(13, 6)
        self.second = nn.Linear(5, 6)
        self.join = nn.ReLU()
        self.score = nn.Linear(6, 2)
        self.aux = nn.Linear(6, 4)
    def forward(self, main, side):
        shared = self.join(self.first(main) + self.second(side))
        return self.score(shared), self.aux(shared)
`
  const roots=[root,path.join(dir,'另一项目'),path.join(dir,'identical copy')]
  const requests=[],projects=new Set()
  for(const [i,folder] of roots.entries()){
    if(i){await mkdir(folder);binding.root=folder;events.get('session/event')(session,{type:'workspace-root/change'})}
    await writeFile(path.join(folder,'net.py'),i?tableModel:signalModel)
    const catalog=JSON.parse(await execute('dlstudio_project',{view:'models'}))
    projects.add(catalog.projectId)
    const model=catalog.models.find(m=>m.name==='Estimator').id
    assert.equal((await command({action:'canvasHint'})).drawing,null)
    if(i){
      assert.equal(model,requests.at(-1).model)
      assert.match(await execute('dlstudio_graph',requests.at(-1)),/版本已变化/)
      assert.equal((await command({action:'canvasHint'})).drawing,null)
    }
    const report=JSON.parse(await execute('dlstudio_graph',{action:'inspect',model}))
    const fields=report.signature.inputs,ids=Object.fromEntries(report.children.map(c=>[c.path,c.id]))
    assert.deepEqual(fields.map(p=>p.name),i?['main','side']:['samples'])
    assert.deepEqual(fields.map(p=>p.shape.find(Number.isInteger)),i?[13,5]:[7])
    assert.ok(studioForwardRows(fields).every(r=>r.shape.startsWith('[')))
    const steps=i?[
      {moduleId:ids.first,title:'主投影',from:[],inputName:'main',input:fields[0].shape,output:['B',6]},
      {moduleId:ids.second,title:'辅助投影',from:[],inputName:'side',input:fields[1].shape,output:['B',6]},
      {moduleId:ids.join,title:'相加激活',from:[1,2],output:['B',6]},
      {moduleId:ids.score,title:'评分',from:[3],outputName:'scores',output:['B',2]},
      {moduleId:ids.aux,title:'返回辅助特征',from:[3],outputName:'attributes',output:['B',4]}
    ]:[
      {moduleId:ids.filter,title:'信号卷积',from:[],inputName:'samples',input:fields[0].shape,output:['B',11,'L']},
      {moduleId:ids.activate,title:'激活',from:[1],outputName:'response',output:['B',11,'L']}
    ]
    const request={action:'display',model,revision:report.revision,topics:[{title:i?'双路融合':'信号变换',steps}]}
    requests.push(request)
    const receipt=JSON.parse(await execute('dlstudio_graph',request))
    assert.ok(receipt.displayed&&!receipt.exported)
    assert.equal(receipt.topics,1);assert.equal(receipt.revision,report.revision)
    const graph=await command({action:'inspectProject',python:'',model})
    assert.equal(graph.drawing.id,receipt.id);assert.equal(graph.projectId,catalog.projectId)
    const view=studioOverviewView(graph,graph.drawing),scene=view.layout(null,960)
    assert.deepEqual(scene.nodes.filter(n=>n.kind==='input').map(n=>n.label),fields.map(f=>f.name))
    assert.deepEqual(scene.nodes.filter(n=>n.kind==='output').map(n=>n.label),i?['scores','attributes']:['response'])
    const {record,ix}=studioSourceIndex(graph),detail=architectureLayout(record,ix)
    const selected=architectureSelection(detail,i?ids.join:ids.filter)
    assert.equal(selected.lit.size,i?4:2)
    assert.equal(detail.nodes.filter(n=>selected.colour(n)==='linked').length,i?4:2)
    assert.deepEqual(await readdir(folder),['net.py'])
  }
  assert.equal(projects.size,3);assert.equal(new Set(requests.map(r=>r.revision)).size,3)
  assert.deepEqual(skills.map(s=>s.name).sort(),['algorithm-development','dlstudio-algorithm-development','dlstudio-model-graph'])
})

test('rejects project, linked and WindowsApps interpreters, invalid IDs and passthrough sandboxes', async t => {
  const { dir, root, ctx, binding, specs } = await fixture(t)
  const scan = options => scanStudioProject(ctx, binding, options, signal)
  const python = path.join(dir, 'python.exe')
  await writeFile(python, '')
  const alias = path.join(dir, 'alias')
  await writeFile(path.join(root, 'python.exe'), '')
  await symlink(root, alias, process.platform === 'win32' ? 'junction' : 'dir')
  for (const file of [path.join(alias, 'python.exe'), path.join(root, 'python.exe'), path.join(dir, 'WindowsApps', 'python.exe'), 'python']) {
    await assert.rejects(scan({ python: file }), /Python/)
  }
  await assert.rejects(scan({ model: '--run' }), /模型编号/)
  ctx.sandbox.confine = async argv => ({ argv, enforcement: 'full' })
  await assert.rejects(scan({ python }), /沙箱/)
  assert.equal(specs.length, 0)
})

test('rejects malformed, truncated and interrupted output, always reaps handles', async t => {
  const { dir, ctx, binding } = await fixture(t)
  const python = path.join(dir, 'python.exe')
  await writeFile(python, '')
  const valid = 'DLSTUDIO_STATIC_V1 {"models":[],"scanned":0,"warnings":[]}\r\n'
  let terminated = 0, waited = 0
  const controller = new AbortController()
  const run = ({ text = valid, lossy = false, exited = true, cancel = false, exitCode = 0, model = '' }) => {
    ctx.subprocess.spawn = spec => ({
      done: cancel ? new Promise(resolve => {
        spec.signal.addEventListener('abort', () => resolve({ exitCode: null, signal: 'SIGTERM' }))
        controller.abort()
      }) : Promise.resolve({ exitCode, signal: null }),
      collected: { stdout: { readFrom: () => ({ text, lossy }) } },
      terminate() { terminated++ }, async waitForExit() { waited++; return exited },
    })
    return scanStudioProject(ctx, binding, { python, model }, controller.signal)
  }
  assert.deepEqual((await run({})).models, [])
  const wrong = { id: 'f'.repeat(16), name: 'Net', line: 1, file: 'net.py', files: { 'net.py': 'a'.repeat(64) }, nodes: [{}], edges: [], warnings: [] }
  await assert.rejects(run({ model: id, text: 'DLSTUDIO_STATIC_V1 ' + JSON.stringify(wrong) }), /静态分析/)
  for (const options of [{ text: 'secret\n' + valid }, { text: 'DLSTUDIO_STATIC_V1 secret' }, { exitCode: 1 }, { lossy: true }, { exited: false }]) {
    await assert.rejects(run(options), error => !error.message.includes('secret'))
  }
  await assert.rejects(run({ cancel: true }), { name: 'AbortError' })
  assert.equal(terminated, 8)
  assert.equal(waited, terminated)
})

test('auto lookup skips unsafe python, falls back to python3 and propagates the deadline', async t => {
  const { dir, root, ctx, binding } = await fixture(t)
  const python = path.join(dir, 'python3.exe')
  await writeFile(python, '')
  const names = []
  ctx.subprocess.resolveExecutable = async name => {
    names.push(name)
    return name === 'python' ? path.join(root, 'python.exe') : python
  }
  const deadline = new AbortController()
  const timeout = AbortSignal.timeout
  t.mock.method(AbortSignal, 'timeout', ms => ms === 30000 ? deadline.signal : timeout(ms))
  let stopped = false
  ctx.subprocess.spawn = spec => ({
    done: new Promise(resolve => {
      spec.signal.addEventListener('abort', () => resolve({ exitCode: null, signal: 'SIGTERM' }))
      deadline.abort()
    }),
    terminate() { stopped = true }, waitForExit: async () => stopped,
  })
  await assert.rejects(scanStudioProject(ctx, binding, {}, signal), /超时/)
  assert.deepEqual(names, ['python', 'python3'])
  assert.equal(stopped, true)
})
