import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, readFile, writeFile, symlink, readdir, realpath, rm } from 'node:fs/promises'
import path from 'node:path'
import { tmpdir } from 'node:os'
import { apply } from '../plugin/host/index.js'
import { hash } from '../plugin/host/storage.js'
import { shareCandidates } from '../plugin/core/records.js'

async function fixture(t) {
  const temp = await realpath(tmpdir())
  const dir = await mkdtemp(path.join(temp, 'dlstudio-test-'))
  t.after(async () => {
    assert.equal(path.dirname(await realpath(dir)), temp)
    assert.match(path.basename(dir), /^dlstudio-test-\w{6}$/)
    await rm(dir, { recursive: true })
  })
  const root = path.join(dir, 'project')
  const { mkdir } = await import('node:fs/promises')
  await mkdir(root)
  const python = path.join(dir, 'python.exe')
  await writeFile(python, 'test executable stub, never launched')
  await writeFile(path.join(root, 'settings.json'), '{}')
  await writeFile(path.join(root, 'model.py'), 'pass')
  const projectId = hash(process.platform === 'win32' ? root.toLowerCase() : root)
  const preview = { schemaVersion: 1, status: 'ready', projectId, launchDigest: hash('launch'), model: { file: 'model.py' } }
  const record = {
    ...preview, status: 'completed', createdAt: new Date().toISOString(), runId: 'a'.repeat(32),
    modules: [{ id: 1, path: 'private_name', type: 'Module' }],
    source: { files: { 'model.py': hash('pass') } }, warnings: ['secret'], edges: [],
    graph: { status: 'skipped', nodes: [], edges: [] }, events: [
      { seq: 0, kind: 'enter', callId: 1, moduleId: 1, inputs: [{ path: 'arg', dtype: 'float32', device: 'cpu', shape: [1], stats: { mode: 'missing' }, slice: { start: 0, values: [987654] } }] },
      { seq: 1, kind: 'exit', callId: 1, moduleId: 1 },
    ],
  }
  const sessions = new Map()
  function agent(id) {
    const events = []
    const session = { id, events, inheritedEventCount: 0, get seq() { return events.length }, readEvents: async (a, b) => events.slice(a, b) }
    sessions.set(id, session)
    return { id, session }
  }
  const alice = agent('alice'), bob = agent('bob')
  const host = { mode: 'workspace-write', enforcement: 'full', launched: [], terminated: 0, events: {} }
  const ctx = {
    sessions, commands: { register(c) { host.command = c } }, tools: { register(tool) { host.tool = tool } },
    skills: { register(skill) { (host.skills ??= new Map()).set(skill.name,skill) } },
    effect(fn) { host.dispose = fn() }, on(event, fn) { host.events[event] = fn },
    workingDirectory: { get: () => root, host: () => host.remote },
    sandboxPolicy: { resolve: ({ session }) => ({ mode: host.mode, sessionId: session.id, workspaceRoot: root }) },
    sandbox: { async confine(argv, policy) {
      assert.equal(policy.mode, 'read-only')
      assert.equal(policy.workspaceRoot, root)
      return { enforcement: host.enforcement, argv: ['managed', ...argv] }
    } },
    subprocess: {
      resolveExecutable: async name => name==='python'?python:name,
      spawn(spec) {
        host.launched.push(spec)
        const scan=spec.argv.some(a=>a.endsWith('studio_static.py'))
        const value = scan ? host.graph : spec.argv.includes('--run') ? record : preview
        const done = host.pause ? new Promise(resolve => spec.signal.addEventListener('abort', () => resolve({ exitCode: null, signal: 'SIGTERM' }))) : Promise.resolve({ exitCode: 0, signal: null })
        host.started?.()
        return { done, terminate() { host.terminated++ }, waitForExit: async () => !host.unconfirmed,
          collected: { stdout: { readFrom: () => ({ text: `${host.prefix ?? ''}${scan?'DLSTUDIO_STATIC_V1':'DLSTUDIO_V1'} ${JSON.stringify(value)}\n`, lossy: host.lossy }) } } }
      },
    },
  }
  apply(ctx)
  const signal = new AbortController().signal
  async function send(body, who = alice) {
    const events = who.session.events
    const commandId = String(events.length)
    events.push({ type: 'command/run', data: { name: 'dlstudio', commandId, source: { kind: 'user' } } })
    const result = await host.command.handler({ agent: who, commandId, signal, rawInput: ' ' + JSON.stringify(body) })
    events.push({ type: 'command/done', data: { commandId, ...result } })
    return result.kind === 'success' ? JSON.parse(result.text) : { error: result.text }
  }
  const context = (who = alice, args = {}) => host.tool.execute(args, { agent: who, signal })
  return { host, root, python, record, send, alice, bob, context, reload: () => apply(ctx), pre: { action: 'preflight', python, config: 'settings.json' } }
}

test('环境列表只限当前本地工作区，不能指定探测目录，不启动进程或消耗预检票', async t => {
  const { host, root, send, pre, record } = await fixture(t)
  const request = { action: 'pythonEnvironments', root }
  assert.ok((await send({ ...request, root: path.dirname(root) })).error)
  assert.ok((await send({ ...request, home: path.dirname(root) })).error)
  host.remote = 'remote'
  assert.ok((await send(request)).error)
  host.remote = undefined
  assert.equal(host.launched.length, 0)
  const { ticket } = await send(pre)
  const result = await send(request)
  assert.ok(Array.isArray(result.items))
  assert.equal(host.launched.length, 1)
  assert.equal((await send({ action: 'run', ticket })).runId, record.runId)
})

test('算法技能来源随包提供，核验路径不依赖用户目录或项目进程', async t => {
  const {host,send}=await fixture(t)
  const skill=host.skills.get('algorithm-development')
  assert.equal(skill.source,'bundled')
  assert.deepEqual(host.skills.get('dlstudio-algorithm-development').resourceBase,skill.resourceBase)
  assert.equal(host.skills.get('dlstudio-algorithm-development').content,skill.content)
  assert.equal(skill.invocation.userInvocable,true)
  assert.equal(skill.invocation.modelInvocable,true)
  assert.deepEqual(await send({action:'algorithmSkill'}),{path:skill.path,version:1})
  assert.ok((await send({action:'algorithmSkill',path:'other'})).error)
  host.remote='elsewhere'
  assert.ok((await send({action:'algorithmSkill'})).error)
  assert.deepEqual(host.launched,[])
})

test('只读预检、一票一次、隔离与确认退出', async t => {
  const { host, send, pre, record, bob, root } = await fixture(t)
  assert.equal(host.command.recordInput, false)
  assert.equal(host.tool.name, 'dlstudio_context')
  assert.ok(host.skills.has('dlstudio-model-graph'))
  const before = await readdir(root)
  const { ticket } = await send(pre)
  assert.match(ticket, /^[a-f0-9]{64}$/)
  assert.deepEqual(await readdir(root), before)
  const run = { action: 'run', ticket }
  assert.ok((await send(run, bob)).error)
  assert.equal((await send(run)).runId, record.runId)
  assert.ok((await send(run)).error)
  assert.equal(host.launched.length, 2)
  assert.deepEqual(host.launched[0].argv.slice(0, 5), ['managed', pre.python, '-I', '-B', '-S'])
  assert.deepEqual(host.launched[1].argv.slice(-3), ['--run', '--expect-digest', record.launchDigest])
  assert.equal(host.terminated, 2)
})

for(const mode of ['workspace-write','danger-full-access'])test(`${mode} 部分保护仅允许本次确认的合成前向，不能串用旧运行票据`,async t=>{
  const {host,send,pre,python,root,record,bob}=await fixture(t)
  const source={file:'model.py',line:1},id='f'.repeat(16)
  const signature={entry:{...source,name:'Model',kind:'class'},inputs:[{kind:'tensor',name:'image',shape:['B',3,'H','W']}]}
  host.graph={...source,id,name:'Model',files:{'model.py':hash('pass')},nodes:[{id:1,parent:null,type:'Model',path:'',source,signature}],warnings:[],edges:[]}
  const scan=()=>send({action:'inspectProject',root,model:id,python:''})
  const inputs=[{name:'image',shape:[1,3,224,224],kind:'tensor',dtype:'float32',fill:'zeros'}]
  let revision
  const preview=(fields={})=>send({action:'quickPreview',root,model:id,revision,python,params:{},inputs,...fields})
  const run=(ticket,trustPartial=false,agent)=>send({action:'quickRun',root,ticket,trustPartial},agent)
  host.enforcement='partial'
  host.mode='read-only';revision=(await scan()).revision
  const result=await preview()
  assert.equal(result.ticket,null,result.error);assert.equal(result.allowed,false)
  host.mode=mode;revision=(await scan()).revision
  assert.ok((await preview({inputs:[{...inputs[0],shape:[1,4,224,224]}]})).error)
  assert.ok((await preview({revision:hash('stale')})).error)
  const trusted=await preview()
  assert.ok(trusted.allowed && trusted.partial && trusted.ticket,trusted.error)
  assert.match(trusted.summary,/224, 224/)
  assert.ok((await run(trusted.ticket,false)).error)
  assert.ok((await run(trusted.ticket,true)).error)
  assert.ok((await send({action:'run',ticket:(await preview()).ticket})).error)
  assert.equal((await send(pre)).ticket,null)
  host.enforcement='full';const old=await send(pre)
  assert.ok((await run(old.ticket,true)).error)
  const normal=await preview();host.enforcement='partial'
  assert.ok((await run(normal.ticket,true)).error)
  const cancelled=await preview();await send({action:'cancel'});assert.ok((await run(cancelled.ticket,true)).error)
  const changed=await preview();await writeFile(path.join(root,'model.py'),'new');assert.ok((await run(changed.ticket,true)).error)
  await writeFile(path.join(root,'model.py'),'pass')
  assert.equal(host.launched.filter(q=>q.argv.includes('--run')).length,0)
  delete record.events[0].inputs[0].slice
  const ok=await preview()
  assert.ok((await run(ok.ticket,true,bob)).error)
  const data=await run(ok.ticket,true)
  assert.equal(data.synthetic,true,data.error);assert.equal(data.revision,revision)
  assert.equal(host.launched.filter(q=>q.argv.includes('--run')).length,1)
  assert.equal((await send({action:'list'})).runs[0].synthetic,true)
  assert.ok((await run(ok.ticket,true)).error)
  const exportRequest={action:'exportMeasured',model:id,revision,root,runId:data.runId}
  assert.ok((await send({...exportRequest,revision:hash('wrong')})).error)
  const diagram=await send(exportRequest)
  assert.equal(diagram.measuredCalls,1,diagram.error)
})

test('工作区请求严格绑定实际目录，拒绝越界、只读初始化和不存在的工作树服务',async t=>{
  const {send,root,host}=await fixture(t)
  const before=await readdir(root)
  for(const body of [
    {action:'createProject',root:path.dirname(root),name:'outside'},
    {action:'inspectProject',root:path.dirname(root),python:'',model:''},
    {action:'inspectFile',root,model:'0'.repeat(16),file:'model.py',sha256:hash('pass')},
    {action:'worktree',root,operation:'enter',name:'temp'},
    {action:'repository',root,extra:true},
  ])assert.ok((await send(body)).error)
  host.mode='read-only'
  assert.match((await send({action:'createProject',root,name:'readonly'})).error,/只读/)
  assert.deepEqual(await readdir(root),before)
  assert.equal(host.launched.length,0)
})

test('离线记录持久化，校验所属会话、来源和内容，按调用共享和撤销', async t => {
  const { root, record, send, context, bob, host, reload } = await fixture(t)
  await writeFile(path.join(root, 'local.json'), JSON.stringify(record))
  const { runId, sha256 } = await send({ action: 'adopt', path: 'local.json' })
  assert.match(runId, /^[0-9a-f]{32}$/)
  assert.notEqual(runId, record.runId)
  await host.dispose()
  reload()
  const open = { action: 'open', runId }
  const select = { action: 'select', runId, callId: 1 }
  assert.equal((await send({ action: 'list' })).runs.length, 1)
  assert.ok((await send(open, bob)).error)
  const saved = await send(open)
  assert.equal(saved.sha256, sha256)
  const target = path.join(root, saved.path)
  const data = await readFile(target, 'utf8')
  assert.equal(hash(data), sha256)
  assert.doesNotMatch(data, /987654|secret/)
  const source = { action: 'source', runId, file: 'model.py' }
  assert.deepEqual(await send(source), { path: 'model.py', sha256: hash('pass') })
  assert.ok((await send({ ...source, file: 'other.py' })).error)
  await writeFile(path.join(root, 'model.py'), 'changed')
  assert.ok((await send(source)).error)
  assert.ok((await send({ ...select, callId: 2 })).error)
  assert.ok((await send(select)).selected)
  assert.match(await context(), /调用 #1/)
  assert.doesNotMatch(await context(), /987654|secret|private_name|model.py/)
  assert.doesNotMatch(await context(bob), /调用 #1/)
  assert.doesNotMatch(await context(undefined, { action: 'run' }), /调用 #1/)
  await send({ action: 'revoke' })
  assert.doesNotMatch(await context(), /调用 #1/)
  await send(select)
  await writeFile(target, data + ' ')
  assert.ok((await send(open)).error)
  assert.doesNotMatch(await context(), /调用 #1/)
  assert.equal(host.launched.length, 0)
})

test('原始输入与完整输出分别授权、核实预览、一次使用、撤销且跨会话拒绝',async t=>{
  const {root,record,send,context,bob,alice} = await fixture(t)
  record.events[1].outputs=[{...record.events[0].inputs[0],slice:{start:0,values:[778899]}}]
  await writeFile(path.join(root,'sample.json'),JSON.stringify(record))
  const {runId}=await send({action:'adopt',path:'sample.json'})
  const [input,output]=shareCandidates(record,1)
  const grant=x=>({action:'grant',runId,callId:1,kind:x.kind,index:x.index,checksum:hash(JSON.stringify(x))})
  assert.ok((await send(grant(input))).error)
  await send({action:'select',runId,callId:1})
  assert.doesNotMatch(await context(),/987654|778899/)
  assert.ok((await send({...grant(input),checksum:'bad'})).error)
  assert.ok((await send(grant(input),bob)).error)
  assert.ok((await send(grant(input))).granted)
  assert.ok((await send(grant(output))).error)
  assert.doesNotMatch(await context(bob),/987654|778899/)
  const first=await context(); assert.match(first,/987654/); assert.doesNotMatch(first,/778899/)
  assert.doesNotMatch(await context(),/987654|778899/)
  assert.ok((await send(grant(output))).granted)
  const second=await context(); assert.doesNotMatch(second,/987654/); assert.match(second,/778899/)
  assert.ok((await send(grant(output))).error)
  assert.doesNotMatch(JSON.stringify(alice.session.events),/987654|778899/)
  await send({action:'revoke'})
  assert.doesNotMatch(await context(),/987654|778899/)
})

test('拒绝路径穿越、目录链接、项目不符、远端、只读写入及未知参数', async t => {
  const { root, send, record, host, pre } = await fixture(t)
  const file = path.join(root, 'local.json')
  const adopt = { action: 'adopt', path: 'local.json' }
  await writeFile(file, JSON.stringify({ ...record, projectId: hash('foreign') }))
  assert.ok((await send(adopt)).error)
  await writeFile(file, JSON.stringify(record))
  await symlink(root, path.join(root, 'linked'), 'junction')
  for (const name of ['../local.json', 'linked/local.json', file, '.dlstudio/local.json', 'x:y.json']) {
    assert.ok((await send({ ...adopt, path: name })).error)
  }
  assert.ok((await send({ ...pre, root })).error)
  assert.ok((await send({ ...pre, python: 'python' })).error)
  host.remote = { id: 'remote' }
  assert.ok((await send(pre)).error)
  host.remote = undefined
  host.mode = 'read-only'
  assert.ok((await send(adopt)).error)
  assert.equal(host.launched.length, 0)
  assert.equal((await send(pre)).ticket, null)
  host.mode = 'workspace-write'
  await symlink(root, path.join(root, '.dlstudio'), 'junction')
  assert.ok((await send(adopt)).error)
})

test('部分保护、策略变化、版本变化、输出截断和进程残留均拒绝发布', async t => {
  const { root, send, pre, host, python } = await fixture(t)
  host.enforcement = 'partial'
  assert.equal((await send(pre)).ticket, null)
  host.enforcement = 'full'
  const run = async () => ({ action: 'run', ticket: (await send(pre)).ticket })
  const first = await run()
  host.enforcement = 'partial'
  assert.ok((await send(first)).error)
  host.enforcement = 'full'
  const second = await run()
  host.mode = 'read-only'
  assert.ok((await send(second)).error)
  host.mode = 'workspace-write'
  const third = await run()
  await writeFile(python, 'changed')
  assert.ok((await send(third)).error)
  assert.ok(host.launched.every(s => !s.argv.includes('--run')))
  for (const key of ['lossy', 'prefix', 'unconfirmed']) {
    const request = await run()
    host[key] = 'secret'
    const result = await send(request)
    assert.ok(result.error)
    assert.doesNotMatch(result.error, /secret/)
    delete host[key]
  }
  assert.ok(!(await readdir(root)).includes('.dlstudio'))
})

test('只取消当前会话任务，卸载释放受管进程', async t => {
  const { host, pre, send, bob } = await fixture(t)
  host.pause = true
  for (const dispose of [false, true]) {
    const started = new Promise(resolve => { host.started = resolve })
    const job = send(pre)
    await started
    assert.equal((await send({ action: 'cancel' }, bob)).cancellationRequested, false)
    assert.ok((await send(pre)).error)
    if (dispose) await host.dispose()
    else assert.equal((await send({ action: 'cancel' })).cancellationRequested, true)
    assert.ok((await job).error)
  }
  assert.equal(host.terminated, 2)
})
