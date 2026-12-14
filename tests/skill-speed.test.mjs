import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { realpath } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { apply } from '../plugin/host/index.js'

// Opt in with DLSTUDIO_BENCH_PYTHON set to a trusted absolute interpreter.
// Local static analysis only. No DSH startup, model import or inference.
const python=process.env.DLSTUDIO_BENCH_PYTHON
test('StackedTransformer 本地静态检查，同一组四次检查及一次提交', {skip:!python},async t=>{
  const root=await realpath(new URL('../examples/stacked/',import.meta.url))
  const scanner=fileURLToPath(new URL('../plugin/python/studio_static.py',import.meta.url))
  const model='5d71736e1648fabd'
  const argv=[python,'-I','-B','-S',scanner,'--project',root,'--model',model]
  const session={id:'bench',inheritedEventCount:0}
  const exec={agent:{id:session.id,session},signal:new AbortController().signal}
  const tools=new Map()
  let launches=0
  apply({sessions:new Map([[session.id,session]]),commands:{register(){}},skills:{register(){}},
    tools:{register:tool=>tools.set(tool.name,tool)},on(){},effect(fn){t.after(fn())},
    workingDirectory:{get:()=>root,host:()=>undefined},
    sandboxPolicy:{resolve:()=>({workspaceRoot:root,mode:'read-only',sessionId:session.id})},
    sandbox:{async confine(input){assert.deepEqual(input,argv);return {argv:['fixture',...input],enforcement:'partial'}}},
    subprocess:{resolveExecutable:async()=>python,spawn(options){
      assert.deepEqual(options.argv,['fixture',...argv])
      launches++
      const text=execFileSync(python,argv.slice(1),{encoding:'utf8',maxBuffer:2*1024*1024,timeout:30000})
      return {done:Promise.resolve({exitCode:0,signal:null}),terminate(){},waitForExit:async()=>true,
        collected:{stdout:{readFrom:()=>({text})}}}
    }}})
  const call=args=>tools.get('dlstudio_graph').execute({model,...args},exec)
  const warm=await call({action:'inspect'})
  const {revision}=JSON.parse(warm)
  assert.ok(revision)
  for(const reuse of [false,true,true,false,false,true]){
    const start=performance.now(),before=launches
    for(let i=0;i<4;i++){
      const args=reuse && i?{action:'inspect',revision}:{action:'inspect'}
      assert.equal(await call(args),warm)
    }
    assert.equal(JSON.parse(await call({action:'display',revision})).revision,revision)
    const elapsed=performance.now()-start
    assert.equal(launches-before,reuse?2:5)
    t.diagnostic(`${reuse?'绑定版本':'逐次重扫'} ${launches-before} 次静态进程，共 ${elapsed.toFixed(1)} ms`)
  }
})
