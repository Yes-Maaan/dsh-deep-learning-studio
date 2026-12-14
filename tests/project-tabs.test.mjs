import test from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {createProjectTabs} from '../client/project-tabs.mjs'
import {registerExperimentTabs} from '../client/experiments.mjs'
import {studioWorkspaceSession} from '../client/workspaces.mjs'

const identity = text => text
function services(initial=true) {
  let id='s', expanded=initial, attach, active
  const calls=[], listeners=new Set(), list={byId:{s:{id:'s',cwd:'D:/项目'}}}
  const right={
    mounted:{getSnapshot:()=>id, subscribe(fn){listeners.add(fn);return ()=>listeners.delete(fn)}},
    toggleExpanded(){expanded=!expanded;calls.push(['expand',expanded])},
    enterFullscreen(){expanded=true;calls.push(['fullscreen'])},
    isExpanded:()=>expanded,
    active:()=>active,
    openResource(address,options){calls.push(['preview',address,options]);active={contentId:address}},
  }
  const ctx={
    sessions:{list:{getSnapshot:()=>list}},
    inject(names,connect){
      assert.deepEqual(names,['sidebarRight'])
      attach=()=>connect({get:name=>({sidebarRight:right})[name]})
    },
  }
  const tabs=createProjectTabs(null,ctx,identity,studioWorkspaceSession)
  return {...tabs,right,attach,list,calls,listeners,select(next){id=next;for(const fn of listeners)fn()}}
}

for(const expanded of [true,false]) test(`mount, switch and disconnect never take over native expansion (${expanded})`,()=>{
  const s=services(expanded),seen=[]
  const off=s.subscribe(()=>seen.push(s.mounted()))
  assert.equal(s.mounted(),'')
  const detach=s.attach()
  s.select(undefined);s.select('other');s.setExpanded('s',!expanded);s.select('s')
  detach()
  assert.equal(s.listeners.size,0)
  const again=s.attach();off();again()
  assert.deepEqual(seen,['s','','other','s','','s'])
  assert.deepEqual(s.calls,[])
  assert.equal(s.right.isExpanded(),expanded)
})

test('compact page buttons use native actions only for the current session',()=>{
  const s=services(false);s.attach()
  s.setExpanded('other',true);s.setExpanded('s',true);s.setExpanded('s',true)
  s.setExpanded('s',false);s.setExpanded('s',true,true)
  assert.deepEqual(s.calls,[['expand',true],['expand',false],['fullscreen']])
})

test('native router receives encoded session addresses, optional lines and exported HTML',async()=>{
  const s=services();s.attach()
  const address='dsh-resource://file/session/s/%E6%8A%A5%E5%91%8A/a%20%23%25%3F.md'
  const controller=new AbortController()
  const tab={visible:true,signal:controller.signal,actions:{openResource:s.right.openResource}}
  const html='.dlstudio/scope/diagrams/run/model.html'
  assert.equal(await s.openFile('s','D:/项目',html),true)
  s.right.openResource=()=>assert.fail('experiment opens must use their own tab')
  assert.equal(await s.openFile('s','D:/项目','.\\报告\\a #%?.md',11,tab),true)
  assert.equal(await s.openFile('s','D:/项目','报告/a #%?.md',undefined,tab),true)
  controller.abort()
  await assert.rejects(s.openFile('s','D:/项目','报告/a.md',1,tab),{name:'AbortError'})
  assert.deepEqual(s.calls,[
    ['preview','dsh-resource://file/session/s/'+html,{destination:'sidebar'}],
    ['preview',address,{destination:'sidebar',params:{line:11}}],
    ['preview',address,{destination:'sidebar'}],
  ])
})

test('reject traversal, invalid lines, background sessions, remote and changed directories',async()=>{
  const s=services();s.attach()
  for(const path of ['../outside','a/../outside','D:\\a','/a','\\\\host\\file','','a\0b']){
    await assert.rejects(s.openFile('s','D:/项目',path),/相对/)
  }
  await assert.rejects(s.openFile('s','D:/项目','a',0),/正整数/)
  await assert.rejects(s.openFile('other','D:/项目','a'),/前台/)
  for(const workingDirectory of [{path:'D:/other'},{path:'D:/项目',host:'remote'}]){
    s.list.byId.s.projectionValues={workingDirectory}
    await assert.rejects(s.openFile('s','D:/项目','a'),/目录/)
  }
  assert.deepEqual(s.calls,[])
})

test('missing viewer and silently ignored opens are reported in Chinese',async()=>{
  const s=services();s.attach()
  s.right.openResource=()=>{throw new Error('no registered tab')}
  await assert.rejects(s.openFile('s','D:/项目','报告.md'),/查看器/)
  s.right.openResource=()=>{}
  await assert.rejects(s.openFile('s','D:/项目','报告.md'),/预览/)
})

test('two independent guide cards, scoped styles, revision keys, tab cancellation and disposal',async()=>{
  const s=services();s.attach()
  const types=new Map(), bodies=new Map(), cleanup=[],effects=[],requests=[]
  const registry={get:key=>types.get(key),register(def){types.set(def.kind,def);return ()=>types.delete(def.kind)}}
  const scope={get:key=>({sidebarRightTabs:registry})[key],effect(fn){cleanup.push(fn())},slots:{
    inject(name,fn){assert.equal(name,'sidebar.right.pane.tab');cleanup.push(fn())},
    register({key},body){bodies.set(key,body);return ()=>bodies.delete(key)},
  }}
  const ctx={inject(names,fn){assert.ok(names.includes('sidebarRightTabs'));fn(scope)}}
  const react={createElement:(type,props,...children)=>({type,props,children}),useSyncExternalStore:(_,read)=>read(),
    useState:value=>[value,()=>{}],useEffect:fn=>effects.push(fn())}
  const bridge=(_,binding,signal)=>({experiments(){requests.push({binding,signal});return {items:[]}}})
  const css=await readFile(new URL('../client/experiments.css',import.meta.url),'utf8')
  registerExperimentTabs(react,ctx,identity,'unrelated{}'+css,s,studioWorkspaceSession,bridge)
  assert.deepEqual([...types.values()].map(def=>def.guide[0].title()),['实验计划','报告与结论'])
  assert.equal(bodies.size,2)
  for(const def of types.values()){
    assert.equal(def.title(),def.guide[0].title());assert.equal(def.patterns,undefined)
    const Body=bodies.get(def.id),controller=new AbortController()
    const tab={id:'tab',navigation:{revision:1},signal:controller.signal,visible:false,actions:{bindCommands:()=>()=>{}}}
    const render=()=>Body({sessionId:'s',useSessions:fn=>fn(s.list),useWorkspaces:fn=>fn({}),useTabInfo:()=>({tab})})
    assert.equal(render(),null)
    tab.visible=true
    const [style,page]=render().children
    assert.match(style.children[0],/\.dls-exp-page/);assert.doesNotMatch(style.children[0],/unrelated/)
    assert.equal(page.props.page,def.guide[0].id)
    tab.navigation.revision++
    assert.notEqual(page.props.key,render().children[1].props.key)
    const current=render().children[1]
    current.type(current.props);await Promise.resolve()
    const request=requests.at(-1)
    assert.deepEqual(request.binding,{sessionId:'s',workspace:'D:/项目'})
    assert.equal(request.signal.aborted,false)
    s.list.byId.s.cwd='D:/other'
    assert.notEqual(current.props.key,render().children[1].props.key)
    await assert.rejects(current.props.openFile('报告/a.md'),/目录/)
    s.list.byId.s.cwd='D:/项目'
    if(def.guide[0].id==='plans')controller.abort()
    for(const release of effects.splice(0))release()
    assert.equal(request.signal.aborted,true)
  }
  assert.equal(requests.length,2)
  for(const release of cleanup.reverse())release()
  assert.equal(types.size,0);assert.equal(bodies.size,0)
})
