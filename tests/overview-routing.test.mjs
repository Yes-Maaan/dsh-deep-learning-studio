import {test} from 'node:test'
import assert from 'node:assert/strict'
import {studioOverview,studioOverviewSvg} from '../plugin/core/overview.js'
import {studioOverviewView} from '../client/overview.mjs'

function fork(reverse,topic){
  const modules=[2,3,4,5,6,7,8,9], inputs=[10,11,12,13,14]
  const entries=[[0,2],[0,4],[1,5],[2,6],[3,3],[4,8]]
  const deps=[[2,7],[3,7],[5,7],[6,7],[5,8],[4,8],[7,8],[8,9]]
  const root={id:1,type:'Net'}
  if(topic){modules.unshift(...inputs);deps.unshift(...entries.map(([i,id])=>[inputs[i],id]))}
  else Object.assign(root,{inRefs:entries,conditionalInRefs:[[0,4]],outRefs:[[0,9]]})
  if(reverse){modules.reverse();deps.reverse()}
  return {id:'demo',revision:'demo',title:'分叉',nodes:[root,...modules.map(id=>({id,parent:1,type:(reverse?'变换':'模块')+id,path:`步骤${id}.模块${id}`}))],
    edges:deps.map(([from,to])=>({from,to,conditional:to===4||from===4}))}
}

// Independent segment test using parametric intersection and 1D projection
// for collinear spans. Read the final SVG paths, including exposed references.
function intersects([a,b],[c,d]){
  const sub=([x,y],[u,v])=>[x-u,y-v], cross=([x,y],[u,v])=>x*v-y*u
  const s=sub(b,a), t=sub(d,c), delta=sub(c,a), den=cross(s,t)
  if(den){
    const i=cross(delta,t)/den,j=cross(delta,s)/den
    return i>=0&&i<=1&&j>=0&&j<=1
  }
  if(cross(delta,s))return false
  const k=s[0]?0:1
  return Math.max(Math.min(a[k],b[k]),Math.min(c[k],d[k]))<=Math.min(Math.max(a[k],b[k]),Math.max(c[k],d[k]))
}
function check(scene,context){
  const visible=scene.edges.filter(e=>!e.hidden)
  const paths=[...studioOverviewSvg(scene).matchAll(/<path d="M([^"]+)" stroke=/g)]
  assert.equal(paths.length,visible.length)
  const segments=[]
  paths.forEach(([,path],i)=>{
    const e=visible[i], points=path.split('L').map(s=>s.split(',').map(Number))
    assert.deepEqual(points,e.points)
    for(const [x,y] of points)assert.ok(x>=0&&x<=scene.width&&y>=0&&y<=scene.height)
    for(let j=1;j<points.length;j++){
      const line=points.slice(j-1,j+1)
      if(line[0].join()===line[1].join())continue
      for(const {edge,segment,index} of segments)if(edge!==e&&intersects(line,segment)){
        if(edge.from===e.from&&j<=2&&index<=2)continue
        assert.fail(`${context} ${edge.from}->${edge.to} ${segment.join(' ')} crosses ${e.from}->${e.to} ${line.join(' ')}`)
      }
      for(const n of scene.nodes){
        const x=n.x+.1,y=n.y+.1,u=n.x+n.width-.1,v=n.y+n.height-.1
        const corners=[[x,y],[x,v],[u,v],[u,y],[x,y]]
        for(let k=1;k<corners.length;k++)assert.ok(!intersects(line,corners.slice(k-1,k+1)),`${context} through ${n.id}`)
      }
      segments.push({edge:e,segment:line,index:j})
    }
  })
}
for(const page of [0,1,2])for(const reverse of [false,true])test(`五路共享与条件汇合 · 页面 ${page} · 逆序 ${reverse}`,()=>{
  const g=fork(reverse,false), t=fork(reverse,true)
  const view=studioOverviewView(g,{model:g.id,revision:g.revision,topics:[t,t]},page)
  for(const width of [320,480,720,1120,1440]){
    const pos=s=>s.nodes.map(n=>[n.id,n.serial,n.x,n.y])
    const base=view.layout(null,width)
    assert.equal(base.edges.length,page?20:15)
    assert.ok(base.edges.filter(e=>e.hidden).length<=3)
    const union=structuredClone(base)
    for(const e of base.edges.filter(e=>e.hidden)){
      const target=base.nodes.find(n=>n.id===e.to), origin=base.nodes.find(n=>n.id===e.from)
      assert.ok(target.references.includes(origin.serial))
    }
    for(const [id,input] of [[undefined],[8],[5],...Array.from({length:5},(_,i)=>[undefined,i])]){
      const s=view.layout(null,width,id,input==null?null:{kind:'input',port:input})
      assert.deepEqual(pos(s),pos(base))
      s.edges.forEach((e,i)=>{if(!e.hidden)union.edges[i]=e})
      check(s,`${width} id=${id} input=${input}`)
    }
    assert.ok(union.edges.every(e=>!e.hidden))
    check(union,`${width} combined`)
  }
})

const active=s=>s.nodes.filter(n=>n.active).map(n=>n.id)
test('程序简图、总览、专题和离线函数沿条件、汇合及控制输入追踪，切换时清除',()=>{
  const draw=Function(`return ${studioOverview.toString()}`)()
  for(const topic of [false,true]){
    const g=fork(false,topic), original=structuredClone(g)
    const scene=selectedPort=>draw(g,1,null,{width:480,topic,selectedPort})
    const s=scene(0)
    assert.deepEqual(active(s),['input-0',...topic?[10]:[],2,4,7,8,9,'output-0'])
    assert.ok(s.nodes.find(n=>n.id===4).possible)
    assert.equal(s.nodes.find(n=>n.id===8).possible,false)
    assert.ok(s.edges.filter(e=>e.active).every(e=>!e.hidden&&e.points))
    assert.ok(s.edges.some(e=>e.active&&e.conditional&&e.to===4))
    assert.match(studioOverviewSvg(s),/stroke-width="2.5" stroke-linejoin="round" stroke-dasharray="5 4"/)
    assert.match(studioOverviewSvg(s),/可能路径/)
    assert.deepEqual(active(scene(4)),['input-4',...topic?[14]:[],8,9,'output-0'])
    assert.deepEqual(active(scene()),[])
    assert.deepEqual(g,original)
  }
})

test('嵌套独立返回、复用调用及聚合边不串亮，未知多输出在证据处停止',()=>{
  const wire=(from,fromPort,to,toPort,fromCall=0,toCall=0)=>({from,fromPort,to,toPort,fromCall,toCall})
  const g={nodes:[
    {id:1,inputs:['a','b','c'],outputs:['u','v','w'],inRefs:[[0,2],[1,2],[2,2]],outRefs:[[0,2],[1,2],[2,2]],
      portEdges:[wire(1,0,2,0),wire(1,1,2,1),wire(1,2,2,0,0,1),wire(2,0,1,0),wire(2,1,1,1),wire(2,0,1,2,1)]},
    {id:2,parent:1,outputs:['p','q'],portEdges:[wire(2,0,3,0),wire(2,1,4,0),wire(3,0,2,0),wire(4,0,2,1)]},
    {id:3,parent:2},{id:4,parent:2}
  ],edges:[]}
  for(const selectedPort of [0,1,2]){
    const scene=studioOverview(g,1,null,{selectedPort})
    assert.deepEqual(active(scene),[`input-${selectedPort}`,2,`output-${selectedPort}`])
    assert.equal(scene.edges.filter(e=>e.active).length,2)
  }
  delete g.nodes[1].portEdges
  assert.deepEqual(active(studioOverview(g,1,null,{selectedPort:0})),['input-0',2])
})

test('实测输入仅沿本次端口证据前进，缺失调用关系不回退到静态图',()=>{
  const graph=fork(false,false),options={measured:true,selectedPort:0}
  assert.deepEqual(active(studioOverview(graph,1,null,options)),['input-0'])
  graph.nodes[0].portEdges=[{from:1,fromPort:0,to:2,toPort:0},{from:2,fromPort:0,to:7,toPort:0}]
  assert.deepEqual(active(studioOverview(graph,1,null,options)),['input-0',2,7])
})

test('折叠组按原成员追踪，循环终止，独立出口不通过折叠合并',()=>{
  const graph={nodes:[{id:1,inRefs:[[0,2],[1,4]],outRefs:[[0,3],[1,4]]},
    ...[2,3,4].map(id=>({id,parent:1,path:`stack.${id}`,type:'Layer'}))],edges:[{from:2,to:3},{from:3,to:2}]}
  const s=studioOverview(graph,1,null,{selectedPort:0})
  assert.deepEqual(active(s),['input-0',2,'output-0'])
  assert.deepEqual(s.nodes[2].members,[2,3,4])
})

test('非平面三对三保留全部九条依赖，大图沿六百个调用走到返回',()=>{
  const nodes=Array.from({length:600},(_,i)=>({id:i+2,parent:1,type:'Op'}))
  const graph={nodes:[{id:1,inRefs:[[0,2],[1,3],[2,4]],outRefs:[[0,5],[1,6],[2,7]]},...nodes.slice(0,6)],
    edges:[2,3,4].flatMap(from=>[5,6,7].map(to=>({from,to})))}
  const s=studioOverview(graph,1,null,{width:320,selectedPort:0})
  assert.equal(s.edges.length,15)
  assert.ok(s.edges.every(e=>!e.hidden&&e.points))
  assert.deepEqual(active(s),['input-0',2,5,6,7,'output-0','output-1','output-2'])
  const chain={nodes:[{id:1,inRefs:[[0,2]],outRefs:[[0,601]]},...nodes],edges:nodes.slice(1).map(n=>({from:n.id-1,to:n.id}))}
  const large=studioOverview(chain,1,null,{width:720,selectedPort:0})
  assert.equal(active(large).length,602)
  assert.ok(large.edges.every(e=>e.active&&e.points&&!e.hidden))
})
