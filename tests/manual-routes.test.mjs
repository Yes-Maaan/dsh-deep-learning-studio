import test from 'node:test'
import assert from 'node:assert/strict'
import {studioManualRoutes} from '../client/manual-routes.mjs'

const node=(id,x,y,width=100,height=64)=>({id,x,y,width,height,inputs:['x'],outputs:['value']})
function port(n,out,index){
  if(index==null)return n.x+n.width/2
  return n.x+15+(n.width-30)*(index+.5)/(out?n.outputs:n.inputs).length
}
function connect(a,b,patch={}){
  return {a,b,input:0,output:0,...patch}
}

function check(nodes,links,moved){
  const before=structuredClone({nodes,links})
  const result=studioManualRoutes(nodes,links,new Set(moved),port)
  assert.deepEqual({nodes,links},before)
  assert.equal(result.length,links.length)
  for(const [i,e] of result.entries()){
    for(const k of ['a','b','output','input','conditional','feedback','evidence','tensorId'])assert.equal(e[k],links[i][k])
    assert.equal(e.x1,port(e.a,true,e.output))
    assert.equal(e.x2,port(e.b,false,e.input))
    const head=`M${e.x1} ${e.a.y}`
    assert.ok(e.path.startsWith(head+'V'),e.path)
    let x=e.x1,y=e.a.y
    const segments=e.path.slice(head.length).match(/[HV][^HV]+/g)
    for(const [index,command] of segments.entries()){
      const n=Number(command.slice(1))
      assert.ok(Number.isFinite(n),command)
      const endX=command[0]==='H'?n:x,endY=command[0]==='V'?n:y
      if(!index || index===segments.length-1)assert.ok(endY<y,`expected upward terminal segment ${e.path}`)
      for(const card of nodes){
        assert.ok(Math.max(x,endX)<=card.x || Math.min(x,endX)>=card.x+card.width ||
          Math.max(y,endY)<=card.y || Math.min(y,endY)>=card.y+card.height,`${e.path} hits ${JSON.stringify(card)}`)
      }
      x=endX;y=endY
    }
    assert.equal(x,e.x2)
    assert.equal(y,e.b.y+e.b.height+3)
  }
  return result
}

test('移动节点保留端口、方向、张量身份和证据，不污染原有边',()=>{
  const a=node(1,-218.5,100),b=node(2,25,-196,227)
  a.outputs=['map','x'];b.inputs=['foo','bar','baz']
  const e=connect(a,b,{input:2,output:0,tensorId:45,conditional:true,evidence:[{from:1,to:2}],
    x1:0,x2:0,path:'M0 0V-1',forks:[{x:0,y:0}],lane:2,track:8,endTrack:7})
  const [after]=check([a,b],[e],[b])
  assert.notEqual(after,e)
  for(const key of ['forks','lane','track','endTrack'])assert.ok(!(key in after))
})

test('移动未连线节点只调整被挡住的旧路径，其他路径和分叉保持原样',()=>{
  const a=node(1,0,250),b=node(2,0,-100),c=node(3,450,250),d=node(4,450,-100),wall=node(5,-10,72)
  const blocked=connect(a,b,{x1:50,x2:50,path:'M50 250V-33'})
  const safe=connect(c,d,{x1:500,x2:500,path:'M500 250V-33'})
  const nodes=[a,b,c,d,wall],links=[blocked,safe]
  assert.deepEqual(check([a,b,c,d],links,[]),links)
  const after=check(nodes,links,[wall])
  assert.notEqual(after[0].path,blocked.path)
  assert.equal(after[1],safe)
  const shifted=node(6,165,45,91)
  const horizontal=connect(a,d,{x1:50,x2:500,path:'M50 250V85H500V-33'})
  assert.notEqual(check([a,b,c,d,shifted],[horizontal],[shifted])[0].path,horizontal.path)
})

test('相同高度、竖直逆序、反馈、自环与长距离跳连均从输出上方绕到输入下方',()=>{
  const a=node(1,-50,-30),b=node(2,76,-30),c=node(3,-50,60),d=node(4,-50,150000)
  const nodes=[a,b,c,d,node(5,76,60),node(6,-210,60),node(7,0,67000,290,536)]
  check(nodes,[connect(a,b),connect(a,c,{feedback:true}),connect(a,a,{feedback:true}),connect(d,a),connect(a,d)],nodes)
})

test('同源分叉在新坐标重算，条件不同或来源不明时不保留旧圆点',()=>{
  const a=node(1,0,200),b=node(2,-180,0),c=node(3,180,0)
  const old=connect(a,b,{x1:50,x2:-130,path:'M50 200V132H-130V67',forks:[{x:900,y:400}]})
  const [left,right]=check([a,b,c],[old,connect(a,c)],[c])
  assert.deepEqual(left.forks,[{x:50,y:132}]);assert.ok(!right.forks)
  const straight=node(4,0,0)
  const [side]=check([a,b,straight],[old,connect(a,straight)],[straight])
  assert.deepEqual(side.forks,[{x:50,y:132}])
  assert.ok(check([a,b,c],[old,connect(a,c,{conditional:true})],[c]).every(e=>!e.forks))
  a.outputs=['x','y']
  assert.ok(check([a,b,c],[connect(a,b,{output:undefined}),connect(a,c,{output:undefined})],[a]).every(e=>!e.forks))
})

test('同一模块不同端口互不借用分叉，平移仅触及一个端口时保留另一端口',()=>{
  const a=node(1,0,200,180), b=node(2,-180,0), c=node(3,180,0), d=node(4,390,0)
  a.outputs=['first','second']
  const link=connect(a,c,{output:1,x1:127.5,x2:230,path:'M127.5 200V132H230V67',forks:[{x:230,y:132}]})
  const second=connect(a,d,{output:1,x1:127.5,x2:440,path:'M127.5 200V132H440V67'})
  const wires=check([a,b,c,d],[connect(a,b),link,second],[b])
  assert.equal(wires[1],link)
  assert.equal(wires[2],second)
  assert.ok(!wires[0].forks)
})

test('多排交错障碍物之间的任意有向连线都避开卡片',()=>{
  const nodes=[]
  for(let i=0;i<30;i++){
    const x=i%5*180-375+(i*7%18),y=Math.floor(i/5)*130-260+(i*13%31)
    nodes.push(node(i,x,y,118+(i*11%15),53+(i*3%15)))
  }
  const links=nodes.flatMap(a=>nodes.filter(b=>a!==b).map(b=>connect(a,b)))
  const first=check(nodes,links,nodes)
  const again=studioManualRoutes(nodes,links,new Set(nodes),port)
  assert.deepEqual(first.map(e=>e.path),again.map(e=>e.path))
})

test('长链平移单节点不重排整张图，仅重算关联两条线',t=>{
  const nodes=Array.from({length:600},(_,i)=>node(i,0,-i*118))
  const links=nodes.slice(1).map((b,i)=>connect(nodes[i],b,{x1:50,x2:50,path:`M50 ${nodes[i].y}V${b.y+b.height+3}`}))
  nodes[300].x=230.5
  const start=performance.now()
  const result=studioManualRoutes(nodes,links,new Set([nodes[300]]),port)
  t.diagnostic(`600 个节点，单卡局部重算 ${(performance.now()-start).toFixed(2)} 毫秒`)
  assert.deepEqual(result.flatMap((e,i)=>e===links[i]?[]:[i]),[299,300])
  assert.equal(result[299].x2,280.5)
  assert.equal(result[300].x1,280.5)
})
