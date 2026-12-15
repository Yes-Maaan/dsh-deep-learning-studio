import test from 'node:test'
import assert from 'node:assert/strict'
import {Script} from 'node:vm'
import {createHash} from 'node:crypto'
import {renderStudioAtlas} from '../plugin/host/atlas.js'

const source={file:'src/model.py',line:7}
function decode(html){
  const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/gi)]
  assert.equal(scripts.length,1)
  new Script(scripts[0][1])
  const hash=createHash('sha256').update(scripts[0][1]).digest('base64')
  assert.ok(html.includes(`script-src 'sha256-${hash}'`))
  return JSON.parse(/^const graphs=(.*);\n/.exec(scripts[0][1])[1])
}
function linear(){
  const signature={entry:{...source,name:'make_net',kind:'factory'},inputs:[{name:'samples',kind:'tensor',shape:['B',8],dtype:'float32',example:[16,8],source}]}
  return {name:'Projection',...source,nodes:[{id:1,type:'Linear',operator:{kind:'Linear',inFeatures:8,outFeatures:3},path:'',inputs:['samples'],outputs:['logits'],signature,source}]}
}

test('入口声明、示例、给定、静态推导和重复实测分别呈现',()=>{
  const graph=linear(),before=structuredClone(graph)
  const measured=[{modulePath:'',callId:1,inputs:[[5,8]],outputs:[[5,3]]},{modulePath:'',callId:2,inputs:[[1,8]],outputs:[[1,3]]},{modulePath:'extra.norm',callId:3,inputs:[[1,3]],outputs:[[1,3]]}]
  const html=renderStudioAtlas([graph],{shapes:[[2,8]],measured})
  const [model]=decode(html)
  assert.deepEqual(graph,before)
  assert.deepEqual(model.flow.nodes[1].inputs[0],{name:'samples',shape:[2,8],evidence:'given'})
  assert.deepEqual(model.flow.nodes[1].outputs[0].shape,[2,3])
  assert.equal(model.flow.nodes[1].outputs[0].evidence,'inferred')
  assert.equal(model.calls.length,3)
  assert.equal(model.calls[2].moduleId,undefined)
  assert.match(model.pages[1].html,/2×3/)
  for(const s of ['make_net','[B, 8]','[16, 8]','[2, 8]','[2, 3]','[5, 3]','extra.norm','3 次调用','y = xWᵀ + b','src/model.py · L7'])assert.ok(html.includes(s),s)
  assert.doesNotMatch(html,/id="c0-(?:training|rollout|loss)"/)
  const bare=renderStudioAtlas([graph])
  assert.doesNotMatch(bare,/id="c0-measured"/)
  assert.deepEqual(decode(bare)[0].flow.nodes[1].outputs[0].shape,['B',3])
})

test('可选布尔开关的占位符不冒充 None，实测不完整时保留限制说明',()=>{
  const graph=linear()
  graph.nodes[0].signature.inputs.push({name:'auxiliary',kind:'bool',optional:true})
  const html=renderStudioAtlas([graph],{shapes:[[1,8],null],measured:[{modulePath:'',callId:1,inputs:[[1,8]],outputs:[[1,3]]}],partial:true})
  assert.doesNotMatch(html,/auxiliary · 可选<\/td>[^\n]*?<td>None<\/td>/)
  assert.match(html,/采集不完整.*采集说明/)
  assert.doesNotMatch(html,/无法核实所有来源或调用/)
})

test('推荐形状和类型保留在简图与入口表，给定值和显式 None 各自独立',()=>{
  const graph=linear(),root=graph.nodes[0]
  delete root.operator
  root.inputs=['t','context','mask']
  root.signature.inputs=[
    {name:'t',kind:'tensor',recommendedShape:['B'],recommendedDtype:'float32'},
    {name:'context',kind:'tensor',recommendedShape:['B','S',64],recommendedDtype:'float16'},
    {name:'mask',kind:'tensor',optional:true,recommendedShape:['L','S'],recommendedDtype:'bool'}
  ]
  const html=renderStudioAtlas([graph]),[model]=decode(html)
  assert.deepEqual(model.flow.nodes[1].inputs.map(p=>p.evidence),['recommended','recommended','recommended'])
  for(const text of ['推荐 [B] · float32','推荐 [B, S, 64] · float16','启用时推荐 [L, S] · bool'])assert.ok(html.includes(text),text)
  assert.match(model.overviews[1].html,/推荐 \[L,S\] · bool/)
  const [concrete]=decode(renderStudioAtlas([graph],{shapes:[[2],[2,32,64],null]}))
  assert.equal(concrete.flow.nodes[1].inputs[1].evidence,'given')
  assert.equal(concrete.flow.nodes[1].inputs[2].isNone,true)
  assert.match(concrete.overviews[1].html,/mask · None/)
  assert.deepEqual(concrete.flow.nodes[1].inputs[1].shape,[2,32,64])
  Object.assign(root.signature.inputs[0],{recommendedShape:['</script>INJECTED'],recommendedDtype:'secret_INJECTED'})
  assert.doesNotMatch(renderStudioAtlas([graph]),/INJECTED/)
})

test('二维卷积符号推导保留空间轴表达式与附加约束，公式只由算子证据触发',()=>{
  const graph=linear(),root=graph.nodes[0]
  root.type='Conv2d'
  root.operator={kind:'Conv2d',inChannels:3,outChannels:12,kernelSize:3,stride:2,padding:1,dilation:1}
  Object.assign(root.signature.inputs[0],{shape:['B',3,'H','W'],example:[1,3,224,224],divisible:{2:4},whenNone:{param:'grid',shape:['B',3,'S','S']}})
  const html=renderStudioAtlas([graph])
  assert.deepEqual(decode(html)[0].flow.nodes[1].outputs[0].shape,['B',12,'⌈H/2⌉','⌈W/2⌉'])
  for(const s of ['H 须能被 4 整除','grid 为空时','⌈H/2⌉','膨胀率','L′ = ⌊'])assert.ok(html.includes(s),s)
  delete root.operator
  assert.doesNotMatch(renderStudioAtlas([graph]),/id="c0-formula"/)
})

test('对话专题使用共享布局，独立编号、导出标识与实测记录隔离',()=>{
  const graph=linear(),topic={name:'专题1',title:'输入与输出 分步复核',nodes:[
    {id:1,path:'',type:'对话复核',inputs:['[B,H,W,2]'],outputs:['[B,H/2,W/2,2]'],inRefs:[[0,2]],outRefs:[[0,2]],source},
    {id:2,path:'步骤1.模块1',parent:1,type:'步骤',inputs:['[B,H,W,2]'],outputs:['[B,H/2,W/2,2]'],source}
  ]}
  const html=renderStudioAtlas([graph,topic],{supplemental:true,measured:[{modulePath:'',callId:1,inputs:[[4,8]],outputs:[[4,3]]}],shapes:[[2,8]]})
  const [main,extra]=decode(html)
  assert.equal(main.calls.length,1)
  assert.deepEqual(extra.calls,[])
  assert.deepEqual(extra.given,[])
  assert.equal(extra.name,topic.title)
  assert.match(extra.pages[1].html,/对话技能补充 · 非实测/)
  assert.match(extra.pages[1].html,/\[B,H\/2,W\/2,2\]/)
  assert.doesNotMatch(main.pages[1].html,/对话技能补充/)
  assert.match(html,/id="c0-topics"[\s\S]*?data-model="1" data-figure="1"/)
  assert.doesNotMatch(html,/id="c1-measured"/)
  assert.ok(html.indexOf('id="c0-topics"')<html.indexOf('id="c0-shapes"'))
})

test('训练、损失和递推说明须有来源，文本转义且不能写入实测',()=>{
  const graph=linear()
  const notes=['training','loss','rollout'].map(kind=>({moduleId:1,kind,title:'说明',text:'对话修订 </script><script>1</script> & <b>示例</b>',source,callId:4,outputs:[[9123]]}))
  const html=renderStudioAtlas([graph],{notes})
  const [model]=decode(html)
  assert.deepEqual(model.calls,[])
  for(const note of notes)assert.ok(html.includes(`id="c0-${note.kind}"`))
  assert.match(html,/对话补充 · 非实测 · src\/model.py · L7/)
  assert.match(html,/&lt;\/script&gt;&lt;script&gt;1&lt;\/script&gt; &amp; &lt;b&gt;/)
  assert.doesNotMatch(html,/9123|id="c0-measured"/)
  const noSource=renderStudioAtlas([graph],{notes:[...notes.map(({source,...note})=>note),{moduleId:1,title:'补充',kind:'overview',text:'待核对'}]})
  assert.doesNotMatch(noSource,/id="c0-(?:training|rollout|loss)"/)
  assert.doesNotMatch(noSource,/对话修订/)
  assert.match(noSource,/非实测 · 未附位置/)
})

test('会话图册默认首专题，可指定程序或其他专题，入口和说明保留原模块编号',()=>{
  const graph=linear(),topic={title:'分组复核',nodes:[
    {id:1,path:'',type:'对话复核',inputs:['[B,8]'],outputs:['[B,3]'],inRefs:[[0,2]],outRefs:[[0,2]],source},
    {id:2,parent:1,path:'步骤1.模块1',type:'投影 + 偏置（× 2）',inputs:['[B,8]'],outputs:['[B,3]'],source}
  ]}
  const notes=[{moduleId:1,kind:'module',title:'投影',text:'保留批次轴',source}]
  const models=[graph,topic,{...topic,title:'最后一轴'}]
  for(const [initialTopic,expected] of [[undefined,1],[0,0],[2,2],[-1,1],[3,1],['</script><script>bad()',1]]){
    const html=renderStudioAtlas(models,{initialTopic,supplemental:true,notes,shapes:[[7,8]]})
    assert.ok(html.includes(`const initialTopic=${expected};`))
    const [main,first,second]=decode(html)
    assert.equal(first.nodes[1].original,1)
    assert.equal(first.nodes[1].type,topic.nodes[1].type)
    assert.equal(second.name,'最后一轴')
    assert.deepEqual(main.flow.nodes[1].outputs[0].shape,[7,3])
    for(const text of ['返回程序图','全部专题','进入原模块','保留批次轴','data-note="1"','详细端口图','返回简图','形状总表','源码依据','selector.value=initialTopic'])assert.ok(html.includes(text),text)
    assert.doesNotMatch(html,/bad\(\)|innerHTML|insertAdjacentHTML|document\.write\(/)
    assert.match(first.overviews[1].html,/非实测/)
    assert.match(first.overviews[1].html,/投影/)
    assert.doesNotMatch(main.overviews[1].html,/对话补充/)
  }
  assert.match(renderStudioAtlas(models,{initialTopic:1}),/const initialTopic=0;/)
  assert.match(renderStudioAtlas([graph],{supplemental:true}),/const initialTopic=0;/)
})

test('专题步骤标题拒绝原始 HTML 和敏感字段，简图和详细图仅接受文本',()=>{
  const graph=linear(),topic={title:'<img src=x onerror="INJECTED">',nodes:[
    {id:1,path:'',type:'对话复核',inputs:['[B,8]'],outputs:['[B,3]']},
    {id:2,parent:1,path:'步骤1.模块2',type:'</text><script>INJECTED</script>',inputs:['[INJECTED<]']},
    {id:3,parent:1,path:'步骤2.模块1',type:'secret_INJECTED'}
  ]}
  const html=renderStudioAtlas([graph,topic],{supplemental:true})
  const [,extra]=decode(html)
  assert.equal(extra.nodes[1].original,undefined)
  assert.doesNotMatch(html,/INJECTED|onerror=/i)
  for(const data of [extra.pages,extra.overviews])for(const page of Object.values(data))assert.doesNotMatch(page.html,/<script|<img|onerror=|<foreignObject/i)
})

test('剔除敏感字段、原始诊断、未知补充类型和伪造形状',()=>{
  const graph=linear(),sig=graph.nodes[0].signature
  Object.assign(sig.entry,{file:'C:\\PRIVATE_RAW\\x.py',name:'secret_PRIVATE_RAW'})
  Object.assign(sig.inputs[0],{shape:['</script>PRIVATE_RAW',8],evidence:'PRIVATE_RAW',source:{file:'../PRIVATE_RAW.py',line:1}})
  sig.warnings=['PRIVATE_RAW']
  const note={moduleId:1,kind:'overview',title:'说明',text:'api_key=PRIVATE_RAW'}
  const html=renderStudioAtlas([graph],{notes:[note,{...note,text:'位置 C:\\PRIVATE_RAW\\x.py'},{...note,text:'PRIVATE_RAW',kind:'measured'}],measured:[{modulePath:'../PRIVATE_RAW',callId:1},{modulePath:'',callId:2,inputs:[['PRIVATE_RAW']],outputs:[],value:'PRIVATE_RAW'}],shapes:[['PRIVATE_RAW']]})
  decode(html)
  assert.doesNotMatch(html,/PRIVATE_RAW|\bfetch\(|<script\s+src|<link\s|onerror=/i)
})

test('各图包含独立样式与标记，离线导出只使用本地 SVG 和二倍画布',()=>{
  const html=renderStudioAtlas([linear()])
  for(const model of decode(html))for(const {width,height,html:svg} of Object.values(model.pages)){
    assert.ok(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"'))
    assert.ok(svg.includes(`width="${width}" height="${height}"`))
    assert.match(svg,/<style>[\s\S]*?\.node rect[\s\S]*?<\/style>/)
    assert.match(svg,/<marker id="arrow"/)
    assert.doesNotMatch(svg,/<script|(?:src|href)=|NaN|undefined/)
  }
  for(const s of ['img-src blob:','导出 SVG','导出 PNG · 2×','image/svg+xml','data.width*2','data.height*2',"canvas.toBlob(resolve,'image/png')",'URL.revokeObjectURL'])assert.ok(html.includes(s),s)
})

test('端口汇合与条件输出给出来源，不猜测广播运算的具体类型',()=>{
  const graph=linear(),root=graph.nodes[0]
  delete root.operator
  root.type='Block'
  root.inRefs=[[0,2]]
  root.outRefs=[[0,2]]
  root.conditionalOutRefs=[[0,2]]
  const transforms=[{kind:'Broadcast'}]
  root.portEdges=[{from:1,fromPort:0,to:2,toPort:0},{from:1,fromPort:0,to:1,toPort:0,transforms},{from:2,fromPort:0,to:1,toPort:0,conditional:true,transforms}]
  graph.nodes.push({id:2,parent:1,path:'projection',type:'Linear',operator:{kind:'Linear',inFeatures:8,outFeatures:8}})
  const html=renderStudioAtlas([graph])
  const [model]=decode(html)
  assert.match(html,/id="c0-branches"/)
  assert.match(html,/广播运算/)
  assert.match(html,/projection<\/button>（条件）/)
  assert.doesNotMatch(html,/残差加法/)
  assert.deepEqual(model.flow.nodes[1].outputs[0].shape,['B',8])
})

test('窗口注意力需有算子证据，输出维度与共享推导一致',()=>{
  const root={id:1,path:'',type:'Window',inputs:['x'],portEdges:[],operator:{kind:'Window',windowAttention:true,numHeads:4,embedDim:16}}
  const read=()=>decode(renderStudioAtlas([{nodes:[root]}],{shapes:[[1,7,9,16]]}))[0].flow.nodes[1].outputs[0].shape
  assert.deepEqual(read(),[1,7,9,16])
  delete root.operator.windowAttention
  assert.equal(read(),null)
})

test('保留条件端口、网格采样、移轴和补齐合并的形状依据',()=>{
  const root={id:1,path:'',type:'Transform',inputs:['x','grid'],outputs:['y'],portEdges:[true,false].map(isNone=>({
    from:1,to:1,fromPort:0,toPort:0,when:{port:1,isNone},transforms:[
      ...isNone?[]:[{kind:'GridSample',gridPort:1}],{kind:'Movedim',dims:[1,-1]},{kind:'PatchMergingPad'}
    ]
  }))}
  for(const [grid,out] of [[null,[1,4,5,12]],[[1,12,14,2],[1,6,7,12]]]){
    const html=renderStudioAtlas([{nodes:[root]}],{shapes:[[1,3,7,9],grid]})
    assert.deepEqual(decode(html)[0].flow.nodes[1].outputs[0].shape,out)
    for(const label of ['grid 为空','grid 非空','网格采样（grid）','Movedim(1, -1)','补齐后合并相邻块'])assert.ok(html.includes(label),label)
  }
})
