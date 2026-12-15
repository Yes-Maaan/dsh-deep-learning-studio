import test from 'node:test'
import assert from 'node:assert/strict'
import {validateStudioInputs,resolveStudioDraft,studioDtypes,studioInputBytes,studioInputSize} from '../plugin/core/input-spec.js'
import {studioForwardRows,studioForwardGate,studioForwardEdit,studioForwardSummary} from '../client/forward.mjs'

const entry={file:'src/model.py',name:'Swin',kind:'class',line:3}
const tensor=(name,shape,dtype='float32',fill='zeros')=>({name,kind:'tensor',shape,dtype,fill})
const image={name:'x',kind:'tensor',shape:['B',3,224,224],dtype:'float32',example:[1,3,224,224]}
const sig={entry,inputs:[image]}
const input=tensor('x',[1,3,224,224])
const check=(values,signature=sig,params={})=>validateStudioInputs(signature,values,params)

test('签名保留符号，示例不自动套用，B=1 产生确定的合成输入',()=>{
  const rows=studioForwardRows(sig.inputs)
  assert.equal(rows[0].shape,'[B, 3, 224, 224]')
  assert.throws(()=>resolveStudioDraft(sig,rows,'',{}),/B/)
  assert.deepEqual(resolveStudioDraft(sig,rows,'B = 1',{}),{entry,inputs:[input],params:{},seed:17})
  assert.deepEqual(resolveStudioDraft(sig,[{...rows[0],shape:'[1,3,224,224]'}],'',{}).inputs,[input])
  for(const bad of ['B=-1','B=0','B=1.2','B=1, B=2','B=1, X=1','B=1e3'])assert.throws(()=>resolveStudioDraft(sig,rows,bad,{}))
  for(const shape of ['','[1,3,224,224','1,,3,224,224','[?,3,224,224]','[1,3,0xE0,224]'])assert.throws(()=>resolveStudioDraft(sig,[{...rows[0],shape}],'',{}))
})

test('双输入跨端口绑定，校验固定轴、整除、类型、共享维和显式 None',()=>{
  const signature={entry,inputs:[{name:'src',kind:'tensor',shape:['B','S',8],divisible:{1:4}},
    {name:'mask',kind:'tensor',dtype:'bool',shape:['B','S'],optional:true,default:null}]}
  const values=[tensor('src',[2,12,8]),tensor('mask',[2,12],'bool')]
  const rows=studioForwardRows(signature.inputs)
  assert.equal(rows[1].kind,'none')
  rows[1]={...rows[1],kind:'tensor',shape:'[2, 12]'}
  assert.deepEqual(resolveStudioDraft(signature,rows,'',{}).inputs,values)
  assert.throws(()=>check([values[0],tensor('mask',[3,12],'bool')],signature),/共享维/)
  assert.throws(()=>check([tensor('src',[2,12,9]),values[1]],signature),/固定/)
  assert.throws(()=>check([tensor('src',[2,11,8]),values[1]],signature),/整除/)
  assert.throws(()=>check([values[0],tensor('mask',[2,12])],signature),/类型/)
  assert.throws(()=>check([values[0],{...values[1],fill:'randn'}],signature),/填充/)
  assert.throws(()=>check(values.slice().reverse(),signature),/顺序/)
  assert.throws(()=>check([values[0]],signature),/数量/)
})

test('可选 grid 缺省时启用另外一组共享尺寸',()=>{
  const signature={entry,inputs:[{name:'a',kind:'tensor',shape:['B','H']},
    {name:'b',kind:'tensor',shape:['B','Hc'],whenNone:{param:'grid',shape:['B','H']}},
    {name:'grid',kind:'tensor',optional:true,default:null}]}
  const values=[tensor('a',[1,8]),tensor('b',[1,4])]
  assert.equal(studioForwardRows(signature.inputs)[1].shape,'[B, H]')
  assert.throws(()=>check([...values,{name:'grid',kind:'none',value:null}],signature),/共享维/)
  assert.doesNotThrow(()=>check([...values,tensor('grid',[1,4,2])],signature))
})

test('不信任入口、字段、输入名、构造参数及原型链，输出与原请求独立',()=>{
  for(const delta of [{name:'a.b'},{name:'class'},{name:'__proto__'},{file:'../a.py'},{file:'/a.py'},{file:'.dlstudio/a.py'},
    {file:'D:/a.py'},{file:'a\\b.py'},{kind:'unsupported'},{line:0},{kind:'preset'},{required:['prototype']}])
    assert.throws(()=>check([input],{...sig,entry:{...entry,...delta}}))
  for(const delta of [{entry},{name:'other'},{fill:'empty'},{dtype:'constructor'},{kind:'unknown'},{keywordOnly:true},{value:0}])
    assert.throws(()=>check([{...input,...delta}]))
  assert.throws(()=>check([Object.assign(Object.create({other:1}),input)]))
  assert.throws(()=>check([input],sig,JSON.parse('{"__proto__":1}')))
  const signature={...sig,entry:{...entry,kind:'preset',required:['depth','bias'],preset:{file:'p.py',name:'BASE',param:'config'}}}
  for(const params of [{},{depth:1,bias:1,x:1},{depth:0.5,bias:false},{depth:2**31,bias:true},{depth:'1',bias:1}])
    assert.throws(()=>check([input],signature,params))
  const spec=resolveStudioDraft(signature,studioForwardRows(signature.inputs),'B=1',{depth:'6',bias:'true'})
  assert.deepEqual(spec.params,{depth:6,bias:true})
  assert.deepEqual(spec.entry,signature.entry)
  assert.notEqual(spec.entry.preset,signature.entry.preset)
  assert.notEqual(check([input]).inputs[0].shape,input.shape)
})

test('未知输入需用户补全，布尔、标量和可选值拒绝隐式转换',()=>{
  const signature={entry,inputs:[{name:'x',kind:'unknown'},{name:'flag',kind:'bool',default:false},{name:'n',kind:'scalar',default:0}]}
  const rows=studioForwardRows(signature.inputs)
  assert.throws(()=>resolveStudioDraft(signature,rows,'',{}),/类型/)
  rows[0]={...rows[0],kind:'tensor',shape:'1, 2'}
  const values=resolveStudioDraft(signature,rows,'',{}).inputs
  assert.deepEqual(values,[tensor('x',[1,2]),{name:'flag',kind:'bool',value:false},{name:'n',kind:'scalar',value:0}])
  assert.throws(()=>check([values[0],{...values[1],value:1},values[2]],signature),/布尔/)
  assert.throws(()=>check([values[0],values[1],{...values[2],value:Infinity}],signature),/有限/)
  assert.throws(()=>check([{name:'x',kind:'none',value:null}]),/None/)
})

test('不同 dtype 在旧上限两侧精确计量，整数溢出和非法形状仍拒绝',()=>{
  const signature={entry,inputs:[{name:'x',kind:'tensor'},{name:'y',kind:'tensor'}]}
  const second=tensor('y',[1024,4096],'float64')
  for(const [dtype,width] of Object.entries(studioDtypes)){
    const n=32*1024*1024/width
    for(const delta of [-1,0,1]){
      const spec=check([tensor('x',[n+delta],dtype),second],signature)
      assert.equal(studioInputBytes(spec.inputs),64*1024*1024+width*delta)
    }
  }
  for(const shape of [[],Array(17).fill(1),Array(2),[0],[-1],[true],['1'],[1.1],[Infinity],[Number.MAX_SAFE_INTEGER]])
    assert.throws(()=>check([tensor('x',shape),second],signature))
  for(const values of [[tensor('x',[2**28,2**26]),second],[tensor('x',[Number.MAX_SAFE_INTEGER],'bool'),second]]){
    assert.throws(()=>check(values,signature),/精确计算/)
    assert.equal(studioInputBytes(values),null)
  }
  assert.equal(studioInputSize(null),'')
  assert.equal(studioInputSize(16),'16 字节')
  assert.equal(studioInputSize(273678352),'261 MiB')
  assert.equal(studioInputSize(3*2**29),'1.5 GiB')
})

test('部分保护必须有本次授权、明确可信选择与有效票',()=>{
  const partial={ticket:'preview',allowed:true,partial:true}
  assert.equal(studioForwardGate(partial,true),true)
  assert.equal(studioForwardGate({...partial,partial:false},false),true)
  for(const trust of [false,1,'true',undefined])assert.equal(studioForwardGate(partial,trust),false)
  for(const preview of [null,{...partial,allowed:false},{...partial,ticket:''},{...partial,partial:undefined}])assert.equal(studioForwardGate(preview,true),false)
})

test('折叠摘要列出每个入口的类型与布局，可选张量展示启用建议且缺省仍为 None',()=>{
  const inputs=[{name:'x',kind:'tensor',shape:['B','H','W',79]},
    {name:'t',kind:'tensor',shape:['B']},{name:'y',kind:'tensor',shape:['B',4]},
    {name:'context',kind:'tensor',optional:true,default:null,recommendedShape:['B',206,'H','W']},
    {name:'mask',kind:'tensor',optional:true,default:null,recommendedShape:['L','S'],recommendedDtype:'bool',recommendation:'仅在注意力分支启用。可广播到注意力分数。'},
    {name:'training',kind:'bool',default:false},{name:'scale',kind:'scalar',default:0}]
  const rows=studioForwardRows(inputs)
  const summary=rows.map((row,i)=>studioForwardSummary(inputs[i],row))
  assert.deepEqual(summary.slice(0,4),['x 张量 float32 [B, H, W, 79]','t 张量 float32 [B]',
    'y 张量 float32 [B, 4]','context None → 张量 float32 [B, 206, H, W] 建议待确认'])
  assert.equal(summary[4],'mask None → 张量 bool [L, S] 建议待确认 · 仅在注意力分支启用')
  assert.deepEqual(summary.slice(-2),['training 布尔值 false','scale 数值 0'])
  const resolve=state=>resolveStudioDraft({entry,inputs},state,'B=2,H=3,W=5',{}).inputs
  assert.deepEqual(resolve(rows).slice(3,5),['context','mask'].map(name=>({name,kind:'none',value:null})))
  const enabled=studioForwardEdit(inputs,rows,3,{kind:'tensor'})
  assert.throws(()=>resolve(enabled),/确认.*context/)
  assert.deepEqual(resolve(studioForwardEdit(inputs,enabled,3,{suggestedShape:null}))[3],tensor('context',[2,206,3,5]))
  assert.deepEqual(resolve(studioForwardEdit(inputs,enabled,3,{shape:'[2, 17]'}))[3],tensor('context',[2,17]))
  assert.equal(rows[3].kind,'none')
})

test('未知类型与秩可改为非张量，形状、示例和 dtype 建议均不隐式执行或约束用户',()=>{
  const inputs=[image,{name:'other',kind:'unknown'},
    {name:'tokens',kind:'tensor',example:[1,12],recommendedDtype:'int64'}]
  const resolve=state=>resolveStudioDraft({entry,inputs},state,'B=1',{}).inputs
  const rows=studioForwardRows(inputs)
  assert.equal(rows[1].kind,'tensor')
  assert.match(studioForwardSummary(inputs[1],rows[1]),/\[B, D\].*待确认/)
  assert.throws(()=>resolveStudioDraft({entry,inputs},rows,'B=1,D=2',{}),/确认.*other/)
  const scalar=studioForwardEdit(inputs,rows,1,{kind:'scalar',value:'1.25'})
  assert.throws(()=>resolve(scalar),/确认.*tokens.*形状/)
  const shape=studioForwardEdit(inputs,scalar,2,{shape:'[3,4,5]'})
  assert.throws(()=>resolve(shape),/确认.*tokens.*数据类型/)
  assert.deepEqual(resolve(studioForwardEdit(inputs,shape,2,{dtype:'float32'})),
    [input,{name:'other',kind:'scalar',value:1.25},tensor('tokens',[3,4,5])])
})

test('部分未知轴使用可确认建议，固定轴仍受约束',()=>{
  const inputs=[{name:'series',kind:'tensor',shape:['B','?',7],recommendedShape:['B',12,8]}]
  const rows=studioForwardRows(inputs)
  assert.equal(rows[0].shape,'[B, 12, 7]')
  const resolve=state=>resolveStudioDraft({entry,inputs},state,'B=2',{}).inputs
  assert.throws(()=>resolve(rows),/请确认/)
  assert.deepEqual(resolve(studioForwardEdit(inputs,rows,0,{shape:'[2,3,7]'})),[tensor('series',[2,3,7])])
  assert.throws(()=>resolve(studioForwardEdit(inputs,rows,0,{shape:'[2,3,8]'})),/固定/)
})

test('具体会话形状只初始化一次，分支切换不覆盖会话值和手工修改',()=>{
  const inputs=[{name:'field',kind:'tensor',shape:['B','Hc'],whenNone:{param:'grid',shape:['B','H']}},
    {name:'grid',kind:'tensor',optional:true,default:null,recommendedShape:['B','Hc',2]},
    {name:'mask',kind:'tensor',optional:true,default:null,shape:['B','Hc']}]
  const shapes=[[1,3],[1,3,2],null]
  const rows=studioForwardRows(inputs,shapes)
  assert.deepEqual(resolveStudioDraft({entry,inputs},rows,'',{}).inputs.map(row=>row.shape??null),shapes)
  assert.deepEqual(rows.map(row=>row.kind),['tensor','tensor','none'])
  assert.equal(studioForwardEdit(inputs,rows,1,{kind:'none'})[0].shape,'[1, 3]')
  const plain=studioForwardRows(inputs,[])
  assert.equal(plain[0].shape,'[B, H]')
  assert.equal(studioForwardEdit(inputs,plain,1,{kind:'tensor'})[0].shape,'[B, Hc]')
  const changed=studioForwardEdit(inputs,plain,0,{shape:'[1, 10]'})
  assert.equal(studioForwardEdit(inputs,changed,1,{kind:'tensor'})[0].shape,'[1, 10]')
  assert.deepEqual(shapes,[[1,3],[1,3,2],null])
})
