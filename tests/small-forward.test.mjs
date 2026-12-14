import test from 'node:test'
import assert from 'node:assert/strict'
import {studioInputBytes,resolveStudioDraft} from '../plugin/core/input-spec.js'
import {studioForwardRows,studioForwardEdit,studioSmallRows,studioForwardGate,studioForwardTransition} from '../client/forward.mjs'

const entry={name:'Model',kind:'class',file:'model.py',line:10}
const tensor=(name,shape,extra={})=>({name,shape,kind:'tensor',dtype:'float32',...extra})
const resolve=(inputs,draft=studioForwardRows(inputs),bindings='')=>
  resolveStudioDraft({entry,inputs},studioSmallRows(inputs,draft,bindings),bindings,{}).inputs

test('图像尺寸遵循轴序、固定值及示例，候选与原符号表单独立',()=>{
  const inputs=[tensor('image',['B','H','W',3],{example:[4,224,20,3],divisible:{1:7,2:4}}),
    tensor('other',['B',3,224,224]),tensor('meta',['B','C'],{example:[4,6]})]
  const draft=studioForwardRows(inputs), snapshot=structuredClone(draft)
  const values=resolve(inputs,draft)
  assert.deepEqual(values.map(row=>row.shape),[[1,35,20,3],[1,3,224,224],[1,6]])
  assert.deepEqual(draft,snapshot)
  assert.equal(draft[0].shape,'[B, H, W, 3]')
  assert.equal(values[0].fill,'small')
  assert.equal(studioInputBytes(values),4*(35*20*3+3*224*224+6))
})

test('共享尺寸下限和整除共同生效，用户改动、固定值和掩码不能绕过校验',()=>{
  const inputs=[tensor('x',['B','H'],{minimum:{1:45}}),tensor('y',['H'],{divisible:{0:8}})]
  assert.deepEqual(resolve(inputs).map(v=>v.shape),[[1,48],[48]])
  assert.throws(()=>resolve(inputs,undefined,'H=40'),/至少为 45/)
  assert.throws(()=>resolve([tensor('x',[16],{minimum:{0:32}})]),/至少为 32/)
  const mask=[tensor('mask',['B'],{dtype:'bool'})]
  assert.throws(()=>resolve(mask,studioForwardEdit(mask,studioForwardRows(mask),0,{fill:'small'})),/填充/)
})

test('双路序列与掩码共享轴按最小公倍数对齐，索引和掩码不使用随机浮点',()=>{
  const inputs=[tensor('src',['S','B',64],{divisible:{0:6}}),tensor('ids',['B','T'],{dtype:'int64'}),
    tensor('padding_mask',['B','S'],{dtype:'bool',divisible:{1:4}}),
    tensor('allowed',['T','S'],{dtype:'bool',recommendation:'scaled_dot_product_attention 掩码'}),
    tensor('attention_mask',['T','S'])]
  const values=resolve(inputs)
  assert.deepEqual(values.map(row=>row.shape),[[12,1,64],[1,8],[1,12],[8,12],[8,12]])
  assert.deepEqual(values.map(row=>row.fill),['small','zeros','zeros','ones','zeros'])
  assert.equal(studioInputBytes(values),12*64*4+8*8+12+8*12+8*12*4)
  assert.throws(()=>resolve(inputs,undefined,'S=8'),/整除/)
  const pair=[tensor('source',['B','S',8],{example:[1,5,8]}),tensor('target',['B','T',8],{example:[1,3,8]})]
  assert.deepEqual(resolve(pair).map(row=>row.shape),[[1,5,8],[1,3,8]])
})

test('保留控制参数默认值和可选分支，None 切换后重新评估条件模板',()=>{
  const inputs=[tensor('a',['B','H']),tensor('b',['B',12],{whenNone:{param:'grid',shape:['B','H']}}),
    tensor('grid',['B',12,2],{optional:true,default:null}),{name:'flag',kind:'bool',default:false},{name:'n',kind:'scalar',default:0}]
  const draft=studioForwardRows(inputs)
  const values=resolve(inputs,draft,'H=19')
  assert.deepEqual(values[1].shape,[1,19])
  assert.deepEqual(values.slice(2).map(item=>item.value),[null,false,0])
  assert.deepEqual(resolve(inputs,studioForwardEdit(inputs,draft,2,{kind:'tensor'}))[1].shape,[1,12])
})

test('保留手工及会话输入并向其他端口传播，共享维冲突时不擅自改写',()=>{
  const inputs=[tensor('x',['B','S']),tensor('y',['S','B'])]
  const draft=studioForwardRows(inputs,[[2,13],null])
  assert.deepEqual(resolve(inputs,draft)[1].shape,[13,2])
  const edited=studioForwardEdit(inputs,draft,1,{shape:'[7, 1]'})
  assert.throws(()=>resolve(inputs,edited),/共享维/)
  assert.throws(()=>resolve(inputs,draft,'B=1'),/共享维/)
  assert.deepEqual(resolve(inputs,undefined,'B=4,S=11')[1].shape,[11,4])
  const filled=studioForwardEdit(inputs,draft,0,{fill:'ones'})
  assert.equal(resolve(inputs,filled)[0].fill,'ones')
})

test('未确认的秩、轴、类型与待填参数不能预检，固定轴不因超预算自动缩小',()=>{
  assert.throws(()=>resolve([{name:'x',kind:'unknown'}]),/确认/)
  assert.throws(()=>resolve([tensor('x',undefined,{example:[4,12]})]),/确认/)
  const unknownRank=[tensor('x',undefined)]
  assert.throws(()=>resolve(unknownRank,studioForwardRows(unknownRank,[[1,7]])),/确认/)
  assert.throws(()=>resolve([tensor('x',['B','?'])]),/确认/)
  assert.throws(()=>resolve([tensor('x',['B'],{dtype:undefined,recommendedDtype:'bool'})]),/数据类型建议/)
  assert.throws(()=>resolve([tensor('x',['B']),{kind:'bool',name:'flag'}]),/布尔值/)
  assert.throws(()=>resolve([tensor('x',['B']),{kind:'scalar',name:'count'}]),/count/)
  assert.throws(()=>resolve([tensor('x',[3,4096,4096])]),/64 MiB/)
  assert.throws(()=>resolve([tensor('x',[3,23],{divisible:{1:4}})]),/整除/)
  const inputs=[tensor('x',['B',4])]
  assert.throws(()=>resolveStudioDraft({entry:{...entry,required:['depth']},inputs},studioSmallRows(inputs,studioForwardRows(inputs)),'',{depth:''}),/depth/)
})

const requestId='f'.repeat(32), scope='frozen', now=1000
const permit={requestId,scope,mode:null,expires:now+10,shapes:'[[1,8],null]'}
const ready={requestId,mode:'ai',phase:'ready',displayId:'drawing',shapes:[[1,8],null]}
const step=(state,event,visible=true,key=scope,time=now)=>studioForwardTransition(state,event,visible,key,time)

test('两种分析路径都只消费一次授权，重复回执或未授权不能启动',()=>{
  for(const event of [ready,{...ready,mode:'program',displayId:'',shapes:[]}]){
    let state=null
    assert.equal(step(state,event).action,'none')
    state=step(permit,{requestId,mode:null,phase:'choice'}).next
    if(event.mode==='ai')state=step(state,{...ready,phase:'waiting',displayId:''}).next
    const result=step(state,event)
    assert.equal(result.action,'consume')
    assert.equal(step(result.next,event).action,'none')
  }
})

test('不可见、过期、切换、范围或回执不符都撤销，不因恢复而消费',()=>{
  const waiting=step(permit,{...ready,phase:'waiting',displayId:''}).next
  for(const result of [step(permit,ready,false),step(permit,ready,true,'other'),step(permit,ready,true,scope,permit.expires),
    step(waiting,{...ready,mode:'program',displayId:''}),step(permit,{...ready,phase:'idle'}),step(permit,{...ready,displayId:''}),
    step(permit,{...ready,requestId:'0'.repeat(32)}),step(permit,{...ready,shapes:[[2,8],null]})]){
    assert.deepEqual(result,{action:'revoke',next:null})
    assert.equal(step(result.next,ready).action,'none')
  }
  const preview={allowed:true,ticket:'token',partial:true,expires:Date.now()+10000}
  assert.equal(studioForwardGate(preview,false),false)
  assert.equal(studioForwardGate({...preview,expires:0},true),false)
  assert.equal(studioForwardGate(preview,true),true)
})
