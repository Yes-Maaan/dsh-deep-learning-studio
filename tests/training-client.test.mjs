import {test} from 'node:test'
import assert from 'node:assert/strict'
import {lossEquations,trainingCodeRows,trainingContextKey,trainingDetailGroups,trainingReader,trainingSections} from '../client/training.mjs'

const experiment={head:'a',digest:'b',file:'configs/one.json',mode:'original'}
const context={model:'network',revision:'v1',experiment,runId:'run1'}

test('损失卡首屏直接按项换行，系数 1 省略，零权重与可选项分开保留',()=>{
  const terms=['charbonnier','balanced_l1','ssim','focal','dice','lpips'].map((name,i)=>
    ({name,weight:[1,.2,.05,.1,.1,.1][i],optional:i===5}))
  const formula={kind:'sum',terms,line:23}
  const rows=lossEquations(formula)
  assert.deepEqual(rows.map(row=>row.terms.length),[2,2,1,1])
  assert.deepEqual(rows.map(row=>row.optional),[false,false,false,true])
  assert.deepEqual(rows.flatMap(r=>r.terms.map(t=>t.weight)),['','0.2','0.05','0.1','0.1','0.1'])
  assert.equal(rows.at(-1).terms[0].label,'LPIPS')
  terms[1].weight=0
  assert.equal(lossEquations(formula)[0].terms[1].weight,'0')
  const item={kind:'loss',name:'Combo',source:'code'}
  assert.equal(trainingSections({items:[item,{...item,formula}]})[0].rows[0].formula,formula)
  for(const [kind,part] of [['mse','²'],['mae','|'],['ce','∑'],['bce','log'],['logits','log']]){
    const [result]=lossEquations({kind,reduction:'none'})
    assert.ok(result.expression.includes(part));assert.equal(result.reduction,'none')
  }
})

test('身份按字段值核对，区分配置、模型版本和实测，平移或重新渲染不使请求失效',()=>{
  const key=trainingContextKey(context)
  assert.deepEqual(JSON.parse(key),context)
  const {head,file,digest,mode}=experiment
  assert.equal(trainingContextKey({...context,experiment:{mode,file,digest,head},zoom:2}),key)
  for(const field of ['model','revision','runId','experiment']){
    assert.notEqual(trainingContextKey({...context,[field]:null}),key)
  }
  for(const field of Object.keys(experiment)){
    assert.notEqual(trainingContextKey({...context,experiment:{...experiment,[field]:'changed'}}),key)
  }
})

test('缺少声明仍能查看损失和优化器，调度器按有无依据显示',()=>{
  for(const data of [null,{items:[]}])assert.deepEqual(trainingSections(data),[{kind:'loss',rows:[]},{kind:'optimizer',rows:[]}])
  const scheduler={kind:'scheduler',name:'StepLR',source:'code'}
  assert.deepEqual(trainingSections({items:[scheduler]})[2],{kind:'scheduler',rows:[{...scheduler,origin:'源码候选'}]})
})

test('同名项保留各自来源和位置，多个声明或代码候选不标成选中',()=>{
  const items=['code','candidate','index','config','code'].map((source,i)=>({kind:'loss',name:'FocalLoss',source,
    details:[{label:'系数',value:String(i)}],sites:[{id:String(i),file:'loss.py',line:i+1,role:'construct'}]}))
  const {rows}=trainingSections({items})[0]
  assert.deepEqual(rows.map(x=>x.origin),['配置选中','项目声明','声明候选','源码候选','源码候选'])
  assert.deepEqual(rows.map(x=>x.sites[0].line),[4,3,2,1,5])
  assert.deepEqual(rows.map(x=>x.details[0].value),['3','2','1','0','4'])
  assert.equal(items[0].source,'code')
  assert.equal(items[0].origin,undefined)
})

test('来源与实际参数分开展示，实验版本和预设不挤占首屏学习率',()=>{
  const info=['来源','实验','版本','实验臂','预设','实现'].map(label=>({label,value:'demo'}))
  const lr={label:'学习率 lr',value:'0.001'}
  assert.deepEqual(trainingDetailGroups([...info,lr]),{metadata:info,parameters:[lr]})
  assert.deepEqual(trainingDetailGroups(info).parameters,[])
})

test('已核验源码按实际行号居中，保留跨行字符串、空行及中文，失效行拒绝',()=>{
  const site={file:'src/model.py',line:21},sha256='a'.repeat(64)
  const lines=['"""',...Array(18).fill('中文说明'),'"""','def train():','',...Array(21).fill('    pass')]
  const rows=trainingCodeRows({fullText:lines.join('\r\n'),sha256},site)
  assert.equal(rows.length,33)
  assert.equal(rows[0].line,5)
  assert.deepEqual(rows[0].parts,[{text:'中文说明',kind:'string'}])
  assert.deepEqual(rows.filter(row=>row.target).map(row=>row.line),[21])
  assert.equal(rows[16].parts[0].kind,'keyword')
  assert.deepEqual(rows[17].parts,[])
  const excerpt={startLine:21,text:'def train():\n    pass',sha256}
  assert.equal(trainingCodeRows(excerpt,site)[0].target,true)
  for(const line of [0,20,23,21.5])assert.throws(()=>trainingCodeRows(excerpt,{...site,line}))
  assert.throws(()=>trainingCodeRows({...excerpt,sha256:''},site))
})

test('切换、收起、刷新后拒绝旧成功和旧错误，失败后可以重新核验',async()=>{
  const reader=trainingReader(),events=[]
  const read=load=>reader.read(load,value=>events.push(value),()=>events.push('failed'))
  let resolve,reject
  const stale=read(()=>new Promise(done=>{resolve=done}))
  await read(()=>Promise.resolve('fresh'))
  resolve('stale')
  await stale
  const closed=read(()=>new Promise((_,fail)=>{reject=fail}))
  reader.invalidate()
  reject(new Error('private'))
  await closed
  await read(()=>{throw new Error('private')})
  await read(()=>Promise.resolve('retried'))
  assert.deepEqual(events,['fresh','failed','retried'])
})
