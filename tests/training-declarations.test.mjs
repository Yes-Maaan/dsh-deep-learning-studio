import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {trainingDeclarations} from '../plugin/host/training-declarations.js'
import {trainingItems,lossFormula} from '../plugin/host/training-cards.js'
import {parseExperiment,parseProjectIndex} from '../plugin/host/experiment-parser.js'

const read=name=>JSON.parse(readFileSync(new URL(`../plugin/skills/algorithm-development/examples/migration/${name}`,import.meta.url),'utf8'))
const entry={file:'legacy.py',name:'Forecast',kind:'class'}
const graph={nodes:[{signature:{entry}}]}
const sample=()=>({graph,index:read('实验项目.json'),config:read('config.json'),file:'config.json'})
const text=row=>row.details.map(x=>`${x.label} ${x.value}`).join(' ')
const select=(data,kind)=>trainingDeclarations(data).items.filter(x=>x.kind===kind)

test('损失公式仅接收受限项及确切来源，不把测试调用或同名候选当成定义',()=>{
  const terms=[{name:'mae',weight:1,optional:false},{name:'dice',weight:0.2,optional:true}]
  const formula={kind:'sum',line:23,terms},row={kind:'loss',name:'MixLoss',line:5,role:'definition',formula}
  assert.deepEqual(lossFormula(row),formula)
  for(const bad of [{weight:Infinity},{weight:-1},{name:'secret'},{name:'x<mi>'},{name:'../x'},{optional:'true'}])
    assert.equal(lossFormula({...row,formula:{...formula,terms:[terms[0],{...terms[1],...bad}]}}),undefined)
  for(const change of [{role:'call'},{kind:'optimizer'},{line:24},{formula:{kind:'mae',line:5,reduction:'mean'}}])
    assert.equal(lossFormula({...row,...change}),undefined)
  const make=(file,id)=>({...row,details:[],site:{file,name:row.name,role:row.role,id,line:5}})
  const item={kind:'loss',name:row.name,source:'config',details:[],entry:{file:'a.py',symbol:'MixLoss'}}
  const [single]=trainingItems([item],[make('a.py','1')])
  assert.deepEqual(single.formula,formula)
  assert.deepEqual(single.sites.map(s=>[s.role,s.line]),[['formula',23],['definition',5]])
  const [ambiguous,...sources]=trainingItems([{...item,entry:undefined}],[make('a.py','1'),make('b.py','2')])
  assert.equal(ambiguous.formula,undefined)
  assert.equal(sources.length,2)
  assert.ok(sources.every(s=>s.source==='code'&&s.formula))
  const constructed={kind:'loss',name:'torch.nn.MSELoss',role:'construct',line:22,formula:{kind:'mse',line:22,reduction:'mean'}}
  const [configured,testCase]=trainingItems([{kind:'loss',name:'MSELoss',source:'config',details:[{label:'归约',value:'sum'}]}],
    [{...constructed,formula:lossFormula(constructed),details:[],site:{...constructed,file:'test.py',id:'2'}}])
  assert.equal(configured.formula,undefined)
  assert.equal(testCase.source,'code')
  assert.equal(testCase.formula.reduction,'mean')
})

test('随包索引的构造与输入绑定仅供声明，普通配置继续拒绝，重复字段不进入两种来源',()=>{
  for(const folder of ['minimal','migration']){
    const raw=readFileSync(new URL(`../plugin/skills/algorithm-development/examples/${folder}/实验项目.json`,import.meta.url),'utf8')
    assert.deepEqual(parseProjectIndex(raw),JSON.parse(raw))
    assert.throws(()=>parseExperiment('test.json',raw))
  }
  assert.throws(()=>parseExperiment('test.json','{"args.0":"x"}'))
  for(const text of ['{"constructor":1,"constructor":2}','{"__proto__":{}}','{"prototype":true}','{"args.__proto__":7}'])
    assert.throws(()=>parseProjectIndex(text))
})

test('同一优化器有多处构造脚本时，各自保留学习率与行号，不合并成配置值',()=>{
  const {items}=trainingDeclarations({config:{optimizer:'adamw'},graph,file:'train.json'})
  const sites=['a.py','b.py'].map((file,i)=>({kind:'optimizer',name:'torch.optim.AdamW',
    details:[{label:'lr',value:String(0.1/(i+1))}],site:{file,line:i+3,role:'construct'}}))
  const [selected,...candidates]=trainingItems(items,sites)
  assert.equal(selected.sites.length,2)
  assert.doesNotMatch(text(selected),/0\.1|0\.05/)
  assert.deepEqual(candidates.map(c=>[c.source,c.sites[0].file,text(c)]),[
    ['code','a.py','L3 · lr 0.1'],['code','b.py','L4 · lr 0.05']])
})

test('同一输入配置的不同实验臂分别列候选，按顺序核对损失和参数组',()=>{
  const data=sample(),before=structuredClone(data)
  const {items,warnings}=trainingDeclarations(data)
  assert.deepEqual(data,before)
  assert.equal(items.length,4)
  assert.ok(items.every(x=>x.source==='candidate'))
  assert.match(warnings.join(' '),/候选/)
  const [base,change,optim]=items
  assert.deepEqual(base.entry,{file:'legacy.py',symbol:'Objective'})
  assert.match(text(base),/loss_test.*版本 1.*实验臂 base.*prediction.*future.*mean.*increment.*delta.*0\.25/)
  assert.match(text(change),/实验臂覆盖.*实验臂 change.*increment.*权重 1/)
  assert.doesNotMatch(text(change),/0\.25/)
  assert.deepEqual(optim.entry,{external:'torch.optim.SGD'})
  assert.match(text(optim),/stem.*branches.*blocks.*0\.01.*readout.*shared.*0\.02/)
})

test('配置中的实验、版本和臂优先，绑定核对覆盖前的原预设',()=>{
  const data=sample()
  const other=structuredClone(data.index.experiments[0]);other.revision=2
  data.index.experiments.push(other)
  Object.assign(data.config,{experiment_id:'loss_test',arm_id:'change'})
  assert.equal(select(data,'loss').length,2)
  data.config.revision=1
  const [chosen]=select(data,'loss')
  assert.equal(chosen.source,'config');assert.equal(chosen.name,'两项等权')
  assert.match(text(chosen),/版本 1.*实验臂 change/)
  data.config.revision=3
  assert.ok(!select(data,'optimizer').length)
  data.config.revision=1;data.config.loss='unknown'
  assert.match(trainingDeclarations(data).warnings.join(' '),/绑定/)
  assert.ok(!select(data,'optimizer').length)
})

test('未选配置只显示同文件同入口的项目声明，排除归档和模板，不查原配置',()=>{
  const data=sample();data.config=null;data.file=''
  data.index.experiments[0].registration='archived'
  const {items}=trainingDeclarations(data)
  assert.deepEqual(items.map(i=>i.source),['index','index'])
  assert.doesNotMatch(JSON.stringify(items),/0\.25|0\.01|change|base1|balanced/)
  data.graph={name:'Forecast',file:'other.py',factory:{file:'legacy.py',name:'build'}}
  assert.deepEqual(trainingDeclarations(data).items,[])
  data.index.components.find(x=>x.kind==='model').entry.symbol='build'
  assert.equal(trainingDeclarations(data).items.length,2)
  data.index.schema_version=2
  assert.deepEqual(trainingDeclarations(data).items,[])
})

test('按路径、映射预设和直接引用配置的实验臂匹配，拒绝错误预设',()=>{
  const data=sample()
  data.graph={mapped:true,name:'Forecast [REGIONAL] · 实验 12345',file:'legacy.py',nodes:[{signature:{entry:{...entry,kind:'preset',preset:{name:'REGIONAL'}}}}]}
  data.index.profiles[0].id='regional'
  data.index.experiments[0].arms=[{arm_id:'run',config:'config.json'}]
  data.config.profile='REGIONAL'
  assert.match(text(select(data,'optimizer')[0]),/实验臂 run.*预设 regional/)
  data.file='configs/other.json';assert.equal(select(data,'optimizer').length,0)
  data.file='config.json';data.config.profile='SMALL';assert.equal(select(data,'optimizer').length,0)
})

test('旧项目只写学习率时保留配置线索，不将源码中任一优化器标为选中',()=>{
  const rows=select({graph,config:{lr:0.0002,weight_decay:0.05,log:'private'},file:'config.json'},'optimizer')
  assert.equal(rows.length,1)
  assert.equal(rows[0].source,'candidate')
  assert.match(text(rows[0]),/未核实优化器类型.*0\.0002.*0\.05/)
  assert.doesNotMatch(text(rows[0]),/private/)
})

test('无索引可识别显式训练配置及嵌套参数，不追踪评价、历史和扩散调度',()=>{
  const config={experiment_id:'trial',revision:2,arm_id:'a',evaluation:{loss:'ignore'},runs:[{optimizer:'ignore'}],
    train:{criterion:{type:'MultiLoss',terms:[{name:'mse',weight:0,mask:'valid',output:'pred',target:'target',reduction:'mean'}]},
      optimizer:{type:'AdamW',params:{lr:0.002,weight_decay:0.05,betas:[0.9,0.99]},param_groups:[{name:'head',lr:0.001}]},
      lr_scheduler:{class_path:'torch.optim.lr_scheduler.StepLR',init_args:{step_size:10,gamma:0.7},interval:'epoch'}},
    scheduler:'DDPMScheduler'}
  const {items}=trainingDeclarations({config,graph,file:'train.yaml'})
  assert.deepEqual(items.map(x=>x.name),['MultiLoss','AdamW','torch.optim.lr_scheduler.StepLR'])
  assert.ok(items.every(x=>x.source==='config'))
  assert.match(text(items[0]),/train.criterion.*trial.*mse.*pred.*target.*valid.*权重 0.*mean/)
  assert.match(text(items[1]),/0\.002.*0\.05.*0\.9, 0\.99.*head.*0\.001/)
  assert.match(text(items[2]),/step_size 10.*gamma 0\.7.*epoch/)
  assert.deepEqual(trainingDeclarations({graph,config:{scheduler:null}}).items,[])
})

test('仅展示允许字段，拒绝越界源码、路径、密钥、原始参数及不安全引用',()=>{
  const data=sample()
  const optim=data.index.components.find(x=>x.kind==='optimizer')
  optim.params_from.lr='credentials.lr';optim.entry={file:'../private.py',symbol:'Bad'}
  Object.assign(data.config,{credentials:{lr:715963},lr_scheduler:{name:'sk-abcdef',api_key:'secret',interval:'C:/secret',gamma:0.3},
    groups:[{name:'head',selector:'access_token',lr:'private',password:'hidden'}]})
  const out=JSON.stringify(trainingDeclarations(data))
  assert.doesNotMatch(out,/credentials|715963|private|Bad|sk-|secret|token|hidden|password/)
  assert.match(out,/0\.3/)
  assert.deepEqual(trainingDeclarations({graph,config:{loss:{name:'sk-abc',key:'ignored'}}}).items,[])
})

test('限制候选及每项细节数量，冲突配置不静默选中',()=>{
  const data=sample()
  data.index.experiments[0].arms=Array.from({length:40},(_,i)=>({arm_id:`arm${i}`,profile:'default'}))
  data.index.components.find(c=>c.id==='standard').terms=Array.from({length:40},()=>({output:'x',target:'y'}))
  const {items,warnings}=trainingDeclarations(data)
  assert.equal(items.length,24);assert.ok(items.every(x=>x.details.length<=24))
  assert.match(warnings.join(' '),/24 项/)
  const direct=trainingDeclarations({graph,config:{loss:'L1',train:{loss:'MSE'}}})
  assert.deepEqual(direct.items.map(x=>x.source),['candidate','candidate'])
})

test('同名配置与声明合并，其他候选不丢失，臂覆盖不带入默认损失参数',()=>{
  const data=sample()
  Object.assign(data.config,{experiment_id:'loss_test',revision:1,arm_id:'change',optimizer:{name:'SGD',params:{lr:0.1}},
    train:{optimizer:'Adam'},lr:0.2})
  delete data.index.profiles[0].bindings
  const losses=select(data,'loss')
  assert.deepEqual(losses.map(x=>x.name),['两项等权'])
  const optimizers=select(data,'optimizer')
  assert.deepEqual(optimizers.map(x=>x.source),['candidate','candidate'])
  assert.match(text(optimizers[0]),/学习率 lr 0\.1/)
  assert.equal(optimizers[1].name,'Adam')
  assert.doesNotMatch(text(optimizers[1]),/branches|0\.01/)
})
