import test from 'node:test'
import assert from 'node:assert/strict'
import {experimentTarget,experimentSettings} from '../plugin/host/experiment-settings.js'
import {Notice} from '../plugin/host/storage.js'
import {validateStudioInputs} from '../plugin/core/input-spec.js'

const file='src/net.py'
const model={id:'a',name:'Net',file,line:2}
const factory={name:'build_model',file:'entry.py',kind:'configFactory',line:11}
const classifier={kind:'class',name:'Net',file,line:2}
const image={name:'x',kind:'tensor',shape:['B',3,'H','W'],dtype:'float32'}
const graph=(entry=classifier,inputs=[image])=>({...model,nodes:[{signature:{entry,inputs}}]})
const plan=(doc,view=graph(),mode='original')=>experimentSettings(doc,view,mode)

test('入口匹配使用文件、预设及本人选择的交集，拒绝歧义及无证据的默认选择',()=>{
  const models=[{...model,name:'Net [SMALL]'},{...model,id:'b',name:'Net [LARGE]'},{...model,file:'other.py',id:'c',name:'Net [SMALL]'}]
  assert.equal(experimentTarget({model:{class:'Net',file:'src\\net.py',preset:'SMALL'}},models).model,'a')
  assert.equal(experimentTarget({model:'Net',preset:'LARGE'},models,'a').model,'b')
  assert.equal(experimentTarget({model:'Net [SMALL]'},models,'c').model,'c')
  assert.throws(()=>experimentTarget({preset:'SMALL'},models,'b'),Notice)
  assert.throws(()=>experimentTarget({model:'Net'},models),Notice)
  assert.throws(()=>experimentTarget({model:'Other'},models,'a'),Notice)
  assert.throws(()=>experimentTarget({model:{file:'../other.py'}},models,'a'),Notice)
  assert.throws(()=>experimentTarget({},[model]),Notice)
  assert.match(experimentTarget({},models,'a').notice,/未指定/)
  assert.deepEqual(experimentTarget({model:'Net'},models,undefined,true).choices,models)
  assert.deepEqual(experimentTarget({},[model],undefined,true).choices,[model])
  assert.equal(experimentTarget({model:'Net'},models,'b',true).model,'b')
  assert.throws(()=>experimentTarget({model:'Net',preset:'LARGE'},models,'a',true),Notice)
})

test('profile 在匹配入口中优先精确预设，再忽略大小写，歧义须选择',()=>{
  const models=['SMALL','Small','REGIONAL','small'].map((name,i)=>({...model,id:`p${i}`,name:`Net [${name}]`}))
  const doc={profile:'small'}
  assert.equal(experimentTarget(doc,models).model,'p3')
  assert.equal(experimentTarget(doc,models.slice(0,1)).model,'p0')
  assert.equal(experimentTarget({profile:'regional'},models).model,'p2')
  assert.equal(experimentTarget({...doc,preset:'SMALL'},models.slice(0,3)).model,'p0')
  assert.throws(()=>experimentTarget({...doc,preset:'SMALL'},models),Notice)
  assert.throws(()=>experimentTarget(doc,models.slice(0,3)),Notice)
  assert.deepEqual(experimentTarget(doc,models.slice(0,3),undefined,true).choices,models.slice(0,2))
  assert.equal(experimentTarget(doc,models.slice(0,3),'p1',true).model,'p1')
  for(const bad of [{profile:42},{profile:' '},{profile:'small',preset:'REGIONAL'},{profile:'regional',model:{preset:'SMALL'}}]){
    assert.throws(()=>experimentTarget(bad,models),Notice)
  }
})

test('实验臂标识、训练字段与裁片不作为构造参数或空间尺寸',()=>{
  const doc={experiment_id:'demo',arm_id:'fast',profile:'small',device:'cpu',crop:[3,4,64],seed:42,batch_size:1,accum:1,steps:3,workers:0,bf16:true,formal:true,diagnose_every:5,save_every:10}
  const view=graph({...classifier,kind:'preset',preset:{name:'SMALL',param:'cfg'},required:['steps']})
  const result=plan(doc,view)
  assert.deepEqual(result.axes,[[1,3,null,null]])
  for(const key of ['params','kwargs','config'])assert.deepEqual(result[key],{})
  assert.match(result.notices.join(' '),/训练/)
  assert.match(result.notices.join(' '),/裁片含义/)
  assert.doesNotMatch(result.notices.join(' '),/未识别/)
  const {crop,...mapped}=doc
  assert.doesNotMatch(plan(mapped,view).notices.join(' '),/未识别|裁片/)
  assert.doesNotMatch(JSON.stringify(result),/demo|fast|cpu|42/)
  assert.throws(()=>plan({...doc,profile:'regional'},view),Notice)
  assert.throws(()=>plan({...doc,preset:'REGIONAL'},view),Notice)
  assert.throws(()=>plan(doc),Notice)
})

test('单一工厂按实际名称与文件定位，构造时独立核对入口签名',()=>{
  const doc={model:{file:'entry.py',factory:'build_model'}}
  const item={...model,factory:{file:factory.file,name:factory.name}}
  assert.equal(experimentTarget(doc,[item]).model,'a')
  assert.equal(experimentTarget({model:'build_model'},[item]).model,'a')
  assert.throws(()=>experimentTarget({model:{file,factory:'build_model'}},[item]),Notice)
  assert.throws(()=>experimentTarget(doc,[{...model,file:'entry.py'}]),Notice)
  assert.throws(()=>plan(doc,graph({...factory,name:'other'})),Notice)
  assert.throws(()=>plan(doc,graph({...factory,kind:'class'})),Notice)
  assert.throws(()=>plan(doc,{...graph(factory),factory:{...factory,file:'stale.py'}}),Notice)
  assert.throws(()=>plan({model:'Net',preset:'OTHER'},graph({...classifier,kind:'preset',preset:{name:'SMALL'}})),Notice)
})

test('配置工厂保留受限嵌套配置，摘要不复制字符串或未采用内容',()=>{
  const config={width:5,channels:[3,5],activation:'relu',branch:{use_bias:true}}
  const x={shape:[1,3,64,96],dtype:'float32',fill:'ones'}
  const view=graph(factory)
  for(const doc of [{model:{factory:'build_model'},config},{model:{config}},{model:{params:config}}]){
    const result=plan({...doc,inputs:{x},train:{dataset:'SENSITIVE'}},view)
    assert.deepEqual(result.config,config)
    assert.deepEqual(result.kwargs,{})
    assert.deepEqual(result.inputs,[{name:'x',kind:'tensor',...x}])
    assert.match(result.summary,/width=5/)
    assert.doesNotMatch(JSON.stringify([result.notices,result.summary]),/relu|SENSITIVE|dataset/)
  }
  assert.throws(()=>plan({model:{width:5}},view),Notice)
  assert.throws(()=>plan({config,model:{config}},view),Notice)
})

test('必填参数与可选参数分流，保留缺项，禁止覆盖预设和已有实例',()=>{
  const entry={...classifier,required:['width','biased','steps']}
  const doc={params:{biased:false},width:12,model:{params:{dropout:0.25},drop_path_rate:0.1}}
  const result=plan(doc,graph(entry))
  assert.deepEqual(result.params,{biased:false,width:12})
  assert.deepEqual(result.kwargs,{dropout:0.25,drop_path_rate:0.1})
  assert.deepEqual(result.config,{})
  assert.match(result.notices.join(' '),/steps/)
  for(const width of [1.5,2147483648,'12'])assert.throws(()=>plan({width},graph(entry)),Notice)
  assert.throws(()=>plan({model:{width:3}},graph({...entry,kind:'instance',required:[]})),Notice)
  assert.throws(()=>plan({model:{cfg:3}},graph({...entry,kind:'preset',preset:{name:'SMALL',param:'cfg'}})),Notice)
  assert.throws(()=>plan({model:{unsupported:'value'}}),Notice)
})

test('模型设置拒绝路径、加载、凭据、训练、动态命令及过大对象，错误不泄露值',()=>{
  for(const key of ['path','url','load_weights','pretrained','checkpoint','api_key','access_token','token','train','device','dataset','factory','target','callback','script','__proto__','constructor','prototype']){
    assert.throws(()=>plan({config:{child:[{[key]:'SENSITIVE'}]}},graph(factory)),e=>e instanceof Notice && !e.message.includes('SENSITIVE'))
    assert.throws(()=>plan({model:{params:{[key]:1}}}),Notice)
  }
  for(const value of ['C:/x','../data','${foo}','load()','a.b',null,Infinity,Array(129).fill(1),[[[[[[1]]]]]],Array(5).fill(Array(128).fill(1))]){
    assert.throws(()=>plan({config:{child:value}},graph(factory)),Notice)
  }
})

test('有序列表和命名输入按签名对齐，明确控制 None 分支，兼容工作台张量列表',()=>{
  const view=graph(classifier,[{...image,whenNone:{param:'mask',shape:['B',3,16,16]}},{name:'mask',kind:'tensor',optional:true,default:null},{name:'rate',kind:'scalar'},{name:'flag',kind:'bool'}])
  const x={shape:[4,3,16,16],dtype:'float32',fill:'zeros'}
  for(const doc of [{inputs:{mask:null,rate:0,flag:false,x}},{inputs:[x,null,0,false]},{inputs:[{name:'rate',value:0},{name:'x',...x},{name:'flag',value:false},{name:'mask',kind:'none'}]}]){
    const {inputs,params}=plan(doc,view)
    assert.deepEqual(inputs.map(v=>v.kind),['tensor','none','scalar','bool'])
    assert.deepEqual(validateStudioInputs(view.nodes[0].signature,inputs,params).inputs,inputs)
  }
  assert.deepEqual(plan({input:{tensors:[{name:'x',...x}]}}).inputs[0],{name:'x',kind:'tensor',...x})
  assert.deepEqual(plan({batch_size:2,image_size:64},view).axes[0],[2,3,null,null])
  assert.throws(()=>plan({inputs:{mask:null,x:[4,3,32,32]}},view),Notice)
})

test('轻量模式只缩小可证实的动态批量与空间轴，合并共享整除和最小约束',()=>{
  const view=graph(classifier,[{...image,divisible:{2:8,3:16}},{name:'mask',kind:'tensor',shape:['B',96,'H','W'],minimum:{3:40},divisible:{2:6}},{name:'seq',kind:'tensor',shape:['S','B',256]}])
  const doc={inputs:{x:[8,3,240,192],mask:[8,96,240,192],seq:[120,8,256]}}
  assert.deepEqual(plan(doc,view).axes,Object.values(doc.inputs))
  const result=plan(doc,view,'light')
  assert.deepEqual(result.axes,[[1,3,24,48],[1,96,24,48],[120,1,256]])
  assert.deepEqual(result.inputs.map(x=>x.shape),result.axes)
  assert.equal(result.changes.length,3)
  assert.deepEqual(doc.inputs.x,[8,3,240,192])
  for(const x of [[8,3,240,128],[8,4,240,192],[8,3,241,192]])assert.throws(()=>plan({inputs:{...doc.inputs,x}},view,'light'),Notice)
})

test('已知符号、部分尺寸和固定轴独立保留，未知值不采用示例或输入工厂',()=>{
  const doc={batch_size:4,image_size:[128,256]}
  assert.deepEqual(plan(doc).axes,[[4,3,128,256]])
  assert.deepEqual(plan({...doc,input_shape:[3,128,256]}).axes,[[4,3,128,256]])
  assert.deepEqual(plan({...doc,model:{params:{in_channels:5}}},graph(classifier,[{...image,shape:['B','C','H','W']}])).axes,[[4,5,128,256]])
  assert.deepEqual(plan({input_shape:['B',3,'H','W'],...doc},graph(),'light').axes,[[1,3,32,32]])
  const view=graph(classifier,[{...image,example:[2,3,16,16],recommendedShape:[2,3,32,32]},{name:'flag',kind:'bool',optional:true,default:true}])
  for(const mode of ['original','light']){
    const result=plan({input:{file:'entry.py',factory:'make_data'},batch_size:8},view,mode)
    assert.deepEqual(result.axes,[[mode==='light'?1:8,3,null,null],null])
    assert.deepEqual(result.inputs,[null,null])
    assert.match(result.notices.join(' '),/不调用/)
    const partial=plan({inputs:{x:{shape:[null,3,'?',128],fill:'ones'}}},view,mode)
    assert.deepEqual(partial.inputs[0],{name:'x',kind:'tensor',fill:'ones'})
    assert.deepEqual(partial.axes[0],[null,3,null,mode==='light'?32:128])
  }
  assert.deepEqual(plan({input_shape:[8,3,128,128]},graph(classifier,[{name:'x',kind:'tensor'}]),'light').axes,[[8,3,128,128]])
})

test('拒绝错误类型、重复输入、非法填充和无效轴，合法大输入保留原始尺寸',()=>{
  for(const inputs of [{other:[1]},[{name:'x'},{name:'x'}],{x:false},{x:{dtype:'int64'}},{x:{fill:'run'}},{x:[0,3,4,4]},{x:[1,3,4]},{x:{data:'path'}}])assert.throws(()=>plan({inputs}),Notice)
  const view=graph(), doc={inputs:{x:{shape:[8,3,1024,1024],dtype:'float32',fill:'ones'}}}
  const original=plan(doc,view)
  assert.deepEqual(validateStudioInputs(view.nodes[0].signature,original.inputs,{}).inputs[0].shape,[8,3,1024,1024])
  assert.deepEqual(plan(doc,view,'light').axes,[[1,3,32,32]])
})
