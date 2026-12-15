import {studioDtypes, studioPortKind, studioPortShape} from '../core/input-spec.js'
import {check, relative} from './storage.js'

const record = v => v && typeof v==='object' && [Object.prototype,null].includes(Object.getPrototypeOf(v))
const positive = n => Number.isSafeInteger(n) && n>0
const numeric = n => typeof n==='boolean' || (Number.isFinite(n) && Math.abs(n)<=2147483647)
const identity = ['file','factory','class','name','preset']
const containers = ['params','config','kwargs']
const factories = ['configFactory','factory']

function modelInfo(doc){
  check(record(doc),'实验配置须为映射。')
  const model=typeof doc.model==='string'?{name:doc.model}:doc.model===undefined?{}:doc.model
  check(record(model),'请用名称或映射指定模型。')
  for(const key of identity)if(Object.hasOwn(model,key))check(typeof model[key]==='string' && model[key].trim(),'模型入口字段须为非空名称。')
  if(Object.hasOwn(doc,'preset'))check(typeof doc.preset==='string' && doc.preset.trim() && (!model.preset || model.preset===doc.preset),'请核对预设名称，避免冲突。')
  const file=model.file && relative(model.file.replace(/^\.\//,''),'.py')
  const preset=model.preset ?? doc.preset
  const profile=doc.profile
  if(Object.hasOwn(doc,'profile')){
    check(typeof profile==='string' && profile.trim(),'profile 须为非空预设名称。')
    check(!preset || preset.toLowerCase()===profile.toLowerCase(),'profile 与 preset 冲突，请核对预设。')
  }
  return {model,file,preset,profile}
}

// 扫描器可能以被构造的类展示单一工厂。文件与名称必须来自同一条证据。
function matches({model,file},item){
  const [base,variant]=item.name.split(/ \[|\]/u)
  const factory=item.factory
  if(model.class && model.class!==base && model.class!==item.name)return false
  if(model.factory && (factory?.name ?? item.name)!==model.factory)return false
  const display=!model.name || [item.name,base].includes(model.name) || (variant && model.name===`${base} [${variant}]`)
  const alias=factory && (!model.name || model.name===factory.name)
  if(!display && !alias)return false
  if(!file)return true
  if(model.factory)return file===(factory?.file ?? item.file)
  return (display && file===item.file) || (!model.class && alias && file===factory.file)
}

export function experimentTarget(doc,models,selectedId,offerChoices=false){
  const info=modelInfo(doc)
  const named=info.profile || info.preset || identity.some(k=>info.model[k])
  let candidates=models.filter(item=>matches(info,item))
  const variant=item=>item.name.split(/ \[|\]/u)[1]
  if(info.profile){
    const exact=candidates.filter(item=>variant(item)===info.profile)
    candidates=exact.length?exact:candidates.filter(item=>variant(item)?.toLowerCase()===info.profile.toLowerCase())
    check(!exact.length || !info.preset || info.profile===info.preset,'profile 与 preset 指向不同预设，请核对。')
  }
  if(info.preset)candidates=candidates.filter(item=>variant(item)===info.preset)
  check(candidates.length,'未找到配置对应的模型，请核对文件、入口和预设。')
  if(named && candidates.length===1){
    check(!offerChoices||!selectedId||candidates[0].id===selectedId,'匹配入口已变化。请刷新配置重新选择。')
    return {model:candidates[0].id}
  }
  if(offerChoices&&!selectedId)return {choices:candidates.map(({id,name,file,line})=>({id,name,file,line}))}
  const selected=candidates.find(item=>item.id===selectedId)
  check(selected,named?'有多个匹配入口，请先在模型列表中选择对应入口。':'配置未指定入口，请先在模型列表中选择。')
  return {model:selected.id,notice:named?'有多个匹配入口，使用本人已选入口。':'配置未指定入口，使用本人已选入口。'}
}

const identifier=/^[A-Za-z][A-Za-z0-9_]{0,63}$/u
const training=new Set('device seed bf16 fp16 amp formal workers num_workers steps max_steps epochs num_epochs accum diagnose_every save_every gradient_accumulation_steps learning_rate lr optimizer scheduler'.split(' '))
// 与 Python validate_experiment 同步。先去掉下划线再检查，避免拼写变体。
const blocked=/path|file|directory|folder|root|url|uri|password|passwd|secret|credential|apikey|accesstoken|authtoken|privatekey|accesskey|authkey|cookie|dataset|loader|load|save|download|weight|checkpoint|ckpt|pretrain|resume|factory|callback|script|command|exec|eval|shell|import|plugin|target|device|cuda|prototype|constructor|train|optimizer|scheduler|logging|database|datamodule|datapipeline|dataprefix|cache|dispatch|instantiate|dir$|token$|^(data|token|key|auth|cmd|code|run|env|config|preset|params|kwargs|seed|python|module)$/u
export function safeKey(key){
  const normalized=key.toLowerCase().replaceAll('_','')
  check(identifier.test(key) && !training.has(key.toLowerCase()) && (!blocked.test(normalized) || ['droppath','droppathrate'].includes(normalized)),'模型设置含不支持或敏感的字段，请仅保留模型结构参数。')
}
function validateConfig(config){
  let count=0
  function visit(value,depth){
    check(++count<=512 && depth<=6,'模型配置过大或嵌套过深，请精简。')
    if(Array.isArray(value) || record(value)){
      check(Object.keys(value).length<=128,'单组模型设置最多 128 项。')
      for(const [key,item] of Object.entries(value)){
        if(!Array.isArray(value))safeKey(key)
        visit(item,depth+1)
      }
    }else check(numeric(value) || (typeof value==='string' && identifier.test(value) && !/^(constructor|prototype)$/i.test(value)),'模型配置仅支持受限数值、布尔值、标识符及其列表或映射。')
  }
  visit(config,0)
}

const topParameters=new Set(('width depth channels in_channels out_channels input_channels output_channels num_classes classes hidden_size hidden_dim input_dim output_dim embed_dim embedding_dim dim heads num_heads layers num_layers num_blocks blocks dropout drop_rate drop_path_rate bias kernel_size stride padding groups patch_size window_size mlp_ratio vocab_size d_model nhead dim_feedforward batch_first').split(' '))
function settings(doc,model,entry,notices){
  const params={}, kwargs={}, config={}, required=entry.required || []
  const seen=new Set(), labels=[]
  function add(key,value,asConfig){
    safeKey(key)
    check(!seen.has(key),'模型参数重复，请只在一处指定。')
    seen.add(key)
    if(asConfig)config[key]=value
    else if(required.includes(key)){
      if(value===null){seen.delete(key);return}
      check(numeric(value) && (typeof value==='boolean' || Number.isInteger(value)),`必填参数 ${key} 仅支持布尔值或范围 ±2147483647 内的整数。`)
      params[key]=value
    }else{
      check(['class','preset','factory'].includes(entry.kind) && key!==entry.preset?.param,'该入口不接受这些构造参数，请核对配置。')
      check(numeric(value),`可选参数 ${key} 仅支持布尔值或受限数值。`)
      kwargs[key]=value
    }
    if(numeric(value) && labels.length<6 && labels.join('，').length+key.length+String(value).length<180)labels.push(`${key}=${value}`)
  }
  for(const source of [doc,model])for(const group of containers){
    if(!Object.hasOwn(source,group))continue
    check(record(source[group]),'模型参数须为映射。')
    const asConfig=entry.kind==='configFactory' && (group==='config' || (source===model && group==='params'))
    for(const [key,value] of Object.entries(source[group]))add(key,value,asConfig)
  }
  for(const [key,value] of Object.entries(model))if(!identity.includes(key) && !containers.includes(key))add(key,value,false)
  const metadata=['model','preset','input','inputs','input_shape','batch_size','image_size','img_size','height','seq_len','length','time_steps','B','H','W','C','S','T','L','F','version',...containers]
  let other=false, skippedTraining=false
  for(const [key,value] of Object.entries(doc)){
    if(['experiment_id','arm_id','profile','preset'].includes(key))continue
    if(key==='crop'){notices.push('crop 未声明裁片含义，请核对并补填输入尺寸。');continue}
    if(training.has(key.toLowerCase())){skippedTraining=true;continue}
    if(required.includes(key) || (topParameters.has(key) && !(key==='width' && doc.height!=null)))add(key,value,false)
    else if(!metadata.includes(key) && !(key==='width' && doc.height!=null))other=true
  }
  if(skippedTraining)notices.push('设备和训练设置不传给模型。')
  if(other)notices.push('未识别的顶层字段已略过。构造参数请放入 model.params。')
  validateConfig(config)
  check(Object.keys(kwargs).length<=128,'可选参数最多 128 项。')
  for(const name of required)if(!Object.hasOwn(params,name))notices.push(`请补填构造参数 ${name}。`)
  const summary=labels.join('，')+(seen.size>labels.length?`（共 ${seen.size} 项设置）`:'')
  return {params,kwargs,config,summary}
}

function inputMap(doc,ports,notices){
  const input=doc.input===undefined?{}:doc.input
  check(record(input),'请用映射指定 input，或用 inputs 列出输入。')
  if(Object.hasOwn(input,'factory'))notices.push('不调用 input.factory，请核对或补填合成输入。')
  const names=ports.map(p=>p.name), values=new Map()
  function put(name,item){
    check(names.includes(name) && !values.has(name),'输入名称重复或与前向签名不符，请核对输入。')
    check(!record(item) || !Object.hasOwn(item,'name') || item.name===name,'输入名称与映射键不符。')
    values.set(name,item)
  }
  const groups=[doc.inputs,input.tensors].filter(v=>v!==undefined)
  check(groups.length<=1,'请只使用 inputs 或 input.tensors 中的一种。')
  for(const group of groups){
    if(Array.isArray(group))group.forEach((item,i)=>put(item?.name ?? names[i],item))
    else {
      check(record(group),'输入须为命名映射或有序列表。')
      for(const [name,item] of Object.entries(group))put(name,item)
    }
  }
  for(const shape of [doc.input_shape,input.shape])if(shape!==undefined){
    const tensors=ports.filter(p=>['tensor','unknown'].includes(studioPortKind(p)))
    check(tensors.length===1,'请用 inputs 按名称指定各张量的形状。')
    put(tensors[0].name,{shape})
  }
  check(Object.keys(input).every(key=>['factory','file','tensors','shape','batch_size','image_size'].includes(key)),'input 中有未支持的字段，请使用 inputs 明确指定。')
  return values
}

function inputRow(port,value){
  const {name}=port, expected=studioPortKind(port)
  if(value===undefined || (value===null && !port.optional))return null
  const item=Array.isArray(value)?{shape:value}:record(value)?value:{value}
  const kind=item.kind ?? (!Object.hasOwn(item,'value')?'tensor':item.value===null?'none':typeof item.value==='boolean'?'bool':'scalar')
  const fields=kind==='tensor'?['shape','dtype','fill']:['value']
  check(Object.keys(item).every(key=>['name','kind',...fields].includes(key)),`${name} 含不支持的输入字段。`)
  if(kind==='none'){
    check(port.optional && port.default==null && item.value==null,`${name} 不能设为 None。`)
    return {name,kind,value:null}
  }
  check(['tensor','bool','scalar'].includes(kind) && (expected==='unknown' || kind===expected),`${name} 输入类型与签名不符。`)
  if(kind!=='tensor'){
    check(kind==='bool'?typeof item.value==='boolean':Number.isFinite(item.value),`请核对 ${name} 的值。`)
    return {name,kind,value:item.value}
  }
  const row={name,kind}
  if(item.dtype!=null){
    const dtype=item.dtype
    check(typeof dtype==='string' && Object.hasOwn(studioDtypes,dtype) && (!port.dtype || dtype===port.dtype || (!port.dtypeFixed && ((port.dtype==='float32' && dtype.includes('float')) || (port.dtype==='int64' && dtype==='int32')))),`${name} 数据类型不支持或与签名不符。`)
    row.dtype=dtype
  }
  if(item.fill!=null){
    const dtype=row.dtype ?? port.dtype
    check(['ones','zeros'].includes(item.fill) || (['randn','small'].includes(item.fill) && (!dtype || dtype.includes('float'))),`${name} 填充方式不适用。`)
    row.fill=item.fill
  }
  if(item.shape!=null){
    check(Array.isArray(item.shape) && item.shape.length>0 && item.shape.length<=16,`${name} 需要 1 至 16 个轴。`)
    row.shape=[...item.shape]
  }
  return row
}

function role(axis){
  if(/^(b|bs|batch|batch_size)$/i.test(axis))return 'B'
  if(/^(h|height|orig_h)\d*$/i.test(axis))return 'H'
  if(/^(w|width|orig_w)\d*$/i.test(axis))return 'W'
}

function hints(doc){
  const result=new Map()
  function bind(key,value){
    if(value==null)return
    check(positive(value) && (!result.has(key) || result.get(key)===value),`请核对 ${key} 的尺寸，须为一致的正整数。`)
    result.set(key,value)
  }
  for(const source of [doc,doc.input,doc.config,doc.params,doc.model,doc.model?.config,doc.model?.params]){
    if(!source)continue
    bind('B',source.batch_size)
    bind('C',source.in_channels ?? source.input_channels)
    bind('S',source.seq_len)
    bind('T',source.time_steps)
    const size=source.image_size ?? source.img_size
    if(size!=null){
      check(positive(size) || (Array.isArray(size) && size.length===2 && size.every(positive)),'image_size 须为正整数或高宽二元组。')
      bind('H',size[0]??size)
      bind('W',size[1]??size)
    }
  }
  for(const key of ['B','H','W','C','S','T','L','F'])bind(key,doc[key])
  bind('H',doc.height)
  if(doc.height!=null)bind('W',doc.width)
  bind('C',doc.channels)
  bind('L',doc.length)
  return result
}

function multiple(a,b){
  let x=a,y=b
  while(y)[x,y]=[y,x%y]
  return a/x*b
}

// 每个共享轴只规划一次。静态示例和推荐值没有实验尺寸的证据。
function dimensions(doc,ports,inputs,mode,notices,changes){
  const known=hints(doc), shared=new Map()
  const plans=ports.map((port,i)=>{
    const row=inputs[i]
    if(row?row.kind!=='tensor':port.optional || studioPortKind(port)!=='tensor')return null
    let template=studioPortShape(port,inputs)
    const shape=row?.shape
    if(port.whenNone && !inputs.some(item=>item?.name===port.whenNone.param)){
      // 可选分支未选定时只锁定两套签名都支持的轴，补填后交核心校验。
      const alternative=port.whenNone.shape
      template=template?.length===alternative.length?template.map((v,j)=>v===alternative[j]?v:null):null
    }
    if(!shape && !template)return null
    const omitBatch=shape && template?.length===shape.length+1 && role(template[0])==='B' && known.has('B')
    const dims=omitBatch?[known.get('B'),...shape]:shape
    check(!template || !dims || template.length===dims.length,`${port.name} 的轴数与签名不符。`)
    return (template || dims).map((_,j)=>{
      const declared=template?.[j], supplied=dims?.[j]
      const fixed=positive(declared), symbol=typeof declared==='string' && declared!=='?'?declared:null
      const label=`${port.name} 第 ${j+1} 轴`
      check(supplied==null || positive(supplied) || (typeof supplied==='string' && /^(?:\?|[A-Za-z_]\w*)$/u.test(supplied)),`${label} 须为正整数或维度符号。`)
      const explicit=typeof supplied==='string' && supplied!=='?'?supplied:null
      const name=symbol || explicit, key=name || Symbol()
      const axis=shared.get(key) || {name:name || label,size:null,min:1,factor:1,role:role(name)}
      const hint=name && known.get(/\d$/.test(name)?name:role(name) || name)
      for(const value of [fixed?declared:null,positive(supplied)?supplied:null,hint,explicit && known.get(explicit)]){
        if(value==null)continue
        check(axis.size==null || axis.size===value,`${label} 与固定尺寸或共享维 ${axis.name} 冲突。`)
        axis.size=value
      }
      axis.fixed ||= fixed
      axis.factor=multiple(axis.factor,port.divisible?.[j]??1)
      axis.min=Math.max(axis.min,port.minimum?.[j]??1)
      shared.set(key,axis)
      return axis
    })
  })
  for(const axis of shared.values()){
    const {name,size,min,factor}=axis
    if(size==null)continue
    check(size>=min && size%factor===0,`${name} 须至少为 ${min} 且能被 ${factor} 整除。`)
    if(mode!=='light' || axis.fixed || !axis.role)continue
    const target=axis.role==='B'?1:32
    const value=Math.max(Math.ceil(min/factor),Math.floor(target/factor))*factor
    if(value<size){
      axis.size=value
      changes.push(`${name} ${size} → ${value}`)
    }
  }
  return plans.map((plan,i)=>{
    const row=inputs[i], port=ports[i]
    const axes=plan?.map(axis=>axis.size) ?? null
    if(axes?.every(positive)){
      inputs[i]={...row,name:port.name,kind:'tensor',shape:axes}
    }else if(row?.kind==='tensor' || (!row && !port.optional)){
      if(row)delete row.shape
      notices.push(`请补填 ${port.name} 的${row || studioPortKind(port)==='tensor'?'输入尺寸':'输入信息'}。`)
    }
    return axes
  })
}

export function experimentSettings(doc,graph,mode){
  const signature=graph?.nodes?.[0]?.signature, entry=signature?.entry, ports=signature?.inputs
  check(['original','light'].includes(mode),'请选择原始尺寸或轻量验证尺寸。')
  check(['class','preset','instance',...factories].includes(entry?.kind) && Array.isArray(ports),'入口缺少可用签名，请重新扫描或切换入口。')
  const info=modelInfo(doc), {model,preset}=info
  const factory=factories.includes(entry.kind)?entry:undefined
  const name=entry.kind==='preset'?`${entry.name} [${entry.preset.name}]`:entry.name
  const actual={name:factory && graph.name || name,file:factory && graph.file || entry.file,factory}
  check((!model.class || ['class','preset'].includes(entry.kind) || (factory && actual.name!==factory.name)) &&
    (!graph.factory || (graph.factory.name===factory?.name && graph.factory.file===factory.file)) && matches(info,actual) &&
    (!model.factory || factory) && (!preset || entry.preset?.name===preset) &&
    (!info.profile || entry.preset?.name?.toLowerCase()===info.profile.toLowerCase()),'实验配置与实际模型入口不符，请核对工厂或预设。')
  const notices=[], changes=[]
  const args=settings(doc,model,entry,notices)
  const values=inputMap(doc,ports,notices)
  const inputs=ports.map(port=>inputRow(port,values.get(port.name)))
  const axes=dimensions(doc,ports,inputs,mode,notices,changes)
  return {inputs,axes,...args,notices,changes}
}
