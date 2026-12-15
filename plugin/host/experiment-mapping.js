import {check,digest,hash,Notice,readLocal,relative} from './storage.js'
import {parseExperiment} from './experiment-parser.js'
import {safeKey} from './experiment-settings.js'

const filename='.local/诊断/工作台前向.json'
const invalid='本机前向映射格式不符。请核对映射版本、模型、通道及实验臂。'
const drift='本机前向映射与正式配置不符。请核对实验臂、预设及配置摘要后刷新。'
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x)
const identifier=s=>typeof s==='string'&&/^[\p{L}_][\p{L}\p{N}_]{0,95}$/u.test(s)
const tag=s=>typeof s==='string'&&/^[\p{L}_\p{N}][\p{L}_\p{N}.-]{0,95}$/u.test(s)
const positive=n=>Number.isSafeInteger(n)&&n>0&&n<=2**30
const dimension=/^(?:(?:[A-Za-z][A-Za-z0-9_]*_)?channels|width|depth|hidden_dim|embed_dim|num_heads|num_layers|num_classes)$/

function keys(value,required,optional=[]){
  check(object(value)&&required.every(key=>Object.hasOwn(value,key))&&
    Object.keys(value).every(key=>required.includes(key)||optional.includes(key)),invalid)
}

function profile(row){
  keys(row,['file','digest','experiment_id','arm_id','profile','model','params','presetFields','inputs'],['crop','image_size'])
  keys(row.model,['file','class','preset'])
  const {file,model,params,presetFields:fields,inputs}=row
  check(relative(file,'')===file&&file.length<=256&&/\.(?:json|toml|ya?ml)$/i.test(file)&&digest(row.digest),invalid)
  check(relative(model.file,'.py')===model.file&&identifier(model.class)&&identifier(model.preset)&&
    identifier(row.profile)&&row.profile.toLowerCase()===model.preset.toLowerCase()&&tag(row.experiment_id)&&tag(row.arm_id),invalid)
  check(object(params)&&Object.keys(params).length<=32&&Object.entries(params).every(([k,v])=>
    identifier(k)&&(typeof v==='boolean'||Number.isInteger(v)&&Math.abs(v)<=2147483647)),invalid)
  check(object(fields)&&Object.keys(fields).length>0&&Object.keys(fields).length<=8&&
    Object.entries(fields).every(([k,v])=>identifier(k)&&dimension.test(k)&&positive(v)&&v<=65536),invalid)
  for(const name of [...Object.keys(fields),...Object.keys(params)])safeKey(name)
  check(object(inputs)&&Object.keys(inputs).length>0&&Object.keys(inputs).length<=64,invalid)
  for(const [key,item] of Object.entries(inputs)){
    check(identifier(key),invalid)
    if(item===null||typeof item==='boolean'||Number.isFinite(item))continue
    keys(item,['shape','dtype','fill'])
    check(Array.isArray(item.shape)&&item.shape.length>0&&item.shape.length<=16&&
      item.shape.every(n=>positive(n)||identifier(n))&&identifier(item.dtype)&&identifier(item.fill),invalid)
  }
  check(row.crop===undefined||row.crop==='row-column-size',invalid)
  check(row.image_size===undefined||positive(row.image_size)&&!row.crop,invalid)
  const variant={file:model.file,name:model.class,preset:model.preset,fields,params}
  const id=hash(JSON.stringify(['dlstudio-preset-v1',variant])).slice(0,16)
  return {id,variant,row,baseName:`${model.class} [${model.preset}]`}
}

// Only this fixed, local, non-executable descriptor is read. A missing mapping
// preserves the normal loader. A malformed one must never be silently applied.
export async function localProfiles(binding){
  let data
  try{data=await readLocal(binding.root,filename,64*1024)}catch(error){
    binding.guard()
    if(error.code==='ENOENT')return []
    throw new Notice('本机前向映射无法安全读取。请核对文件、链接及 64 KiB 上限。')
  }
  binding.guard()
  let doc
  try{doc=parseExperiment(filename,new TextDecoder('utf8',{fatal:true}).decode(data))}
  catch{throw new Notice('本机前向映射不是有效的静态 JSON。请核对编码及字段。')}
  keys(doc,['version','profiles'])
  check(doc.version===1&&Array.isArray(doc.profiles)&&doc.profiles.length<=64,invalid)
  const profiles=doc.profiles.map(profile)
  check(new Set(profiles.map(p=>p.row.file)).size===profiles.length,'本机映射重复指定了同一份正式配置。请仅保留一项。')
  return profiles
}

export function mappedCatalog(catalog,profiles){
  const original=catalog.models
  const models=[...original]
  for(const {variant,id,baseName} of profiles){
    if(models.some(m=>m.id===id))continue
    const found=original.filter(m=>m.name===baseName&&m.file===variant.file&&!m.factory)
    if(found.length!==1)continue
    models.push({...found[0],id,mapped:true,name:`${baseName} · 实验 ${id.slice(0,5)}`})
  }
  return {...catalog,models}
}

export async function mappedSource(binding,source){
  const selected=(await localProfiles(binding)).find(p=>p.row.file===source.file)
  if(!selected)return source
  const {row}=selected
  check(row.digest===source.digest,drift)
  const doc=parseExperiment(source.file,source.text)
  for(const key of ['experiment_id','arm_id','profile'])check(doc[key]===row[key],drift)
  for(const key of ['model','preset','params','inputs','input','input_shape','config','kwargs','image_size','img_size']){
    check(!Object.hasOwn(doc,key),'正式配置已声明模型或输入。请移除重复的本机映射并重新核对。')
  }
  const merged={...doc,model:row.model,params:row.params,inputs:row.inputs}
  if(row.crop){
    check(Array.isArray(doc.crop)&&doc.crop.length===3&&positive(doc.crop[2])&&
      doc.crop.slice(0,2).every(n=>Number.isSafeInteger(n)&&n>=0),'请核对配置中的裁片起始行、起始列和边长。')
    merged.image_size=doc.crop[2]
    delete merged.crop
  }else if(row.image_size)merged.image_size=row.image_size
  const combined=hash(JSON.stringify(['dlstudio-mapping-v1',source.digest,row]))
  return {...source,digest:combined,selected,doc:merged}
}
