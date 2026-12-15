import {check,digest,Notice} from './storage.js'
import {experimentMeta,readExperimentFile} from './experiment-files.js'
import {mappedSource} from './experiment-mapping.js'
import {parseExperiment} from './experiment-parser.js'
import {experimentSettings,experimentTarget} from './experiment-settings.js'
import {validateStudioInputs} from '../core/input-spec.js'

const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const scales={original:'实验原始尺寸',light:'轻量验证尺寸'}
const changed='实验配置或本机前向映射已变化。请刷新配置列表，重新选择并核对。'
const targetChanged='实验配置与所选模型入口不符。请重新选择配置对应的入口。'

// The browser supplies a reference, never executable instructions or the config
// passed to the model. Reconstruct it from the checked-out, committed bytes.
export async function checkExperiment(ctx,binding,ref,signal,start){
  check(ref&&Object.keys(ref).length===4&&typeof ref.file==='string'&&digest(ref.digest)&&
    typeof ref.mode==='string'&&Object.hasOwn(scales,ref.mode)&&typeof ref.head==='string',changed)
  const current=await readExperimentFile(ctx,binding,ref.file,signal,start,mappedSource)
  binding.guard()
  check(current.head===ref.head,'实验配置的 Git 提交已变化。请刷新配置列表并重新核验。')
  check(current.file===ref.file&&current.digest===ref.digest,changed)
  return current
}

function resolveSettings(binding,graph,source,mode,preview){
  const {head,file,digest,text}=source
  const doc=source.doc??parseExperiment(file,text)
  check(doc&&typeof doc==='object'&&!Array.isArray(doc),'实验配置顶层须为对象。请为每个实验选择一份声明式配置。')
  const catalog=binding.state.catalog?.models||[]
  const models=(catalog.some(entry=>entry.id===graph.id)?catalog:[...catalog,graph]).filter(m=>!m.mapped)
  const mapping=source.selected
  const {model,notice,choices}=mapping?{model:mapping.id}:experimentTarget(doc,models,preview?preview.selected:graph.id,!!preview)
  if(mapping){
    check(!preview?.selected||preview.selected===model,targetChanged)
    check(graph.id===model||catalog.some(item=>item.id===model&&item.mapped),'未找到本机映射对应的实验入口。请重新扫描模型并核对预设。')
  }
  const experiment={file,head,digest,mode}
  if(choices)return {model:graph.id,experiment,choices,notices:['配置未能唯一确定模型，请选择一个入口。']}
  if(model!==graph.id)return {model,experiment,inputs:[],params:{},summary:'',changes:[],notices:['请先切换到配置指定的模型入口。']}
  check(graph.nodes?.[0]?.signature?.entry,'所选模型缺少可验证的构造入口。请切换入口或仅按源码分析。')
  const {inputs,params,axes,notices,changes,summary,config,kwargs}=experimentSettings(doc,graph,mode)
  const settings={...config,...params,...kwargs}
  if(mapping){
    check(graph.mapped===true,targetChanged)
    const entry=graph.nodes[0].signature.entry
    check(entry.kind==='preset'&&entry.name===mapping.variant.name&&entry.file===mapping.variant.file&&
      entry.preset?.name===mapping.variant.preset&&same(params,mapping.variant.params)&&!Object.keys(kwargs).length,targetChanged)
    settings[entry.preset.param]=mapping.variant.fields
    const overrides=Object.entries(mapping.variant.fields).map(([k,v])=>`${k}=${v}`).join('、')
    notices.unshift(`本机映射补齐合成输入与构造参数。使用 ${mapping.variant.preset} 副本，${overrides}。`)
    if(mapping.row.crop)notices.push(`裁片边长 ${doc.image_size}，起点坐标不参与合成。`)
  }
  const effective=Object.keys(settings).length?JSON.stringify(settings,null,2):''
  return {model,experiment,inputs,params,axes,notices:notice?[notice,...notices]:notices,changes,summary,effective,config,kwargs,
    ...experimentMeta(doc),...(mapping?{mapped:true,presetFields:mapping.variant.fields}:{})}
}

// Read training metadata separately. It must never become constructor arguments
// or extend the source manifest used to authorize a forward.
export async function trainingExperiment(ctx,binding,graph,ref,signal){
  const source=await checkExperiment(ctx,binding,ref,signal)
  const plan=resolveSettings(binding,graph,source,ref.mode)
  check(plan.model===graph.id,targetChanged)
  return source.doc??parseExperiment(source.file,source.text)
}

export async function experimentPlan(ctx,binding,graph,body,signal){
  check(typeof body.mode==='string'&&Object.hasOwn(scales,body.mode),'请选择实验原始尺寸或轻量验证尺寸。')
  check(body.model===graph.id,targetChanged)
  const source=await mappedSource(binding,await readExperimentFile(ctx,binding,body.file,signal))
  binding.guard()
  check(body.head===source.head,'Git 提交已切换。请刷新实验配置列表。')
  const {config,kwargs,...preview}=resolveSettings(binding,graph,source,body.mode,body)
  return preview
}

// Missing values may be supplied by the form. An experiment must never silently
// turn into a different set of model parameters or a differently sized input.
export function checkExperimentForm(plan,spec){
  const mismatch=name=>`当前表单的 ${name} 与实验配置不符。${plan.mapped?'请重新载入配置恢复原值。':'请恢复配置值，或切换到自定义输入。'}`
  for(const [key,value] of Object.entries(plan.params))check(value===spec.params[key],mismatch(key))
  for(const [i,actual] of spec.inputs.entries()){
    const preset=plan.inputs[i],axes=plan.axes?.[i]
    if(preset)for(const field of ['kind','shape','dtype','fill','value']){
      if(preset[field]!==undefined&&preset[field]!==null)check(same(preset[field],actual[field]),mismatch(actual.name))
    }
    if(axes)check(axes.length===actual.shape?.length&&axes.every((size,k)=>size==null||size===actual.shape[k]),mismatch(actual.name))
  }
}

export async function experimentSpec(ctx,binding,graph,body,signal,start){
  const source=await checkExperiment(ctx,binding,body.experiment,signal,start)
  const plan=resolveSettings(binding,graph,source,body.experiment.mode)
  check(plan.model===graph.id,targetChanged)
  let spec
  try{spec=validateStudioInputs(graph.nodes[0].signature,body.inputs,body.params)}
  catch(error){throw new Notice(error.message||'请补齐实验配置所需的输入。')}
  checkExperimentForm(plan,spec)
  const {file,head,digest,mode}=plan.experiment
  spec.experiment={head,digest,mode,config:plan.config,kwargs:plan.kwargs}
  if(plan.presetFields)spec.experiment.presetFields=plan.presetFields
  const summary=[`实验配置 ${file} · ${head.slice(0,10)} · ${scales[mode]}`,plan.summary,
    plan.mapped&&plan.notices[0],...plan.changes].filter(Boolean).join('\n')
  return {spec,experiment:plan.experiment,summary}
}

export function sameExperiment(a,b){
  return !!a&&!!b&&a.file===b.file&&a.head===b.head&&a.mode===b.mode&&a.digest===b.digest
}
