import {randomBytes} from 'node:crypto'
import {check,digest,hash,locateSource,readLocal,relative,runId} from './storage.js'
import {parseProjectIndex} from './experiment-parser.js'
import {checkTrainingIndex} from './experiment-files.js'
import {trainingExperiment} from './experiment-forward.js'
import {scanTrainingSources} from './inspect-project.js'
import {trainingDeclarations} from './training-declarations.js'

const indexName='实验项目.json'
const expired='训练组件的来源已变化，请刷新组件或重新分析模型。'
const kinds=['loss','optimizer','scheduler']
const roles=['definition','construct','call']
const symbol=value=>typeof value==='string'&&value.length<=160&&/^[_\p{L}][\w\p{L}\p{N}]*(?:\.[_\p{L}][\w\p{L}\p{N}]*)*$/u.test(value)
const clean=value=>typeof value==='string'&&value.length>0&&value.length<=256&&!/[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/.test(value)
function projectFile(file){
  return clean(file)&&!file.includes('\\')&&!file.split('/').some(part=>part.startsWith('.'))&&relative(file,'.py')===file
}

async function projectIndex(ctx,binding,experiment,signal){
  let data
  try{
    data=await readLocal(binding.root,indexName,256*1024)
    if(experiment)await checkTrainingIndex(ctx,binding,signal,experiment.head,data)
    return {index:parseProjectIndex(new TextDecoder('utf-8',{fatal:true}).decode(data)),stamp:hash(data)}
  }catch(error){
    binding.guard()
    if(!data&&error.code==='ENOENT')return {index:null,stamp:'absent'}
    return {index:null,stamp:'invalid',warning:'项目索引无法核验，请检查格式及提交版本。已略过该索引。'}
  }
}

function sourceTargets(items){
  const targets=[]
  for(const {kind,entry} of items){
    if(!entry?.file||!symbol(entry.symbol))continue
    try{if(!projectFile(entry.file))continue}catch{continue}
    const row={kind,file:entry.file,symbol:entry.symbol}
    if(!targets.some(t=>t.kind===kind&&t.file===row.file&&t.symbol===row.symbol))targets.push(row)
  }
  while(Buffer.byteLength(JSON.stringify(targets))>10000)targets.pop()
  return targets
}

// Only a closed set of math forms can cross this boundary. Project text
// cannot supply MathML tags, CSS, URLs or command payloads.
export function lossFormula(row){
  const raw=row.formula
  if(row.kind!=='loss'||!raw||!Number.isSafeInteger(raw.line)||raw.line<row.line||raw.line>1048576)return
  const {kind,line,reduction}=raw
  if(kind!=='sum'){
    const types={mse:['MSELoss','mse_loss'],mae:['L1Loss','l1_loss'],ce:['CrossEntropyLoss','cross_entropy'],
      bce:['BCELoss','binary_cross_entropy'],logits:['BCEWithLogitsLoss','binary_cross_entropy_with_logits']}
    if(typeof kind!=='string'||!Object.hasOwn(types,kind)||line!==row.line||!['mean','sum','none'].includes(reduction))return
    const [cls,fn]=types[kind]
    if(!(row.role==='construct'&&['torch.nn.'+cls,'torch.nn.modules.loss.'+cls].includes(row.name))&&
       !(row.role==='call'&&row.name==='torch.nn.functional.'+fn))return
    return {kind,line,reduction}
  }
  if(row.role!=='definition'||!Array.isArray(raw.terms)||raw.terms.length<2||raw.terms.length>12)return
  const terms=[]
  for(const term of raw.terms){
    const {name,weight,optional}=term??{}
    if(typeof name!=='string'||!/^[A-Za-z][A-Za-z0-9_]{0,31}$/.test(name)||
       /password|passwd|private|secret|credential|token|api_?key|auth|bearer|cookie|(?:^|_)(?:sk|ghp|hf|key)_|[a-f0-9]{24}|[0-9]{12}/i.test(name)||
       !Number.isFinite(weight)||weight<0||weight>1e6||typeof optional!=='boolean'||terms.some(t=>t.name===name))return
    terms.push({name,weight,optional})
  }
  if(!terms[0].optional)return {kind,line,terms}
}

// No paths are accepted by the location request. Keep each scan's private
// source allowlist independent from forward evidence and the model file list.
function sourceSites(rows,locations){
  const accepted=[]
  for(const row of rows){
    const {kind,name,file,line,role,sha256,details}=row
    if(!kinds.includes(kind)||!roles.includes(role)||!symbol(name)||!digest(sha256)||
        !Number.isSafeInteger(line)||line<1||line>1048576||!Array.isArray(details)||details.length>12)continue
    try{if(!projectFile(file))continue}catch{continue}
    const id=String(locations.length)
    const formula=lossFormula(row)
    locations.push({file,sha256,line,formulaLine:formula?.line})
    accepted.push({kind,name,formula,site:{id,name,file,line,role},details:details.filter(d=>clean(d?.label)&&clean(d.value))
      .map(({label,value})=>({label,value}))})
  }
  return accepted
}

function corresponds(item,row){
  if(row.kind!==item.kind)return false
  const {entry}=item
  if(entry?.file)return entry.file===row.site.file&&entry.symbol===row.name
  if(entry?.external)return entry.external===row.name
  const leaf=row.name.split('.').at(-1)
  return row.name===item.name||leaf===item.name||row.name.startsWith('torch.')&&leaf.toLowerCase()===item.name.toLowerCase()
}

// Configuration values and constructor literals have distinct provenance.
// Even identical names at different locations do not establish execution.
export function trainingItems(declarations,sites){
  const result=[],grouped=new Map()
  for(const item of declarations){
    const {kind,name,source,details}=item
    // A name or external package is insufficient to bind a test constructor
    // to a configuration. Its exact reduction belongs to its source card.
    const matches=sites.filter(row=>corresponds(item,row)&&
      (kind!=='loss'||item.entry?.file||!row.formula))
    const links=matches.map(row=>row.site)
    const fields=[...details]
    if(item.entry?.external&&item.name!==item.entry.external&&!fields.some(d=>d.value===item.entry.external))fields.push({label:'外部实现',value:item.entry.external})
    if(item.entry?.file&&!links.length)fields.push({label:'源码',value:'未核实项目内定义'})
    result.push({kind,name,source,details:fields,sites:links})
  }
  for(const row of sites){
    const {kind,name,site,details}=row
    const key=JSON.stringify([kind,name,site.file])
    let group=grouped.get(key)
    if(!group){
      group={kind,name,source:'code',details:[],sites:[]}
      grouped.set(key,group)
    }
    group.sites.push(site)
    for(const {label,value} of details)group.details.push({label:`L${site.line} · ${label}`,value})
  }
  for(const group of grouped.values()){
    const linked=result.filter(item=>item.source!=='code'&&group.sites.every(s=>item.sites.includes(s)))
    // Keep parameters from multiple scripts separate from effective settings.
    if(!linked.length||linked.some(item=>item.sites.length!==group.sites.length))result.push(group)
    else for(const item of linked)item.details.push(...group.details.map(d=>({...d,label:`源码 ${d.label}`})))
  }
  for(const item of result){
    if(item.kind!=='loss')continue
    const rows=sites.filter(row=>item.sites.includes(row.site))
    const definitions=rows.filter(row=>row.site.role==='definition')
    const sources=definitions.length?definitions:rows.filter(row=>row.site.role==='construct'||
      row.site.name.startsWith('torch.nn.functional.'))
    // A call in another file or a second definition cannot select a formula.
    if(sources.length!==1||!sources[0].formula)continue
    const {site,formula}=sources[0]
    item.formula=formula
    if(formula.line!==site.line)item.sites.unshift({...site,id:`f${site.id}`,line:formula.line,role:'formula'})
  }
  return result
}

async function verifyModel(binding,graph){
  const record={source:{files:graph.files}}
  for(const file of Object.keys(graph.files))await locateSource(binding,record,file)
  binding.guard()
}

export async function trainingView(ctx,binding,graph,body,signal){
  const {state}=binding
  const previous=state.training
  if(body.action==='trainingSource'){
    check(previous?.graph===graph&&runId(body.snapshot)&&body.snapshot===previous.snapshot&&
      typeof body.site==='string'&&/^f?(?:0|[1-9]\d?)$/.test(body.site),expired)
    const location=previous.locations[Number(body.site.replace(/^f/,''))]
    const line=body.site.startsWith('f')?location?.formulaLine:location?.line
    check(line,expired)
    const {experiment}=previous
    if(experiment)await trainingExperiment(ctx,binding,graph,experiment,signal)
    await verifyModel(binding,graph)
    check((await projectIndex(ctx,binding,experiment,signal)).stamp===previous.indexStamp,expired)
    const {file,sha256}=location
    const checked=await locateSource(binding,{source:{files:{[file]:sha256}}},file)
    check(state.training===previous,expired)
    return {...checked,line}
  }

  const {experiment}=body
  check(experiment===null||typeof experiment==='object'&&!Array.isArray(experiment),expired)
  previous?.controller?.abort()
  const owner=state.training={controller:new AbortController()}
  const limited=AbortSignal.any([signal,owner.controller.signal,AbortSignal.timeout(30000)])
  const config=experiment?await trainingExperiment(ctx,binding,graph,experiment,limited):null
  const {index,stamp,warning}=await projectIndex(ctx,binding,experiment,limited)
  const {items,warnings}=trainingDeclarations({index,config,graph,file:experiment?.file??''})
  if(warning)warnings.push(warning)
  const locations=[]
  let sites=[]
  try{
    const scan=await scanTrainingSources(ctx,binding,sourceTargets(items),limited)
    sites=sourceSites(scan.sites,locations)
    if(scan.partial||sites.length!==scan.sites.length)warnings.push('仅列出能够核实的部分源码位置。')
  }catch{
    binding.guard()
    warnings.push('训练源码暂时无法分析，请核对静态分析解释器后刷新。')
  }
  await verifyModel(binding,graph)
  check(state.training===owner,expired)
  const snapshot=randomBytes(16).toString('hex')
  state.training={graph,experiment,indexStamp:stamp,locations,snapshot}
  return {snapshot,items:trainingItems(items,sites),warnings}
}
