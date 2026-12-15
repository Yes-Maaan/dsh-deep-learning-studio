import {check,digest,hash,load,Notice,receipts,runId} from './storage.js'
import {studioRevision} from './graph-skill.js'
import {verifySources} from './analysis-measurement.js'
import {createProjectIndex,projectStamp} from './project-index.js'
import {studioMeasurementIssue} from '../core/records.js'
import {validateStudioInputs} from '../core/input-spec.js'
import {checkExperiment,experimentSpec,sameExperiment} from './experiment-forward.js'

const noStore='本机项目实测索引不可用。请检查插件存储后重试，原会话仍可回放。'
const noProof='缺少可信的工作台合成前向回执。请从原会话选择成功记录。'
const wrongScope='此绘图请求不属于当前会话。请在“项目模型”复用实测生成新请求。'
const wrongProject='项目目录或 Git 工作树不匹配。请切回原工作树。'
const wrongEntry='模型入口或预设不匹配。请切回原入口。'
const wrongInput='输入或构造参数与实测不符。请核对形状、类型、填充及开关，或选择另一条记录。'
const wrongExperiment='实验配置或尺寸选择与实测不符。请切回原配置和规模，或重新匹配。'
const wrongSource='模型结构或相关源码已变化。请还原原版本后重新核验。'
const noRequest='本会话没有可恢复的实测请求。请在“项目模型”选择已有实测。'
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const version=(workspace,graph)=>studioRevision({scope:workspace},graph)
const describe=error=>error instanceof Notice?error.message:noStore
const missing=error=>error?.code==='ENOENT'||error?.code==='ENOTDIR'

function compare(stamp,row,graph){
  check(stamp.workspace===row.workspace,wrongProject)
  check(stamp.head===row.head,`Git 提交已从 ${row.head.slice(0,10)} 变为 ${stamp.head.slice(0,10)}。请切回原提交或选择当前版本记录。`)
  if(graph){
    check(row.model===graph.id,wrongEntry)
    check(row.modelVersion===version(stamp.workspace,graph),wrongSource)
  }
}

// The receipt comes from the original command log or host storage, never a
// caller-supplied path, scope or file hash. Do not widen ordinary history access.
async function verified(binding,graph,row,shapes){
  let result
  try{result=await load({...binding,scope:row.scope},row)}catch(error){
    binding.guard()
    if(missing(error))throw new Notice('实测记录或校验清单已丢失。请恢复原文件或选择其他记录。')
    if(error?.code==='EACCES'||error?.code==='EPERM')throw new Notice('当前无法读取实测记录。请核对文件权限后重试。')
    throw new Notice('实测记录损坏或完整性校验失败。请恢复原始记录。')
  }
  const {record}=result
  check(record.projectId===binding.projectId,wrongProject)
  check(digest(record.source?.configDigest),'旧记录缺少合成设置摘要，仅可回放。请改选带完整摘要的记录。')
  const issue=studioMeasurementIssue(record,shapes)
  check(!issue,issue)
  try{await verifySources(binding,graph,record)}catch(error){
    binding.guard()
    if(missing(error))throw new Notice('实测依赖的源文件缺失。请恢复原文件后重试。')
    if(error instanceof Notice)throw error
    throw new Notice('暂时无法核实实测依赖。请检查源码访问权限后重试。')
  }
  return result
}

function inputSpec(graph,body){
  if(body.inputs===null&&body.params===null&&!body.legacy)return null
  check(body.inputs&&body.params,'请在原表单补齐运行时的输入和构造参数，再核验记录。')
  try{return validateStudioInputs(graph.nodes[0].signature,body.inputs,body.params)}
  catch{throw new Notice('当前表单不满足模型输入约束。请按原运行设置补齐后再核验。')}
}

function makeRow(stamp,graph,receipt,record,spec,adopted){
  // Match the bytes sent to studio_quick, including non-tensor options and seed.
  const config=hash(JSON.stringify(spec))
  check(config===record.source.configDigest,wrongInput)
  const shapes=spec.inputs.map(x=>x.shape??null)
  const summary=spec.inputs.map(x=>x.kind==='tensor'?`[${x.shape.join(',')}] ${x.dtype} ${x.fill}`:
    x.kind==='none'?'省略':x.kind==='bool'?'布尔':'数值').join('，').slice(0,512)
  const environment=['python','torch'].flatMap(key=>{
    const value=record.environment?.[key]
    return typeof value==='string'&&/^\d{1,3}(?:\.\d{1,3}){1,3}(?:\+(?:cpu|cu\d{2,4}))?$/.test(value)?[`${key==='python'?'Python':'PyTorch'} ${value}`]:[]
  }).concat('CPU').join(' · ')
  return {workspace:stamp.workspace,head:stamp.head,model:graph.id,modelVersion:version(stamp.workspace,graph),
    scope:receipt.scope,runId:receipt.runId,sha256:receipt.sha256,config,shapes,createdAt:record.createdAt,summary,environment,adopted}
}

function publicRow(row,reason='',legacy=false){
  const {runId,createdAt,head='',shapes=[],summary='',environment='',config='',adopted=false}=row
  return {runId,createdAt,head,shapes,summary,environment,config,adopted,reason,legacy,...(row.experiment?{experiment:row.experiment}:{})}
}

function details(row,req){
  return {runId:row.runId,head:row.head,adopted:row.adopted,shapes:row.shapes,reused:req.reused,persistent:true,
    measurementId:req.id,measurementExpires:Date.now()+1800000,...(row.experiment?{experiment:row.experiment}:{})}
}

function owned(binding,req){
  check(req,noRequest)
  check(req.scope===binding.scope,wrongScope)
  check(req.status!=='revoked','已主动取消这次实测绘图。请重新选择实测生成新草稿。')
  check(req.status==='active','已有新的分析或输入，旧绘图请求已被替代。请使用最新草稿。')
  return req
}

export function createProjectReuse(ctx){
  const index=createProjectIndex(ctx)
  if(!index)return null
  async function stamp(binding,signal){
    const value=await projectStamp(ctx,binding,signal)
    binding.guard()
    return value
  }
  async function bind(binding,row,id,reused){
    binding.guard()
    const req={id,scope:binding.scope,workspace:row.workspace,runId:row.runId,status:'active',reused}
    await index.bind(req)
    try{binding.guard()}catch(error){await index.revoke(req.scope,id);throw error}
    binding.state.measuredRequests.add(id)
    return details(row,req)
  }
  async function checkRequest(binding,req){
    const active=owned(binding,await index.request(req.id))
    binding.guard()
    check(req.workspace===active.workspace&&req.runId===active.runId,noRequest)
  }
  async function resolve(binding,req,graph,signal,current){
    owned(binding,req)
    current??=await stamp(binding,signal)
    check(current.workspace===req.workspace,wrongProject)
    const row=await index.get(current.workspace,req.runId)
    check(row,noProof)
    compare(current,row,graph)
    if(row.experiment)await checkExperiment(ctx,binding,row.experiment,signal,current)
    const result=await verified(binding,graph,row,row.shapes)
    check(row.config===result.record.source.configDigest,wrongInput)
    await checkRequest(binding,req)
    return {...result,row}
  }
  // Old versions did not attest a Git commit. Only the originating session can
  // present its receipt and match the exact settings before voluntary adoption.
  function eligible(binding,graph,row){
    return row?.scope===binding.scope&&row.synthetic===true&&!row.phase&&!row.experiment&&!row.projectIndexed&&row.entryId===graph.id&&
      (row.status==='completed'||row.status==='partial')
  }
  async function legacy(binding,graph,body,spec,current,signal){
    const history=await receipts(binding.session,binding.state,signal)
    const original=history.get(`${binding.scope}/${body.runId}`)
    check(eligible(binding,graph,original),noProof)
    check(original.revision===studioRevision(binding,graph),wrongSource)
    if(original.head)compare(current,{workspace:current.workspace,head:original.head})
    const result=await verified(binding,graph,original,spec.inputs.map(x=>x.shape??null))
    return {...result,row:makeRow(current,graph,original,result.record,spec,true)}
  }
  return {
    close:()=>index.close(),
    async activeModel(binding){
      const req=await index.active(binding.scope)
      if(!req)return
      const row=await index.get(req.workspace,req.runId)
      binding.guard()
      return row?.model
    },
    async reserved(binding,id){
      const existing=await index.request(id)
      binding.guard()
      return !!existing
    },
    async snapshot(binding,signal){
      try{return await stamp(binding,signal)}catch(error){binding.guard();return {notice:describe(error)}}
    },
    async register(binding,before,prior,receipt,id,signal){
      try{
        if(before.notice)return {measurementNotice:before.notice}
        const {graph,spec}=prior
        const shapes=spec.inputs.map(x=>x.shape??null)
        const {record}=await verified(binding,graph,receipt,shapes)
        const row=makeRow(before,graph,receipt,record,spec,false)
        if(prior.experiment){
          check(prior.experiment.head===before.head,wrongExperiment)
          row.experiment=prior.experiment
        }
        compare(await stamp(binding,signal),row,graph)
        await index.put(row)
        binding.guard()
        const info=id?await bind(binding,row,id,false):{}
        return {projectIndexed:true,head:row.head,...info}
      }catch(error){
        binding.guard()
        return {measurementNotice:describe(error),...(before.head?{head:before.head}:{})}
      }
    },
    async list(binding,graph,signal,offset=0){
      const current=await stamp(binding,signal)
      const saved=await index.list(current.workspace)
      const registered=new Set(saved.map(x=>x.runId))
      const rows=[]
      const modelVersion=version(current.workspace,graph)
      for(const row of saved){
        if(row.model!==graph.id)continue
        const reason=row.head!==current.head?`Git 提交不同。请切回 ${row.head.slice(0,10)} 或选择当前提交的记录。`:
          row.modelVersion!==modelVersion?wrongSource:''
        rows.push(publicRow(row,reason))
      }
      const history=await receipts(binding.session,binding.state,signal)
      const revision=studioRevision(binding,graph)
      for(const row of [...history.values()].reverse()){
        if(!eligible(binding,graph,row)||registered.has(row.runId))continue
        const reason=row.revision!==revision?wrongSource:row.head&&row.head!==current.head?'记录的 Git 提交与当前版本不同。请切回原提交。':''
        rows.push(publicRow({...row,summary:'请按原表单核验，运行时提交未知'},reason,true))
      }
      rows.sort((a,b)=>Number(!!a.reason)-Number(!!b.reason)||Number(a.legacy)-Number(b.legacy)||Date.parse(b.createdAt)-Date.parse(a.createdAt))
      const page=rows.slice(offset,offset+32)
      const result={head:current.head,rows:page,nextOffset:offset+page.length<rows.length?offset+page.length:null,active:null,notice:''}
      const active=await index.active(binding.scope)
      if(!offset&&active&&saved.some(row=>row.runId===active.runId&&row.model===graph.id)){
        try{
          const {row}=await resolve(binding,active,graph,signal,current)
          result.active=details(row,active)
          if(binding.state.measurementIssue?.requestId===active.id)result.notice=binding.state.measurementIssue.message
        }catch(error){result.notice=describe(error)}
      }
      binding.guard()
      return result
    },
    async match(binding,graph,body,signal){
      const current=await stamp(binding,signal)
      const {experiment,spec}=await experimentSpec(ctx,binding,graph,body,signal,current)
      check(current.head===experiment.head,wrongExperiment)
      const config=hash(JSON.stringify(spec)),modelVersion=version(current.workspace,graph)
      const saved=await index.list(current.workspace)
      let notice=''
      for(const row of saved){
        if(row.model!==graph.id||row.head!==current.head||row.config!==config||!sameExperiment(row.experiment,experiment))continue
        if(row.modelVersion!==modelVersion){notice||=wrongSource;continue}
        try{
          const {record}=await verified(binding,graph,row,row.shapes)
          check(record.source.configDigest===config,wrongInput)
          return {row:publicRow(row)}
        }catch(error){binding.guard();notice||=describe(error)}
      }
      binding.guard()
      return {row:null,notice:notice||'没有完全匹配的实测，可预检后确认运行一次。'}
    },
    async use(binding,graph,body,signal){
      check(typeof body.legacy==='boolean'&&runId(body.requestId)&&!binding.state.measuredRequests.has(body.requestId)&&
        !binding.state.completedRequests.has(body.requestId)&&body.requestId!==binding.state.drawing?.payload.requestId,
      '请求号已使用或无效。请重新选择记录。')
      check(!body.legacy||!body.experiment,wrongExperiment)
      const current=await stamp(binding,signal)
      let row=await index.get(current.workspace,body.runId),result
      if(body.legacy){
        check(!row,'旧记录已接入。请刷新实测列表后选择复用。')
        result=await legacy(binding,graph,body,inputSpec(graph,body),current,signal)
        row=result.row
      }else{
        check(row,noProof)
        compare(current,row,graph)
        if(body.experiment)check(sameExperiment(body.experiment,row.experiment),wrongExperiment)
        let spec
        if(row.experiment&&(body.inputs!==null||body.params!==null||body.experiment)){
          const verifiedSpec=await experimentSpec(ctx,binding,graph,{...body,experiment:row.experiment},signal,current)
          spec=verifiedSpec.spec
        }else{
          if(row.experiment)await checkExperiment(ctx,binding,row.experiment,signal,current)
          spec=inputSpec(graph,body)
        }
        if(spec)check(hash(JSON.stringify(spec))===row.config,wrongInput)
        result=await verified(binding,graph,row,row.shapes)
        check(result.record.source.configDigest===row.config,wrongInput)
      }
      compare(await stamp(binding,signal),row,graph)
      if(body.legacy)await index.put(row)
      const info=await bind(binding,row,body.requestId,true)
      return {...info,path:result.path,sha256:result.sha256}
    },
    async request(binding,id){
      let req
      try{req=await index.request(id)}catch(error){
        // A fresh local-only run is still usable if the durable store went offline.
        if(binding.state.measurement?.id!==id)throw error
      }
      binding.guard()
      return req?owned(binding,req):null
    },
    async read(binding,req,graph,args,signal){
      const {record,row}=await resolve(binding,req,graph,signal)
      check(args.shapes===undefined||same(args.shapes,row.shapes),'绘图输入形状与所选实测不同。请使用 measurement.shapes。')
      return {record,link:{persistent:true,req,row,shapes:row.shapes,revision:studioRevision(binding,graph)}}
    },
    async finish(binding,link,graph,signal){
      // Never reuse the earlier read's stamp. The config and mapping reads are
      // bracketed by this fresh stamp and an independent matching end stamp.
      const current=await stamp(binding,signal)
      if(link.row.experiment)await checkExperiment(ctx,binding,link.row.experiment,signal,current)
      compare(current,link.row,graph)
      await checkRequest(binding,link.req)
    },
    async restore(binding,graph,id,signal){
      const req=await index.active(binding.scope)
      check(req?.runId===id,'请先在本会话选择并核验该项目实测。')
      return resolve(binding,req,graph,signal)
    },
    async revoke(binding,id,reason='revoked'){
      const target=id??(await index.active(binding.scope))?.id
      binding.guard()
      return target?index.revoke(binding.scope,target,reason):false
    }
  }
}

export const projectIndexUnavailable=noStore
