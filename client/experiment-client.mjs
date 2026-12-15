import { studioForwardRows } from './forward.mjs'
import { studioInputBytes, studioPortShape } from '../plugin/core/input-spec.js'

export function studioExperimentLabel(experiment){
  return [experiment.head.slice(0,10),experiment.file,experiment.mode==='light'?'轻量验证':'实验原始尺寸'].join(' · ')
}

export function studioExperimentGroups(files){
  const groups=new Map()
  for(const row of files){
    const group=row.experimentId||''
    if(!groups.has(group))groups.set(group,[])
    const name=group||row.armId||row.profile||row.mapped?row.file.split('/').pop():row.file
    const label=[name,row.armId,row.profile,row.reason].filter(Boolean).join(' · ')
    groups.get(group).push({file:row.file,label})
  }
  for(const rows of groups.values()){
    const seen=new Set(),duplicates=new Set()
    for(const {label} of rows){if(seen.has(label))duplicates.add(label);seen.add(label)}
    for(const row of rows)if(duplicates.has(row.label))row.label+=' · '+row.file
  }
  return groups
}

export function studioNeedsExperiment(catalog,graph,plan){
  return !!graph&&(graph.mapped===true||!!catalog?.models?.some(row=>row.id===graph.id&&row.mapped))&&
    !(plan?.mapped&&plan.model===graph.id&&plan.experiment)
}

export function studioExperimentScale(plan,modified){
  const {head,file,mode}=plan.experiment
  return {confirm:modified,selection:{head,file,mode:mode==='original'?'light':'original',selected:plan.model}}
}

// Only the short, validated identifier and scale cross the conversation boundary.
export function studioExperimentPrompt(experiment){
  const {head,digest,mode}=experiment||{}
  if(typeof head!=='string'||typeof digest!=='string'||!/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(head)||!/^([a-f0-9]{64})$/.test(digest)||!['light','original'].includes(mode))return ''
  return `实验设置摘要 ${digest.slice(0,10)}，提交 ${head.slice(0,10)}，${mode==='light'?'轻量验证，勿将实测尺寸外推为原始尺寸':'实验原始尺寸'}。优先采用本次合成前向的实测形状与调用，标明未覆盖分支，不要用源码默认值替代实验设置。`
}

export function studioExperimentSettings(signature,plan,path){
  const ports=signature?.inputs,required=signature?.entry?.required||[]
  if(!signature?.entry||!Array.isArray(ports)||ports.length!==plan.inputs.length)throw Error('配置与模型签名不匹配，请重新扫描入口。')
  const rows=studioForwardRows(ports).map((row,i)=>{
    const input=plan.inputs[i]
    if(input===null)return row
    if(!input||row.name!==input.name)throw Error('配置输入名称或顺序已改变，请重新核对。')
    if(input.kind!=='tensor')return {...row,kind:input.kind,value:input.kind==='scalar'?String(input.value):input.value}
    return {...row,kind:'tensor',dtype:input.dtype??row.dtype,fill:input.fill??row.fill,
      suggestedDtype:input.dtype?null:row.suggestedDtype,fillEdited:true,dtypeEdited:true}
  })
  for(const [i,row] of rows.entries()){
    if(row.kind!=='tensor'&&row.kind!=='none')continue
    const port=ports[i],shape=plan.inputs[i]?.shape
    // Do not promote an example or a source default to a configured size.
    const dims=shape??plan.axes?.[i]??studioPortShape(port,rows)
    row.shape=dims?.length?`[${dims.map(n=>n??'?').join(', ')}]`:''
    row.suggestedShape=!shape&&dims?.length&&dims.every(n=>Number.isSafeInteger(n)&&n>0)?row.shape:null
    row.edited=true
  }
  const params=Object.fromEntries(required.map(k=>[k,Object.hasOwn(plan.params,k)?String(plan.params[k]):'']))
  return {rows,params,path,bindings:'',small:false}
}

// A redirect carries no settings. Re-read against the newly inspected entry and
// publish only after both responses agree on the exact committed source.
export async function studioLoadExperiment(api,view,catalog,selection,python,valid,onSwitch){
  let target=view
  const read=model=>api.experimentPlan({...selection,model})
  const first=await read(view.graph.id)
  if(!valid())return null
  if(first.choices?.length)return {choices:first.choices}
  if(selection.selected&&first.model!==selection.selected)throw Error('所选入口已变化，请重新选择实验配置。')
  if(first.model!==view.graph.id){
    if(!catalog.models.some(m=>m.id===first.model))throw Error('配置入口未在扫描列表中，请重新扫描。')
    onSwitch?.()
    target=await api.structure(first.model,python)
    if(!valid())return null
  }
  const plan=target===view?first:await read(target.graph.id)
  if(!valid())return null
  const {file,head,mode,digest}=plan.experiment
  if(plan.choices?.length||target.graph.projectId!==view.graph.projectId||plan.model!==first.model||plan.model!==target.graph.id||
    [first.experiment,selection].some(item=>item.file!==file||item.head!==head||item.mode!==mode)||first.experiment.digest!==digest)
    throw Error('项目、配置或模型入口已变化，请重新选择。')
  return {target,plan}
}

// Host inspection changes the active entry before the plan or form is ready.
// Until publication, an error or tab change must restore the previous revision.
export async function studioApplyExperiment(api,{view,catalog,selection,python,path,history,valid,owned,expectedDigest},publish){
  let switched=false
  try{
    const loaded=await studioLoadExperiment(api,view,catalog,selection,python,valid,()=>{switched=true})
    if(!loaded||!valid())return
    if(expectedDigest&&loaded.plan?.experiment.digest!==expectedDigest)throw Error('配置或本机补充已变化，请重新选择实验配置。')
    if(loaded.choices)return loaded.choices
    const {target,plan}=loaded,g=target.graph
    if(studioNeedsExperiment(catalog,g,plan))throw Error('请从 AI + Skill 选择此入口对应的实验配置。')
    const settings=studioExperimentSettings(g.nodes[0].signature,plan,path)
    const updated=target===view?history:await api.measurementList(g).catch(e=>({rows:[],notice:String(e?.message||e)}))
    if(!valid())return
    publish(target,{...plan,settings},updated)
    switched=false
  }finally{
    if(switched&&owned())await api.recheckForward(view.graph,python)
  }
}

export function studioExperimentCost(rows){
  const inputs=[]
  for(const row of rows){
    if(row.kind!=='tensor')continue
    const shape=row.shape.replace(/[\[\]]/g,'').split(/[,，×]/).map(Number)
    if(!shape.every(n=>Number.isSafeInteger(n)&&n>0))return null
    inputs.push({...row,shape})
  }
  return inputs.length?studioInputBytes(inputs):null
}

export function studioExperimentRequest(graph,resolved,experiment){
  if(!experiment||resolved.error||!resolved.inputs||!resolved.params)return null
  return {model:graph.id,revision:graph.revision,inputs:resolved.inputs,params:resolved.params,experiment}
}

export function studioExperimentRoute(list,candidate,{refresh=false,needsConfig=false}={}){
  return refresh||needsConfig||list.files.some(item=>!item.reason)?'experiment':candidate?'reuse':'forward'
}

export function studioExperimentNotice(list){
  if(list.notice)return list.notice
  if(!list.files.length)return '当前提交没有可用的实验配置。可刷新配置或选择原始模型入口。'
  return list.files.some(item=>!item.reason)?'':list.files[0].reason
}

// Keep the editor identity and its plan while browsing. Only the explicit
// custom-input action detaches the plan. Matching stays scoped to forward.
export function studioExperimentNavigate(round,destination){
  const custom=destination==='custom'
  return {...round,mode:'ai',phase:custom?'forward':destination,plan:custom?undefined:round.plan}
}

export function studioExperimentHold(match){
  return !!(match?.pending||match?.error||match?.row)
}

export function studioExperimentContext(analysis){
  const match=analysis?.mode==='ai'&&analysis.phase==='forward'
  const plan=match||analysis?.returnToAI?analysis.plan:null
  return {plan,experiment:plan?.experiment,match:match?plan?.experiment:null}
}

// Mark the first match only when it actually starts. Effect cleanup can cancel
// the microtask during a Strict Mode replay without delaying the real request.
export function scheduleStudioExperimentMatch(previous,scope,api,request,publish){
  let current=true,timer
  async function run(){
    if(!current)return
    previous.current=scope
    let result
    try{
      const {row,notice}=await api.experimentMatch(request)
      result={request,row,notice}
    }catch(error){result={request,error:String(error?.message||error)}}
    if(current)publish(result)
  }
  if(previous.current===scope)timer=setTimeout(run,250)
  else queueMicrotask(run)
  return ()=>{current=false;clearTimeout(timer)}
}

export function useStudioExperimentMatch(React,api,graph,resolved,experiment,active){
  const [result,setResult]=React.useState(null),[retry,refresh]=React.useState(0)
  const previous=React.useRef(null)
  const identity=JSON.stringify([graph.projectId,graph.id,graph.revision,experiment,retry])
  const scope=React.useMemo(()=>({identity}),[identity,api])
  // Rebuilt form objects with identical command payloads must not restart a match.
  const payload=React.useMemo(()=>JSON.stringify(studioExperimentRequest(graph,resolved,experiment)),[graph,resolved,experiment])
  const request=React.useMemo(()=>JSON.parse(payload),[payload,scope])
  React.useEffect(()=>{
    if(!active||!request||result?.request===request)return
    return scheduleStudioExperimentMatch(previous,scope,api,request,setResult)
  },[scope,api,request,active,result])
  if(!request)return null
  if(result?.request!==request)return {pending:true}
  return {...result,retry:()=>refresh(n=>n+1),retest:()=>setResult({request,notice:'已选择重新实测，请核对运行环境。'})}
}

export function studioExperimentSource(h,t,row,file){
  const meta=[row.experimentId&&`${t('实验')} ${row.experimentId}`,row.armId&&`${t('实验臂')} ${row.armId}`,row.profile&&`${t('预设')} ${row.profile}`,row.mapped&&t('含本机补充')].filter(Boolean)
  return h('details',null,h('summary',null,meta.join(' · ')||t('配置路径')),h('code',null,file))
}

export function createExperimentPicker(React,api){
  const {createElement:h,useState}=React,{t}=api
  return function ExperimentPicker({list,disabled,apply,edited,previous,refresh}){
    const [file,select]=useState(previous?.file||''),[mode,scale]=useState(previous?.mode||'original')
    const [choices,options]=useState(null),[selected,choose]=useState('')
    const clear=()=>{options(null);choose('')}
    async function load(){
      const next=await apply({head:list.head,file,mode,...(selected?{selected}:{})})
      if(next){options(next);choose('')}
    }
    const item=list.files.find(row=>row.file===file)
    const notice=studioExperimentNotice(list)
    const button=(text,onClick,props)=>h('button',{type:'button',disabled,onClick,...props},t(text))
    return h('section',{className:'dls-project-runs','aria-label':t('实验配置')},
      h('div',{className:'dls-method-footer'},h('strong',null,t('当前提交'), ' · ',list.head?.slice(0,10)),
        h('span',null,t('只读解析，按配置匹配入口。不会运行项目或发送消息。')),button('刷新配置',()=>{clear();refresh()})),
      notice&&h('span',{role:'status'},t(notice)),list.partial&&h('small',null,t('只列出部分配置，可缩小扫描范围后重试。')),
      h('select',{value:item?file:'',disabled,'aria-label':t('选择实验配置'),onChange:e=>{clear();select(e.target.value)}},
        h('option',{value:''},t('请选择项目中的配置文件')),
        ...Array.from(studioExperimentGroups(list.files),([group,rows])=>{
          const items=rows.map(row=>h('option',{key:row.file,value:row.file,title:row.file},row.label))
          return group?h('optgroup',{key:group,label:`${t('实验')} ${group}`},items):items
        })),
      item&&(item.experimentId||item.armId||item.profile||item.mapped)&&h('div',{className:'dls-run-evidence'},studioExperimentSource(h,t,item,file)),
      item?.reason&&h('span',{role:'alert'},item.reason),
      h('div',{className:'dls-method-footer'},...['original','light'].map(value=>button(value==='original'?'实验原始尺寸':'轻量验证',()=>{clear();scale(value)},{key:value,'aria-pressed':mode===value})),
        h('span',null,t(mode==='original'?'保持配置指定的输入尺寸。':'仅缩小允许变化的批量与空间轴。'))),
      choices&&h('span',{role:'status'},t('配置未唯一指定模型，请选择本次实验入口。')),
      choices&&h('select',{value:selected,disabled,'aria-label':t('选择本次实验入口'),onChange:e=>choose(e.target.value)},
        h('option',{value:''},t('请选择模型和预设')),
        choices.map(row=>h('option',{key:row.id,value:row.id},`${row.name} · ${row.file} L${row.line}`))),
      edited&&h('strong',null,t('已有表单输入。应用配置会替换这些值，并可能切换模型。')),
      button(edited?'替换表单并核对配置':'载入配置并核对入口',load,{className:'dls-primary',disabled:disabled||!item||!!item.reason||!!choices&&!selected}))
  }
}
