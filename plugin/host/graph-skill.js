import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {randomBytes} from 'node:crypto'
import {check,hash,digest,locateSource,Notice,publishDiagram,readLocal,relative} from './storage.js'
import {studioShapeFlow} from '../core/shape-flow.js'

const file = new URL('../skills/dlstudio-model-graph/SKILL.md',import.meta.url)
const source = readFileSync(file,'utf8').replaceAll('\r\n','\n')
const header = /^---\nname: ([\w-]+)\ndescription: ([^\n]+)\n---\n+/.exec(source)
if(header?.[1]!=='dlstudio-model-graph')throw new Error('缺少随包模型分析技能。')
export const graphSkill = {
  name:header[1],description:header[2],content:source.slice(header[0].length),source:'bundled',
  path:fileURLToPath(file),resourceBase:{kind:'directory',path:fileURLToPath(new URL('.',file))},
  invocation:{modelInvocable:true,userInvocable:true},
}

// Keep the shared graph bound to a source revision, even when edits leave the
// public constructor name and its source line (hence entry id) unchanged.
export function studioRevision(binding,graph) {
  return hash(JSON.stringify([binding.scope,graph.id,graph.files,graph.nodes,graph.edges]))
}

function nodeEntry(node){
  const {id,parent,path,type,source,site,conditionalSite,functionalSite,conditional,external,operator,layers,layerNumber}=node
  return {id,parent,path,type,source,site,conditionalSite,functionalSite,conditional,external,operator,layers,layerNumber}
}

// Only the host may attach captured shapes, from a matching stored receipt.
export function measuredCalls(record){
  const modules=new Map(record.modules.map(m=>[m.id,m.path]))
  const seen=new Map()
  for(const e of record.events){
    if(e.kind==='enter')seen.set(e.callId,{modulePath:modules.get(e.moduleId),callId:e.callId,
      inputs:(e.inputs||[]).map(t=>t.shape),outputs:[]})
    if(e.kind==='exit'&&seen.has(e.callId))seen.get(e.callId).outputs=(e.outputs||[]).map(t=>t.shape)
  }
  for(const {from,to} of record.edges||[]){
    if(!seen.has(from)||!seen.has(to)||from===to)continue
    const prior=seen.get(to).upstream??=[]
    if(!prior.includes(from))prior.push(from)
  }
  return [...seen.values()]
}

export function graphShapes(graph,shapes){
  if(shapes===undefined)return []
  const signature=graph.nodes[0].signature?.inputs
  check(Array.isArray(shapes) && signature && shapes.length===signature.length && shapes.length<=64,'输入形状与模型入口不匹配。')
  const bindings=new Map()
  for(const [i,dims] of shapes.entries()){
    const row=signature[i]
    if(dims==null){check(row.optional||row.kind!=='tensor',`需要填写 ${row.name} 的维度。`);continue}
    const alternative=row.whenNone && signature.findIndex(v=>v.name===row.whenNone.param)
    const fixed=Number.isInteger(alternative)&&alternative>=0 && shapes[alternative]==null?row.whenNone.shape:row.shape
    check(['tensor','unknown'].includes(row.kind)&&Array.isArray(dims)&&dims.length>0&&dims.length<=16&&
      (!fixed||fixed.length===dims.length),'请按入口的张量轴顺序填写具体形状。')
    dims.forEach((n,j)=>{
      const a=fixed?.[j]
      check(Number.isSafeInteger(n)&&n>0&&n<=2**30&&(!row.divisible?.[j] || n%row.divisible[j]===0),`输入 ${row.name} 的第 ${j+1} 轴无效。`)
      if(typeof a==='number')check(n===a,`输入 ${row.name} 的第 ${j+1} 轴应为 ${a}。`)
      if(typeof a==='string'&&a!=='?'){
        check(!bindings.has(a)||bindings.get(a)===n,`共享维度 ${a} 的数值不一致。`)
        bindings.set(a,n)
      }
    })
  }
  return shapes
}

const chapterKinds=['overview','module','formula','shape','training','rollout','loss']
function prose(value,size){
  check(typeof value==='string'&&value.trim()&&value.length<=size&&
    !/[\x00-\x1f<>\u202a-\u202e\u2066-\u2069]|[A-Za-z]:[\\/]|\\|(?:^|\s)\/[A-Za-z0-9_.-]+\/|(?:password|api[_-]?key|secret|credential|access[_-]?token|bearer\s|-----BEGIN|sk-[a-z0-9_-]{12,})/i.test(value),
    '图解补充须为限长纯文本，不能包含标记、绝对路径或敏感内容。')
  return value.trim()
}
const allowedKeys=(value,keys)=>value && typeof value==='object'&&!Array.isArray(value)&&Object.keys(value).every(k=>keys.includes(k))

// Conversation-authored diagrams use local step numbers, separate from the
// scanner's identifiers. None of these claims enter the runtime trace.
export async function graphAdditions(binding,graph,notes=[],topics=[],legacy=false){
  check(Array.isArray(notes)&&notes.length<=40&&Array.isArray(topics)&&topics.length<=8,'补充说明或专题图超限。')
  const known=new Map(graph.nodes.map(n=>[n.id,n])), files=new Map(),sources=new Map()
  const citation=async source=>{
    check(allowedKeys(source,['file','line'])&&Number.isSafeInteger(source.line)&&source.line>0,'请给出可核对的源码行号。')
    const name=relative(source.file,'.py')
    check(!name.split('/').some(part=>part.startsWith('.')||/^(?:envs?|venv|site-packages|credentials?|secrets?|private|data|datasets?|weights|checkpoints)$/i.test(part)),'请只引用模型相关的源码。')
    if(!files.has(name)){
      check(files.size<16,'请减少引用的源码文件数量。')
      binding.guard()
      const bytes=await readLocal(binding.root,name,1024*1024)
      const checksum=hash(bytes)
      if(Object.hasOwn(graph.files,name))check(checksum===graph.files[name],'引用的源码已变化。')
      sources.set(name,checksum)
      files.set(name,bytes.toString('utf8').split('\n').length)
    }
    check(source.line<=files.get(name),'引用行超出文件范围。')
    return {file:name,line:source.line}
  }
  const revisions=[]
  for(const note of notes){
    check(allowedKeys(note,['moduleId','kind','title','text','source']) && known.has(note.moduleId)&&chapterKinds.includes(note.kind),'请将补充说明关联到本图的有效模块。')
    const source=await citation(note.source||known.get(note.moduleId).source)
    check(!['training','loss','rollout'].includes(note.kind)||note.source,'训练、递推和损失说明需要给出对应的源码位置。')
    revisions.push({moduleId:note.moduleId,title:prose(note.title,72),text:prose(note.text,1400),kind:note.kind,source})
  }
  const extra=[]
  for(const topic of topics){
    check(allowedKeys(topic,['title','steps']) && Array.isArray(topic.steps) && topic.steps.length>0 && topic.steps.length<=32,'每个专题图需要 1 到 32 个步骤。')
    const root={id:1,parent:null,path:'',type:'对话复核',source:graph.nodes[0].source,inRefs:[],outRefs:[],inputs:[],outputs:[]}
    const nodes=[root],edges=[],used=new Set()
    for(const [i,step] of topic.steps.entries()){
      check(allowedKeys(step,['moduleId','title','input','output','inputName','outputName','from','conditional','source']) && known.has(step.moduleId),'专题图的每个步骤都须绑定已知模块。')
      const name=prose(step.title,28)
      check(/^[\p{L}\p{N}_][\p{L}\p{M}\p{N}_ .·＋+×→()（）、，：:【】\[\]—-]*$/u.test(name),'专题步骤可使用中文、字母、空格、括号、数字或乘号。')
      const shape=v=>{
        if(!v)return ['未知']
        check(Array.isArray(v)&&v.length<=16&&v.every(d=>Number.isSafeInteger(d)&&d>=0&&d<=2**30||typeof d==='string'&&/^[A-Za-z0-9_?×*()+\-\/]{1,24}$/.test(d)),'专题维度必须是数字或符号表达式。')
        return ['['+v.join(',')+']']
      }
      const original=known.get(step.moduleId),id=i+2,inputs=shape(step.input),outputs=shape(step.output)
      check(step.conditional===undefined||typeof step.conditional==='boolean','条件标志无效。')
      const current={id,parent:1,path:`步骤${i+1}.模块${step.moduleId}`,type:name,inputs,outputs,
        source:await citation(step.source||original.source),conditional:!!step.conditional}
      for(const [key,field] of [['inputName','inputLabel'],['outputName','outputLabel']])if(step[key]!==undefined){
        const label=prose(step[key],32)
        check(/^[\p{L}\p{M}\p{N}_ .·＋+×→()（）、，：:【】\[\]—-]+$/u.test(label),'数据块名称含不支持的符号。')
        current[field]=label
      }
      check(Array.isArray(step.from)&&step.from.length<=i&&new Set(step.from).size===step.from.length,'专题图上游应使用前面步骤的序号。')
      for(const parent of step.from){
        check(Number.isSafeInteger(parent)&&parent>=1&&parent<=i,'上游步骤从 1 开始，不能前向或循环引用。')
        used.add(parent+1);edges.push({from:parent+1,to:id,conditional:current.conditional})
      }
      if(!step.from.length){
        const main=graph.nodes[0],signature=main.signature?.inputs||[]
        const incoming=(main.inRefs||[]).filter(([,to])=>to===step.moduleId)
        // Local topics may use the same name as a model input after its shape
        // has changed. Only a verified entry boundary can supply a missing hint.
        const candidates=[...new Set(incoming.map(([port])=>signature[port]).filter(Boolean))]
        let match
        if(legacy){
          const named=signature.filter(v=>v.name===name||(/掩码|mask/i.test(name)&&/mask/i.test(v.name)))
          if(named.length===1)match=named[0]
        }
        if(!match&&!extra.length){
          const direct=step.moduleId===main.id?signature:candidates
          if(current.inputLabel)match=direct.find(v=>v.name===current.inputLabel)
          else if(candidates.length===1)match=candidates[0]
        }
        if(match){
          current.inputLabel??=match.name
          const transformed=!legacy&&main.portEdges?.some(e=>e.from===main.id&&e.to===step.moduleId&&
            signature[e.fromPort]===match&&e.modified)
          const dims=!transformed&&(match.shape??match.recommendedShape)
          if(!step.input&&dims)current.inputHint=(match.shape?'':'推荐 ')+`[${dims.join(',')}]`
        }
        // Some early topics model a data source as their first step. Keep its
        // documented value as a source, never invert an arbitrary operator.
        if(legacy&&!current.inputHint&&!step.input&&step.output&&/(?:输入|特征|场|序列|数据|记忆|编码结果)$/u.test(name))current.inputHint=outputs[0]
        root.inRefs.push([root.inputs.length,id]);root.inputs.push(inputs[0])
      }
      else if(!step.input)current.inputs=step.from.map(parent=>nodes[parent].outputs[0])
      nodes.push(current)
    }
    for(const node of nodes.slice(1))if(!used.has(node.id)){
      root.outRefs.push([root.outputs.length,node.id]);root.outputs.push(node.outputs[0])
    }
    const title=prose(topic.title,72)
    check(/^[\p{L}\p{M}\p{N}_ .·＋+×→()（）、，：:【】\[\]—-]+$/u.test(title),'专题标题含不支持的符号。')
    extra.push({name:`对话专题${extra.length+1}`,title,...root.source,nodes,edges,warnings:[]})
  }
  return {revisions,extra,sources:Object.fromEntries(sources)}
}

export async function prepareDrawing(binding,graph,args,legacy=false){
  binding.guard()
  const revision=studioRevision(binding,graph)
  check(legacy||args.revision===revision,'模型版本已变化，请重新检查。')
  const shapes=graphShapes(graph,args.shapes?.length?args.shapes:undefined)
  const {revisions:notes,extra:topics,sources}=await graphAdditions(binding,graph,args.notes,args.topics,legacy)
  binding.guard()
  const payload={model:graph.id,revision,notes,topics,shapes,legacy}
  // Bind the verified user-supplied fields and source hashes, independent of
  // derived labels and layout so changing the renderer cannot stale a drawing.
  const raw=JSON.stringify([binding.scope,revision,args.notes||[],args.topics||[],shapes,sources],(_,v)=>{
    if(v&&typeof v==='object'&&!Array.isArray(v))return Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]]))
    return v
  })
  const data=JSON.stringify([binding.scope,payload,sources])
  check(Buffer.byteLength(data)<=384*1024,'本次专题过大，请减少步骤或分次检查。')
  return {payload,sources,checksum:hash(raw)}
}

async function displayDrawing(binding,graph,args,order){
  const drawing=await prepareDrawing(binding,graph,args)
  const {state,guard}=binding
  for(const name of Object.keys(graph.files))await locateSource(binding,{source:{files:graph.files}},name)
  guard()
  check(state.paintOrder===order,'已有更新的重绘请求，请查看当前模型。')
  const {model,revision,notes,topics}=drawing.payload
  const id=randomBytes(16).toString('hex')
  state.drawing={...drawing,id}
  return {canvas:'dlstudio/v1',id,model,revision,checksum:drawing.checksum,annotations:notes.length,topics:topics.length,
    displayed:true,exported:false,location:'本会话 · 平台模式 → 项目模型。可用“导出图解”另存。'}
}

export function graphSection(graph,revision,moduleId,offset=0,shapes=[]){
  const root=moduleId==null?graph.nodes[0]:graph.nodes.find(n=>n.id===moduleId)
  check(root,'未找到模块，请核对当前版本和节点编号。')
  const children=graph.nodes.filter(n=>n.parent===root.id)
  check(Number.isSafeInteger(offset)&&offset>=0&&(offset===0||offset<children.length),'模块分页位置已失效。')
  const nodes=children.slice(offset,offset+16)
  const ids=new Set(nodes.map(n=>n.id))
  const edges=graph.edges.filter(e=>ids.has(e.from)||ids.has(e.to))
  const routes=(root.portEdges||[]).filter(r=>ids.has(r.from)||ids.has(r.to)||!children.length)
  const {inputs,outputs,inRefs,outRefs,conditionalInRefs,conditionalOutRefs}=root
  const clipped=[inputs,outputs,inRefs,outRefs,conditionalInRefs,conditionalOutRefs].some(items=>items?.length>48)
  const short=items=>items?.slice(0,48)
  const flow=studioShapeFlow(graph,shapes)
  const describe=node=>({...nodeEntry(node),shapeFlow:flow.nodes[node.id]})
  return {
    model:graph.id,name:graph.name,revision,static:true,nodeCount:graph.nodes.length,edgeCount:graph.edges.length,
    signature:graph.nodes[0].signature,gaps:flow.gaps.slice(0,8),
    module:{...describe(root),inputs:short(inputs),outputs:short(outputs),inRefs:short(inRefs),outRefs:short(outRefs),
      conditionalInRefs:short(conditionalInRefs),conditionalOutRefs:short(conditionalOutRefs)},
    children:nodes.map(describe),childCount:children.length,offset,nextOffset:offset+nodes.length<children.length?offset+nodes.length:null,
    edges:edges.slice(0,48),portEdges:routes.slice(0,48),limited:clipped||edges.length>48||routes.length>48,
    warnings:graph.warnings,
  }
}

export async function exportGraph(binding,graph,revision,{notes,topics,shapes,measured,partial,drawing,initialTopic}={}) {
  const {state,guard,mode}=binding
  guard()
  check(mode!=='read-only','当前工作区只读，仍可在平台打开模型图。')
  check(!state.writing&&!state.job,'项目正在处理其他操作，稍后再导出。')
  check(digest(revision)&&revision===studioRevision(binding,graph),'模型版本已改变，请重新分析。')
  state.writing=true
  try{
    for(const name of Object.keys(graph.files))await locateSource(binding,{source:{files:graph.files}},name)
    // Lazy import keeps the scanner, UI and skill usable independently of an export.
    const {renderStudioAtlas}=await import('./atlas.js')
    guard()
    if(drawing){
      check(drawing===state.drawing && drawing.payload.revision===revision,'画布已更新，请按当前版本重新导出。')
      for(const name of Object.keys(drawing.sources))await locateSource(binding,{source:{files:drawing.sources}},name)
    }
    const {revisions,extra}=drawing?{revisions:drawing.payload.notes,extra:drawing.payload.topics}:await graphAdditions(binding,graph,notes,topics)
    check(initialTopic==null || Number.isInteger(initialTopic)&&initialTopic>=0&&initialTopic<=extra.length,'请选择本图中的专题。')
    const content=renderStudioAtlas([graph,...extra],{notes:revisions,shapes:graphShapes(graph,shapes),measured,partial,supplemental:extra.length>0,initialTopic})
    guard()
    if(drawing)check(drawing===state.drawing,'重绘版本已经变化，请重试。')
    const receipt=await publishDiagram(binding,randomBytes(16).toString('hex'),content)
    return {...receipt,model:graph.id,name:graph.name,revision,nodes:graph.nodes.length,edges:graph.edges.length,
      annotations:revisions.length,topics:extra.length,measuredCalls:measured?.length||0,displayId:drawing?.id||'',initialTopic}
  }finally{state.writing=false}
}

export function registerGraphSkill(ctx,bind,scan){
  ctx.skills.register(graphSkill)
  ctx.tools.register({
    name:'dlstudio_graph',host:'independent',
    description:'检查真实入口与符号形状流。用户要求绘制或修改时，用 display 将简图、专题和说明直接交付本会话的平台模型画布。不运行模型，不生成文件。导出由用户点击平台的导出图解按钮。',
    parameters:{type:'object',properties:{
      action:{type:'string',enum:['inspect','display']},
      model:{type:'string',description:'dlstudio_project 列出的模型入口 id。'},
      moduleId:{type:'integer',minimum:1,description:'仅 inspect 可选。要展开的模块编号，默认根模块。'},
      offset:{type:'integer',minimum:0,description:'仅 inspect 可选。使用前页的 nextOffset。'},
      revision:{type:'string',description:'inspect 返回的版本。display 和继续检查时使用。'},
      shapes:{type:'array',description:'按入口顺序的具体形状，非张量为 null。仅作静态推导。',items:{anyOf:[{type:'array',items:{type:'integer',minimum:1}},{type:'null'}]}},
      notes:{type:'array',description:'仅 display，附加可核查的对话说明。',items:{type:'object',properties:{moduleId:{type:'integer'},title:{type:'string'},text:{type:'string'},kind:{type:'string',enum:chapterKinds},source:{type:'object',properties:{file:{type:'string'},line:{type:'integer'}},required:['file','line'],additionalProperties:false}},required:['moduleId','title','text','kind'],additionalProperties:false}},
      topics:{type:'array',description:'仅 display。第一幅用作总览，后续为局部专题。每步绑定原模块编号，from 指向该专题内从 1 开始的前面步骤。',items:{type:'object',properties:{title:{type:'string'},steps:{type:'array',items:{type:'object',properties:{
        moduleId:{type:'integer'},title:{type:'string'},from:{type:'array',items:{type:'integer'}},conditional:{type:'boolean'},
        inputName:{type:'string',description:'支路起点的输入数据名。'},outputName:{type:'string',description:'支路终点的输出数据名。'},
        input:{type:'array',items:{anyOf:[{type:'string'},{type:'integer'}]}},output:{type:'array',items:{anyOf:[{type:'string'},{type:'integer'}]}},
        source:{type:'object',properties:{file:{type:'string'},line:{type:'integer'}},required:['file','line'],additionalProperties:false}
      },required:['moduleId','title','from'],additionalProperties:false}}},required:['title','steps'],additionalProperties:false}}
    },required:['action','model'],additionalProperties:false},
    output:{schema:{type:'string'},render:(_,text)=>[{type:'text',text}]},
    async execute(args,exec){
      try{
        check(['inspect','display'].includes(args?.action)&&typeof args.model==='string'&&/^[a-f0-9]{16}$/.test(args.model),'请使用当前会话列出的模型编号和 inspect 或 display。')
        const display=args.action==='display'
        const allowed=display?['action','model','revision','shapes','notes','topics']:['action','model','revision','moduleId','offset','shapes']
        check(Object.keys(args).every(k=>allowed.includes(k))&&(!display||digest(args.revision))&&
          (!('moduleId' in args)||(Number.isSafeInteger(args.moduleId)&&args.moduleId>0))&&
          (!('offset' in args)||(Number.isSafeInteger(args.offset)&&args.offset>=0)),'请先检查结构，再将同一版本展示在画布。')
        const binding=bind(exec.agent,exec.signal)
        const order=display?Symbol():null
        if(display)binding.state.paintOrder=order
        const graph=await scan(binding,args.model,exec.signal)
        binding.guard()
        const revision=studioRevision(binding,graph)
        if(args.revision!==undefined)check(args.revision===revision,'模型版本已变化，请重新检查。')
        const result=display?await displayDrawing(binding,graph,args,order):graphSection(graph,revision,args.moduleId,args.offset,graphShapes(graph,args.shapes))
        binding.guard()
        return JSON.stringify(result)
      }catch(err){return err instanceof Notice?err.message:'结构分析未完成，请检查入口、文件版本及当前会话权限。'}
    },
  })
}
