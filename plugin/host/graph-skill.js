import {graphSkill} from './bundled-skills.js'
import {randomBytes} from 'node:crypto'
import {check,hash,digest,locateSource,Notice,publishDiagram,readLocal,receipts,relative,runId} from './storage.js'
import {studioDisplayFlow,studioShapeFlow,studioRoutedNode,studioArgumentKind} from '../core/shape-flow.js'
import {studioParameterRows} from '../core/records.js'
import {checkMeasurement,clearMeasurement,measurementOverview,measurementPage,readMeasurement} from './analysis-measurement.js'
import {staticOverview,drawingFills,withDrawingFills} from './drawing-overview.js'

export {graphSkill}

// Keep the shared graph bound to a source revision, even when edits leave the
// public constructor name and its source line (hence entry id) unchanged.
export function studioRevision(binding,graph) {
  // Derived display hints, including their local edges, postdate saved receipts.
  // Strip only this top-level node field. Keep original key order for old hashes.
  const nodes=graph.nodes.map(({derivedPorts,...node})=>node)
  return hash(JSON.stringify([binding.scope,graph.id,graph.files,nodes,graph.edges]))
}

function nodeEntry(node){
  const {id,parent,path,type,source,site,conditionalSite,functionalSite,conditional,external,operator,layers,layerNumber}=node
  const callSites=node.derivedPorts?.callSites
  return {id,parent,path,type,source,site,callSites,conditionalSite,functionalSite,conditional,external,operator,layers,layerNumber}
}

// Only the host may attach captured shapes, from a matching stored receipt.
export function measuredCalls(record){
  const modules=new Map(record.modules.map(m=>[m.id,m.path]))
  const seen=new Map()
  for(const e of record.events){
    if(e.kind==='enter'){
      const call={modulePath:modules.get(e.moduleId),callId:e.callId,inputs:(e.inputs||[]).map(t=>t.shape),outputs:[]}
      if(e.parameters?.length){
        const parameters=studioParameterRows(e.parameters)
        if(parameters.length)call.parameters=parameters
      }
      seen.set(e.callId,call)
    }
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
      check(n>=(row.minimum?.[j]??1),`输入 ${row.name} 的第 ${j+1} 轴小于模型要求。`)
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

// Model diagrams often contain Q/K/V, B=1, MLP (2×), and similar labels.
// Accept these without admitting markup, filesystem paths or URLs into SVG.
function drawingLabel(value,limit,kind){
  const text=prose(value,limit)
  check(/^[\p{L}\p{M}\p{N}_ .·＋+×→()（）、，：:【】\[\]—,=＝%％÷*\/／−–-]+$/u.test(text)&&
    !/(?:^|[\s(（=])\/[\w.]+(?:\/|$)|\/\/|\.\.\/|:\//u.test(text),`${kind}含不支持的符号。请使用简短纯文本。`)
  return text
}

const portKeys=['moduleId','field','index','name','shape']
const portLimit=256
const portAxis=/^(?:\?|[A-Za-z0-9_(][A-Za-z0-9_?×*()+\/-]{0,23})$/u
function reusedIds(graph){
  const reused=new Set()
  for(const owner of graph.nodes)for(const e of [...(owner.portEdges||[]),...(owner.derivedPorts?.edges||[])]){
    if(e.fromCall>0&&e.from!==owner.id)reused.add(e.from)
    if(e.toCall>0&&e.to!==owner.id)reused.add(e.to)
  }
  return reused
}

function checkedPortShapes(graph,shapes,rows=[],recover=false){
  check(Array.isArray(rows)&&rows.length<=portLimit,'详细图端口形状数量超限。')
  if(!rows.length)return []
  const base=studioShapeFlow(graph,shapes),{nodes}=base,root=graph.nodes[0],seen=new Set(),reused=reusedIds(graph)
  const checked=rows.map((row,position)=>{
    check(allowedKeys(row,portKeys),'请按 inspect 返回的端口填写形状。')
    const {moduleId,field,shape}=row
    let {index,name}=row
    check(Number.isSafeInteger(moduleId)&&moduleId>0&&['inputs','outputs'].includes(field)&&Number.isSafeInteger(index)&&index>=0,'端口编号或方向无效。')
    const ports=nodes[moduleId]?.[field],where=`portShapes[${position}] #${moduleId} ${field}[${index}]`
    if(recover&&ports?.[index]?.name!==name){
      const node=graph.nodes.find(n=>n.id===moduleId),map=field==='inputs'&&node?.derivedPorts?.routing?.oldInputs
      if(map&&node.inputs?.[index]===name&&map.filter(i=>i===map[index]).length===1)index=map[index]
      // A saved collection could show the caller's local variable rather
      // than the callee's formal argument. Accept the old label only on a
      // one-to-one mapping, and only when recovering a signed drawing.
      if(field==='inputs'&&node?.type==='ModuleList'&&node.derivedPorts?.routing?.inputs&&ports?.[index]){
        const ids=(node.inputs||[]).flatMap((old,i)=>old===name?[map?map[i]:i]:[])
        if(ids.length===1&&ids[0]===index&&(!map||map.filter(i=>i===index).length===1))name=ports[index].name
      }
      // Older sketches stored the generated label when an operator had no
      // Python signature. Match its exact direction and ordinal, never a
      // similarly named slot. The checksum still authenticates the old row.
      const fallback=field==='inputs'?'输入':'输出'
      if(!node?.[field]?.[index]&&name===`${fallback} ${index+1}`&&ports?.[index])name=ports[index].name
    }
    const port=ports?.[index]
    check(port&&typeof name==='string'&&name.length<=256&&name.trim()&&name===port.name,`${where} 端口不存在或名称与 inspect 不一致。`)
    check(!reused.has(moduleId)&&ports.filter(p=>p.name===name).length===1,`${where} 端口重名或模块有多次调用，请跳过该项。`)
    const signature=moduleId===root.id&&field==='inputs'&&root.signature?.inputs?.[index]
    check(!port.control&&!port.isNone&&!['scalar','bool'].includes(signature?.kind),'不能为控制参数或缺省端口补充张量形状。')
    check(!seen.has(port),'同一端口不能重复提交形状。')
    seen.add(port)
    check(Array.isArray(shape)&&shape.length>0&&shape.length<=16&&shape.some(d=>d!=='?')&&shape.every(d=>
      Number.isSafeInteger(d)&&d>=0&&d<=2**30||typeof d==='string'&&portAxis.test(d)&&!/^\d+$/u.test(d)),
      '端口形状应包含 1 到 16 个有依据的数字或符号轴，数字请用整数。')
    if(port.shape){
      const partial=port.shape[0]==='…',tail=partial?port.shape.slice(1):port.shape
      check((partial?shape.length>=tail.length:shape.length===tail.length)&&tail.every((d,i)=>d==='?'||d===shape[shape.length-tail.length+i]),
        '端口形状与当前输入或已知维度冲突。')
    }
    return {moduleId,field,index,name,shape:shape.slice()}
  })
  // The renderer also checks consumers' declared dimensions after transforms.
  // Do not acknowledge a port that the resulting detail view would discard.
  const projected=studioDisplayFlow(graph,shapes,[],checked,base)
  for(const {moduleId,field,index,shape} of checked){
    check(JSON.stringify(projected.nodes[moduleId][field][index].shape)===JSON.stringify(shape),'端口形状与下游约束冲突。')
  }
  return checked
}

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
      const name=drawingLabel(step.title,28,`专题 ${extra.length+1} 第 ${i+1} 步`)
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
        const label=drawingLabel(step[key],32,`专题 ${extra.length+1} 第 ${i+1} 步数据块`)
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
      else if(!step.input){
        current.inputs=step.from.map(parent=>nodes[parent].outputs[0])
        // These labels explain the summary edges. A source-level operation
        // between two modules may still change the actual receiving shape.
        current.inheritedInput=true
      }
      nodes.push(current)
    }
    for(const node of nodes.slice(1))if(!used.has(node.id)){
      root.outRefs.push([root.outputs.length,node.id]);root.outputs.push(node.outputs[0])
    }
    const title=drawingLabel(topic.title,72,`专题 ${extra.length+1} 标题`)
    extra.push({name:`对话专题${extra.length+1}`,title,...root.source,nodes,edges,warnings:[]})
  }
  return {revisions,extra,sources:Object.fromEntries(sources)}
}

export async function prepareDrawing(binding,graph,args,legacy=false,recover=false){
  binding.guard()
  const revision=studioRevision(binding,graph)
  check(legacy||args.revision===revision,'模型版本已变化，请重新检查。')
  check(args.requestId===undefined||runId(args.requestId),'本轮关联编号无效。')
  if(args.requestId||args.portShapes!==undefined)check(args.shapes===undefined||Array.isArray(args.shapes),'输入形状与模型入口不匹配。')
  const shapes=graphShapes(graph,args.shapes?.length?args.shapes:undefined)
  const portShapes=checkedPortShapes(graph,shapes,args.portShapes,recover)
  const {revisions:notes,extra:topics,sources}=await graphAdditions(binding,graph,args.notes,args.topics,legacy)
  binding.guard()
  const payload={model:graph.id,revision,notes,topics,shapes,legacy}
  if(portShapes.length)payload.portShapes=portShapes
  if(args.requestId)payload.requestId=args.requestId
  // Bind the verified user-supplied fields and source hashes, independent of
  // derived labels and layout so changing the renderer cannot stale a drawing.
  const proof=[binding.scope,revision,args.notes||[],args.topics||[],shapes,sources]
  if(payload.requestId)proof.push(payload.requestId)
  if(payload.portShapes)proof.push(recover?args.portShapes:payload.portShapes)
  const raw=JSON.stringify(proof,(_,v)=>{
    if(v&&typeof v==='object'&&!Array.isArray(v))return Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]]))
    return v
  })
  const data=JSON.stringify([binding.scope,payload,sources])
  check(Buffer.byteLength(data)<=384*1024,'本次专题过大，请减少步骤或分次检查。')
  return {payload,sources,checksum:hash(raw)}
}

async function displayDrawing(binding,graph,args,order,evidence,signal){
  const link=evidence?.link
  let fills
  if(args.overview&&args.topics?.length){
    graphShapes(graph,args.shapes?.length?args.shapes:undefined)
    const rows=drawingFills(graph,args,evidence?.record,reusedIds(graph))
    if(rows.length)fills=rows
  }
  const drawing=await prepareDrawing(binding,graph,withDrawingFills(args,fills))
  const {state,guard}=binding
  for(const name of Object.keys(graph.files))await locateSource(binding,{source:{files:graph.files}},name)
  guard()
  check(state.paintOrder===order,'已有更新的重绘请求，请查看当前模型。')
  if(link?.persistent)await binding.reuse.finish(binding,link,graph,signal)
  else if(link){
    if(link.experiment)await binding.verifyExperiment(link.experiment,signal)
    checkMeasurement(binding,link)
  }
  else{
    if(state.measurement)clearMeasurement(state)
    await binding.reuse?.revoke(binding,null,'replaced')
  }
  guard()
  check(state.paintOrder===order,'已有更新的重绘请求，请查看当前模型。')
  const {model,revision,notes,topics,requestId}=drawing.payload
  const id=randomBytes(16).toString('hex')
  state.drawing={...drawing,id,order,previousId:state.drawing?.id??state.recovery?.id??''}
  if(requestId)state.completedRequests?.add(requestId)
  return {canvas:'dlstudio/v1',id,model,revision,requestId,checksum:drawing.checksum,annotations:notes.length,topics:topics.length,fills,
    ...(drawing.payload.portShapes?{portShapes:drawing.payload.portShapes.length}:{}),
    displayed:true,exported:false,location:'本会话 · 平台模式 → 项目模型。可用“导出图解”另存。'}
}

export function graphSection(graph,revision,moduleId,offset=0,shapes=[],compact=false,overview=false){
  let root=moduleId==null?graph.nodes[0]:graph.nodes.find(n=>n.id===moduleId)
  check(root,'未找到模块，请核对当前版本和节点编号。')
  root=studioRoutedNode(root)
  const children=graph.nodes.filter(n=>n.parent===root.id)
  check(Number.isSafeInteger(offset)&&offset>=0&&(offset===0||offset<children.length),'模块分页位置已失效。')
  const nodes=children.slice(offset,offset+16)
  const flow=studioShapeFlow(graph,shapes)
  const reused=reusedIds(graph),missingPorts=[]
  let truncated=false
  const selected=root.id===graph.nodes[0].id&&graph.nodes.length<=64?graph.nodes:
    overview?[root,...children]:[root,...nodes]
  for(const node of selected){
    if(reused.has(node.id))continue
    for(const field of ['inputs','outputs']){
      const ports=flow.nodes[node.id][field],names=new Set(),ambiguous=new Set()
      for(const p of ports){if(names.has(p.name))ambiguous.add(p.name);names.add(p.name)}
      for(const [index,p] of ports.entries()){
        const kind=field==='inputs'&&node.signature?.inputs?.[index]?.kind
        if(studioArgumentKind(p)||kind==='bool'||kind==='scalar'||ambiguous.has(p.name)||
           (p.shape&&!p.shape.includes('…')&&!p.shape.includes('?')))continue
        if(missingPorts.length>=48){truncated=true;break}
        missingPorts.push({moduleId:node.id,field,index,name:p.name})
      }
    }
  }
  const hints={missingPorts,reusedModules:[...reused].slice(0,128),...(truncated||reused.size>128?{partialHints:true}:{})}
  if(overview)return staticOverview(graph,revision,root,children,flow,hints)
  const ids=new Set(nodes.map(n=>n.id))
  const edges=graph.edges.filter(e=>ids.has(e.from)||ids.has(e.to))
  const routes=[...(root.portEdges||[]),...(root.derivedPorts?.edges||[])].filter(r=>ids.has(r.from)||ids.has(r.to)||!children.length)
  const {inRefs,conditionalInRefs,conditionalOutRefs}=root
  const boundary=flow.nodes[root.id]
  const inputs=boundary.inputs.map(p=>p.name),outputs=boundary.outputs.map(p=>p.name)
  const outRefs=[...(root.outRefs||[])]
  for(const {index,from} of root.derivedPorts?.returns||[]){
    if(!outRefs.some(([i,id])=>i===index&&id===from))outRefs.push([index,from])
  }
  const clipped=[inputs,outputs,inRefs,outRefs,conditionalInRefs,conditionalOutRefs].some(items=>items?.length>48)
  const short=items=>items?.slice(0,48)
  const describe=node=>{
    const row=flow.nodes[node.id],indexed=ports=>ports.map((port,index)=>({...port,index}))
    if(compact){
      const io=items=>items.slice(0,32).map(p=>{
        const argument=studioArgumentKind(p)
        const hint=argument?{argument}:p.whenEnabled?{whenEnabled:p.whenEnabled,otherwise:null}:p.origin?{origin:p.origin}:null
        return [p.name,p.isNone?'None':p.value??p.control??p.shape,p.evidence,...(hint?[hint]:[])]
      })
      const {id,path,type,layers,source,site,conditional,operator}=node
      const sites=node.derivedPorts?.callSites
      const callSites=sites?.length===1&&sites[0].file===site?.file&&sites[0].line===site?.line?undefined:sites
      return {id,path,type,layers,source,site,callSites,conditional,operator,inputs:io(row.inputs),outputs:io(row.outputs)}
    }
    return {...nodeEntry(node),shapeFlow:{...row,inputs:indexed(row.inputs),outputs:indexed(row.outputs)}}
  }
  if(compact){
    const sig=graph.nodes[0].signature
    const signature=sig&&{entry:sig.entry,inputs:sig.inputs.map(({source,evidence,...p})=>p),warnings:sig.warnings}
    return {model:graph.id,name:graph.name,revision,static:true,nodeCount:graph.nodes.length,edgeCount:graph.edges.length,
      signature,module:describe(root),children:nodes.map(describe),childCount:children.length,
      offset,nextOffset:offset+nodes.length<children.length?offset+nodes.length:null,
      format:'端口为 [名称,形状或参数,形状依据,可选说明]。argument 为 scalar、bool 或 none 时不画张量列。origin 标注局部赋值或未知来源。callSites 优先于 site 定位前向。连接为 [来源模块,输出序号,接收模块,输入序号,变换,条件]。使用从 0 开始的原序号，所属模块编号代表边界。',
      portEdges:routes.slice(0,48).map(e=>[e.from,e.fromPort,e.to,e.toPort,e.transforms|| (e.modified?'中间变换':null),e.when||!!e.conditional]),
      edges:edges.slice(0,48).map(e=>[e.from,e.to,!!e.conditional]),...hints,
      limited:clipped||edges.length>48||routes.length>48||[root,...nodes].some(n=>['inputs','outputs'].some(k=>flow.nodes[n.id][k].length>32)),warnings:graph.warnings}
  }
  return {
    model:graph.id,name:graph.name,revision,static:true,nodeCount:graph.nodes.length,edgeCount:graph.edges.length,
    signature:graph.nodes[0].signature,gaps:flow.gaps.slice(0,8),
    module:{...describe(root),inputs:short(inputs),outputs:short(outputs),inRefs:short(inRefs),outRefs:short(outRefs),
      conditionalInRefs:short(conditionalInRefs),conditionalOutRefs:short(conditionalOutRefs)},
    children:nodes.map(describe),childCount:children.length,offset,nextOffset:offset+nodes.length<children.length?offset+nodes.length:null,
    edges:edges.slice(0,48),portEdges:routes.slice(0,48),limited:clipped||edges.length>48||routes.length>48,
    warnings:graph.warnings,...hints,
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
    const current=graphShapes(graph,shapes),drawingShapes=drawing?.payload.shapes
    const portShapes=JSON.stringify(current)===JSON.stringify(drawingShapes)?drawing?.payload.portShapes:undefined
    const content=renderStudioAtlas([graph,...extra],{notes:revisions,shapes:current,drawingShapes,portShapes,measured,partial,supplemental:extra.length>0,initialTopic})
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
      compact:{type:'boolean',description:'仅 inspect。快速绘图用 true，返回简明输入输出、实际连接、可补形状的 missingPorts 和禁止补填的 reusedModules。'},
      overview:{type:'boolean',description:'首次 inspect 用 true 一次获取静态主干、末端与可选实测代表调用。按需细查时去掉此项并传 moduleId 或 measurementOffset。display 用 true 可为精确对应模块的专题步骤补齐唯一确定的单张量形状。'},
      offset:{type:'integer',minimum:0,description:'仅 inspect 可选。使用前页的 nextOffset。'},
      measurementId:{type:'string',pattern:'^[a-f0-9]{32}$',description:'仅 inspect。传本轮实测绘图提示中的关联编号，附加已核验的脱敏调用和依赖。'},
      measurementOffset:{type:'integer',minimum:0,description:'仅与 measurementId 合用，传 measurement.nextOffset 继续读取调用。'},
      revision:{type:'string',description:'inspect 返回的版本。display 和继续检查时使用。'},
      requestId:{type:'string',pattern:'^[a-f0-9]{32}$',description:'仅 display，原样传回本轮提示中的关联编号。'},
      measured:{type:'boolean',description:'仅 display，按新实测或复用实测绘图时传 true，并携带当前会话的 requestId。若无法核验，不会转为静态图。'},
      shapes:{type:'array',description:'按入口顺序的具体形状，非张量为 null。用于静态推导，实测绘图时须与 measurement.shapes 一致。',items:{anyOf:[{type:'array',items:{type:'integer',minimum:1}},{type:'null'}]}},
      portShapes:{type:'array',maxItems:portLimit,description:'仅 display。按 inspect 的 shapeFlow 补充详细图缺失的张量形状，索引从 0 开始，名称须一致。',items:{type:'object',properties:{
        moduleId:{type:'integer',minimum:1},field:{type:'string',enum:['inputs','outputs']},index:{type:'integer',minimum:0},name:{type:'string',minLength:1,maxLength:256},
        shape:{type:'array',minItems:1,maxItems:16,items:{anyOf:[{type:'integer',minimum:0,maximum:2**30},{type:'string',pattern:portAxis.source}]}}
      },required:portKeys,additionalProperties:false}},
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
      let binding,measurementRequest,order
      try{
        check(['inspect','display'].includes(args?.action)&&typeof args.model==='string'&&/^[a-f0-9]{16}$/.test(args.model),'请使用当前会话列出的模型编号和 inspect 或 display。')
        const display=args.action==='display'
        const allowed=display?['action','model','revision','shapes','notes','topics','requestId','portShapes','measured','overview']:['action','model','revision','moduleId','offset','shapes','compact','measurementId','measurementOffset','overview']
        check(Object.keys(args).every(k=>allowed.includes(k))&&(!display||digest(args.revision))&&
          (!('overview' in args)||typeof args.overview==='boolean')&&
          (!('compact' in args)||typeof args.compact==='boolean')&&
          (!('requestId' in args)||runId(args.requestId))&&
          (!('measured' in args)||(args.measured===true&&runId(args.requestId)))&&
          (!('measurementId' in args)||runId(args.measurementId))&&
          (!('measurementOffset' in args)||(args.measurementId&&Number.isSafeInteger(args.measurementOffset)&&args.measurementOffset>=0))&&
          (!('moduleId' in args)||(Number.isSafeInteger(args.moduleId)&&args.moduleId>0))&&
          (!('offset' in args)||(Number.isSafeInteger(args.offset)&&args.offset>=0)),'请先检查结构，再将同一版本展示在画布。')
        check(!args.overview||!['moduleId','offset','measurementOffset'].some(k=>k in args),'局部与分页检查请去掉 overview，保留本轮版本和实测关联。')
        binding=bind(exec.agent,exec.signal)
        const id=args.measurementId??args.requestId
        const measured=args.measurementId||args.measured||binding.state.measuredRequests?.has(id)
        if(measured)measurementRequest=id
        const request=id&&await binding.reuse?.request(binding,id)
        if(request)measurementRequest=id
        // Older drafts predate the explicit flag. A reload must not turn a
        // known measured request into an unrelated static drawing.
        if(display&&id&&!measurementRequest&&binding.session?.readEvents){
          const history=await receipts(binding.session,binding.state,exec.signal)
          for(const row of history.values())if(row.scope===binding.scope&&row.synthetic===true&&row.measurementId===id){
            measurementRequest=id
            throw new Notice('原会话的实测请求未恢复。请在“项目实测”核验原记录并准备新草稿。')
          }
        }
        let evidence=measured&&!request?await readMeasurement(binding,args,exec.signal):null
        order=display?Symbol():null
        if(display)binding.state.paintOrder=order
        const graph=await scan(binding,args.model,exec.signal,{revision:args.revision,display,persistent:!!request})
        binding.guard()
        const revision=studioRevision(binding,graph)
        if(request)evidence=await binding.reuse.read(binding,request,graph,args,exec.signal)
        else if(evidence){
          checkMeasurement(binding,evidence.link)
          if(evidence.link.revision!==revision)clearMeasurement(binding.state)
          check(evidence.link.revision===revision,'实测与当前模型版本不符，请核对源码。')
        }
        if(args.revision!==undefined)check(args.revision===revision,'模型版本已变化，请重新检查。')
        if(display&&(request||args.overview&&evidence))check(args.shapes!==undefined,'实测绘图缺少入口形状。请原样传入 measurement.shapes。')
        const result=display?await displayDrawing(binding,graph,args,order,evidence,exec.signal):
          graphSection(graph,revision,args.moduleId,args.offset,graphShapes(graph,args.shapes??evidence?.link.shapes),args.compact,args.overview)
        if(!display&&evidence){
          result.measurement=args.overview?measurementOverview(evidence.record,evidence.link.shapes):
            measurementPage(evidence.record,evidence.link.shapes,args.measurementOffset)
          if(request){
            const {head,adopted,createdAt}=evidence.link.row
            result.measurement.origin={reused:request.reused,commit:head.slice(0,12),adopted,createdAt}
          }
          const experiment=evidence.link.row?.experiment??evidence.link.experiment
          if(experiment)result.measurement.experiment={commit:experiment.head.slice(0,12),digest:experiment.digest.slice(0,12),mode:experiment.mode,
            ...(graph.mapped?{mapped:true}:{})}
        }
        binding.guard()
        if(binding.state.measurementIssue?.requestId===measurementRequest)binding.state.measurementIssue=undefined
        if(display&&binding.state.drawingIssue?.requestId===args.requestId)binding.state.drawingIssue=undefined
        return JSON.stringify(result)
      }catch(err){
        const message=err instanceof Notice?err.message:'结构分析未完成，请检查入口、文件版本及当前会话权限。'
        if(!binding||exec.signal?.aborted)return message
        if(!measurementRequest){
          if(!order||binding.state.paintOrder!==order||!runId(args.requestId))return message
          binding.state.drawingIssue={requestId:args.requestId,message}
          return `静态绘图未通过。${message}`
        }
        binding.state.measurementIssue={requestId:measurementRequest,message}
        return `实测绘图未通过。${message}`
      }
    },
  })
}
