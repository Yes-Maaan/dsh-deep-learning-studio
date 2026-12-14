import {lstat,opendir,realpath} from 'node:fs/promises'
import path from 'node:path'
import {isDeepStrictEqual as equal} from 'node:util'
import {check,digest,hash,LIMIT,readLocal,relative,runId} from './storage.js'
import {location,metadata,positive,topicTitle} from './atlas-sections.js'

// Older exports have no signed receipt or source digests. Treat them only as
// conversation annotations and compare the recorded topology before reuse.
async function recent({root,scope,guard}){
  check(digest(scope))
  let dir=root
  for(const part of ['.dlstudio',scope,'diagrams']){
    guard()
    dir=path.join(dir,part)
    check((await lstat(dir)).isDirectory()&&await realpath(dir)===dir)
  }
  const rows=[]
  let count=0
  for await(const item of await opendir(dir)){
    if(++count>512)break
    if(!runId(item.name)||!item.isDirectory())continue
    const target=path.join(dir,item.name)
    try{
      const stat=await lstat(target)
      if(stat.isDirectory()&&await realpath(target)===target)rows.push({id:item.name,time:stat.mtimeMs})
    }catch{/* A removed export does not invalidate its siblings. */}
  }
  return rows.sort((a,b)=>b.time-a.time).slice(0,8)
}

function citation(value){
  const source=location(value)
  check(source&&relative(source.file,'.py')===value.file&&equal(source,value))
  return source
}

// Only parse the literal JSON assignment. The CSP checksum detects corruption,
// not authorship. Never evaluate the following script or reuse any page markup.
async function extract(binding,id){
  const {root,scope,guard}=binding
  guard()
  check(digest(scope)&&runId(id))
  const bytes=await readLocal(root,`.dlstudio/${scope}/diagrams/${id}/model.html`,LIMIT)
  guard()
  const html=bytes.toString('utf8'),marker='<script>const graphs='
  const start=html.indexOf(marker),end=html.indexOf(';\n',start),stop=html.indexOf('</script>')
  const csp=/script-src 'sha256-([A-Za-z0-9+/]{43}=)'/.exec(html.slice(0,512))
  check(html.startsWith('<!doctype html><html lang="zh-CN"><meta charset="utf-8">')&&csp&&
    start>0&&start===html.indexOf('<script')&&end>start&&stop>end&&html.slice(stop)==='</script></html>')
  check(hash(html.slice(start+8,stop))===Buffer.from(csp[1],'base64').toString('hex'))
  const diagrams=JSON.parse(html.slice(start+marker.length,end))
  check(Array.isArray(diagrams)&&diagrams.length>=2&&diagrams.length<=9)
  const [main,...extra]=diagrams
  check(!Object.hasOwn(main,'overviews')&&main.supplemental===false&&main.rootId===1&&main.nodes[0].id===1&&Array.isArray(main.edges))
  const entry=citation(main.entry)
  const key=hash(JSON.stringify([root,scope,id,hash(bytes)]))
  const known=new Set(main.nodes.map(n=>n.id))
  const topics=extra.map(d=>topic(d,main.nodes[0].source,known))
  const notes=chapters(html.slice(0,start),known)
  const data={notes,topics}
  if(main.given?.length){
    check(Array.isArray(main.given)&&main.given.length<=64&&main.given.every(v=>v===null||
      Array.isArray(v)&&v.length&&v.length<=16&&v.every(x=>positive(x)&&x<=2**30)))
    data.shapes=main.given
  }
  return {entry,key,main,data}
}

function shape(value){
  if(value==='未知')return
  check(typeof value==='string'&&value.length<=401&&value.startsWith('[')&&value.endsWith(']'))
  const axes=value==='[]'?[]:value.slice(1,-1).split(',')
  check(axes.length<=16&&axes.every(v=>/^[A-Za-z0-9_?×*()+/-]{1,24}$/.test(v)))
  return axes.map(v=>/^(0|[1-9]\d*)$/.test(v)&&Number(v)<=2**30?Number(v):v)
}

function topic(d,source,known){
  check(d.supplemental===true&&d.rootId===1&&d.nodes[0].type==='对话复核'&&d.nodes[0].id===1&&
    equal(d.entry,source)&&equal(d.nodes[0].source,source)&&topicTitle(d.name)&&d.name.length<=72&&
    Array.isArray(d.nodes)&&d.nodes.length>=2&&d.nodes.length<=33&&Array.isArray(d.edges)&&d.edges.length<=496)
  const upstream=d.nodes.map(()=>[])
  for(const {from,to,conditional} of d.edges){
    check(positive(from)&&from>=2&&positive(to)&&from<to&&to<=d.nodes.length&&
      conditional===!!d.nodes[to-1].conditional&&!upstream[to-1].includes(from-1))
    upstream[to-1].push(from-1)
  }
  const steps=d.nodes.slice(1).map((n,i)=>{
    const match=/^步骤(\d+)\.模块([1-9]\d*)$/.exec(n.path)
    check(match&&Number(match[1])===i+1&&known.has(Number(match[2]))&&n.id===i+2&&n.parent===1&&
      typeof n.type==='string'&&/^[\p{L}_][\p{L}\p{N}_.-]{0,27}$/u.test(n.type)&&
      (n.conditional===undefined||typeof n.conditional==='boolean')&&Array.isArray(n.inputs)&&
      Array.isArray(n.outputs)&&n.outputs.length===1)
    const from=upstream[i+1],step={moduleId:Number(match[2]),title:n.type,source:citation(n.source),from,conditional:!!n.conditional}
    // Multiple input labels were generated from predecessor outputs by graphAdditions.
    if(n.inputs.length===1&&n.inputs[0]!=='未知')step.input=shape(n.inputs[0])
    else check(equal(n.inputs,from.length?from.map(k=>d.nodes[k].outputs[0]):['未知']))
    if(n.outputs[0]!=='未知')step.output=shape(n.outputs[0])
    return step
  })
  return {title:d.name,steps}
}

// The legacy renderer omitted revisions from the JSON. Match its exact note
// template inside the main book only, rejecting nested tags and unknown fields.
function chapters(html,known){
  const begin=html.indexOf('<div id="book0" hidden>'),end=html.indexOf('<div id="book1" hidden>')
  check(begin>=0&&end>begin)
  const book=html.slice(begin,end),notes=[]
  const decode=s=>s.replaceAll('&quot;','"').replaceAll('&amp;','&')
  const pattern=/^<b>([^<>]{1,432})<\/b> · <button class="jump" data-jump="(\d+)">[^<>]*<\/button><p>([^<>]{1,8400})<\/p><small>对话补充 · 非实测 · ([^<>]{1,1024}) · L(\d+)<\/small><\/div>/
  for(const section of book.split('<section class="chapter" id="c0-').slice(1)){
    const name=section.split('"',1)[0]
    const kind=name==='input'?'overview':name==='modules'?'module':name==='shapes'?'shape':name
    for(const body of section.split('</section>',1)[0].split('<div class="note">').slice(1)){
      const m=pattern.exec(body)
      check(m&&known.has(Number(m[2]))&&notes.length<40&&['overview','module','shape','formula','training','rollout','loss'].includes(kind))
      notes.push({kind,moduleId:Number(m[2]),title:decode(m[1]),text:decode(m[3]),source:citation({file:m[4],line:Number(m[5])})})
    }
  }
  check(notes.length===book.split('<div class="note">').length-1)
  return notes
}

export async function findLegacyDiagram(binding,catalog){
  for(const {id} of await recent(binding).catch(()=>[])){
    try{
      const {entry,key,main}=await extract(binding,id)
      const matches=catalog.models.filter(m=>m.file===entry.file&&m.line===entry.line&&m.name===main.name)
      if(matches.length===1)return {model:matches[0].id,key,id}
    }catch{/* Ignore damaged, unrelated and non-supplemental exports. */}
  }
  binding.guard()
  return null
}

export async function restoreLegacyDiagram(binding,graph,candidate){
  const {entry,key,main,data}=await extract(binding,candidate.id)
  const message='旧图来源或模型结构已变化，请重新绘制。'
  check(candidate.key===key&&candidate.model===graph.id&&entry.file===graph.file&&entry.line===graph.line&&
    main.name===graph.name&&main.nodes.length===graph.nodes.length&&main.edges.length===graph.edges.length,message)
  for(const [i,node] of graph.nodes.entries()){
    const old=main.nodes[i],current=metadata(node,false)
    for(const field of ['id','parent','path','type','layers','layerNumber'])check(equal(old[field],node[field]),message)
    // Python emits null for absent sites, while the atlas omits them.
    for(const field of ['source','site','functionalSite','conditionalSite'])check(equal(old[field],node[field]??undefined),message)
    for(const field of ['conditional','operator','external'])check(equal(old[field],current[field]),message)
  }
  check(equal(main.edges,graph.edges.map(({from,to,conditional})=>({from,to,conditional:!!conditional}))),message)
  return data
}
