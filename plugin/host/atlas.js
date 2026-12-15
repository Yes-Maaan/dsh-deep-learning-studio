import {createHash} from 'node:crypto'
import {architectureLayout,archPort,studioSourceIndex,studioCounts} from '../core/atlas-layout.js'
import {studioOverview,studioOverviewSvg} from '../core/overview.js'
import {studioRoutedNode,studioArgumentKind} from '../core/shape-flow.js'
import {esc,positive,label,location,metadata,evidence,sections,topicTitle} from './atlas-sections.js'
function modelName(name,fallback){
  // Scanner variants use “Model [config] (parameter · file.py)”.
  const match=typeof name==='string' && /^([^ ]+) \[([^\]]+)\](?: \(([^ ]+) · (.+)\))?$/.exec(name)
  if(!match)return label(name,fallback)
  const [,type,config,parameter,file]=match
  const relative=location({file,line:1})?.file
  return `${label(type,fallback)} [${label(config)}]`+(parameter&&relative?` (${label(parameter)} · ${relative})`:'')
}
function diagram(graph,options,supplemental){
  if(!Array.isArray(graph?.nodes)||!graph.nodes.length)throw Error('未找到可导出的模型节点')
  if(!supplemental)graph={...graph,nodes:graph.nodes.map(studioRoutedNode)}
  const ids=new Set(), groups=new Set()
  for(const {id,parent} of graph.nodes){
    if(!positive(id)||ids.has(id)||parent!=null&&!positive(parent))throw Error('模型节点编号无效')
    ids.add(id)
    if(parent!=null)groups.add(parent)
  }
  const nodes=graph.nodes.map(n=>metadata(n,supplemental)), parents=new Map(nodes.map(n=>[n.id,n.parent]))
  for(const n of nodes){
    let depth=0
    for(let p=n.parent;p!=null;p=parents.get(p))if(!ids.has(p)||++depth>=nodes.length)throw Error('模块父级无效或存在循环')
  }
  const edges=(graph.edges||[]).map(({from,to,conditional})=>{
    if(!ids.has(from)||!ids.has(to))throw Error('模块依赖指向未知节点')
    return {from,to,conditional:!!conditional}
  })
  const warnings=graph.warnings?.length||graph.nodes[0].signature?.warnings?.length?['静态分析存在限制，部分定义或依赖可能缺失。请回到工作台查看原始提示。']:[]
  const name=supplemental&&topicTitle(graph.title)||modelName(graph.name,nodes[0].type)
  // Keep full port references in memory only. Sanitize layout labels before
  // producing SVG as well as projecting the separately serialized inspector.
  const layoutNodes=graph.nodes.map(({inRefs,outRefs,conditionalInRefs,conditionalOutRefs,portEdges,derivedPorts},i)=>
    ({...nodes[i],inRefs,outRefs,conditionalInRefs,conditionalOutRefs,portEdges,
      derivedPorts:derivedPorts?{...derivedPorts,routing:derivedPorts.routing?.inputs?{inputs:nodes[i].inputs,merges:derivedPorts.routing.merges}:undefined}:undefined}))
  const facts=evidence(graph,nodes,layoutNodes,edges,{...options,supplemental})
  const {flow}=facts
  const {record,ix}=studioSourceIndex({name,nodes:layoutNodes,edges,warnings,files:{}})
  const counts=studioCounts(record,ix), opened=new Set()
  const first=architectureLayout(record,ix,opened,counts,null,{flow})
  const rootId=first.root?.id??(nodes.length===1?nodes[0].id:0)
  const pages={}, visible=new Set(),covered=new Set()
  pages[rootId]=renderPage(first,visible,covered,supplemental)
  for(const id of groups)if(id!==rootId){
    pages[id]=renderPage(architectureLayout(record,ix,opened,counts,id,{flow}),visible,covered,supplemental)
  }
  if(nodes.some(n=>n.id!==first.root?.id&&!visible.has(n.id)))throw Error('模块未全部显示')
  if(edges.some(e=>!covered.has(`${e.from}/${e.to}`)))warnings.push('部分依赖仅列在模块详情中。')
  // Rebuild the selected overview offline without carrying raw call metadata,
  // transform arguments, or source snippets into the document.
  const boundaries={}
  for(const n of layoutNodes){
    const refs={}
    for(const key of ['inRefs','outRefs','conditionalInRefs','conditionalOutRefs'])if(Array.isArray(n[key])){
      refs[key]=n[key].filter(r=>Array.isArray(r)&&Number.isSafeInteger(r[0])&&r[0]>=0&&ids.has(r[1])).map(([port,id])=>[port,id])
    }
    if(Array.isArray(n.portEdges))refs.portEdges=[...n.portEdges,...(n.derivedPorts?.edges||[])].filter(e=>ids.has(e.from)&&ids.has(e.to)).map(e=>({
      from:e.from,to:e.to,fromPort:Number.isSafeInteger(e.fromPort)?e.fromPort:undefined,toPort:Number.isSafeInteger(e.toPort)?e.toPort:undefined,conditional:!!e.conditional
    }))
    if(Object.keys(refs).length)boundaries[n.id]=refs
  }
  const overviews={}
  for(const key of Object.keys(pages)){
    const scene=studioOverview({name,nodes:layoutNodes,edges},Number(key),flow,{topic:supplemental})
    const {width,height}=scene
    if(!Number.isFinite(width+height)||width<=0||height<=0)throw Error('简图布局尺寸无效')
    overviews[key]={width,height,html:studioOverviewSvg(scene)}
  }
  return {name,entry:location(graph),rootId,pages,overviews,boundaries,nodes,edges,warnings,supplemental,partial:options.partial===true,...facts}
}

const svgCss=`.wire{fill:none;stroke:#668199;stroke-width:1.8}.conditional{stroke-dasharray:6 4}
.node rect{stroke:#87a8c5;fill:#e2edf8;stroke-width:1.4}.mint rect{fill:#e3f1ec;stroke:#74af9c}.gold rect{fill:#ede8f6;stroke:#a495c5}.peach rect{fill:#fbeddc;stroke:#d4a367}.lilac rect{fill:#f6e4e6;stroke:#cd8c96}
.wire.active{stroke:#c43c00;stroke-width:3.6}.node.linked rect{fill:#28def2;stroke:#006e83;stroke-width:2.5}.node.selected rect{fill:#ffb51b;stroke:#a53b00;stroke-width:3.5}.node:is(.linked,.selected) text{fill:#102034}
.node text{font:13px Arial,'Microsoft YaHei',sans-serif;fill:#354d66}.node .type{font-size:15px;font-weight:bold;fill:#203850}.node .facts{font-size:12px}.node .plus{font-size:18px;fill:#34587b}.node .port{font-size:11px}`

function renderPage(scene,count,covered,supplemental){
  const {width,height,nodes,links}=scene
  if(!Number.isFinite(width+height)||width<=0||height<=0)throw Error('模块布局尺寸无效')
  const wires=links.map(e=>{
    if(!e.path||!/^[MHVL0-9e+. -]+$/.test(e.path))throw Error('模块依赖连线无效')
    for(const r of e.evidence||[])if(!r.slot)covered.add(`${r.from}/${r.to}`)
    const dots=(e.forks||[]).map(({x,y})=>`<circle cx="${x}" cy="${y}" r="3.2" fill="#668199"/>`).join('')
    return `<path d="${e.path}" data-from="${esc(e.a.id)}" data-to="${esc(e.b.id)}" class="wire${e.conditional?' conditional':''}" marker-end="url(#arrow)"/>${dots}`
  })
  const cards=nodes.map(n=>{
    const x=n.width/2,y=n.height/2,port=!!n.field,group=n.children>0
    const portName=s=>s.replace(/ · 未知$/,'')
    const label=port?n.name:n.type, desc=port?portName(n.shape):n.caption
    if(!port)count.add(n.id)
    if(![x,y,n.x,n.y].every(Number.isFinite))throw Error('模块位置无效')
    const txt=(pos,s,c)=>`<text x="${x}" y="${pos}" class="${c}" text-anchor="middle">${esc(s)}</text>`
    const facts=port?[]:[...n.badges.map(([v,n])=>[v,n].filter(Boolean).join(' ')),...n.details]
    const attrs=`role="button" tabindex="0" ${port?`data-${n.field==='inputs'?'port':'output'}="${n.port}"`:`data-id="${n.id}"`} data-key="${esc(n.id)}" aria-label="${esc(port?n.name+' · '+desc:n.name)}"`
    const ports=(field,pos)=>{
      if(port)return ''
      const {data,pins}=n.slots[field],out=field==='outputs'
      const at=i=>archPort(n,out,i)-n.x
      return data.map(i=>`<text class="port" x="${at(i)}" y="${pos}" text-anchor="middle">${esc(portName(n[field][i]))}</text>`).join('')+
        pins.map(i=>`<rect x="${at(i)-3}" y="${(out?0:n.height)-3}" width="6" height="6" rx="1" style="fill:#536c82;stroke:#fff"><title>${esc(n[field][i])}</title></rect>`).join('')
    }
    const tone=!port&&supplemental?(/注意力|窗口|移窗|Swin|调制/.test(label)?'gold':/归一|平均|相加|残差|采样/.test(label)?'mint':/投影|解码|卷积|分类|回归|前馈/.test(label)?'peach':/门控|激活|监督/.test(label)?'lilac':n.tone):n.tone
    const tooltip=port?(n.argument?n.full:n.name):[n.name,...n.parameters].join('\n')
    return `<g ${attrs} class="node ${tone}" transform="translate(${n.x} ${n.y})"><title>${esc(tooltip)}</title><rect width="${n.width}" height="${n.height}" rx="${port?22:12}"/>${ports('outputs',14)}${txt(y-(port?4:6)-facts.length*7,label,'type')}${txt(y+(port?12:13)-facts.length*7,desc,'caption')}${facts.map((s,k)=>txt(y+30-facts.length*7+15*k,s,'facts')).join('')}${ports('inputs',n.height-6)}${group?`<text x="${n.width-20}" y="${y}" class="plus">＋</text>`:''}</g>`
  })
  const extra=supplemental?28:0
  const source=supplemental?'<text x="0" y="-21" font-size="13" fill="#634b88">对话技能补充 · 非实测</text>':''
  const html=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="-20 ${-20-extra} ${width+40} ${height+40+extra}" width="${width+40}" height="${height+40+extra}" aria-label="模块依赖"><style>${svgCss}</style><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="5" refY="3.5" orient="auto"><path d="M0 0 L6 3.5 L0 7 Z" fill="#668199"/></marker><marker id="arrow-lit" markerUnits="userSpaceOnUse" markerWidth="13" markerHeight="12" refX="12" refY="6" orient="auto"><path d="M0 0L13 6L0 12Z" fill="#c43c00"/></marker></defs>${source}${wires.join('')}${cards.join('')}</svg>`
  return {width:width+40,height:height+40+extra,html}
}

export function renderStudioAtlas(graphs,options={}){
  if(!Array.isArray(graphs)||!graphs.length)throw Error('请至少选择一个模型')
  const matching=JSON.stringify(options.shapes||[])===JSON.stringify(options.drawingShapes||[])
  const topics=options.supplemental===true && matching
    ?graphs.slice(1).map(g=>({nodes:g.nodes.map(n=>metadata(n,true))})):[]
  const models=graphs.map((graph,i)=>diagram(graph,i===0?{...options,topics,portShapes:matching?options.portShapes:undefined}:{},i>0&&options.supplemental===true))
  const hasTopics=models[1]?.supplemental===true
  const initialTopic=hasTopics?(Number.isInteger(options.initialTopic)&&options.initialTopic>=0&&options.initialTopic<models.length?options.initialTopic:1):0
  if(hasTopics){
    const ids=new Set(models[0].nodes.map(n=>n.id))
    for(const topic of models.slice(1))for(const n of topic.nodes){
      const original=Number(/^步骤\d+\.模块(\d+)$/.exec(n.path)?.[1])
      if(ids.has(original))n.original=original
    }
  }
  const books=models.map((model,i)=>sections(model,i,i===0&&options.supplemental===true?models.slice(1):[]))
  const diagrams=models.map(({revisions,outputRefs,routes,...data})=>data)
  const js=`const graphs=${JSON.stringify(diagrams).replaceAll('<','\\u003c').replaceAll('>','\\u003e')};
const initialTopic=${initialTopic};
${studioArgumentKind.toString().replace(/\r\n?/g,'\n')}
${studioOverview.toString().replace(/\r\n?/g,'\n')}
${studioOverviewSvg.toString().replace(/\r\n?/g,'\n')}
const el=id=>document.getElementById(id), nav=el('nav'), stage=el('stage'), selector=el('models'), choose=el('choose');
let model,overviewGraph,page,displayed,scale=1,fitted=true,detailed=false;
function view(selectedId,selectedPort,selectedOutput){
  if(detailed)return model.pages[page];
  if(selectedId===page&&selectedPort===undefined&&selectedOutput===undefined)return model.overviews[page];
  const scene=studioOverview(overviewGraph,page,model.flow,{topic:model.supplemental,selectedId,selectedPort,selectedOutput});
  return {width:scene.width,height:scene.height,html:studioOverviewSvg(scene)}
}
function draw(box,data){
  const doc=new DOMParser().parseFromString(data.html,'image/svg+xml');
  if(doc.documentElement.localName!=='svg')throw Error('无效图形');
  box.replaceChildren(document.importNode(doc.documentElement,true))
}
function option(box,text,value){const item=document.createElement('option');item.textContent=text;item.value=value;box.add(item)}
function selectDetail(key){
  const nodes=new Map(Array.from(stage.querySelectorAll('[data-key]'),n=>[n.dataset.key,n]));
  const picked=nodes.get(key);if(!picked)return;
  picked.classList.add('selected');
  for(const edge of stage.querySelectorAll('.wire')){
    const {from,to}=edge.dataset;if(from!==key&&to!==key)continue;
    nodes.get(from===key?to:from)?.classList.add('linked');
    edge.classList.add('active');edge.setAttribute('marker-end','url(#arrow-lit)');
    for(let dot=edge.nextElementSibling;dot?.localName==='circle';dot=dot.nextElementSibling)dot.setAttribute('fill','#c43c00');
  }
}
function go(id,port,output){
  const group=!!model.pages[id];const node=model.nodes.find(n=>n.id===id)||{id:0,type:model.name};
  page=group?id:(node.parent||model.rootId);
  displayed=view(id,port,output);draw(stage,displayed);const selected=stage.querySelector('[data-id="'+id+'"]');if(selected)selected.classList.add('selected');
  if(detailed)selectDetail(port!=null?'inputs'+port:output!=null?'outputs'+output:String(id));
  el('mode').setAttribute('aria-pressed',String(detailed));el('mode').textContent=detailed?'返回简图':'详细端口图';
  el('legend').hidden=!detailed;
  el('hint').textContent=detailed?'自下向上阅读 · 方点表示参数连接 · 选择模块查看参数 · ＋ 展开':'点击分组逐层展开，选择模块查看形状和源码依据';
  choose.value=node.id;el('up').disabled=page===model.rootId;
  el('where').textContent=node.path||model.name;el('kind').textContent=node.type;
  nav.replaceChildren();let pointer=node;const chain=[];
  while(pointer){chain.unshift(pointer);pointer=model.nodes.find(n=>n.id===pointer.parent)}
  if(!model.rootId&&id)chain.unshift({id:0,path:'全图'});
  for(const n of chain){const b=document.createElement('button');b.textContent=n.path?n.path.split('.').pop():model.name;b.onclick=()=>go(n.id);nav.append(b)}
  const detail=el('detail');detail.replaceChildren();
  const notes=el('notes');notes.replaceChildren();
  if(node.original){
    const back=document.createElement('button');back.dataset.jump=node.original;back.dataset.model='0';back.textContent='进入原模块';notes.append(back)
  }
  if(node.original||model===graphs[0])for(const note of el('book0').querySelectorAll('[data-note="'+(node.original||id)+'"]')){
    const copy=note.cloneNode(true);copy.querySelector('[data-jump]').dataset.model='0';notes.append(copy)
  }
  el('inspector').scrollTop=0;
  function pair(k,v){if(v===undefined||v===null||v==='')return;const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;detail.append(dt,dd)}
  const location=s=>s?s.file+' · L'+s.line:'';
  if(id===model.rootId)pair('入口',location(model.entry));
  if(id===model.nodes[0].id)for(const input of model.signature?.inputs||[]){
    const hint=[input.recommendedShape?'['+input.recommendedShape.join(', ')+']':'',input.recommendedDtype].filter(Boolean).join(' · ');
    if(hint)pair(input.name+(input.optional?' · 启用时推荐':' · 推荐'),hint)
  }
  if(node.callSites)pair('前向位置',node.callSites.map(location).join('\\n'));
  pair('定义或声明',location(node.source));pair('源码引用',location(node.site));pair('条件路径',location(node.conditionalSite));pair('参数引用',location(node.functionalSite));pair('外部声明',node.external);
  const props={layers:'层数',numHeads:'注意力头数',embedDim:'通道宽度',windowSize:'窗口',shiftSize:'配置位移',inFeatures:'输入特征',outFeatures:'输出特征',inChannels:'输入通道',outChannels:'输出通道',kernelSize:'卷积核',stride:'步长'};
  for(const [key,label] of Object.entries(props)){const v=node[key]??node.operator?.[key];pair(label,Array.isArray(v)?v.join(' × '):v)}
  const row=model.flow.nodes[id];
  const sources={given:'给定',declared:'声明',inferred:'推导',recommended:'推荐',topic:'专题',ai:'AI 补充'};
  for(const [key,title] of [['inputs','输入'],['outputs','输出']]){
    const all=row?.[key]||[],params=all.filter(studioArgumentKind),ports=all.filter(p=>!studioArgumentKind(p));
    for(const port of ports)if(port.origin)pair(port.name,port.origin.kind==='local'?'局部赋值 · '+location(port.origin):'来源待核对');
    pair(title,ports.map(p=>p.name+(p.whenEnabled&&p.shape?' '+p.whenEnabled+' 开启时 ['+p.shape.join(', ')+']，否则 None':p.shape?' ['+p.shape.join(', ')+'] '+(sources[p.evidence]||''):p.upstream?' 上游 ['+p.upstream.join(', ')+']':' 未知')).join('\\n'))
    pair(title+'参数',params.map(p=>p.name+' · '+(p.isNone?'None':p.value??(p.control==='bool'?'布尔开关':'标量'))+' '+(sources[p.evidence]||'')).join('\\n'))
  }
  for(const call of model.calls)if(call.moduleId===id){const show=list=>list.map(v=>v?'['+v.join(', ')+']':'').join(' · ');pair('实测 #'+call.callId,show(call.inputs)+' → '+show(call.outputs));if(call.parameters)pair('实测参数 #'+call.callId,call.parameters.map(p=>p.name+' = '+(p.value??'None')).join(' · '))}
  const children=model.nodes.filter(n=>n.parent===node.id);if(children.length)pair('直接子模块',children.length);
  for(const [tag,side,other] of [['上游','to','from'],['下游','from','to']]){const names=model.edges.filter(e=>e[side]===id).map(e=>model.nodes.find(n=>n.id===e[other]).path+(e.conditional?'（条件）':''));pair(tag,names.join(' · '))}
  stage.scrollTop=stage.scrollLeft=0;fit();selected?.scrollIntoView({block:'nearest',inline:'nearest'});
}
function zoom(z){const data=displayed;scale=Math.min(3,Math.max(.03,z));const svg=stage.firstElementChild;svg.style.width=data.width*scale+'px';svg.style.height=data.height*scale+'px';el('ratio').textContent=Math.round(scale*100)+'%'}
function fit(){fitted=true;const p=displayed;zoom(Math.min(1.25,(stage.clientWidth-22)/p.width,(stage.clientHeight-12)/p.height))}
function change(){
  detailed=false;model=graphs[selector.value];choose.replaceChildren();if(!model.rootId)option(choose,'全图',0);
  overviewGraph={name:model.name,edges:model.edges,signature:model.signature,nodes:model.nodes.map(n=>({...n,...model.boundaries[n.id]}))};
  for(const n of model.nodes)option(choose,(n.path||'整体')+' · '+n.type,n.id);
  el('modelName').textContent=model.name;
  el('origin').textContent=model.supplemental?'专题 · 对话补充 · 非实测':'程序分析 · 结构与形状流';
  el('basis').textContent=model.supplemental?'专题形状由对话补充，未经前向实测。可选择步骤进入原模块核对。':'形状按声明与给定尺寸推导。条件路径是否执行取决于实际输入。源码位置相对工程根目录。';
  el('count').textContent=model.nodes.length+' 个节点 · '+model.edges.length+' 条模块依赖 · '+Object.keys(model.pages).length+' 张图'+(model.calls.length?' · '+model.calls.length+' 次实测调用':'');
  el('warn').textContent=model.warnings.join(' ')+(model.flow.gaps?' 有 '+model.flow.gaps+' 处形状追踪提示，请在工作台核对。':'');
  graphs.forEach((g,i)=>{el('book'+i).hidden=g!==model});
  const book=el('book'+selector.value);
  const toc=book.querySelector('nav').cloneNode(true);
  if(model.supplemental){
    const back=document.createElement('button');back.dataset.switch='0';back.textContent='返回程序图';toc.prepend(back);
    const topics=document.createElement('button');topics.dataset.scroll='c0-topics';topics.textContent='全部专题';back.after(topics);
    const firstNote=el('book0').querySelector('[data-note]');
    if(firstNote){const b=document.createElement('button');b.dataset.scroll=firstNote.closest('section').id;b.textContent='对话说明';topics.after(b)}
  }
  el('toc').replaceChildren(toc);
  book.querySelectorAll('[data-figure]').forEach(box=>{
    if(!box.firstElementChild)draw(box,graphs[box.dataset.model].overviews[box.dataset.figure]);
  });
  go(model.rootId)
}
function download(blob,name){
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
async function exportPage(id,format,index=selector.value){
  const data=id===undefined?displayed:graphs[index].overviews[id];
  const file='model-'+(Number(index)+1)+(id===undefined&&detailed?'-ports-':'-overview-')+(id??page)+'.'+format;
  const svg=new Blob([data.html],{type:'image/svg+xml;charset=utf-8'});
  if(format==='svg')return download(svg,file);
  const width=Math.ceil(data.width*2),height=Math.ceil(data.height*2);
  if(width>32767||height>32767||width*height>64000000)throw Error('此图超过 2× PNG 尺寸上限，请导出 SVG 或展开局部模块。');
  const image=new Image(),url=URL.createObjectURL(svg);
  try{
    image.src=url;await image.decode();
    const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
    const ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,width,height);ctx.drawImage(image,0,0,width,height);
    const png=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
    if(!png)throw Error();download(png,file)
  }finally{URL.revokeObjectURL(url)}
}
function switchModel(index){selector.value=index;change();el('overall').scrollIntoView()}
function navigate(target){
  const local=stage.contains(target),figure=target.closest('[data-figure]'),index=target.dataset.model??figure?.dataset.model;
  if(index!==undefined&&index!==selector.value)switchModel(index);
  if(figure)detailed=false;
  if(target.hasAttribute('data-port')||target.hasAttribute('data-output')){
    const out=target.hasAttribute('data-output'),scope=Number(figure?.dataset.figure??page),port=Number(out?target.dataset.output:target.dataset.port);
    const description=target.getAttribute('aria-label');
    go(scope,out?undefined:port,out?port:undefined);
    if(description){const p=document.createElement('p');p.textContent=(out?'输出 ':'输入 ')+(port+1)+' · '+description;el('notes').prepend(p)}
    if(!local)el('overall').scrollIntoView();return
  }
  go(Number(target.dataset.jump||target.dataset.id));if(!local)el('overall').scrollIntoView()
}
document.addEventListener('click',e=>{
  const target=e.target.closest('[data-id],[data-port],[data-output],[data-jump],[data-scroll],[data-size],[data-save],[data-switch]');if(!target)return;
  const d=target.dataset;
  if(d.switch!==undefined){switchModel(d.switch);return}
  if(d.save!==undefined){exportPage(d.page,d.save,d.model).catch(err=>alert(err.message?.startsWith('此图')?err.message:'导出失败，请尝试 SVG。'));return}
  if(d.size!==undefined){target.closest('figure').querySelector('.diagram').classList.toggle('native');return}
  if(d.scroll){if(d.scroll.startsWith('c0-')&&model.supplemental)switchModel(0);if(d.scroll==='overall')go(model.rootId);el(d.scroll).scrollIntoView();return}
  navigate(target)
});
document.addEventListener('keydown',e=>{if((e.key==='Enter'||e.key===' ')&&e.target.matches('[data-id],[data-port],[data-output]')){e.preventDefault();navigate(e.target)}});
graphs.forEach((g,i)=>option(selector,(g.supplemental?'专题 '+i+' · ':graphs[1]?.supplemental?'程序图 · ':'')+g.name+(g.entry?' · '+g.entry.file+' L'+g.entry.line:''),i));selector.value=initialTopic;selector.onchange=change;choose.onchange=()=>go(Number(choose.value));
el('mode').onclick=()=>{detailed=!detailed;go(Number(choose.value))};
el('up').onclick=()=>go(model.nodes.find(n=>n.id===page)?.parent||model.rootId);
el('fit').onclick=fit;el('plus').onclick=()=>{fitted=false;zoom(scale*1.25)};el('minus').onclick=()=>{fitted=false;zoom(scale/1.25)};
window.addEventListener('resize',()=>{if(fitted)fit()});change();`
  const digest=createHash('sha256').update(js).digest('base64')
  return `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src blob:; style-src 'unsafe-inline'; script-src 'sha256-${digest}'; object-src 'none'; base-uri 'none'"><title>模型结构与形状流 · 源码核查</title>
<style>*{box-sizing:border-box}body{font:14px/1.55 system-ui,'Microsoft YaHei',sans-serif;margin:0;color:#182f41;background:#f2f6fa}header,nav,footer,.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{padding:17px 25px;color:white;background:#132c3e}h1{font-size:19px;margin:0 20px 0 0}#count{margin-left:auto;font-variant-numeric:tabular-nums;color:#b7deeb}select,button{font:inherit;border:1px solid #c9d7e3;border-radius:7px;background:white;color:#1c435a;padding:5px 11px;cursor:pointer;max-width:100%}button:hover:enabled{background:#e2f1f7}button:disabled{opacity:.55}main{display:grid;grid-template-columns:minmax(0,1fr) 320px;height:calc(100dvh - 72px)}article{display:flex;flex-direction:column;min-height:0;min-width:0}nav{background:white;padding:10px 16px;border-bottom:1px solid #dce6ee;justify-content:space-between}#nav{padding:0;justify-content:start;border:0;gap:2px}#nav button{border:0;padding:2px 5px}#nav button+button:before{content:'›';padding-right:10px}#nav button:last-child{font-weight:650;color:#0d736e}#stage{overflow:auto;min-height:0;flex:1;background-image:radial-gradient(#dae3ea 1px,transparent 1px);background-size:19px 19px}svg{display:block;margin:auto}footer{padding:11px 20px;font-size:12px;color:#4b6477}aside{background:white;border-left:1px solid #dce6ee;overflow:auto;padding:22px}h2{font-size:20px;margin:20px 0 2px;line-height:1.4;overflow-wrap:anywhere}aside select{width:100%}#where{font:13px/1.6 monospace;color:#12736b;overflow-wrap:anywhere}dt{color:#657b89;font-size:12px;margin-top:12px}dd{margin:0;overflow-wrap:anywhere}p,summary{font-size:13px;color:#50687b}details{border-top:1px solid #d6e3ea;padding-top:14px}summary{cursor:pointer}
.node[role]{cursor:pointer}.node[role]:hover rect,.node:focus rect,.node.selected rect{stroke:#146a87;stroke-width:3.5}#ratio{min-width:44px;text-align:center;font-size:12px}
body{background:#f2f5f8;color:#243448;font-size:15px}header{background:white;color:#243448;padding:24px max(20px,calc((100% - 1600px)/2))}#origin{width:100%;letter-spacing:2px;font-size:12px;color:#5d819f;font-weight:700}h1{font-size:30px;overflow-wrap:anywhere}#count{color:#486780;background:#e5eef7;padding:5px 13px;border-radius:20px;font-size:13px}
#toc{position:sticky;top:0;z-index:2}.toc{justify-content:center;gap:6px;padding:8px;background:#fffffffa}.toc button,.jump{border:0;color:#37688c;background:transparent}.jump{padding:0;text-align:left;overflow-wrap:anywhere;text-decoration:underline;text-underline-offset:3px}.book nav{display:none}
.wrap{max-width:1648px;margin:auto;padding:0 24px 24px}.legend,.bar{display:flex;flex-wrap:wrap;align-items:center;gap:18px}.legend{margin:18px 0;font-size:14px;color:#4d6479}.legend i{display:inline-block;width:17px;height:14px;border-radius:4px;background:var(--c);margin-right:6px;vertical-align:middle}
main,.chapter{background:white;border:1px solid #dce6ee;border-radius:14px;overflow:hidden;scroll-margin-top:100px}main{height:clamp(510px,75dvh,930px)}.chapter{padding:24px 28px;margin-top:24px}.chapter h2{font-size:22px;margin:0 0 16px}.chapter p,small,figcaption{font-size:14px;line-height:1.75;color:#536c82}.controls{font-size:13px;gap:6px}.bar{justify-content:space-between;background:#f8fafc;padding:12px 18px}.bar strong{overflow-wrap:anywhere}
figure{margin:18px 0;border:1px solid #dce6ee;border-radius:10px;overflow:hidden}.diagram,.scroll{overflow:auto;max-height:76vh}.diagram:not(.native) svg{max-width:100%;height:auto}.diagram:not(.native){max-height:none}figcaption{border-top:1px solid #edf0f4;padding:14px 20px;overflow-wrap:anywhere}figcaption details{margin-top:12px}figcaption summary{color:#37688c;cursor:pointer}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:14px;text-align:left}th,td{padding:11px 14px;vertical-align:top;border-bottom:1px solid #e6edf4;min-width:110px;max-width:430px;overflow-wrap:anywhere}td,dd,.note p{white-space:pre-line}th{position:sticky;top:0;background:#eaf0f6;color:#36546e}tr:nth-child(even){background:#f8fafc}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(390px,100%),1fr));gap:18px}.formula,.note{border-radius:10px;background:#f4f7fb;padding:18px;overflow-wrap:anywhere}.note{margin:16px 0;border-left:4px solid #a495c5;background:#f6f4fa}.math{font:21px/1.6 'Cambria Math',serif;color:#304867}h3{margin:0 0 12px}
@media(max-width:820px){main{display:block;height:auto}article{height:76dvh}aside{border:0}header{padding:14px 16px}#count{margin-left:0}.wrap{padding:0 10px}.chapter{padding:16px}.toc{flex-wrap:nowrap;overflow:auto;justify-content:start}.toc button{flex:none}.legend{gap:8px}h1{font-size:24px}}
#stage [data-id].selected rect{stroke:#146a87;stroke-width:3}#nav{flex-wrap:nowrap;overflow:auto;max-width:100%}#nav button{flex:none}#mode,.toc [data-switch]{background:#e4f3f3;color:#135b59;font-weight:650}.legend[hidden]{display:none}#overall{margin-top:14px}#models{max-width:min(100%,560px)}
</style>
<header><div id="origin"></div><h1 id="modelName"></h1><select id="models" aria-label="切换模型或专题"></select><span id="count"></span></header>
<div id="toc"></div><div class="wrap"><div class="legend" id="legend" hidden><span><i style="--c:#e2edf8"></i>输入与一般模块</span><span><i style="--c:#e3f1ec"></i>归一化、池化与输出</span><span><i style="--c:#ede8f6"></i>注意力</span><span><i style="--c:#fbeddc"></i>卷积与投影</span><span><i style="--c:#f6e4e6"></i>激活与随机失活</span><span>实线 · 依赖　虚线 · 条件依赖</span></div>
<main id="overall"><article><nav><nav id="nav" aria-label="层级"></nav><div class="controls"><button id="up">上一级</button><button id="mode">详细端口图</button><button id="minus" aria-label="缩小">−</button><span id="ratio"></span><button id="plus" aria-label="放大">＋</button><button id="fit">适应画布</button><button data-save="svg">导出 SVG</button><button data-save="png">导出 PNG · 2×</button></div></nav><section id="stage"></section><footer id="hint"></footer></article>
<aside id="inspector"><select id="choose" aria-label="定位模块"></select><h2 id="kind"></h2><div id="where"></div><div id="notes"></div><dl id="detail"></dl><details open><summary>源码证据与限制</summary><p id="basis"></p><p id="warn"></p></details></aside></main><div class="book">${books.join('')}</div></div><script>${js}</script></html>`
}
