// Configuration only. A shift can be disabled at runtime by input geometry.
export function windowAttentionLabel(operator) {
  if (!['WindowAttention','ShiftedWindowAttention','ShiftedWindowAttentionV2'].includes(operator?.kind)) return null
  const vector=(values,min,join)=>Array.isArray(values) && values.length &&
    values.every(v=>Number.isSafeInteger(v) && v>=min) ? values.join(join) : '未知'
  return `窗口 ${vector(operator.windowSize,1,'×')} · 配置位移 ${vector(operator.shiftSize,0,'、')}`
}

// Matrix sizes in the illustration are per sample and head. The source
// analyser does not establish whether extra bias/zero keys are appended.
function attentionMatrices(op,count,inputs,output) {
  const width=op.embedDim
  if(!count || !Number.isSafeInteger(width) || width<=0 || width%count ||
    (op.numHeads!=null && op.numHeads!==count))return null
  const shapes=inputs.map(p=>p?.shape)
  const rank=shapes[0]?.length
  if(rank!==2 && !(rank===3 && typeof op.batchFirst==='boolean'))return null
  const sizes=[width,op.kdim,op.vdim]
  const valid=d=>Number.isSafeInteger(d) ? d>0 : typeof d==='string' && !!d.trim() && !/[?…]/.test(d)
  if(shapes.some((s,i)=>!Array.isArray(s) || s.length!==rank || !s.every(valid) ||
    (Number.isSafeInteger(s.at(-1)) && sizes[i]!=null && s.at(-1)!==sizes[i])))return null
  const [q,k,v]=shapes
  const seq=rank===2 || !op.batchFirst ? 0 : 1
  if(rank===3 && shapes.some(s=>s[1-seq]!==q[1-seq]))return null
  if(k[seq]!==v[seq])return null
  if(Array.isArray(output?.shape) && !output.shape.includes('…') &&
    (output.shape.length!==rank || output.shape.some((d,i)=>d!==q[i])))return null
  const head=width/count, score=`${q[seq]}×${k[seq]}`
  const query=`${q[seq]}×${head}`, memory=`${k[seq]}×${head}`
  return {'proj-Q':query,'proj-K':memory,'proj-V':memory,score,scale:score,mask:score,softmax:score,
    value:query,concat:`${q[seq]}×${width}`,'output-projection':`${q[seq]}×${width}`}
}

// This diagram is a mathematical expansion of one call. Its parts are local
// diagram keys only and never enter the execution tree, replay, or AI grants.
export function attentionStructure(call, detail=false, heads=0, ports) {
  const m=call?.m
  if (m?.type!=='MultiheadAttention' || (m.operator && m.operator.kind!==m.type)) return null
  const source=!!call.static
  if (source && !m.operator) return null
  const verified=!source && m.operator?.kind===m.type
  const inputs=call.inputs || []
  const arg=(index,key)=>inputs.find(t=>t.path===`args[${index}]` || t.path===`kwargs['${key}']`)
  const mask=verified && (arg(5,'attn_mask') || arg(3,'key_padding_mask'))
  const shape=t=>Array.isArray(t?.shape)?t.shape.join('×')||'标量':'未采集'
  const count=(source || verified) && Number.isSafeInteger(heads) && heads>0 ? heads : null
  const boundary=source ? [ports?.inputs?.[0],ports?.inputs?.[1],ports?.inputs?.[2],ports?.outputs?.[0]] : []
  const matrices=source && attentionMatrices(m.operator,count,boundary.slice(0,3),boundary[3])
  const origins={declared:'源码声明',given:'指定输入',recommended:'推荐输入',inferred:'静态推导',topic:'会话补充'}
  const evidence=boundary.map(p=>Array.isArray(p?.shape) && origins[p.evidence]).filter(Boolean)
  const note=source ? ['静态示意（非实测）',[...new Set(evidence)].join('、'),matrices && '单样本每头，省略附加键值'].filter(Boolean).join(' · ') : null
  const portLabel=i=>Array.isArray(boundary[i]?.shape) ? shape(boundary[i]) : '未知'
  const bindings=['query','key','value'].map((k,i)=>verified ? shape(arg(i,k)) : '未核实')
  const output=shape(call.outputs?.find(t=>['outputs[0]','outputs'].includes(t.path)))
  const nodes=[],wires=[]
  const add=(id,kind,title,subtitle,x,y,w,h,tone)=>{
    const module=kind && {id:`illustration.${id}`,path:subtitle,type:kind,operator:{kind,...(kind==='Softmax'?{dim:-1}:{})}}
    if (source && module) module.static=true
    if(matrices?.[id]){
      const short={score:'QKᵀ',scale:'缩放',mask:'掩码后得分',softmax:'沿键归一化',value:'权重乘 V'}
      if(id.startsWith('proj-')){
        title=`Linear · ${id.slice(-1)}`
        subtitle=matrices[id]
      }else subtitle=`${short[id] || subtitle} · ${matrices[id]}`
    }
    const port=boundary[['Q','K','V','out'].indexOf(id)]
    const origin=Array.isArray(port?.shape) && origins[port.evidence]
    nodes.push({id,module,title,subtitle,x,y,w,h,tone,...(origin && {origin})})
  }
  // Coordinates are centres. Increased height is reserved only by the nested
  // scaled dot-product panel. Both levels keep exactly the same outer ports.
  const wire=(from,to,x,y,endY,via)=>wires.push({from,to,d:`M${x} ${y}${via||''}V${endY}`})
  const upper=221, lower=detail?634:309, height=lower+170
  add('out',null,'输出',source ? portLabel(3) : output,280,47,174,38,'mint')
  add('output-projection','Linear','Linear','输出投影',280,109,224,46,'sky')
  add('concat','Concat','Concat','拼接各头',280,177,224,46,'gold')
  wire('output-projection','out',280,86,68)
  wire('concat','output-projection',280,154,134)
  wire('attention','concat',280,upper,202)
  const xs=[101,280,459]
  for (const [i,key] of ['Q','K','V'].entries()) {
    const x=xs[i]
    add(key,null,key,source ? portLabel(i) : bindings[i],x,lower+132,148,46,'mint')
    add(`proj-${key}`,'Linear','Linear',`${key} 投影`,x,lower+56,148,50,'sky')
    wire(key,`proj-${key}`,x,lower+109,lower+83)
    wire(`proj-${key}`,'attention',x,lower+31,lower+2)
  }
  if(detail){
    add('value','ValueMatMul','MatMul','注意力权重与 V 相乘',280,upper+83,254,48,'lilac')
    add('softmax','Softmax','Softmax','沿键的维度归一化',190,upper+153,232,48,'mint')
    add('mask','Mask','Mask',mask?`掩码输入 ${shape(mask)}`:'可选掩码',190,upper+223,232,48,'rose')
    add('scale','Scale','Scale','按每头键维数缩放',190,upper+293,232,48,'gold')
    add('score','ScoreMatMul','MatMul','Q 与转置后的 K 相乘',190,upper+363,232,48,'lilac')
    wire('value','attention-output',280,upper+59,upper+46)
    wire('softmax','value',190,upper+129,upper+109)
    wire('mask','softmax',190,upper+199,upper+179)
    wire('scale','mask',190,upper+269,upper+249)
    wire('score','scale',190,upper+339,upper+319)
    wire('head-Q','score',101,lower,upper+389)
    wire('head-K','score',280,lower,upper+389)
    wire('head-V','value',459,lower,upper+109,`V${upper+121}H366`)
  }
  const name=m.path||m.type
  const owner=!source && m.instances?.length>1?`${name} · #${call.id}`:name
  return {width:560,height,links:[],nodes:[],attention:{owner,nodes,wires,upper,lower,detail,count,verified,mask:!!mask,call,note}}
}

export function drawStudioAttention(model,ui) {
  const {h,t,action,arrow,onDetail,openLeaf,current}=ui
  const {upper,lower,nodes,wires,count,detail,verified,owner}=model
  const connected=new Set()
  const lit=w=>!!current && (w.from===current || w.to===current)
  for(const w of wires)if(lit(w)){connected.add(w.from);connected.add(w.to)}
  const label=(x,y,value,cls,max=Infinity)=>{
    let text='',width=0
    for(const ch of value){
      width+=ch.charCodeAt(0)>255 ? 13 : 8
      if(width>max){text=Array.from(text).slice(0,-1).join('')+'…';break}
      text+=ch
    }
    return h('text',{x,y,className:cls,textAnchor:'middle'},text!==value && h('title',null,value),text)
  }
  const card=(node)=>{
    const {id,x,y,w,h:height,tone,title,subtitle,module}=node
    const props=module ? action(`${t('查看公式')} ${owner} · ${t(module.path)}`,()=>openLeaf(node),{'aria-pressed':current===id}) : {}
    return h('g',{key:id,className:'arch-part','data-tone':tone,'data-flow':current===id?'selected':connected.has(id)?'linked':undefined,transform:`translate(${x} ${y})`,...props},
      h('title',null,[title,t(subtitle),node.origin].filter(Boolean).join(' · ')),
      id.startsWith('proj-') && count>1 && h('rect',{x:-w/2+5,y:-height/2-5,width:w,height,rx:8,className:'arch-echo'}),
      h('rect',{x:-w/2,y:-height/2,width:w,height,rx:module?8:height/2,className:'arch-body'}),
      label(0,-2,t(title),'arch-op'),
      label(0,14,t(subtitle),'arch-caption',w-(module?42:24)),
      module && label(w/2-14,5,'ƒ','arch-fn'))
  }
  const groupLabel=`${t(detail?'收起':'展开')} ${owner} · ${t('缩放点积注意力')}`
  const heads=count?t('每头示意'):t('头数未知')
  const top=detail?upper+22:(upper+lower)/2
  return h('g',{className:'arch-attention'},
    label(280,16,model.call.static?t(model.note):verified?t('数学结构示意 · 仅边界形状来自记录'):t('同名参考结构 · 算子身份未核实'),'arch-note',548),
    h('g',{'data-tone':'lilac'},
      !detail && count>1 && h('rect',{x:28,y:upper-6,width:516,height:lower-upper,rx:13,className:'arch-echo'}),
      h('rect',{x:22,y:upper,width:516,height:lower-upper,rx:13,className:detail?'arch-frame':'arch-body'}),
      h('g',{className:'arch-attention-title','data-flow':connected.has('attention')?'linked':undefined,...action(groupLabel,onDetail,{'aria-expanded':detail})},
        h('title',null,groupLabel),
        h('rect',{x:22,y:upper,width:516,height:detail?44:lower-upper,rx:12,className:'arch-body'}),
        h('rect',{x:33,y:top-13,width:84,height:26,rx:13,className:'arch-pill'}),label(75,top+5,heads,'arch-count',76),
        label(285,detail?top+6:top-1,'Scaled Dot-Product Attention','arch-title'),
        !detail && label(285,top+19,t('缩放点积注意力'),'arch-caption'),
        h('rect',{x:495,y:top-14,width:28,height:28,rx:7,className:'arch-pill'}),label(509,top+7,detail?'−':'+','arch-disclosure'))),
    h('g',{className:'arch-wires'},wires.map(w=>h('path',{key:`${w.from}/${w.to}`,d:w.d,className:'arch-link','data-lit':lit(w),markerEnd:`url(#${arrow}${lit(w)?'-lit':''})` }))),
    detail && ['Q','K','V'].map((key,i)=>h('text',{key,x:[85,264,443][i],y:lower-6,className:'arch-variable'},key)),
    nodes.map(card))
}
