// 浏览器与宿主共用。入口及约束来自宿主重新解析的签名，客户只提交具体值。
export const studioDtypes = Object.freeze({float32:4,float64:8,float16:2,bfloat16:2,int64:8,int32:4,int16:2,int8:1,uint8:1,bool:1})
const studioReserved = new Set(('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield __proto__ constructor prototype').split(' '))
const studioName = s => typeof s==='string' && s.length<=128 && /^[_\p{ID_Start}]\p{ID_Continue}*$/u.test(s) && !studioReserved.has(s)
const studioFile = s => typeof s==='string' && s.length<=1024 && s.endsWith('.py') && !/[:\\\x00-\x1f]/.test(s) &&
  s.split('/').every(part=>part && !/[. ]$/.test(part) && part.toLowerCase()!=='.dlstudio')
const studioPositive = n => Number.isSafeInteger(n) && n>0
function studioRequire(ok,message,field){ if(!ok)throw Object.assign(new Error(message),{field}) }
// Preserve the failing form field without parsing a translated error message.
function studioInputMap(items,validate){
  return items.map((item,i)=>{
    try{return validate(item,i)}catch(error){error.field??=`input:${i}`;throw error}
  })
}
function studioList(value,max,label){
  studioRequire(Array.isArray(value) && value.length<=max && Reflect.ownKeys(value).length===value.length+1 &&
    Object.keys(value).length===value.length && Object.keys(value).every((key,index)=>key===String(index)),`${label}列表无效，最多 ${max} 项`)
}
function studioFields(value,keys,label){
  studioRequire(value && typeof value==='object' && [Object.prototype,null].includes(Object.getPrototypeOf(value)) &&
    Reflect.ownKeys(value).length===keys.length && keys.every(k=>Object.hasOwn(value,k)),`${label}字段缺失或含未许可的字段`)
}
function studioEntry(raw,params){
  studioRequire(raw && ['class','instance','preset','factory','configFactory'].includes(raw.kind),raw?.reason || '无法构造此入口，请改用诊断配置')
  const {file,name,line,kind,required=[],preset}=raw
  studioRequire(studioName(name) && studioFile(file) && studioPositive(line) && line<=2*1024*1024,'模型入口名称或源码位置无效')
  const entry={file,name,line,kind}
  if(kind==='preset'){
    studioFields(preset,['file','name','param'],'预设')
    studioRequire(studioName(preset.name) && studioName(preset.param) && studioFile(preset.file),'预设名称或文件无效')
    entry.preset={file:preset.file,name:preset.name,param:preset.param}
  }else studioRequire(preset===undefined,'入口不接受预设')
  studioList(required,128,'必填参数')
  studioRequire(kind!=='instance' || !required.length,'现有实例不能再传入构造参数')
  studioRequire(required.every(studioName) && new Set(required).size===required.length && !required.includes(preset?.param),'构造参数名称无效')
  studioFields(params,required,`构造参数（${required.join('、') || '无'}）`)
  for(const key of required){
    const n=params[key]
    studioRequire(typeof n==='boolean' || (Number.isInteger(n) && Math.abs(n)<=2147483647),`构造参数 ${key} 仅支持布尔值或范围 ±2147483647 内的整数`,`param:${key}`)
  }
  if(raw.required)entry.required=[...required]
  return entry
}
function studioBind(bindings,symbol,n,name){
  studioRequire(studioPositive(n),`${name} 的尺寸必须为正整数`)
  if(symbol==null || symbol==='?')return
  if(typeof symbol==='number')studioRequire(symbol===n,`${name} 固定为 ${symbol}，当前为 ${n}`)
  else {
    studioRequire(studioName(symbol),`${name} 符号无效`)
    studioRequire(!bindings.has(symbol) || bindings.get(symbol)===n,`${name} 与共享维 ${symbol}=${bindings.get(symbol)} 冲突`)
    bindings.set(symbol,n)
  }
}
export function studioPortShape(port,inputs){
  const alt=port.whenNone
  return alt && inputs.some(row=>row?.name===alt.param && row.kind==='none') ? alt.shape : port.shape
}
export function studioPortKind(port){
  return port.kind==='unknown' && (port.shape || port.divisible || port.dtype || port.whenNone)?'tensor':port.kind
}

// 只为表单提供候选值，最终仍由 resolveStudioDraft 和宿主签名分别校验。
function studioSmallAxis(name,example){
  if(/^(b|bs|batch|batch_size)$/i.test(name))return 1
  const size=/^(h|w|height|width|orig_h|orig_w)\d*$/i.test(name)?32:
    /^(s|l|t|seq_len|length|time|sequence)\d*$/i.test(name)?8:null
  return size?Math.min(size,example || size):example || 8
}
function studioAxisMultiple(a,b){
  if(!studioPositive(a) || !studioPositive(b))return null
  let x=a,y=b
  while(y)[x,y]=[y,x%y]
  const multiple=a/x*b
  return studioPositive(multiple)?multiple:null
}
export function studioSmallShapes(ports,rows,bindingsText=''){
  const shared=new Map(), bound=new Map()
  for(const pair of bindingsText.trim().replace(/\s*=\s*/g,'=').split(/[,，\s]+/u)){
    const [name,value]=pair.split('=')
    if(studioName(name) && /^\d+$/.test(value))bound.set(name,Number(value))
  }
  const plans=ports.map((port,i)=>{
    const row=rows[i]
    if(row.kind!=='tensor')return null
    const template=studioPortShape(port,rows), axes=template || port.recommendedShape || port.example
    if(!Array.isArray(axes) || !axes.length)return null
    const sample=port.example?.length===axes.length && port.example.every((n,j)=>studioPositive(n) && n>=(port.minimum?.[j]??1) &&
      (!studioPositive(axes[j]) || n===axes[j]) && n%(port.divisible?.[j]??1)===0)?port.example:[]
    const chosen=row.edited || row.supplied ? row.shape.replace(/[\[\]]/gu,'').split(/[,，×]/u):[]
    return axes.map((axis,j)=>{
      if(typeof axis==='number')return {fixed:axis}
      const hint=port.recommendedShape?.length===axes.length?port.recommendedShape[j]:null
      const key=studioName(axis)?axis:Symbol(), item=shared.get(key) || {name:axis,multiple:1,minimum:1}
      const example=sample[j] || hint
      if(studioPositive(example))item.example=Math.min(item.example || example,example)
      item.multiple=studioAxisMultiple(item.multiple,port.divisible?.[j]??1)
      item.minimum=Math.max(item.minimum,port.minimum?.[j]??1)
      if(/^\d+$/.test(chosen[j]?.trim()))bound.set(key,Number(chosen[j]))
      shared.set(key,item)
      return {key}
    })
  })
  for(const [key,{name,multiple,minimum,example}] of shared){
    if(bound.has(key))continue
    const n=Math.max(minimum,studioSmallAxis(name,example))
    bound.set(key,multiple?Math.ceil(n/multiple)*multiple:null)
  }
  return plans.map(plan=>plan?.map(({fixed,key})=>fixed??bound.get(key))??null)
}

function studioTensorBytes({shape,dtype}){
  return shape.reduce((size,n)=>size*n,studioDtypes[dtype])
}
export function studioInputBytes(inputs){
  const bytes=inputs.reduce((sum,item)=>item.kind==='tensor'?sum+studioTensorBytes(item):sum,0)
  return Number.isSafeInteger(bytes)?bytes:null
}
export function studioInputSize(bytes){
  if(bytes==null)return ''
  const units=['字节','KiB','MiB','GiB','TiB','PiB']
  let i=0
  while(bytes>=1024&&i<units.length-1){bytes/=1024;i++}
  return `${bytes.toLocaleString('zh-CN',{maximumFractionDigits:2})} ${units[i]}`
}
export function validateStudioInputs(signature,inputs,params){
  const entry=studioEntry(signature?.entry,params)
  const ports=signature.inputs, names=new Set(), symbols=new Map()
  studioList(ports,128,'入口')
  studioList(inputs,128,'输入')
  studioRequire(inputs.length===ports.length,'输入数量与入口签名不符')
  let bytes=0
  const concrete=studioInputMap(inputs,(item,i)=>{
    const port=ports[i], name=port?.name
    studioRequire(studioName(name) && !names.has(name) && item?.name===name,`第 ${i+1} 个输入名称或顺序不符`)
    names.add(name)
    const kind=item.kind
    studioFields(item,kind==='tensor'?['name','kind','shape','dtype','fill']:['name','kind','value'],name)
    if(kind==='none'){
      studioRequire(port.optional===true && port.default==null && item.value===null,`${name} 不允许传入 None`)
      return {name,kind,value:null}
    }
    const expected=studioPortKind(port)
    studioRequire(['tensor','scalar','bool'].includes(kind) && (expected===kind || expected==='unknown'),`${name} 输入类型不符`)
    if(kind!=='tensor'){
      const value=item.value
      studioRequire(kind==='bool'?typeof value==='boolean':Number.isFinite(value),`${name} 需要${kind==='bool'?'布尔值':'有限数值'}`)
      return {name,kind,value}
    }
    const {shape,dtype,fill}=item
    studioList(shape,16,`${name} 轴`)
    const template=studioPortShape(port,inputs)
    studioRequire(shape.length && (template==null || (Array.isArray(template) && template.length===shape.length)),`${name} 需要 ${template?.length ?? '1 至 16'} 个轴`)
    studioRequire(typeof dtype==='string' && Object.hasOwn(studioDtypes,dtype),`${name} 数据类型不支持`)
    studioRequire(!port.dtype || dtype===port.dtype || (!port.dtypeFixed && ((port.dtype==='float32' && dtype.includes('float')) || (port.dtype==='int64' && dtype==='int32'))),`${name} 数据类型与 ${port.dtype} 不符`)
    studioRequire(fill==='ones' || fill==='zeros' || (['randn','small'].includes(fill) && dtype.includes('float')),`${name} 填充方式不适用`)
    shape.forEach((n,j)=>studioBind(symbols,template?.[j],n,`${name} 第 ${j+1} 轴`))
    for(const [axis,factor] of Object.entries(port.divisible || {})){
      studioRequire(/^(0|[1-9]\d*)$/.test(axis) && studioPositive(factor) && shape[axis]%factor===0,`${name} 第 ${Number(axis)+1} 轴须能被 ${factor} 整除`)
    }
    for(const [axis,bound] of Object.entries(port.minimum || {})){
      studioRequire(/^(0|[1-9]\d*)$/.test(axis) && studioPositive(bound) && shape[axis]>=bound,`${name} 第 ${Number(axis)+1} 轴至少为 ${bound}`)
    }
    bytes+=studioTensorBytes(item)
    studioRequire(Number.isSafeInteger(bytes),'无法精确计算合成输入字节数，请核对各轴尺寸')
    return {name,kind,shape:[...shape],dtype,fill}
  })
  studioRequire(bytes>0,'请至少提供一个张量输入')
  return {entry,inputs:concrete,params:{...params},seed:17}
}

// 表单文本仅在本地解析。先收集具体轴，再跨端口替换符号，不从示例隐式推断。
export function resolveStudioDraft(signature,rows,bindingsText,params){
  const bindings=new Map(), used=new Set()
  if(bindingsText.trim())for(const pair of bindingsText.trim().replace(/\s*=\s*/g,'=').split(/[,，\s]+/u)){
    const [key,n,...extra]=pair.split('=')
    studioRequire(studioName(key) && /^\d+$/.test(n) && !extra.length,'请按 B=1, H=224 填写维度绑定','bindings')
    try{studioBind(bindings,key,Number(n),key)}catch(error){error.field='bindings';throw error}
  }
  const values=studioInputMap(rows,(row,i)=>{
    const {name,kind,dtype,fill}=row
    if(kind==='none')return {name,kind,value:null}
    if(kind==='bool')return {name,kind,value:row.value}
    if(kind==='scalar'){
      studioRequire(/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(row.value.trim()),`请填写 ${name} 数值`)
      return {name,kind,value:Number(row.value)}
    }
    studioRequire(kind==='tensor',`请确认 ${name} 的输入类型`)
    studioRequire(!row.suggestedShape || row.shape!==row.suggestedShape,`请确认或修改 ${name} 的类型和形状建议`)
    studioRequire(!row.suggestedDtype || dtype!==row.suggestedDtype,`请确认或修改 ${name} 的数据类型建议`)
    const text=row.shape.trim(), template=studioPortShape(signature.inputs[i],rows)
    studioRequire(text && text.startsWith('[')===text.endsWith(']'),`请补全 ${name} 的形状`)
    const shape=(text.startsWith('[')?text.slice(1,-1):text).split(/[,，×]/u).map((token,j)=>{
      const dim=token.trim(), declared=template?.[j], label=`${name} 第 ${j+1} 轴`
      if(studioName(declared))used.add(declared)
      if(/^\d+$/.test(dim)){
        studioBind(bindings,declared,Number(dim),label)
        return Number(dim)
      }
      studioRequire(studioName(dim),`请补全 ${label} 的正整数尺寸`)
      used.add(dim)
      return dim
    })
    return {name,kind,shape,dtype,fill}
  })
  for(const key of bindings.keys())studioRequire(used.has(key),`输入中没有维度 ${key}`,'bindings')
  for(const row of values)if(row.shape)row.shape=row.shape.map(dim=>{
    if(typeof dim==='number')return dim
    studioRequire(bindings.has(dim),`请填写 ${dim} 的尺寸，例如 ${dim}=1`,'bindings')
    return bindings.get(dim)
  })
  const args=Object.fromEntries(Object.entries(params).map(([k,v])=>{
    const text=v.trim()
    studioRequire(text,`请填写必需的构造参数 ${k}`,`param:${k}`)
    return [k,text==='true' || text==='false'?text==='true':/^[+-]?\d+$/.test(text)?Number(text):null]
  }))
  return validateStudioInputs(signature,values,args)
}
