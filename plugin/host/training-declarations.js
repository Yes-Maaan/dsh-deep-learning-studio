// Read already verified documents only. No discovery, imports, interpolation or
// execution of the project's config resolver. Never return arbitrary config keys.
const roles={loss:['loss','criterion','loss_fn','loss_function','losses'],
  optimizer:['optimizer','optim'],scheduler:['lr_scheduler','scheduler','lr_schedule']}
const kinds=Object.keys(roles)
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x)
const own=(x,k)=>object(x)&&Object.hasOwn(x,k)?x[k]:undefined
const list=x=>Array.isArray(x)?x:[]
const positive=n=>Number.isSafeInteger(n)&&n>0
const number=n=>Number.isFinite(n)&&Math.abs(n)<1e12
const sensitive=/password|passwd|credential|secret|token|bearer|private|api[._-]?key|access[._-]?key|auth|cookie|__proto__|constructor|prototype|(?:^|[._-])(?:sk|ghp|hf|key)[_-]|[a-f0-9]{24}|[0-9]{12}|[a-z0-9]{40}|密钥|密码|凭据|口令|令牌|\.(?:json|ya?ml|toml|pth?|ckpt|safetensors|txt|pem|env|csv|np[yz])$/iu
const id=s=>typeof s==='string'&&/^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,95}$/u.test(s)&&!s.includes('..')&&!sensitive.test(s)&&!s.endsWith('.py')?s:''
const symbol=s=>id(s)&&/^[\p{L}_][\p{L}\p{N}_]*(?:\.[\p{L}_][\p{L}\p{N}_]*)*$/u.test(s)?s:''
const same=(a,b)=>id(a)&&id(b)&&a.toLowerCase()===b.toLowerCase()
const sourceFile=s=>typeof s==='string'&&s.length<=256&&s.endsWith('.py')&&s.slice(0,-3).split('/').every(id)
function entryOf(row){
  const entry=own(row,'entry')??row
  if(!object(entry))return
  if(entry.external!=null){
    if(!entry.file&&symbol(entry.external))return {external:entry.external}
  }else if(sourceFile(entry.file)&&symbol(entry.symbol))return {file:entry.file,symbol:entry.symbol}
}
function lookup(doc,field){
  if(!symbol(field)||/(?:^|[._])(?:path|file|url|dir|root|env|key|credentials|runs|records|history|evaluations)(?:[._]|$)/i.test(field))return
  return field.split('.').reduce(own,doc)
}

// A factory and the class it constructs can have different files. Compare
// complete pairs, never the cross product of known names and paths.
function modelMatches(graph,model,profile,config){
  const entry=graph?.nodes?.[0]?.signature?.entry
  // Compare the model signature in memory only. Class names such as TokenNet
  // need not pass the stricter redaction used for outgoing training labels.
  const impl=model?.entry
  if(model?.kind!=='model'||typeof impl?.file!=='string'||typeof impl.symbol!=='string'||impl.external)return false
  const base=typeof graph?.name==='string'?graph.name.split(' [')[0]:''
  const names=[entry,graph?.factory,{file:graph?.file,name:base}]
  if(!names.some(x=>x?.name===impl.symbol&&x.file===impl.file))return false
  const preset=entry?.preset?.name??graph?.name?.match?.(/ \[([^\]]+)\]/u)?.[1]
  const explicit=model.entry?.preset??model.preset??profile?.preset
  if(explicit!=null&&!same(explicit,preset))return false
  if(preset&&config?.profile!=null&&!same(config.profile,preset))return false
  if(config?.profile!=null&&profile&&!same(config.profile,profile.id)&&!same(config.profile,explicit))return false
  if(preset&&!explicit&&profile&&!same(profile.id,preset))return false
  return true
}

function selections(index,graph,config,file,warn){
  const components=new Map(), profiles=new Map(), byPath=new Map(), used=new Set(), rows=[]
  if(index==null)return {rows,components}
  if(index.schema_version!==1||!Array.isArray(index.components)||!Array.isArray(index.profiles)){
    warn('项目索引版本或结构无法核验。');return {rows,components}
  }
  for(const [input,map] of [[index.components,components],[index.profiles,profiles]])for(const row of input){
    if(!id(row?.id)||map.has(row.id)){
      warn('项目索引含重复或无效的标识，未采用相关声明。')
      if(id(row?.id))map.set(row.id,null)
    }else map.set(row.id,row)
  }
  for(const p of profiles.values())if(p){
    if(!byPath.has(p.config))byPath.set(p.config,[])
    byPath.get(p.config).push(p)
  }
  function add(p,experiment,arm){
    const path=arm?.config??p?.config
    if(typeof path!=='string'||!path||config&&file!==path||p&&path!==p.config||
      path.includes('\\')||path.includes(':')||path.split('/').some(s=>!s||s.startsWith('.')))return
    if(arm)used.add(p)
    const meta={experiment_id:experiment?.experiment_id,revision:experiment?.revision,arm_id:arm?.arm_id,profile:p?.id}
    if(['experiment_id','revision','arm_id'].some(k=>config?.[k]!=null&&config[k]!==meta[k]))return
    const select={...p?.select,...arm?.select},model=components.get(select.model)
    if(!modelMatches(graph,model,p,config))return
    // Bindings describe the unmodified profile, even for an overriding arm.
    if(config&&p?.bindings!=null&&(!object(p.bindings)||Object.entries(p.bindings).some(([role,field])=>
      !id(own(p.select,role))||lookup(config,field)!==p.select[role]))){
      warn('预设绑定与配置不符，未采用该预设的组件。');return
    }
    rows.push({select,meta,arm,profile:p})
  }
  for(const exp of list(index.experiments)){
    if(!object(exp)||exp.registration!=null&&exp.registration!=='prospective')continue
    if(!id(exp.experiment_id)||!positive(exp.revision)||!Array.isArray(exp.arms)){
      warn('实验计划未内联或版本不明，无法核验对应实验臂。');continue
    }
    for(const arm of exp.arms){
      if(!id(arm?.arm_id))continue
      const matches=byPath.get(arm.config)
      const p=arm.profile!=null?profiles.get(arm.profile):matches?.length===1?matches[0]:null
      if(!p&&(arm.profile!=null||matches?.length>1)){
        warn('实验臂的预设缺失或存在多个匹配，请核对项目索引。');continue
      }
      add(p,exp,arm)
    }
  }
  for(const p of profiles.values())if(p&&!used.has(p))add(p)
  if(config&&!rows.length)warn('项目声明与当前配置、模型或实验臂未匹配，仅核对配置本身。')
  if(rows.length>1)warn('有多项匹配的预设或实验臂，以下列为候选。')
  return {rows,components}
}

const numeric={loss:'weight alpha beta gamma delta eps label_smoothing ignore_index pos_weight',
  optimizer:'lr learning_rate weight_decay momentum dampening eps beta1 beta2 nesterov amsgrad maximize',
  scheduler:'step_size gamma factor patience cooldown threshold min_lr max_lr base_lr eta_min T_max t_max T_0 T_mult total_steps warmup_steps warmup_epochs num_warmup_steps num_training_steps pct_start last_epoch power frequency epochs steps_per_epoch start_factor end_factor total_iters'}
const labels={lr:'学习率 lr',learning_rate:'学习率',weight_decay:'权重衰减',weight:'权重',output:'输出',target:'目标',mask:'掩码',
  reduction:'归约',selector:'选择规则',interval:'调用间隔',timing:'调用时机',step_on:'调用时机',monitor:'监控指标',frozen:'冻结范围'}
const fields={loss:['output','target','mask','reduction'],optimizer:[],scheduler:['interval','timing','step_on','monitor','mode','threshold_mode','anneal_strategy']}
const kindLabel={loss:'损失函数',optimizer:'优化器',scheduler:'学习率调度器'}
const implName=x=>typeof x==='string'?id(x):id(x?.type)||id(x?.class)||id(x?.class_path)||id(x?._target_)||id(x?.name)
const scalar=n=>number(n)||typeof n==='boolean'?String(n):''
const sequence=(x,clean)=>Array.isArray(x)&&x.length&&x.length<=12&&x.every(v=>clean(v))?x.map(clean).join(', '):''

function describe(item,row,meta,origin,warn){
  const {kind,details}=item
  function add(label,value){
    if(!value)return
    if(details.length<24&&value.length<=256)details.push({label,value})
    else warn('组件信息较多，仅展示部分参数。')
  }
  add('来源',origin)
  add('实验',id(meta.experiment_id));add('版本',positive(meta.revision)?String(meta.revision):'')
  add('实验臂',id(meta.arm_id));add('预设',id(meta.profile))
  if(row.id!==item.name)add('组件',id(row.id))
  const implementation=item.entry?.external??item.entry?.symbol??implName(row)
  if(implementation!==item.name)add('实现',implementation)
  const values=parameters(row)
  for(const k of numeric[kind].split(' '))add(labels[k]??k,scalar(values[k]))
  for(const k of fields[kind])add(labels[k]??k,id(values[k])||scalar(values[k]))
  if(kind==='scheduler')add('milestones',sequence(values.milestones,scalar))
  if(kind==='optimizer'){
    add('betas',sequence(values.betas,scalar));add('冻结范围',sequence(values.frozen,id)||id(values.frozen))
  }
  if(kind==='scheduler')return
  const loss=kind==='loss'
  const parts=loss?values.terms??values.losses??values.components:values.groups??values.param_groups
  const pairs=Array.isArray(parts)?parts.map(x=>['',x]):object(parts)?Object.entries(parts):[]
  const weights=values.weights
  const aligned=Array.isArray(weights)&&weights.length===pairs.length&&weights.every(number)
  if(loss&&Array.isArray(weights)&&!pairs.length)add('权重',sequence(weights,scalar))
  if(loss&&Array.isArray(weights)&&pairs.length&&!aligned)warn('损失权重与分项未能逐一对应。')
  if(pairs.length>24)warn('组件信息较多，仅展示部分参数。')
  for(const [i,[key,part]] of pairs.slice(0,24).entries()){
    const name=implName(part)||id(key), segments=[name]
    const sub=loss?['output','target','mask','weight','reduction']:['selector','lr','learning_rate','weight_decay','momentum']
    for(const k of sub){
      let value=own(part,k)
      if(k==='weight')value??=number(part)?part:aligned?weights[i]:own(weights,name)
      const text=['output','target','mask','selector','reduction'].includes(k)?id(value)||scalar(value):scalar(value)
      if(text)segments.push(`${labels[k]??k} ${text}`)
    }
    add(`${loss?'损失项':'参数组'} ${i+1}`,segments.filter(Boolean).join(' · '))
  }
}

function parameters(row){
  return Object.assign(Object.create(null),...[row.init_args,row.config,row.params,row.kwargs,row].filter(object))
}
// Only follow explicit training sections. Do not search arbitrary subtrees
// (especially evaluation results, runs and diffusion noise schedules).
function directRows(config){
  const rows=[]
  const sections=['train','training','trainer','optimization','train_config','training_config','hparams','config']
  function visit(obj,path,depth){
    if(!object(obj))return
    for(const kind of kinds)for(const key of roles[kind]){
      const value=own(obj,key)
      if(value==null||value===false||value?.enabled===false||/^(none|null|off|disabled)$/i.test(implName(value)))continue
      const row=typeof value==='string'?{name:value}:Array.isArray(value)&&kind==='loss'?{terms:value}:value
      if(!object(row))continue
      const name=implName(row)
      if(kind==='scheduler'&&/ddpm|ddim|diffusion|noise|eulerdiscrete|pndm/i.test(name))continue
      const extra=kind==='optimizer'?['lr','learning_rate','weight_decay','param_groups']:kind==='loss'?['loss_weights']:[]
      const defaults={}
      for(const k of extra)if(own(obj,k)!=null)defaults[k==='loss_weights'?'weights':k]=obj[k]
      const data={...defaults,...parameters(row)}
      if(kind==='loss'&&key==='losses'&&!name&&!data.terms)data.terms=value
      rows.push({kind,row:data,path:path+key})
      if(kind==='optimizer'&&depth<2)visit(value,path+key+'.',depth+1)
    }
    if(depth<2)for(const k of sections)visit(own(obj,k),path+k+'.',depth+1)
  }
  visit(config,'',0)
  return rows
}

export function trainingDeclarations({index,config,graph,file}){
  const items=[],warnings=new Set(),warn=text=>warnings.add(text)
  config=object(config)?config:null
  const {rows,components}=selections(index,graph,config,file,warn)
  const direct=directRows(config)
  function emit(kind,row,meta,origin,source){
    if(items.length>=24){warn('组件较多，仅展示前 24 项。');return}
    const entry=entryOf(row)
    const name=implName(row)||id(row.id)||entry?.symbol||entry?.external||kindLabel[kind]
    const item={kind,name,source,details:[],...(entry?{entry}:{})}
    describe(item,row,meta,origin,warn)
    if(name!==kindLabel[kind]||item.details.some(d=>!['来源','实验','版本','实验臂','预设'].includes(d.label)))items.push(item)
  }
  for(const kind of kinds){
    const explicit=direct.filter(x=>x.kind===kind)
    const linkedRows=new Set()
    for(const {select,meta,arm,profile} of rows){
      if(items.length>=24){warn('组件较多，仅展示前 24 项。');break}
      if(!Object.hasOwn(select,kind))continue
      const component=components.get(select[kind])
      if(component?.kind!==kind){warn('项目组件缺失或类别不符，请核对选择。');continue}
      let row={...component}
      const override=own(arm?.select,kind)!=null
      const origin=override?'实验臂覆盖':profile?'项目预设':'项目声明'
      const resolved=[]
      for(const [k,field] of Object.entries(object(component.params_from)?component.params_from:{})){
        if(![...numeric[kind].split(' '),...fields[kind],'weights','groups','frozen','betas','milestones','terms','param_groups'].includes(k))continue
        if(!config){warn('选择实验配置后可核对引用的参数值。');continue}
        const value=lookup(config,field)
        if(value===undefined||Object.hasOwn(row,k)){
          delete row[k];warn('部分组件参数来源缺失或冲突，需核对原配置。');continue
        }
        row[k]=value;resolved.push(k)
      }
      const bound=profile?.bindings?.[kind]
      const entry=entryOf(component)
      const aliases=[component.id,component.name,component.type,entry?.symbol,entry?.external,entry?.external?.split('.').at(-1)]
      const linked=explicit.filter(x=>x.path===bound||aliases.some(a=>same(a,implName(x.row)))||
        override&&same(profile?.select?.[kind],implName(x.row)))
      for(const x of linked)linkedRows.add(x)
      if(linked.length===1&&!override)row={...linked[0].row,...row}
      const conflict=explicit.length>1||explicit.length&&!linked.length
      if(conflict)warn('配置与项目选择存在多个线索，未判定实际组件。')
      if(arm?.cli_overrides?.length)warn('存在启动参数覆盖，实际值需核对运行记录。')
      emit(kind,row,meta,origin+(resolved.length?' · 参数来自配置':''),
        rows.length>1||conflict?'candidate':config?'config':'index')
    }
    if(explicit.length>1)warn('配置中存在多个同类声明，未判定实际选择。')
    for(const item of explicit)if(!linkedRows.has(item))
      emit(kind,item.row,config,item.path,explicit.length>1||rows.some(x=>x.select[kind])?'candidate':'config')
    // A legacy config may specify only the learning rate and leave optimizer
    // selection to Python. Do not infer which constructor consumes this value.
    if(kind==='optimizer'&&config&&!items.some(item=>item.kind===kind)){
      const settings={}
      for(const key of ['lr','learning_rate','weight_decay'])if(number(own(config,key)))settings[key]=config[key]
      if(Object.keys(settings).length)emit(kind,{...settings,name:'优化参数'},config,'配置字段，未核实优化器类型','candidate')
    }
  }
  return {items,warnings:[...warnings]}
}
