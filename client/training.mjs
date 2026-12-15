import { dlsPythonLine, dlsSourceIndex } from './code.mjs'

const trainingKinds = {
  loss: ['损失', '损失函数', 'M3 5Q12 31 21 5M12 14v-4M10 12h4'],
  optimizer: ['优化器', '优化器', 'M3 6h5m4 0h9M3 12h10m4 0h4M3 18h3m4 0h11M12 6a2 2 0 1 1-4 0a2 2 0 1 1 4 0M17 12a2 2 0 1 1-4 0a2 2 0 1 1 4 0M10 18a2 2 0 1 1-4 0a2 2 0 1 1 4 0'],
  scheduler: ['调度', '学习率调度器', 'M3 4v16h18M6 7h5v5h5v4h5']
}
const trainingOrigins = {config:'配置选中',index:'项目声明',candidate:'声明候选',code:'源码候选'}
const trainingRoles = {formula:'公式',definition:'定义',construct:'构造',call:'调用'}

// A different run, configuration or model mounts an independent reader. A new
// object representing the same context (for example during a pan) does not.
export function trainingContextKey({model,revision,experiment,runId}) {
  const config=experiment && {head:experiment.head,digest:experiment.digest,file:experiment.file,mode:experiment.mode}
  return JSON.stringify({model,revision,experiment:config??null,runId})
}

export function trainingSections(data) {
  const items=data?.items||[]
  return Object.keys(trainingKinds).flatMap(kind=>{
    const entries=items.filter(item=>item.kind===kind)
    if(kind==='scheduler'&&!entries.length)return []
    const rows=Object.keys(trainingOrigins).flatMap(source=>entries.filter(item=>item.source===source)
      .map(item=>({...item,origin:trainingOrigins[source]})))
    if(kind==='loss')rows.sort((a,b)=>Number(!!b.formula)-Number(!!a.formula))
    return [{kind,rows}]
  })
}

export function trainingDetailGroups(details) {
  const metadata=[],parameters=[]
  for(const row of details){
    if(['来源','实验','版本','实验臂','预设','组件','实现','外部实现','源码'].includes(row.label))metadata.push(row)
    else parameters.push(row)
  }
  return {metadata,parameters}
}

export function trainingCodeRows(data,site) {
  const doc=dlsSourceIndex(data,site.file,data.sha256)
  if(doc.line(site.line)==null)throw Error('源码位置已失效。')
  const rows=[],first=Math.max(doc.first,site.line-16),last=Math.min(doc.last,site.line+16)
  let quote='',budget=24000
  for(let n=doc.first;n<=last;n++){
    const text=doc.line(n)
    const color=n>=first && text.length<=24000 && (budget>0||n===site.line)
    const parsed=dlsPythonLine(text,quote,color)
    quote=parsed.quote
    if(n<first)continue
    budget-=parsed.parts.length
    rows.push({line:n,target:n===site.line,parts:color?parsed.parts:[{text}]})
  }
  return rows
}

// Revocation is local. No cancellation or retry is sent to a running model.
export function trainingReader() {
  let generation=0
  return {
    invalidate(){generation++},
    async read(load,accept,reject){
      const request=++generation
      try {
        const response=await load()
        if(request===generation)accept(response)
      } catch {
        if(request===generation)reject()
      }
    }
  }
}

// Keep long formulas breakable at term boundaries, even in the narrow drawer.
const lossNames={charbonnier:'Charbonnier',balanced_l1:'Bal-L1',ssim:'SSIM',focal:'Focal',dice:'Dice',lpips:'LPIPS',mse:'MSE',mae:'MAE',l1:'L1',l2:'L2',ce:'CE',bce:'BCE'}
export function lossEquations(formula){
  if(!formula)return []
  if(formula.kind==='sum'){
    const rows=[]
    for(const {name,weight,optional} of formula.terms){
      const label=Object.hasOwn(lossNames,name)?lossNames[name]:name
      const previous=rows.at(-1)
      const term={label,weight:weight===1?'':String(weight),sign:rows.length?'+':'='}
      if(!previous||previous.optional!==optional||previous.terms.length>=2||
          previous.terms[0].label.length+label.length+previous.terms[0].weight.length+term.weight.length>20)
        rows.push({optional,terms:[term]})
      else previous.terms.push(term)
    }
    return rows
  }
  const {kind,reduction}=formula
  const expression={mse:'(ŷ − y)²',mae:'|ŷ − y|',ce:'−∑ₖ yₖ log pₖ',bce:'−y log p − (1−y) log(1−p)',logits:'−y log p − (1−y) log(1−p)'}[kind]
  if(!expression)return []
  const note={ce:'p = softmax(z)，按有效样本',logits:'p = σ(z)',bce:'p 为预测概率'}[kind]
  return [{expression,reduction,note}]
}

export function createTrainingCards(React,api) {
  const {createElement:h,useLayoutEffect,useMemo,useRef,useState}=React,{t}=api
  const button=(text,onClick,props)=>h('button',{type:'button',onClick,...props},t(text))

  function Equation({formula}){
    const rows=lossEquations(formula)
    if(!rows.length)return null
    return h('div',{className:'dls-loss-math',role:'group','aria-label':t('损失函数公式'),tabIndex:0},
      rows.map(({terms,optional,expression,reduction,note},i)=>h('div',{key:i,className:'dls-loss-line'},
        optional&&h('small',null,t('可选')),
        terms?h('math',null,i===0&&h('mi',null,'ℒ'),...terms.map(({sign,weight,label},j)=>h('mrow',{key:j},
          h('mo',null,sign),weight&&h('mn',null,weight),h('msub',null,h('mi',null,'ℒ'),h('mtext',null,label))))):
        h('math',null,h('mi',null,'ℒ'),h('mo',null,'='),reduction!=='none'&&h('mi',null,reduction),
          h('mtext',null,reduction==='none'?expression:`(${expression})`)),
        note&&h('small',null,t(note)))))
  }

  function Code({site,rows}) {
    const viewport=useRef(null),target=useRef(null)
    useLayoutEffect(()=>{
      const box=viewport.current,line=target.current
      if(box&&line)box.scrollTop=line.offsetTop-(box.clientHeight-line.offsetHeight)/2
    },[rows])
    return h('div',{className:'dls-training-code'},
      h('code',null,`${t(trainingRoles[site.role])} · ${site.file} · L${site.line}`),
      h('div',{ref:viewport,className:'dls-codeview-viewport',tabIndex:0,role:'region','aria-label':`${t('源码上下文')} · L${site.line}`},
        h('div',{className:'dls-codeview-gutter','aria-hidden':true},rows.map(r=>h('div',{key:r.line,'data-target':r.target},r.line))),
        h('div',{className:'dls-codeview-text'},rows.map(r=>h('div',{key:r.line,'data-line':r.line,'data-target':r.target,
          'aria-current':r.target?'location':undefined,ref:r.target?target:null},
          r.parts.map(({text,kind},i)=>kind?h('span',{key:i,'data-token':kind},text):text))))))
  }

  function Entry({item,onSource}) {
    const {source,name,origin,details=[],sites=[]}=item
    const {metadata,parameters:values}=trainingDetailGroups(details)
    const parameters=parts=>h('dl',null,parts.map(({label,value},i)=>h('div',{key:i},h('dt',null,t(label)),h('dd',null,value))))
    const links=parts=>parts.map(site=>h('button',{key:site.id,type:'button',className:'dls-training-link',
      title:site.name,'aria-label':`${name} · ${t(origin)} · ${t(trainingRoles[site.role])} · ${site.file} · L${site.line}`,
      onClick:e=>onSource(site,e.currentTarget)},
      h('span',null,t(trainingRoles[site.role])),h('code',null,site.file),h('strong',null,`L${site.line}`)))
    return h('article',null,
      h('div',{className:'dls-training-name'},h('strong',null,name),h('span',{'data-source':source},t(origin))),
      item.formula&&h(Equation,{formula:item.formula}),
      metadata.length>0&&h('small',null,metadata.map(({label,value})=>`${t(label)} ${value}`).join(' · ')),
      values.length?parameters(values.slice(0,5)):!item.formula&&h('small',null,t('暂无可核实的参数。')),
      values.length>5&&h('details',null,h('summary',null,`${t('更多参数')} · ${values.length-5}`),parameters(values.slice(5))),
      sites.length?links(sites.slice(0,3)):h('small',null,t('未找到可核实的项目内源码位置。')),
      sites.length>3&&h('details',null,h('summary',null,`${t('更多位置')} · ${sites.length-3}`),links(sites.slice(3))))
  }

  function Reader({identity,active}) {
    const query=useMemo(()=>JSON.parse(identity),[identity])
    const reader=useMemo(trainingReader,[])
    const [data,setData]=useState(null),[error,fail]=useState(''),[kind,choose]=useState('')
    const [source,show]=useState(null)
    const buttons=useRef({}),origin=useRef(null),back=useRef(null),heading=useRef(null),restore=useRef(false)
    const panel=React.useId(),panelRef=useRef(null)
    const sections=useMemo(()=>trainingSections(data),[data])
    const current=sections.find(section=>section.kind===kind)
    function refresh(){
      show(null);fail('');setData(null);origin.current=null
      reader.read(()=>api.trainingCards(query),result=>{
        if(!result?.snapshot||!Array.isArray(result.items)||!Array.isArray(result.warnings))throw Error()
        setData(result)
        if(!result.items.some(item=>item.kind==='scheduler')){
          if(panelRef.current?.matches('[data-kind=scheduler]:focus-within'))buttons.current.loss?.focus({preventScroll:true})
          choose(k=>k==='scheduler'?'':k)
        }
      },()=>fail('无法核验训练组件，请刷新重试。若项目版本已变化，请重新分析模型。'))
    }
    useLayoutEffect(()=>{
      if(active)refresh()
      else {show(null);setData(null);origin.current=null;restore.current=false}
      return ()=>reader.invalidate()
    },[active,query,reader])
    useLayoutEffect(()=>{
      if(!active)return
      if(source)back.current?.focus({preventScroll:true})
      else if(restore.current){
        const button=origin.current
        if(button?.isConnected)button.focus({preventScroll:true})
        else heading.current?.focus({preventScroll:true})
        restore.current=false
      }
    },[!!source,active])
    function select(next){
      if(source)reader.invalidate()
      show(null);origin.current=null
      choose(next===kind?'':next)
      const target=buttons.current[next]||buttons.current.loss
      target?.focus({preventScroll:true})
    }
    function readCode(site,button){
      origin.current=button
      show({site})
      reader.read(()=>api.trainingSource(query,data.snapshot,site),result=>{
        show({site,rows:trainingCodeRows(result,site)})
      },()=>{
        restore.current=panelRef.current?.matches(':focus-within')
        origin.current=null;show(null);setData(null)
        fail('源码位置无法核验，请刷新组件或重新分析模型。')
      })
    }
    function goBack(){reader.invalidate();restore.current=true;show(null)}
    function keyDown(e){
      if(e.key==='Escape'&&kind){e.preventDefault();e.stopPropagation();source?goBack():select(kind)}
    }
    const title=kind&&t(trainingKinds[kind][1])
    function entries(){
      if(error)return h('div',{role:'alert'},t(error))
      if(!data)return h('p',{role:'status'},t('正在核验训练组件…'))
      const rows=current?.rows||[]
      const cards=(list)=>list.map((item,i)=>h(Entry,{key:i,item,onSource:readCode}))
      const formulaFirst=kind==='loss'&&rows[0]?.formula
      const warnings=data.warnings.length>0&&h('div',{className:'dls-training-warnings'},data.warnings.map((s,i)=>h('p',{key:i},t(s))))
      return h(React.Fragment,null,
        !formulaFirst&&h('p',null,t('按配置、声明及源码核对，未验证实际训练。')),
        !formulaFirst&&warnings,
        rows.length?cards(rows.slice(0,3)):h('p',null,t('当前模型缺少可核实的组件信息。可选择实验配置后再查看。')),
        formulaFirst&&warnings,
        rows.length>3&&h('details',null,h('summary',null,`${t('其余组件')} · ${rows.length-3}`),cards(rows.slice(3))))
    }
    return h('aside',{className:'dls-training','data-open':!!kind,'aria-label':t('训练组件'),onKeyDown:keyDown},
      h('div',{className:'dls-training-rail'},sections.map(({kind:id})=>{
        const [short,label,path]=trainingKinds[id],open=id===kind
        return h('button',{type:'button',key:id,ref:el=>{buttons.current[id]=el},title:t(label),'aria-label':t(label),
          'aria-expanded':open,'aria-controls':open?panel:undefined,onClick:()=>select(id)},
          h('svg',{viewBox:'0 0 24 24','aria-hidden':true,width:18,height:18},h('path',{d:path})),h('span',null,t(short)))
      })),
      kind&&h('section',{className:'dls-training-panel',id:panel,ref:panelRef,'data-kind':kind,'aria-label':title},
        h('header',null,
          source&&button('返回详情',goBack,{ref:back,title:'Esc'}),
          h('strong',{tabIndex:-1,ref:heading},title),
          !source&&kind==='loss'&&current?.rows[0]?.formula&&h('small',null,t('静态核对')),
          !source&&button(error?'刷新重试':'刷新',()=>{if(data||error)refresh()},{'aria-disabled':!data&&!error}),
          button('×',()=>select(kind),{'aria-label':t('收起训练组件'),title:t('收起训练组件')})),
        h('div',{key:kind,className:'dls-training-details',hidden:!!source},entries()),
        source&&(source.rows?h(Code,source):h('p',{role:'status'},t('正在核验源码…')))))
  }
  return function TrainingCards({context,active}){
    if(!context)return null
    const identity=trainingContextKey(context)
    return h(Reader,{key:identity,identity,active})
  }
}
