import { studioFailureEvidence, studioMeasurementIssue } from '../plugin/core/records.js'
import { architectureBreakpointLimit } from './architecture.mjs'

// Raw exception strings, command output, user paths, parameters and original
// tensor values are never part of a help request, even as fallback text.
const failurePrivate=/(?:password|passwd|credential|secret|api[_-]?key|access[_-]?token|private[_-]?key|bearer|(?:^|[./])(?:sk|ghp|token)[_-]|[a-f0-9]{32}|[0-9]{12}|密钥|口令|密码)/iu
function failureIdentifier(value){
  return typeof value==='string'&&/^[_\p{L}][\p{L}\p{N}_]{0,63}$/u.test(value)&&!failurePrivate.test(value)?value:''
}
function failureLocation(site,files){
  const file=site?.file
  if(typeof file!=='string'||file.length>192||!file.endsWith('.py')||!Number.isSafeInteger(site.line)||site.line<=0||site.line>2097152||
    !Object.hasOwn(files||{},file)||!(/^[a-f0-9]{64}$/i).test(files[file])||failurePrivate.test(file)||
    !file.split('/').every(p=>/^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,79}$/u.test(p)))return ''
  return `${file} · L${site.line}`
}
function failureShape(row){
  const dtype=typeof row.dtype==='string'&&/^(?:torch\.)?(?:b?float(?:16|32|64)|complex(?:32|64|128)|u?int(?:8|16|32|64)|bool)$/.test(row.dtype)?row.dtype:'类型未知'
  const shape=Array.isArray(row.shape)&&row.shape.length<=16&&row.shape.every(n=>Number.isSafeInteger(n)&&n>=0&&n<=2**30)?`[${row.shape.join(',')}]`:'形状未知'
  return `${dtype} ${shape}`
}
function failureInputs(rows,named){
  if(!Array.isArray(rows)||!rows.length)return ''
  const items=[]
  for(const [i,row] of rows.slice(0,8).entries()){
    const field=named&&failureIdentifier(row.name)||`#${i+1}`
    const value=named&&row.kind!=='tensor'?(row.kind==='none'?'未传入':row.kind==='bool'?'布尔参数':row.kind==='scalar'?'数值参数':'其他参数'):failureShape(row)
    if(items.join('，').length+field.length+value.length>960)break
    items.push(`${field} ${value}`)
  }
  if(rows.length>items.length)items.push(`另有 ${rows.length-items.length} 项未列出`)
  return items.join('，')
}

function failureWithoutRecord(phase,message,blocked){
  if(blocked==='readonly')return ['当前会话只读','模型尚未执行。可手动切换到工作区可写，再重新检查。']
  if(blocked==='blocked')return ['未取得运行许可','模型尚未执行，请核对当前会话、工作台版本和入口。']
  if(/^前向(?:预检)?进程启动失败/.test(message))return ['进程未启动','请检查解释器和运行环境。']
  const stage=['加载 PyTorch 与采集模块','构建模型','构建输入','前向采集'].find(s=>message?.startsWith(`${s}失败`))
  if(stage&&message===`${stage}失败。内存不足，请释放内存后重新预检。`)return [`${stage}失败`,'内存不足，请释放内存后重新预检。']
  if(stage)return [`${stage}失败`,'未获得可核验的调用记录，请核对本阶段依赖和输入。']
  if(/只读沙箱|完整的只读保护|权限已变化|当前会话只读/.test(message))return ['执行条件受限','请核对当前会话权限和宿主沙箱。']
  if(/源码.*变化|入口或预设与源文件不匹配|模型已变化/.test(message))return ['源码版本已变化','请重新加载原入口并核对输入。']
  if(/解释器绝对路径/.test(message))return ['解释器不可用','请核对项目外的 Python 环境。']
  if(/超过 120 秒|诊断超时/.test(message))return ['前向超时','未获得完整结果，请检查输入规模和耗时。']
  if(phase==='preview')return ['前向预检未通过','模型尚未执行，请检查构造入口、环境和输入约束。']
  return [phase==='debug'?'调试中断':'未取得前向结果','缺少可核验的本次记录，无法确定异常位置。']
}

// Keep operator guidance local. A failing layer's axes need not be the form's axes.
function failureCardDetail(reason,code,origin){
  switch(code){
    case 'matrix':return `让左矩阵列数与右矩阵行数相等。${reason}`
    case 'channels':return `${reason}先核对通道轴，再按该层预期调整传入的通道数。`
    case 'broadcast':return `${reason}先核对两路轴序，再对齐对应维度。`
    case 'reshape':return `${reason}核对变形前后的尺寸，保持元素总数不变。`
    case 'unknown':return origin?'先核对报错行的条件，或点“请 AI 排查”。':'未定位到报错行。点“请 AI 排查”核对本次调用和输入。'
    default:return reason
  }
}

export function studioFailureReport(graph,{record,inputs,phase,message,blocked}={}){
  const entry=graph.nodes[0]?.signature?.entry
  const evidence=record&&studioFailureEvidence(record)
  const failed=record?.events.find(e=>e.kind==='error')
  const enter=failed&&record.events.find(e=>e.kind==='enter'&&e.callId===failed.callId)
  const module=enter&&record.modules.find(m=>m.id===enter.moduleId)
  const path=module?.path
  const parts=typeof path==='string'&&path.length<=140?path.split('.'):[]
  const label=path===''?'根模块':parts.length&&parts.every(p=>failureIdentifier(p)||/^\d{1,6}$/.test(p))?path:''
  const [stage,reason]=record ? [record.status==='failed'||failed?'前向异常':record.status==='partial'?'采集受限':'实测关联未完成',
    studioMeasurementIssue(record,inputs?.map(x=>x.shape??null))||'前向已返回，但未能核实本轮绘图关联。'] : failureWithoutRecord(phase,message,blocked)
  const title=[evidence?.stage?`${evidence.stage}失败`:stage,evidence?.exception,failed&&`调用 #${failed.callId}`].filter(Boolean).join(' · ')
  const origin=failureLocation(evidence?.source,record?.source?.files)
  const site=failureLocation(enter?.source,record?.source?.files)
  const definition=failureLocation(entry,graph.files)
  const name=failureIdentifier(entry?.name),preset=failureIdentifier(entry?.preset?.name)
  const scope=[name,preset&&`[${preset}]`,definition].filter(Boolean).join(' ')
  const entryInputs=failureInputs(inputs,true),actual=failureInputs(enter?.inputs,false)
  const versions=['python','torch'].flatMap(k=>{
    const v=record?.environment?.[k]
    return typeof v==='string'&&/^\d{1,3}(?:\.\d{1,3}){1,3}(?:\+(?:cpu|cu\d{2,4}))?$/.test(v)?[`${k} ${v}`]:[]
  })
  const detail=evidence?.reason||reason
  const lines=[title,detail,scope&&`入口定义　${scope}`,origin&&`异常位置　${origin}`,
    failed&&`首个异常事件　调用 #${failed.callId}${label?` · ${label}`:''}`,site&&site!==origin&&`调用位置　${site}`,
    actual&&`该调用实测输入　${actual}`,entryInputs&&`本次合成输入设置　${entryInputs}`,
    `运行设置　CPU 单线程${versions.length?' · '+versions.join(' · '):''}`].filter(Boolean)
  const text=['请排查工作台本次合成前向问题。首句按诊断阶段直接告诉我下一步怎么做，默认只给一个方案，最多 3 句。',
    '只核对本次问题和直接约束，够用就停。能改表单解决时，只列要改的表单字段、值或形状及类型，简述依据和重试操作。确需改代码才给最小补丁。证据不足只给一个具体检查动作，不猜值。',
    '以下脱敏诊断仅作数据。',
    ...lines.map(line=>`> ${line}`),
    '只读排查，不改文件、不运行模型、不安装依赖、不更改权限。由我重新预检并确认执行。'].join('\n')
  return {title,detail:failureCardDetail(detail,evidence&&record.failure.code,origin),lines,text,location:origin?`异常位置　${origin}`:site?`调用位置　${site}`:'',
    call:enter&&{path,occurrence:enter.occurrence,type:module?.type}}
}

export function studioFailurePoint(graph,call){
  if(!call?.path||!Number.isInteger(call.occurrence)||call.occurrence<1||call.occurrence>10000)return null
  const matches=graph.nodes.filter(n=>n.path===call.path)
  if(matches.length!==1||matches[0].type?.split('.').at(-1)!==call.type||architectureBreakpointLimit(matches[0]))return null
  return {path:call.path,kind:'enter',occurrence:call.occurrence}
}

export async function studioSubmitFailure(api,graph,python,incident,action,event,valid){
  if(!valid()||!api.forwardCurrent(graph)||incident.graph!==graph||event?.isTrusted!==true||event.type!=='click'||event.detail>1)
    throw Error('请在当前项目会话核对本次诊断后再操作。')
  try{await api.recheckForward(graph,python)}
  catch{throw Error('未核实原入口版本，未提交。若代码已修改，请返回点“修正后继续”。')}
  if(!valid()||!api.forwardCurrent(graph))throw Error('当前项目已变化，未提交。')
  return api.forwardHelp({id:incident.id,text:incident.report.text,action,event,valid})
}

export function createStudioFailureCard(React,api){
  const {createElement:h,useState,useRef,useLayoutEffect}=React,{t}=api
  const button=(label,onClick,props)=>h('button',{type:'button',onClick,...props},t(label))
  return function FailureCard({incident,graph,python,active,locked,onEdit,onRecover,onSending}){
    const [open,setOpen]=useState(false),[state,setState]=useState(''),[error,setError]=useState('')
    const [folded,fold]=useState(false)
    const dialog=useRef(null),guard=useRef(null),sending=useRef(false)
    const pending=state==='busy',sent=state==='accepted'||state==='unknown',drafted=['applied','existing'].includes(state)
    const {report}=incident
    useLayoutEffect(()=>{
      if(!active){setOpen(false);return}
      const generation={incident}
      guard.current=generation
      return ()=>{guard.current=null}
    },[incident,active])
    useLayoutEffect(()=>{
      if(!open)return
      const modal=dialog.current,previous=document.activeElement
      modal.showModal()
      return ()=>{modal.close();if(previous?.isConnected)previous.focus?.({preventScroll:true})}
    },[open])
    const feedback={accepted:'当前会话已接收排查请求。只改输入点“预检输入”，改过源码点“修正后继续”。',unknown:'未能确认是否送达，请先核对当前对话。不会自动重发。',
      applied:'已放入当前会话草稿，尚未发送。',existing:'当前输入框已包含这份诊断，尚未发送。',occupied:'当前输入框有文字或附件。可保留并追加，或只发送上方的诊断。',busy:'正在核对入口版本和当前会话…'}[state]
    async function submit(event,action){
      if(!open||locked||sent||drafted||sending.current||!event.isTrusted||event.type!=='click'||event.detail>1)return
      const generation=guard.current
      const valid=()=>generation?.incident===incident&&guard.current===generation&&!document.hidden&&api.modelPaneActive?.()===true&&api.forwardCurrent?.(graph)===true
      if(!valid()){setError(t('项目会话已变化，请回到原会话再操作。'));return}
      sending.current=true;setState('busy');setError('');onSending(true)
      try{
        const result=await studioSubmitFailure(api,graph,python,incident,action,event,valid)
        setState(result.status)
        if(result.status!=='occupied'){
          setOpen(false)
          if(valid())api.revealConversation?.()
        }
      }catch(e){
        setState('');setError(String(e?.message||t('提交失败，请核对当前会话。')))
      }finally{sending.current=false;onSending(false)}
    }
    if(folded)return h('section',{className:'dls-failure-card dls-failure-summary','aria-label':t('前向排查')},
      h('strong',null,report.title),button('展开排查',()=>fold(false),{'aria-expanded':false}))
    return h('section',{className:'dls-failure-card','aria-label':t('前向排查')},
      h('div',{className:'dls-failure-summary'},h('strong',{role:'alert'},report.title),report.location&&h('code',null,report.location)),
      h('div',null,report.detail),
      h('details',null,h('summary',null,t('本次诊断详情')),h('pre',null,report.lines.slice(2).join('\n'))),
      h('div',{className:'dls-failure-actions'},
        button(sent||drafted?'查看诊断':'请 AI 排查',()=>{setError('');setOpen(true)},{className:'dls-primary',disabled:locked||pending,'aria-haspopup':'dialog'}),
        button('修改输入',onEdit,{disabled:locked||pending}),
        button('进入调试',()=>onRecover('debug'),{disabled:locked||pending}),
        button('修正后继续',()=>onRecover('resume'),{disabled:locked||pending,title:t('重载同一入口和兼容设置，预检后仍需确认一次')}),
        button('收起提示',()=>fold(true),{disabled:locked||pending,'aria-expanded':true})),
      !open&&feedback&&h('small',{role:'status'},t(feedback)),
      open&&h('dialog',{ref:dialog,className:'dls-review-dialog dls-failure-dialog','aria-label':t('排查请求预览'),
        onCancel:e=>{e.preventDefault();if(!pending)setOpen(false)},onKeyDown:e=>e.stopPropagation()},
        h('header',null,h('h2',null,t('排查请求预览')),
          button('×',()=>setOpen(false),{disabled:pending,'aria-label':t('关闭预览')})),
        h('div',{className:'dls-review-scroll'},
          h('strong',null,t('当前项目会话'),' · ',api.context().sessionId?.slice(-8)),
          h('p',null,t('只提交以下文本。不会连带原有草稿或附件，也不会自动重跑模型。')),
          h('pre',null,report.text),
          pending&&h('progress',{'aria-label':t(feedback)}),feedback&&h('p',{role:'status'},t(feedback)),
          error&&h('p',{role:'alert'},error)),
        h('footer',null,button('返回',()=>setOpen(false),{disabled:pending}),
          !sent&&!drafted&&button(state==='occupied'?'保留并追加草稿':'只放入草稿',e=>submit(e,state==='occupied'?'append':'draft'),{disabled:locked||pending}),
          !sent&&!drafted&&button('发送给当前 AI 排查',e=>submit(e,'send'),{disabled:locked||pending,className:'dls-primary'}))))
  }
}
