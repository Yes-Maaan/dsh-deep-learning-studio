import { resolveStudioDraft, studioPortKind } from '../plugin/core/input-spec.js'
import { studioForwardRows, studioSmallRows } from './forward.mjs'

export function studioRecoverFields(previous,signature){
  const {bindings,path,small}=previous, ports=signature.inputs
  const changes=[], old=new Map()
  for(const row of previous.rows)old.set(row.name,old.has(row.name)?null:row)
  const rows=studioForwardRows(ports).map((fresh,i)=>{
    const {name}=fresh, port=ports[i], row=old.get(name)
    if(!old.has(name)){
      changes.push(`新增输入 ${name}`)
      return fresh
    }
    old.delete(name)
    const kind=studioPortKind(port)
    const compatible=row?.kind==='none'?port.optional && port.default==null:kind==='unknown' || kind===row?.kind
    if(!row || !compatible){
      changes.push(`输入 ${name} ${row?'类型已变化':'名称重复'}，已重置`)
      return fresh
    }
    if(row.kind!=='tensor')return {...fresh,kind:row.kind,value:row.value}
    // 旧行是实际展示值。避免小尺寸建议覆盖它，也不继承旧会话的 supplied 来源。
    const {shape,dtype,fill,suggestedShape,suggestedDtype}=row
    return {...fresh,kind:'tensor',shape,dtype,fill,suggestedShape,suggestedDtype,edited:true,dtypeEdited:true,fillEdited:true}
  })
  for(const name of old.keys())changes.push(`已删除输入 ${name}`)
  const params=Object.fromEntries((signature.entry.required||[]).map(name=>{
    if(Object.hasOwn(previous.params,name))return [name,previous.params[name]]
    changes.push(`新增必填构造参数 ${name}`)
    return [name,'']
  }))
  for(const name of Object.keys(previous.params))if(!Object.hasOwn(params,name))changes.push(`已删除构造参数 ${name}`)
  const conflict=signature.warnings?.find(text=>text.includes('静态维度约束冲突'))
  if(conflict)changes.push(conflict)
  try{resolveStudioDraft(signature,small?studioSmallRows(ports,rows,bindings):rows,bindings,params)}
  catch(error){changes.push(error.message)}
  const needsReview=changes.length>0
  const notice=needsReview?`请核对并修正后重新预检。${changes.join('。')}`:'已恢复原输入，请重新预检。'
  return {rows,params,bindings,path,small,notice,needsReview}
}
