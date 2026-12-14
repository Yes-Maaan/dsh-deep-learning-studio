// 只接受声明式数据。项目选中的能力不能执行脚本，也不接收原始张量。
const extensionId = /^[a-z][a-z\d-]{1,63}$/
function extensionLabel(v) {
  if (typeof v !== 'string' || !v.length || v.length > 128 || /[\u0000-\u001f]/u.test(v)) throw new Error('扩展声明缺少有效的名称或字段。')
  return v
}

function axisDefinition(axis) {
  if (!Number.isSafeInteger(axis?.size) || axis.size < 1) throw new Error('维度长度无效。')
  if (axis.labels && (!Array.isArray(axis.labels) || axis.labels.length !== axis.size)) throw new Error('坐标数量与维度不符。')
  return {name:extensionLabel(axis.name),size:axis.size,labels:axis.labels?.map(extensionLabel)}
}

// 同一登记表可以供多个项目使用，选用关系按项目隔离。登记后显式启用。
export function createExtensionRegistry() {
  const catalog = new Map(), enabled = new Map()
  function register(raw) {
    if (!raw || raw.apiVersion !== 1 || !extensionId.test(raw.id) || typeof raw.id !== 'string' ||
        typeof raw.version !== 'string' || !/^\d+\.\d+\.\d+$/.test(raw.version)) throw new Error('扩展接口不兼容或版本无效。')
    if (catalog.has(raw.id)) throw new Error('此扩展已登记，请先移除旧版本。')
    if (raw.access !== 'metadata' || raw.viewer !== 'axes' || !Array.isArray(raw.tensors) ||
        raw.tensors.length===0 || raw.tensors.length>12) throw new Error('首版只接受读取元信息的维度查看扩展。')
    const item = {id:raw.id,version:raw.version, title:extensionLabel(raw.title),
      dataset:extensionLabel(raw.dataset),viewer:raw.viewer,
      tensors:raw.tensors.map(t=>{
        if (!['inputs','outputs'].includes(t?.side) || !Number.isSafeInteger(t.index) || t.index<0 ||
          !Array.isArray(t.axes) || t.axes.length>16) throw new Error('扩展输入输出映射无效。')
        return {side:t.side,index:t.index,axes:t.axes.map(axisDefinition)}
      })}
    catalog.set(item.id,item)
    return item.id
  }
  function lookup(id) {
    if (!catalog.has(id)) throw new Error('扩展未登记。')
    return catalog.get(id)
  }
  function toggle(project,id,on) {
    const item = lookup(id)
    if (!project) throw new Error('请先选择项目。')
    const choices = enabled.get(project) ?? new Set()
    if (on) {
      for (const previous of choices) {
        const other=lookup(previous)
        if (previous!==id && other.tensors.some(x=>item.tensors.some(y=>x.side===y.side && x.index===y.index))) {
          throw new Error(`与已启用的“${other.title}”指向相同张量，请先停用其中一个。`)
        }
      }
      choices.add(id)
    } else choices.delete(id)
    if (choices.size) enabled.set(project,choices); else enabled.delete(project)
  }
  function remove(id) {
    lookup(id)
    for (const project of enabled.keys()) toggle(project,id,false)
    catalog.delete(id)
  }
  function describe(record) {
    // 只给模型根调用的输入与输出贴标签，不解释任何隐藏层。
    const top = record.events.find(e=>e.kind==='enter' && e.parentCallId==null)
    const end = record.events.find(e=>e.callId===top?.callId && e.kind==='exit')
    return Array.from(enabled.get(record.projectId) ?? []).flatMap(id=>{
      const item = lookup(id)
      return item.tensors.map(t=>{
        const tensor = (t.side==='inputs'?top:end)?.[t.side]?.[t.index]
        const matches = tensor && tensor.shape.length===t.axes.length && t.axes.every((a,i)=>tensor.shape[i]===a.size)
        return {id,version:item.version,dataset:item.dataset,side:t.side,index:t.index,
          axes:matches?structuredClone(t.axes):[],available:Boolean(matches)}
      })
    })
  }
  return {register,toggle,remove,describe,list(project){
    return Array.from(catalog.values(),({id,version,title,dataset})=>({id,version,title,dataset,active:!!enabled.get(project)?.has(id)}))
  }}
}
