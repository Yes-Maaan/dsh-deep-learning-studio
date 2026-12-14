// 选区只存在于当前工作台实例。代码坐标为从 1 开始的 Unicode 字符位置，末端不含。
export function sameCodeSelection(text, selection) {
  if(typeof text!=='string' || !selection || typeof selection.text!=='string' || !selection.text.trim()) return false
  const {startLine,startColumn,endLine,endColumn}=selection
  if(![startLine,startColumn,endLine,endColumn].every(n=>Number.isSafeInteger(n)&&n>0) || startLine>endLine) return false
  const lines=text.split(/(\r\n|\r|\n)/)
  const a=2*(startLine-1), b=2*(endLine-1)
  if(b>=lines.length) return false
  const start=[...lines[a]],end=a===b?start:[...lines[b]]
  if(startColumn>start.length+1||endColumn>end.length+1) return false
  const value=a===b ? start.slice(startColumn-1,endColumn-1).join('') :
    start.slice(startColumn-1).join('')+lines.slice(a+1,b).join('')+end.slice(0,endColumn-1).join('')
  return selection.text===value
}

export function studioCodeReference(record,snippet) {
  if(!snippet?.text?.trim() || !snippet.file || !snippet.sha256 || record.source?.files?.[snippet.file]!==snippet.sha256) return null
  const {startLine,endLine,startColumn,endColumn}=snippet
  const title=`${snippet.file} · ${startLine}:${startColumn}–${endLine}:${endColumn}`
  if(snippet.text.length>15500) return {kind:'code',title,runId:record.runId,projectId:record.projectId,tooLong:true,text:'选区过长，请缩短后再引用。'}
  const fence='`'.repeat(Math.max(3,...Array.from(snippet.text.matchAll(/`+/g),m=>m[0].length+1)))
  return {kind:'code',runId:record.runId,projectId:record.projectId,snippet,title,
    text:`代码选区 · ${title}\n${record.static?'源码分析':'诊断'} ${record.runId.slice(0,12)} · 文件 SHA-256 ${snippet.sha256.slice(0,12)}\n${fence}python\n${snippet.text}\n${fence}`}
}

export function studioModuleReference(record,call,makeSummary) {
  if(!call?.m) return null
  const m=call.m
  const shortName=String(m.type).replace(/[^A-Za-z0-9_]/g,'').slice(0,64)
  const title=`${m.path||m.type} · 调用 #${call.id}`
  // 路径只在本地标题中展示。默认草稿收录标准算子名、调用编号及受控摘要。
  const role = /^(?:Encoder|Decoder|TransformerEncoder|TransformerDecoder|TransformerEncoderLayer|TransformerDecoderLayer)$/.test(shortName) ? shortName : ''
  const descriptor=m.operator?.kind===shortName ? shortName : `${role || '模块'} ${typeof m.id==='number'?m.id:'（自定义）'}`
  return {kind:'module',title,runId:record.runId,projectId:record.projectId,
    text:`模型选区 · ${descriptor} · 第 ${call.occurrence ?? '?'} 次调用\n${makeSummary(record,call.id)}`}
}

export async function appendStudioReference(api,record,reference,current) {
  if(!reference || reference.tooLong || reference.text.length>16000 || !reference.text.trim()) throw new Error('请选取更短的代码片段。')
  const session=api.context().sessionId
  if(!session || typeof api.appendDraft!=='function') throw new Error('请先在右侧连接当前项目会话。')
  await api.verifyReference(record,reference)
  if (session!==api.context().sessionId || current()!==reference) throw new Error('项目、选区或会话已变化，未加入草稿。')
  if (!await api.appendDraft(reference.text)) throw new Error('当前草稿暂不可编辑，请检查会话状态。')
}
