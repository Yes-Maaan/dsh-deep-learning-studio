import { readFileSync,writeFileSync,statSync } from 'node:fs'
import { validateRecord,compare,summary,redactRecord } from '../plugin/core/records.js'

const load = path => {
  const info=statSync(path)
  if (!info.isFile() || info.size>32*1024*1024) throw new Error('需要 32 MiB 以内的诊断记录。')
  return validateRecord(JSON.parse(readFileSync(path,'utf8')))
}
function main([file,action,arg]) {
  if (!file) throw new Error('用法：node scripts/record.mjs <诊断记录> [--call 调用号 | --compare 另一份记录 | --strip 新文件]')
  const record=load(file)
  if(action==='--strip') {
    const clean=redactRecord(record)
    writeFileSync(arg,JSON.stringify(clean),{flag:'wx',mode:0o600})
    console.log('无切片记录已保存。仍包含项目结构、相对路径和统计，仅供本地工作台使用。')
    return
  }
  if(action==='--call') return console.log(summary(record,Number(arg)))
  if(action==='--compare') {
    const result=compare(record,load(arg))
    console.log(result.comparable?'已核对主要对照条件':'部分条件无法核实，不能直接判定科研效果')
    console.log(result.changes.join('\n') || '已检查项未见差异')
    return
  }
  if(action) throw new Error('未知操作。')
  const map=new Map(record.modules.map(m=>[m.id,m]))
  console.log(`运行 ${record.runId} · ${record.status} · 模块 ${map.size} · 事件 ${record.events.length} · 确认依赖 ${record.edges.length} · FX ${record.graph.status}`)
  const enters=record.events.filter(e=>e.kind==='enter')
  for(const e of enters.slice(0,100)) {
    const m=map.get(e.moduleId)
    console.log(`#${e.callId} ${m.path||'根模块'} · ${m.type} · 第 ${e.occurrence} 次`)
  }
  if(enters.length>100) console.log(`另有 ${enters.length-100} 次调用，请在工作台分页查看。`)
  const issue=record.events.find(e=>e.kind==='error'||[...(e.inputs||[]),...(e.outputs||[])].some(t=>t.stats.nan||t.stats.posInf||t.stats.negInf))
  console.log(issue?`首次可见异常 · 事件 ${issue.seq}\n${summary(record,issue.callId)}`:'已观测范围内未发现异常事件。')
  if(record.graph.reason) console.log(record.graph.reason)
  for (const line of record.warnings) console.log(line)
}
try { main(process.argv.slice(2)) } catch (err) { console.error(err.message);process.exitCode=1 }
