// Export a portable read-only copy of the same source graphs shown in Studio.
// No source text, weights, session data or absolute paths are embedded.
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {writeFile} from 'node:fs/promises'
import {resolve,isAbsolute,relative} from 'node:path'
import assert from 'node:assert/strict'
import {renderStudioAtlas} from '../plugin/host/atlas.js'

const [python,out,...args]=process.argv.slice(2)
if(!python||!isAbsolute(python)||!out?.endsWith('.html')||!args.length)throw Error('用法：node scripts/atlas.mjs <Python 绝对路径> <新文件.html> --project <工程目录> [--entry <入口名称>]')
const sources=[]
for(let n=0;n<args.length;n+=2){
  const value=args[n+1]
  if(!value)throw Error('缺少参数')
  if(args[n]==='--project')sources.push({root:resolve(value),names:[]})
  else if(args[n]==='--entry' && sources.length)sources.at(-1).names.push(value)
  else throw Error('未知参数 '+args[n])
}
const scanner=fileURLToPath(new URL('../plugin/python/studio_static.py',import.meta.url))
const graphs=[]
for(const {root,names} of sources){
  const rel=relative(root,python)
  if(!isAbsolute(rel)&&!/^\.\.[/\\]/.test(rel))throw Error('请使用项目外的 Python')
  const scan=(...extra)=>{
    const text=execFileSync(python,['-I','-B','-S',scanner,'--project',root,...extra],{encoding:'utf8',timeout:30000,maxBuffer:2*1024*1024,windowsHide:true})
    assert.ok(text.startsWith('DLSTUDIO_STATIC_V1 '))
    return JSON.parse(text.slice('DLSTUDIO_STATIC_V1 '.length))
  }
  const {models}=scan()
  if(!models.length)throw Error('没有识别到入口')
  if(!names.length)names.push(models[0].id)
  for(const name of names){
    const entries=models.filter(m=>m.id===name||m.name===name)
    if(entries.length!==1)throw Error('请用唯一入口名或入口 ID。候选项为 '+models.map(m=>`${m.name} (${m.id})`).join('、'))
    const graph=scan('--model',entries[0].id)
    graphs.push(graph)
  }
}
const html=renderStudioAtlas(graphs)
await writeFile(out,html,{flag:'wx'})
for(const graph of graphs)console.log(`${graph.name}  ${graph.nodes.length} 个节点  ${graph.edges.length} 条依赖`)
