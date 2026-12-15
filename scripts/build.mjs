// 只拼接本项目内约定的命名导出。遇到非本地依赖或不支持的语法立即失败。
import { readFile, writeFile } from 'node:fs/promises'
import { Script } from 'node:vm'
import { buildAtlas } from './build-atlas.mjs'
const root = new URL('../',import.meta.url)
const read = path => readFile(new URL(path,root),'utf8')
const [manifest,records,extensions,bridge,workbench,entry,baseCss] = await Promise.all([
  'plugin/package.json','plugin/core/records.js','plugin/core/extensions.js','client/bridge.mjs','client/workbench.js','client/entry.js','client/workbench.css'
].map(read))
const components=['formulas','architecture','code','training','workspaces','project','forward-review','forward','experiments','platform','overview']
const shared=await Promise.all(['shape-flow','input-spec','overview'].map(name=>read(`plugin/core/${name}.js`)))
const modules=await Promise.all(['reference','attention','repetition','source-index','trace','project-tabs','conversation','analysis','debug','manual-routes','arrangement','diagram-editor','symbols','failure','recovery','experiment-client',...components].map(async name=>{
  const source=await read(`client/${name}.mjs`)
  return source.replace(/^import \{[^\n]+\} from '(?:\.\/(?:analysis|debug|architecture|attention|repetition|trace|source-index|experiments|experiment-client|project-tabs|manual-routes|arrangement|diagram-editor|forward-review|code|training|symbols|forward|workspaces|failure|recovery)\.mjs|\.\.\/plugin\/core\/(?:input-spec|shape-flow|overview|records)\.js)'\s*$/gm,'')
}))
const css=[baseCss,...await Promise.all(components.map(name=>read(`client/${name}.css`)))].join('\n')
const source = [records,extensions,...shared,...modules,bridge.replace(/^import \{[^\n]+\} from '(?:\.\.\/plugin\/core\/records\.js|\.\/(?:reference|experiments)\.mjs)'\s*$/gm,''),workbench,entry]
  .map(part => part.replace(/^export (?=(?:async )?function |const |class )/gm,'')).join('\n')
if (/^(import|export)\s/m.test(source)) throw new Error('客户端含未处理的模块引用。')
const labels = new Set(['深度学习工作台'])
for (const [_,text] of [workbench,entry,...shared,...modules].join('\n').matchAll(/'([^'\n]{1,120})'/gu)) if (/[\u4E00-\u9FFF]/u.test(text)) labels.add(text)
const output = `// 由 scripts/build.mjs 从项目源码生成，请修改对应源码后重新生成。\nwindow.__ModuleLoader__.load({\n  id:${JSON.stringify(JSON.parse(manifest).name)},\n  factory(require){\n    'use strict'\n${source}\n    return studioClient(require('react'),${JSON.stringify(css)},${JSON.stringify([...labels])})\n  }\n})\n`
new Script(output)
await buildAtlas({check:process.argv.includes('--check')})
const target = new URL('plugin/client.js',root)
if (process.argv.includes('--check')) {
  if (await readFile(target,'utf8') !== output) throw new Error('客户端产物已过期，请重新构建。')
} else await writeFile(target,output)
console.log(`客户端语法通过，${Buffer.byteLength(output)} 字节。`)
