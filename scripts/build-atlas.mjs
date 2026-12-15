import {readFile, writeFile} from 'node:fs/promises'
import {pathToFileURL} from 'node:url'

// Keep the host independent of the client loader and of the checkout.
export async function buildAtlas({check=false}={}) {
  const target=new URL('../plugin/core/atlas-layout.js',import.meta.url)
  const pieces=['// 由 scripts/build-atlas.mjs 从画布源码生成，请修改对应源码后重新生成。']
  pieces.push("import {studioArgumentKind} from './shape-flow.js'")
  for(const [name,end] of [
    ['source-index'],['repetition'],['attention','export function drawStudioAttention('],
    ['architecture','// atlas-layout-end']
  ]) {
    let text=(await readFile(new URL(`../client/${name}.mjs`,import.meta.url),'utf8')).replaceAll('\r\n','\n')
    if(end){
      const index=text.indexOf('\n'+end)
      if(index<0)throw Error(`找不到 ${name} 画布布局分界符`)
      text=text.slice(0,index)
    }
    // The component also imports UI helpers. Only these two pure modules
    // can supply imports to the extracted portion of the layout.
    if(name==='architecture')text=text.replace(/^import \{[^\n]+\} from '\.\/(attention|repetition)\.mjs'$/gm,'')
    text=text.replace(/^export (?=function |const )/gm,'')
    if(/^(import|export)\s|\b(?:React|document|window\.|drawStudioAttention)\b/m.test(text))throw Error(`${name} 包含未处理的画布依赖`)
    pieces.push(text.trim())
  }
  pieces.push('export {studioSourceIndex, studioCounts, architectureLayout, archPort}\n')
  const output=pieces.join('\n\n')
  if(check){
    if((await readFile(target,'utf8')).replaceAll('\r\n','\n')!==output)throw Error('图册布局已过期，请重新构建。')
  }else await writeFile(target,output)
}

if(process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url)await buildAtlas({check:process.argv.includes('--check')})
