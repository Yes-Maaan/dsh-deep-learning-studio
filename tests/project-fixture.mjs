import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {realpath} from 'node:fs/promises'
import path from 'node:path'

export const env=Object.fromEntries(Object.entries(process.env).filter(([key])=>!/^GIT_/i.test(key)))
Object.assign(env,{GIT_CONFIG_NOSYSTEM:'1',GIT_CONFIG_GLOBAL:process.platform==='win32'?'NUL':'/dev/null',GIT_TERMINAL_PROMPT:'0'})

// Keep only persisted data across unmounts. Each mount must release its own domain handle.
export function memoryStorage(){
  const data=new Map(),open=new Map()
  return {
    get:name=>open.get(name),
    async open({name,tables}){
      assert.ok(!open.has(name))
      const domain={name,async close(){open.delete(name)},table(table){
        assert.ok(Object.hasOwn(tables,table))
        const key=JSON.stringify([name,table])
        if(!data.has(key))data.set(key,new Map())
        const rows=data.get(key)
        return {get:k=>rows.get(k),entries:()=>rows.entries(),async put(k,v){rows.set(k,structuredClone(v))}}
      }}
      open.set(name,domain)
      return domain
    },
    snapshot:()=>JSON.stringify([...data.values()].map(rows=>[...rows])),
  }
}

export async function gitExecutable(){
  if(process.platform==='win32')return realpath(execFileSync('where.exe',['git.exe'],{encoding:'utf8'}).split(/\r?\n/)[0])
  for(const part of env.PATH.split(path.delimiter)){
    try{return await realpath(path.join(part,'git'))}catch{}
  }
  throw new Error('Git unavailable')
}
