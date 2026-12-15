import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

// Only fixed package resources are read. Session projects never supply these paths.
function bundledSkill(name) {
  const file = new URL(`../skills/${name}/SKILL.md`, import.meta.url)
  const source = readFileSync(file, 'utf8').replaceAll('\r\n', '\n')
  const header = /^---\nname: ([\w-]+)\ndescription: ([^\n]+)\n---\n+/.exec(source)
  if (header?.[1] !== name) throw new Error(`随包技能 ${name} 的声明无效。`)
  return {
    name, description: header[2], content: source.slice(header[0].length), source: 'bundled',
    path: fileURLToPath(file), resourceBase: { kind: 'directory', path: fileURLToPath(new URL('.', file)) },
    invocation: { modelInvocable: true, userInvocable: true },
  }
}

export const algorithmSkill = bundledSkill('algorithm-development')
export const graphSkill = bundledSkill('dlstudio-model-graph')
