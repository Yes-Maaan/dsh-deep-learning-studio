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
// Desktop presets can resolve local skills before host registrations. Keep an
// explicit, verifiable route to the same resource without changing the preset.
export const studioAlgorithmSkill = {
  ...algorithmSkill, name: 'dlstudio-algorithm-development',
  description: '工作台随包的 algorithm-development。按实验项目标准 v1 初始化、只读检查或改造项目时使用，尤其适用于同名个人技能优先的会话。',
}
export const graphSkill = bundledSkill('dlstudio-model-graph')
