// Intern child signatures bottom up. Each registered path contributes once,
// including descendants that were never entered (e.g. fused projections).
function studioLayerMembers(modules) {
  const paths = new Map()
  for (const m of modules.values()) {
    for (const path of new Set([m.path, ...(m.aliases || [])])) {
      paths.set(path, {path, m, children:new Map()})
    }
  }
  for (const node of paths.values()) {
    if (!node.path) continue
    const dot = node.path.lastIndexOf('.')
    node.parent = paths.get(node.path.substring(0, dot))
    node.parent?.children.set(node.path.slice(dot + 1), node)
  }

  const signatures = new Map(), members = new Map()
  for (const node of [...paths.values()].sort((a,b)=>b.path.length-a.path.length)) {
    const {m, children} = node
    const key = JSON.stringify([m.type, m.source?.file, m.source?.line, m.directParams, m.params,
      m.operator, Array.from(children, ([name, child])=>[name, child.signature])])
    if (!signatures.has(key)) signatures.set(key, signatures.size)
    node.signature = signatures.get(key)

    if (children.size < 2 || !children.has('0')) continue
    const first = children.get('0')
    if (!first.m.type) continue
    const layers = []
    for (let i=0; i<children.size; i++) {
      const layer = children.get(String(i))
      // An alias cannot identify which registered slot was invoked.
      if (!layer || layer.signature !== first.signature || layer.m.aliases?.length > 1) break
      layers.push(layer.m)
    }
    if (layers.length !== children.size) continue
    layers.forEach((layer, index)=>members.set(layer.id, {container:node, index}))
  }
  return members
}

export function studioCounts(record, ix) {
  // Source stacks carry explicit layers/ordinal metadata, never execution counts.
  const members = record.static ? new Map() : studioLayerMembers(ix.modules)
  const totals = new Map(), groups = new Map(), result = new Map()
  for (const event of record.events) {
    if (event.kind !== 'enter') continue
    const call = ix.calls.get(event.callId)
    if (!call?.m || call.m.id !== event.moduleId) continue
    totals.set(call.m.id, (totals.get(call.m.id) || 0) + 1)
    const member = members.get(call.m.id)
    if (!member) continue
    const {container, index} = member
    const parent = ix.calls.get(call.parent)?.m
    // ModuleList often has no forward call. Its owner invokes each layer directly.
    if (!parent || (parent.id !== container.m.id &&
        !(container.m.type === 'ModuleList' && parent.id === container.parent?.m.id))) continue
    if (!groups.has(call.parent)) groups.set(call.parent, new Map())
    const byContainer = groups.get(call.parent)
    if (!byContainer.has(container)) byContainer.set(container, new Map())
    const slots = byContainer.get(container)
    slots.set(index, slots.has(index) ? null : call.id)
  }

  for (const {id, m} of ix.calls.values()) {
    const count = totals.get(m?.id)
    const kind=m?.operator?.kind
    const heads = kind==='MultiheadAttention' || (record.static && /^(?:Shifted)?WindowAttention(?:V2)?$/.test(kind)) ? m.operator.numHeads : 0
    const item = {layers:0, calls:count > 1 ? count : 0,
      heads:Number.isSafeInteger(heads) && heads > 0 ? heads : 0, layerIds:[]}
    for (const [container, slots] of groups.get(id) || []) {
      if (slots.size !== container.children.size || [...slots.values()].includes(null)) continue
      // One badge has room for one unambiguous stack only.
      if (item.layers) {
        item.layers = 0
        item.layerIds = []
        break
      }
      item.layers = slots.size
      item.layerIds = Array.from({length:slots.size}, (_,i)=>slots.get(i))
    }
    result.set(id, item)
  }
  return result
}
