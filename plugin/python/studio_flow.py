"""Bounded AST data flow for module graphs. Never import or evaluate model code."""
import ast
from copy import copy
from dataclasses import dataclass, field, replace
from studio_frameworks import CONTAINERS, SEQUENCES


DYNAMIC = '部分前向逻辑依赖运行时条件或动态调用，仅展示可定位的源码依赖。'
UNKNOWN = object()
ATTENTION = ('query', 'key', 'value', 'key_padding_mask', 'need_weights',
             'attn_mask', 'average_attn_weights', 'is_causal')
TENSOR_METHODS = frozenset('reshape view flatten permute transpose movedim moveaxis contiguous clone detach squeeze unsqueeze '
                           'expand repeat chunk split unbind mean sum max min softmax relu sigmoid tanh '
                           'float double half to type_as masked_fill matmul bmm'.split())
TENSOR_FUNCTIONS = TENSOR_METHODS | {'cat', 'concat', 'stack', 'add', 'mul', 'sub', 'div', 'gelu', 'dropout', 'linear'}


def dotted(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return dotted(expr.value) + '.' + expr.attr
    return ''


def patch_pad(graph, file, fn):
    """Prove pad-to-even followed by four complementary NHWC slices and cat."""
    if len(fn.args.args) != 1 or len(fn.body) != 8 or not isinstance(fn.body[-1], ast.Return):
        return False
    if not all(isinstance(s, ast.Assign) and len(s.targets) == 1 for s in fn.body[:-1]):
        return False
    # This small primitive should not expand the scan budget on arbitrary
    # eight-statement helpers (large literals, long expressions or deep trees).
    for i, part in enumerate(ast.walk(fn)):
        graph.step()
        if i >= 256 or isinstance(part, ast.Constant) and not (part.value is Ellipsis or type(part.value) is int and abs(part.value) <= 16):
            return False
        if isinstance(part, ast.Name) and len(part.id) > 128:
            return False
    project = graph.project
    shape, padding, *slices, join, result = fn.body
    names, source = shape.targets[0], fn.args.args[0].arg
    if not isinstance(names, ast.Tuple) or len(names.elts) != 3 or not all(isinstance(a, ast.Name) for a in names.elts):
        return False
    h, w, _ = (a.id for a in names.elts)
    if len({h, w, source, names.elts[-1].id}) != 4 or len(source) > 128:
        return False
    def matches(expr, template):
        return ast.dump(expr) == ast.dump(ast.parse(template, mode='eval').body)
    def torch_call(expr, symbol):
        return (isinstance(expr, ast.Call) and len(expr.args) == 2 and not expr.keywords
                and project.symbol(file, expr.func) == symbol and dotted(expr.func).partition('.')[0] in project.names[file])
    if (not matches(shape.value, f'{source}.shape[-3:]') or not torch_call(padding.value, 'torch.nn.functional.pad')
            or dotted(padding.value.args[0]) != source or not matches(padding.value.args[1], f'(0,0,0,{w}%2,0,{h}%2)')
            or not torch_call(join.value, 'torch.cat') or not matches(join.value.args[1], '-1')
            or not isinstance(join.targets[0], ast.Name) or dotted(result.value) != dotted(join.targets[0])
            or not isinstance(join.value.args[0], (ast.Tuple, ast.List))):
        return False
    base = dotted(padding.targets[0])
    if not base.isidentifier():
        return False
    parts = {dotted(s.targets[0]) for s in slices}
    args = join.value.args[0].elts
    return (len(parts) == len(args) == 4 and '' not in parts and base not in parts
            and {dotted(a) for a in args} == parts and all(any(matches(s.value, f'{base}[..., {i}::2, {j}::2, :]')
            for s in slices) for i in (0, 1) for j in (0, 1)))


@dataclass(frozen=True)
class Value:
    # Negative IDs denote forward inputs. True means a possible source only.
    refs: dict
    parts: tuple = ()
    label: str = ''
    weight: int = 0
    # Precise origins are separate from legacy node-level dependencies. Unknown
    # operations may keep the latter but must break the former.
    ports: dict = field(default_factory=dict)
    modified: bool = False
    packed: bool = False
    transforms: tuple = ()
    axis: tuple = ()  # (origin, rank, position) from an exact shape unpack
    refold: tuple = ()  # recoverable only by flattening the same pair again
    # Precision added after the base graph was introduced. Keep these routes
    # out of the original signature and bridge indices used by saved drawings.
    details: tuple = ()
    # A broadcast can be followed by a layout change before its *single*
    # result enters a block. Preserve that order apart from the old ports.
    joined: tuple = ()
    sum_only: bool = False
    # Identity is shared only by reads of the same local assignment. A fresh
    # evaluation at the same source line (e.g. in a loop) gets a new object.
    assignment: dict = None


EMPTY = Value({})


def combined(values, known=True):
    refs, ports = {}, {}
    for value in values:
        for key, possible in value.refs.items():
            refs[key] = refs.get(key, True) and possible
        if known:
            for key, possible in value.ports.items():
                ports[key] = ports.get(key, True) and possible
    return Value(refs, ports=ports, modified=True)


def sequence(values):
    parts = tuple(values)
    return replace(combined(parts), parts=parts, packed=True)


def alternatives(a, b):
    if a is b:
        return a
    refs = {key: a.refs.get(key, True) or b.refs.get(key, True) for key in a.refs.keys() | b.refs.keys()}
    ports = {key: a.ports.get(key, True) or b.ports.get(key, True) for key in a.ports.keys() | b.ports.keys()}
    return Value(refs, label=a.label or b.label, weight=a.weight if a.weight == b.weight else 0,
                 ports=ports, modified=a.modified or b.modified, packed=a.packed or b.packed)


class Forward:
    """Propagate origins through local bindings and project each use onto sibling nodes."""
    def __init__(self, graph, node, file, env, aliases, methods=None):
        self.graph, self.node, self.file = graph, node, file
        self.env, self.aliases, self.methods = env.copy(), {}, methods or {}
        self.attributes = aliases.copy()
        self.prefix = node['path'] + '.' if node['path'] else ''
        self.refs, self.functions, self.returns = {}, {}, []
        self.conditional = False
        self.when = None
        self.stack = ()
        self.calls = {}  # Shared by forks and helpers. Never reuse a call on another branch.

    def warn(self):
        self.graph.project.warn(DYNAMIC)

    def location(self, expr):
        return {'file': self.file, 'line': expr.lineno}

    def fork(self, conditional=False):
        self.graph.step(1 + len(self.env) + len(self.refs) + len(self.aliases) + len(self.functions))
        other = copy(self)
        other.conditional |= conditional
        other.env, other.aliases = self.env.copy(), self.aliases.copy()
        other.refs, other.functions = self.refs.copy(), self.functions.copy()
        return other

    def integer(self, expr):
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            n = self.integer(expr.operand)
            return -n if n is not None else None
        if isinstance(expr, ast.Call) and dotted(expr.func) == 'len' and len(expr.args) == 1:
            container = self.lookup(expr.args[0])
            if container and container['id'] not in self.graph.incomplete and container['type'] in CONTAINERS:
                return len(self.children(container))
        value = expr.value if isinstance(expr, ast.Constant) else self.env.get(dotted(expr))
        return value if type(value) is int and abs(value) <= 2**31 else None

    def children(self, container):
        self.graph.step(1 + len(self.graph.nodes) // 16)
        return [n for n in self.graph.nodes if n['parent'] == container['id']]

    def lookup(self, expr):
        if isinstance(expr, ast.Subscript):
            base, index = self.lookup(expr.value), self.integer(expr.slice)
            if base and base['type']=='ModuleDict' and isinstance(expr.slice,ast.Constant) and isinstance(expr.slice.value,str):
                return self.graph.paths.get(f"{base['path']}.{expr.slice.value}")
            if base and index is not None:
                if index < 0:
                    index += len(self.children(base))
                return self.graph.paths.get(f"{base['path']}.{index}")
        name = dotted(expr)
        if name.startswith('self.'):
            name = name[5:]
            return self.graph.paths.get(self.prefix + self.attributes.get(name, name))
        if name in self.aliases and name not in self.refs:
            return self.graph.paths.get(self.prefix + self.aliases[name])
        return None

    def site(self, node, expr, functional=False):
        field = 'functionalSite' if functional else 'conditionalSite' if self.conditional else 'site'
        if not node.get(field):
            node[field] = self.location(expr)
        if not self.conditional:
            node.pop('conditional', None)
        elif not node.get('site'):
            node['conditional'] = True

    def call_site(self, node, expr):
        sites = node.setdefault('derivedPorts', {}).setdefault('callSites', [])
        loc = self.location(expr)
        if len(sites) < 32 and loc not in sites:
            sites.append(loc)

    def port(self, owner, field, index, child, possible):
        # Conditional references are a subset, keeping the legacy pair format intact.
        point = [index, child]
        flags = 'conditional' + field[0].upper() + field[1:]
        if point not in owner.get(field, ()):
            self.graph.port(owner, field, index, child)
            if possible and point in owner.get(field, ()):
                owner.setdefault(flags, []).append(point)
        elif not possible and point in owner.get(flags, ()):
            owner[flags].remove(point)

    def lineage(self, key):
        result = []
        while key and key > 0 and key != self.node['id']:
            self.graph.step()
            result.append(key)
            key = self.graph.nodes[key - 1]['parent']
        return result

    def route(self, source, dest, possible, index=0, label=''):
        # Pop the common ancestry. Each remaining container boundary gets a port,
        # and the only graph edge is between children of the common ancestor.
        left, right = self.lineage(source), self.lineage(dest)
        while left and right and left[-1] == right[-1]:
            left.pop()
            right.pop()
        if left and right:
            self.graph.connect(left[-1], right[-1], conditional=possible)
        elif source < 0 and right:
            self.port(self.node, 'inRefs', -source - 1, right[-1], possible)
        elif not dest and left:
            self.port(self.node, 'outRefs', index, left[-1], possible)
        for chain, incoming in ((left, False), (right, True)):
            for child, parent in zip(chain, chain[1:]):
                owner = self.graph.nodes[parent - 1]
                if owner['type'] not in CONTAINERS:
                    continue
                slot = index if incoming else 0
                names = owner.setdefault('inputs' if incoming else 'outputs', [])
                while len(names) <= slot and len(names) < 512:
                    names.append(f'input[{len(names)}]' if incoming else 'output')
                if slot < len(names):
                    if incoming and label and names[slot].startswith('input['):
                        names[slot] = label
                    self.port(owner, 'inRefs' if incoming else 'outRefs', slot, child, possible)

    def transfer(self, value, dest, conditional):
        for origin, possible in value.ports.items():
            self.cross(origin, dest, conditional or possible, value.modified, value.label, value.transforms)
        chain = value.joined or value.transforms
        if (chain and chain[0]['kind'] == 'Broadcast' and not conditional and not self.when
                and not any(value.ports.values()) and len(value.ports) == chain[0].get('count', 2)):
            if value.sum_only:
                chain = (dict(chain[0], operation='add'), *chain[1:])
            self.joint_port(value, dest, chain)
        for origin, possible, chain in value.details:
            self.detail_route(origin, dest, conditional or possible, chain)

    def joint_port(self, value, dest, chain):
        child = self.graph.nodes[dest[0]-1]
        if dest[2] or not child['parent'] or any(origin[2] for origin in value.ports):
            return
        owner = self.graph.nodes[child['parent']-1]
        if owner is self.node:
            # Plain modules need the additional transform but already use one slot.
            if value.joined:
                self.graph.joined.append((owner, child, dest[1], tuple(value.ports), None, chain))
            return
        if (owner['parent'] != self.node['id'] or owner['type'] != 'ModuleList'
                or owner['id'] in self.graph.incomplete):
            return
        mapping = self.graph.bridges.get((owner['id'], 'inputs'), {})
        slots = tuple(mapping.get((source, value.modified, str(value.transforms))) for source in value.ports)
        if None not in slots and len(set(slots)) == len(slots):
            self.graph.joined.append((self.node, owner, dest[1], tuple(value.ports), slots, chain))

    def detail_route(self, origin, dest, conditional, chain):
        """Retain the exact argument slot across an activation and a layer loop."""
        if origin[2] or dest[2] or max(origin[1], dest[1]) >= 512:
            return
        origin_id, dest_id = origin[0], dest[0]
        src, dst = self.graph.nodes[origin_id-1], self.graph.nodes[dest_id-1]
        def boundary(n):
            if n is self.node or n['parent'] == self.node['id']:
                return n
            if n['parent']:
                owner = self.graph.nodes[n['parent']-1]
                if (owner['parent'] == self.node['id'] and owner['type'] == 'ModuleList'
                        and owner['id'] not in self.graph.incomplete):
                    return owner
        a, b = boundary(src), boundary(dst)
        if not a or not b or (a is b and a is not self.node):
            return
        if a is not src and ([0, origin_id] not in a.get('outRefs', ()) or origin[1] != 0):
            return
        if b is not dst and [dest[1], dest_id] not in b.get('inRefs', ()):
            return
        def add(owner, source, port, target, slot, changed=False):
            edges = owner.setdefault('derivedPorts', {}).setdefault('edges', [])
            edge = dict(fromPort=port, fromCall=0, to=target['id'], toPort=slot, toCall=0,
                        conditional=conditional, modified=changed, **{'from': source['id']})
            if changed and chain:
                edge['transforms'] = list(chain)
            if changed and self.when and owner is self.node:
                edge['when'] = dict(port=self.when[0], isNone=self.when[1])
            if len(edges)<512 and edge not in edges and edge not in owner.get('portEdges', ()):
                edges.append(edge)
        if a is not src:
            add(a, src, origin[1], a, 0)
        if b is not dst:
            add(b, b, dest[1], dst, dest[1])
        add(self.node, a, origin[1], b, dest[1], True)

    def cross(self, origin, dest, possible, modified, label, transforms):
        left, right = self.lineage(origin[0]), self.lineage(dest[0])
        owner = self.node
        while len(left) > 1 and len(right) > 1 and left[-1] == right[-1]:
            owner = self.graph.nodes[left.pop() - 1]
            right.pop()
        # Only cross indexed collection boundaries. A custom module's own
        # forward, or a Sequential's implicit chain, has a separate call scope.
        boundaries = left[1:] + right[1:]
        if owner is not self.node:
            boundaries.append(owner['id'])
        for key in boundaries:
            if key in self.graph.incomplete or self.graph.nodes[key - 1]['type'] not in CONTAINERS - SEQUENCES:
                return
        source = origin
        for key in left[1:]:
            parent = self.graph.nodes[key - 1]
            # The consumer can read only the second tuple item, or read the
            # two in reverse order. Its first use is not the tuple's slot 0.
            slot = source[1] if self.graph.tuple_outputs.get(source[0], 0) > source[1] else 0
            output = self.graph.bridge(parent, 'outputs', source, slot, '')
            if output is None:
                return
            self.graph.transfer(parent, source, output, possible)
            source = output
        target = dest
        for key in right[1:]:
            parent = self.graph.nodes[key - 1]
            entry = self.graph.bridge(parent, 'inputs', (origin, modified, str(transforms)), dest[1], label)
            if entry is None:
                return
            self.graph.transfer(parent, entry, target, possible)
            target = entry
        self.graph.transfer(owner, source, target, possible, modified, transforms,
                            self.when if owner is self.node else None)

    def invoke(self, dest, expr, args, functional=False):
        self.site(dest, expr, functional)
        self.call_site(dest, expr)
        key = dest['id']
        parent = self.graph.nodes[dest['parent'] - 1] if dest['parent'] else None
        collection = parent and parent is not self.node and parent['type'] in CONTAINERS - SEQUENCES
        if collection:
            self.call_site(parent, expr)
        call = self.calls.get(key, 0)
        self.calls[key] = call + 1
        attention = dest['type'] == 'MultiheadAttention' and 'portEdges' not in dest and not dest.get('framework')
        names = ATTENTION if attention else dest.get('inputs', ('input',))
        positional = len(expr.args) if not functional else 1
        dynamic = any(isinstance(x, ast.Starred) for x in expr.args) or any(not kw.arg for kw in expr.keywords)
        signature = self.graph.forwards.get(key)
        if signature:
            formal = signature[0][1].args
            dynamic |= positional > len(formal.posonlyargs) + len(formal.args) - 1
        bound = {}
        for i, arg in enumerate(args):
            keyword = expr.keywords[i - positional].arg if i >= positional else None
            slot = names.index(keyword) if not dynamic and keyword in names else i
            for source, possible in arg.refs.items():
                self.route(source, key, possible or self.conditional, slot, arg.label)
            if dynamic or (i >= positional and keyword not in names):
                continue
            if signature and not functional and slot < len(names):
                operand = expr.args[i] if i < positional else expr.keywords[i-positional].value
                bound[slot] = (arg, operand)
            self.transfer(arg, (key, slot, call), self.conditional)
        if signature and not functional:
            # A shared module can be called with different roles. Its first
            # invocation must not determine a binding for the entire card.
            eligible = (key not in self.graph.call_bindings and not dynamic and len(bound) == len(args)
                        and 0 < len(names) <= 64 and not self.conditional)
            self.graph.call_bindings[key] = (self.node, expr, bound) if eligible else None
        label = dest['path'][len(self.prefix):]

        def output(port):
            return Value({key: self.conditional}, label=label, ports={(key, port, call): self.conditional})

        count = 2 if attention else self.graph.tuple_outputs.get(key, 0)
        if count:
            self.graph.step(count)
            parts = [output(i) for i in range(count)]
            if attention:
                weights = expr.args[4] if len(expr.args) > 4 else next(
                    (kw.value for kw in expr.keywords if kw.arg == 'need_weights'), None)
                if weights is not None and self.truth(weights) is False:
                    parts[1] = replace(parts[1], ports={})
            return replace(sequence(parts), label=label)
        return output(0)

    def helper(self, file, fn, expr, args, method=False, local=False):
        if fn in self.stack or len(self.stack) >= 16:
            self.warn()
            return EMPTY
        child = self.fork()
        child.file, child.stack, child.returns = file, self.stack + (fn,), []
        self.graph.used.add(file)
        if not local:
            child.refs, child.functions, child.aliases = {}, {}, {}
            child.env = {k: v for k, v in self.env.items() if k.startswith('self.')}
        params = (fn.args.posonlyargs + fn.args.args)[int(method):]
        bindings = {p.arg: (src, v) for p, src, v in zip(params, expr.args, args)}
        bindings.update((kw.arg, (kw.value, v)) for kw, v in zip(expr.keywords, args[len(expr.args):]) if kw.arg)
        for p in params + fn.args.kwonlyargs:
            src, value = bindings.get(p.arg, (None, EMPTY))
            module = self.lookup(src)
            child.bind(ast.Name(id=p.arg), value)
            if module:
                child.refs.pop(p.arg)
                child.aliases[p.arg] = module['path'][len(self.prefix):]
        child.block(fn.body)
        return child.result()

    def input_port(self, value):
        if not value.modified and len(value.ports) == 1:
            owner, port, call = next(iter(value.ports))
            if owner == self.node['id'] and not call:
                return port

    def reshape_axes(self, data, args):
        """Prove [B,T,E,H,W] -> [B,T*E,H,W] from variable identities, not names."""
        if len(args) != 4 or len(data.ports) != 1:
            return (), ()
        origin = next(iter(data.ports))
        def axis(expr, pos):
            return self.refs.get(dotted(expr), EMPTY).axis == (origin, 5, pos)
        pair = args[1]
        if (not data.modified and isinstance(pair, ast.BinOp) and isinstance(pair.op, ast.Mult)
                and all(axis(a, i) for i, a in enumerate((args[0], pair.left, pair.right, *args[2:])))):
            return ({'kind': 'Flatten', 'startDim': 1, 'endDim': 2},), ()
        # After sampling, the spatial axes come from the grid. A following
        # flatten(1,2) cancels this exact split. Other consumers stay unknown.
        tail = args[-1]
        if (len(data.transforms) == 2 and data.transforms[0] == dict(kind='Flatten', startDim=1, endDim=2)
                and data.transforms[1]['kind'] == 'GridSample' and all(axis(a, i) for i, a in enumerate(args[:3]))
                and isinstance(tail, ast.Starred) and isinstance(tail.value, ast.Subscript)):
            shape, span = tail.value.value, tail.value.slice
            if (isinstance(shape, ast.Attribute) and shape.attr == 'shape' and isinstance(span, ast.Slice)
                    and self.integer(span.lower) == 1 and self.integer(span.upper) == 3 and span.step is None
                    and self.input_port(self.refs.get(dotted(shape.value), EMPTY)) == data.transforms[1]['gridPort']):
                return (), data.transforms
        return (), ()

    def transforms(self, data, op, expr, offset=0):
        """Only a complete, single-source chain supports shape propagation."""
        if data.refold and op == 'flatten' and not expr.keywords and [self.integer(a) for a in expr.args[offset:]] == [1, 2]:
            return data.refold
        if data.modified and not data.transforms or len(data.transforms) >= 8 or len(data.ports) != 1:
            return ()
        args = expr.args[offset:]
        if op in ('clone', 'detach', 'contiguous', 'relu', 'sigmoid', 'tanh', 'gelu', 'dropout', 'softmax', 'to', 'float', 'double', 'half', 'type_as'):
            return (*data.transforms, {'kind': 'Identity'})
        if expr.keywords:
            return ()
        if len(args) == 1 and isinstance(args[0], (ast.List, ast.Tuple)):
            args = args[0].elts
        if len(args) > 12:
            return ()
        dims = [self.integer(a) for a in args]
        if None in dims:
            return ()
        if op == 'permute' and dims and sorted(dims) == list(range(len(dims))):
            step = dict(kind='Permute', dims=dims)
        elif op == 'transpose' and len(dims) == 2:
            step = dict(kind='Transpose', dims=dims)
        elif op in ('movedim', 'moveaxis') and len(dims) == 2:
            step = dict(kind='Movedim', dims=dims)
        elif op in ('view', 'reshape') and dims and dims.count(-1) <= 1 and all(d == -1 or d > 0 for d in dims):
            step = dict(kind='Reshape', dims=dims)
        elif op == 'flatten' and len(dims) <= 2:
            step = dict(kind='Flatten', startDim=dims[0] if dims else 0, endDim=dims[1] if len(dims) > 1 else -1)
        elif op in ('squeeze', 'unsqueeze') and len(dims) == 1:
            step = dict(kind=op.capitalize(), dim=dims[0])
        else:
            return ()
        return (*data.transforms, step)

    def call(self, expr):
        func, name = expr.func, dotted(expr.func)
        dest = self.lookup(func)
        args = [self.value(a) for a in expr.args] + [self.value(kw.value) for kw in expr.keywords]
        if dest:
            return self.invoke(dest, expr, args)
        if isinstance(func,ast.Attribute) and func.attr=='append' and isinstance(func.value,ast.Name) and len(args)==1:
            key=func.value.id
            previous=self.refs.get(key)
            if previous is not None:
                self.graph.step(len(previous.parts)+len(previous.refs))
                self.refs[key] = sequence((*previous.parts, args[0])) if previous.packed else combined((previous, args[0]), known=False)
                return EMPTY
        if isinstance(func, ast.Attribute) and self.stack and func.attr == self.stack[-1].name and isinstance(func.value, ast.Call) and dotted(func.value.func) == 'super':
            parent = self.graph.super_forward(self.node, self.file, self.stack[-1])
            if parent:
                return self.helper(*parent, expr, args, method=True)
            self.warn()
        if name.startswith('self.'):
            if name[5:] in self.methods:
                return self.helper(self.file, self.methods[name[5:]], expr, args, method=True)
            self.warn()
        if isinstance(func, ast.Name) and name not in self.refs:
            if name in self.functions:
                return self.helper(self.file, self.functions[name], expr, args, local=True)
            fn = self.graph.project.defs.get((self.file, name))
            if isinstance(fn, ast.FunctionDef):
                if (len(args) == 1 and len(expr.args) == 1 and not args[0].modified and len(args[0].ports) == 1
                        and patch_pad(self.graph, self.file, fn)):
                    return replace(args[0], modified=True, transforms=({'kind': 'PatchMergingPad'},))
                return self.helper(self.file, fn, expr, args)
        if self.graph.project.symbol(self.file, func) == 'torch.nn.functional.linear':
            kwargs = {k.arg: arg for k, arg in zip(expr.keywords, args[len(expr.args):])}
            data = args[0] if expr.args else kwargs.get('input', EMPTY)
            weight = args[1] if len(expr.args) >= 2 else kwargs.get('weight', EMPTY)
            if weight.weight:
                owner = self.graph.nodes[weight.weight - 1]
                if owner['type'] == 'Linear':
                    return self.invoke(owner, expr, [data], functional=True)
        # A method call also consumes its receiver, e.g. self.norm(x).permute(...).
        receiver = self.value(func.value if isinstance(func, ast.Attribute) else func)
        if isinstance(func, ast.Attribute) and func.attr in ('size', 'numel', 'dim', 'stride'):
            return EMPTY
        if isinstance(func, ast.Attribute) and func.attr in ('new_zeros', 'new_ones', 'new_empty', 'new_full'):
            return combined(args, known=False)
        result = combined([receiver, *args], known=False)
        if (isinstance(func, ast.Attribute) and func.attr in ('view', 'reshape', 'contiguous')
                and receiver.details and not expr.keywords):
            # Unresolved sizes keep the dependency, never the old dimensions.
            dims = [self.integer(arg) for arg in expr.args]
            reshape = func.attr != 'contiguous'
            valid = reshape and 0 < len(dims) <= 12 and dims.count(-1) <= 1 and all(
                v is not None and (v > 0 or v == -1) for v in dims)
            extra = ({'kind':'Reshape', 'dims':dims},) if valid else ()
            return replace(result, details=tuple((source, possible, steps + extra
                if steps and len(steps) < 8 and (valid or not reshape) else ())
                for source, possible, steps in receiver.details))
        if (self.graph.project.symbol(self.file, func) == 'torch.nn.functional.grid_sample'
                and name.partition('.')[0] in self.graph.project.names[self.file]
                and name.partition('.')[0] not in self.refs and len(expr.args) >= 2):
            data, grid = args[:2]
            port = self.input_port(grid)
            if port is not None and len(data.ports) == 1 and (not data.modified or data.transforms) and len(data.transforms) < 8:
                return replace(result, ports=data.ports, transforms=(*data.transforms, dict(kind='GridSample', gridPort=port)))
        if isinstance(func, ast.Attribute) and func.attr in TENSOR_METHODS and receiver.ports:
            # Reshape sizes, dtype templates and similar metadata aren't tensor inputs.
            data = [receiver, *args] if func.attr in ('masked_fill', 'matmul', 'bmm') else [receiver]
            joint = receiver.joined or receiver.transforms
            if (joint and joint[0]['kind'] == 'Broadcast' and len(joint) < 8
                    and func.attr in ('permute', 'transpose', 'movedim', 'moveaxis', 'contiguous')):
                one = replace(receiver, ports={next(iter(receiver.ports)): False}, modified=False, transforms=())
                tail = self.transforms(one, func.attr, expr)
                if tail:
                    return replace(result, ports=receiver.ports, joined=(*joint, *tail), sum_only=receiver.sum_only)
            if func.attr in ('view', 'reshape') and not expr.keywords:
                chain, refold = self.reshape_axes(receiver, expr.args)
                if chain or refold:
                    return replace(result, ports=receiver.ports, transforms=chain, refold=refold)
            return replace(result, ports=combined(data).ports, transforms=self.transforms(receiver, func.attr, expr))
        namespace, _, op = self.graph.project.symbol(self.file, func).rpartition('.')
        root = name.partition('.')[0]
        if (root in self.graph.project.names[self.file] and root not in self.refs
                and namespace == 'torch.nn.functional' and op == 'silu' and len(expr.args) == 1
                and all(kw.arg == 'inplace' for kw in expr.keywords) and 0 < len(args[0].ports) <= 8):
            data = args[0]
            chain = data.transforms if data.modified else ({'kind':'Identity'},)
            return replace(result, details=tuple((port, possible, chain) for port, possible in data.ports.items()))
        if (root in self.graph.project.names[self.file] and root not in self.refs
                and namespace in ('torch', 'torch.nn.functional') and op in TENSOR_FUNCTIONS):
            fields = ('input',)
            if op in ('cat', 'concat', 'stack'):
                fields = ('tensors',)
            elif op in ('matmul', 'add', 'mul', 'sub', 'div'):
                fields = ('input', 'other')
            elif op == 'bmm':
                fields = ('input', 'mat2')
            elif op == 'linear':
                fields = ('input', 'weight', 'bias')
            data = args[:min(len(fields), len(expr.args))]
            data.extend(v for kw, v in zip(expr.keywords, args[len(expr.args):]) if kw.arg in fields)
            chain = self.transforms(data[0], op, expr, 1) if len(data) == 1 and expr.args else ()
            return replace(result, ports=combined(data).ports, transforms=chain)
        return result

    def value(self, expr):
        self.graph.step()
        if expr is None:
            return EMPTY
        if isinstance(expr, ast.Name):
            ref = self.refs.get(expr.id, EMPTY)
            self.graph.step(len(ref.ports))
            return replace(ref, label=expr.id)
        if isinstance(expr, ast.Attribute):
            if expr.attr == 'weight':
                owner = self.lookup(expr.value)
                if owner:
                    return Value({}, weight=owner['id'])
            result = self.value(expr.value)
            if expr.attr in ('shape', 'dtype', 'device', 'ndim'):
                return EMPTY
            return Value(result.refs)
        if isinstance(expr, (ast.Tuple, ast.List)):
            return sequence(self.value(x) for x in expr.elts)
        if isinstance(expr, ast.Subscript):
            base = self.value(expr.value)
            index = self.integer(expr.slice)
            if base.parts and index is not None and -len(base.parts) <= index < len(base.parts):
                return base.parts[index]
            index_value = self.value(expr.slice)
            return Value(combined((base, index_value)).refs, ports={} if base.packed else base.ports, modified=True)
        if isinstance(expr, ast.Call):
            return self.call(expr)
        if isinstance(expr, ast.IfExp):
            self.value(expr.test)
            choice = self.truth(expr.test)
            if choice is not UNKNOWN:
                return self.value(expr.body if choice else expr.orelse)
            self.warn()
            return self.merge(self.fork(True).value(expr.body), self.fork(True).value(expr.orelse))
        if isinstance(expr, ast.BoolOp):
            values = [self.value(expr.values[0]), *(self.fork(True).value(x) for x in expr.values[1:])]
            result = combined(values)
            return replace(result, ports=dict.fromkeys(result.ports, True))
        if isinstance(expr, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.warn()
            return EMPTY
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)):
            sides = self.value(expr.left), self.value(expr.right)
            result = combined(sides)
            count = len(result.ports)
            if 2 <= count <= 8 and all((not side.modified and len(side.ports) == 1) or
                    (len(side.transforms) == 1 and side.transforms[0]['kind'] == 'Broadcast') for side in sides):
                summing = isinstance(expr.op, ast.Add) and all(not v.modified or v.sum_only for v in sides)
                return replace(result, transforms=({'kind': 'Broadcast', **({'count': count} if count > 2 else {})},), sum_only=summing)
            return result
        return combined((self.value(part) for part in ast.iter_child_nodes(expr) if not isinstance(part, ast.expr_context)),
                        known=isinstance(expr, (ast.BinOp, ast.UnaryOp, ast.Compare)))

    def merge(self, a, b):
        self.graph.step(1 + len(a.ports) + len(b.ports))
        if a is b:
            return a
        if a.parts and len(a.parts) == len(b.parts):
            return sequence(self.merge(x, y) for x, y in zip(a.parts, b.parts))
        return alternatives(a, b)

    def truth(self, expr):
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            v = self.truth(expr.operand)
            return UNKNOWN if v is UNKNOWN else not v
        if (isinstance(expr,ast.Compare) and len(expr.ops)==1 and isinstance(expr.ops[0],(ast.Is,ast.IsNot))
                and isinstance(expr.comparators[0],ast.Constant) and expr.comparators[0].value is None):
            key=dotted(expr.left)
            if self.lookup(expr.left): return isinstance(expr.ops[0],ast.IsNot)
            if key in self.env and self.env[key] is None: return isinstance(expr.ops[0],ast.Is)
        v = expr.value if isinstance(expr, ast.Constant) else self.env.get(dotted(expr), UNKNOWN)
        return bool(v) if v is None or type(v) in (bool, int) else UNKNOWN

    def bind(self, target, value, expr=None):
        self.graph.step()
        if isinstance(target, (ast.Tuple, ast.List)):
            if (isinstance(expr, ast.Attribute) and expr.attr == 'shape' and len(target.elts) <= 16
                    and all(isinstance(t, ast.Name) for t in target.elts)):
                origin = self.refs.get(dotted(expr.value), EMPTY)
                if self.input_port(origin) is not None:
                    for i, item in enumerate(target.elts):
                        self.bind(item, Value({}, axis=(next(iter(origin.ports)), len(target.elts), i)))
                    return
            exact = len(value.parts) == len(target.elts)
            for i, item in enumerate(target.elts):
                source = expr.elts[i] if exact and isinstance(expr, (ast.Tuple, ast.List)) else None
                self.bind(item, value.parts[i] if exact else Value(value.refs), source)
        elif isinstance(target, ast.Starred):
            self.bind(target.value, value)
        elif isinstance(target, ast.Name):
            key = target.id
            module = self.lookup(expr)
            n = self.integer(expr)
            if (expr is not None and hasattr(expr, 'lineno') and not value.ports and not value.details
                    and not isinstance(expr, (ast.Name, ast.Constant, ast.IfExp, ast.BoolOp))):
                value = replace(value, assignment=self.location(expr))
            self.refs[key] = value
            self.env.pop(key, None)
            self.functions.pop(key, None)
            self.aliases.pop(key, None)
            if module:
                self.aliases[key] = module['path'][len(self.prefix):]
                self.refs.pop(key)
            elif n is not None:
                self.env[key] = n
            elif isinstance(expr, ast.Constant) and type(expr.value) is bool:
                self.env[key] = expr.value

    def validation(self, body):
        for stmt in body:
            self.graph.step()
            if isinstance(stmt, ast.If):
                if not self.validation(stmt.body) or not self.validation(stmt.orelse):
                    return False
            elif not isinstance(stmt, (ast.Raise, ast.Pass, ast.Assert)):
                return False
        return True

    def condition(self, stmt):
        if self.validation(stmt.body) and self.validation(stmt.orelse):
            return True
        self.value(stmt.test)
        choice = self.truth(stmt.test)
        if choice is not UNKNOWN:
            return self.block(stmt.body if choice else stmt.orelse)
        self.warn()
        a, b = self.fork(True), self.fork(True)
        test = stmt.test
        if (self.when is None and isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], (ast.Is, ast.IsNot)) and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None):
            port = self.input_port(self.refs.get(dotted(test.left), EMPTY))
            if port is not None:
                a.when = (port, isinstance(test.ops[0], ast.Is))
                b.when = (port, not a.when[1])
        left, right = a.block(stmt.body), b.block(stmt.orelse)
        if left and right:
            self.refs = {k: self.merge(a.refs.get(k, EMPTY), b.refs.get(k, EMPTY)) for k in a.refs.keys() | b.refs.keys()}
            for key in ('env', 'aliases', 'functions'):
                first, second = getattr(a, key), getattr(b, key)
                setattr(self, key, {k: v for k, v in first.items() if second.get(k, UNKNOWN) is v})
        elif left or right:
            survivor = a if left else b
            self.refs, self.env = survivor.refs, survivor.env
            self.functions, self.aliases = survivor.functions, survivor.aliases
            self.when = survivor.when
            self.conditional = True
        return left or right

    def loop(self, stmt):
        it, target = stmt.iter, stmt.target
        counter = None
        if isinstance(it, ast.Call) and dotted(it.func) == 'enumerate' and len(it.args) == 1 and not it.keywords and isinstance(target, (ast.List, ast.Tuple)) and len(target.elts) == 2:
            counter, target = target.elts
            it = it.args[0]
        container = self.lookup(it)
        if (isinstance(it,ast.Call) and isinstance(it.func,ast.Attribute) and it.func.attr in ('items','values')
                and not it.args and not it.keywords and not counter):
            base = it.func.value
            if dotted(base)=='self':
                parent=self.node
                if not self.node.get('moduleDictionary'): parent=None
            else:
                parent=self.lookup(base)
                if parent and parent['type']!='ModuleDict': parent=None
            if parent and parent['id'] not in self.graph.incomplete:
                if it.func.attr=='items' and isinstance(target,(ast.Tuple,ast.List)) and len(target.elts)==2:
                    self.bind(target.elts[0],EMPTY)
                    target=target.elts[1]
                if isinstance(target,ast.Name):
                    for child in self.children(parent):
                        self.graph.step()
                        self.bind(target,EMPTY)
                        self.refs.pop(target.id)
                        self.aliases[target.id]=child['path'][len(self.prefix):]
                        if not self.block(stmt.body): return False
                    return self.block(stmt.orelse)
        if (container and container['id'] not in self.graph.incomplete and
                container['type'] in CONTAINERS-{'ModuleDict'} and isinstance(target, ast.Name)):
            self.site(container, stmt)
            for i, child in enumerate(self.children(container)):
                self.graph.step()
                if counter:
                    self.bind(counter, EMPTY, ast.Constant(i))
                self.bind(target, EMPTY)
                self.refs.pop(target.id)
                self.aliases[target.id] = child['path'][len(self.prefix):]
                if not self.block(stmt.body):
                    return False
            return self.block(stmt.orelse)
        if isinstance(it, ast.Call) and dotted(it.func) == 'range' and 1 <= len(it.args) <= 3 and not it.keywords and not counter:
            args = [self.integer(a) for a in it.args]
            if None not in args and (len(args) < 3 or args[2]):
                for i in range(*args):
                    self.graph.step()
                    self.bind(target, EMPTY, ast.Constant(i))
                    if not self.block(stmt.body):
                        return False
                return self.block(stmt.orelse)
        # Never unroll an unresolved iterable. Its assignments may invalidate origins.
        self.warn()
        for item in ast.walk(stmt):
            self.graph.step()
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                self.bind(item, EMPTY)
        return True

    def block(self, body):
        for stmt in body:
            self.graph.step()
            if isinstance(stmt, ast.Return):
                self.returns.append((self.value(stmt.value), self.conditional, self.when))
                return False
            if isinstance(stmt, ast.Raise):
                return False
            if isinstance(stmt, ast.If):
                if not self.condition(stmt):
                    return False
            elif isinstance(stmt, ast.For):
                if not self.loop(stmt):
                    return False
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and stmt.value:
                value = self.value(stmt.value)
                if isinstance(stmt, ast.AugAssign):
                    self.bind(stmt.target, combined((self.value(stmt.target), value)))
                else:
                    for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                        self.bind(target, value, stmt.value)
            elif isinstance(stmt, ast.Expr):
                self.value(stmt.value)
            elif isinstance(stmt, ast.FunctionDef):
                self.functions[stmt.name] = stmt
            elif not isinstance(stmt, (ast.Pass, ast.Assert)):
                self.warn()
                return False
        return True

    def result(self):
        if not self.returns:
            return EMPTY
        result, first_conditional, _ = self.returns[0]
        if first_conditional and len(self.returns) == 1:
            return replace(self.merge(result, EMPTY), transforms=result.transforms)
        for value, _, _ in self.returns[1:]:
            result = self.merge(result, value)
        return result

    def read(self, fn):
        self.stack = (fn,)
        if self.node['parent'] is None:
            self.call_site(self.node, fn)
        args = (fn.args.posonlyargs + fn.args.args)[1:] + fn.args.kwonlyargs
        self.node['inputs'] = [a.arg for a in args]
        for i, arg in enumerate(args):
            self.refs[arg.arg] = Value({-1-i: False}, ports={(self.node['id'], i, 0): False})
            self.env.pop(arg.arg, None)
        self.block(fn.body)
        counts = {len(result.parts) for result, _, _ in self.returns}
        if len(counts) == 1 and 0 < next(iter(counts)) <= 512:
            self.graph.tuple_outputs[self.node['id']] = next(iter(counts))
        for result, possible, self.when in self.returns:
            parts = result.parts or (result,)
            labels = self.node.setdefault('outputs', [])
            for i, item in enumerate(parts):
                if i >= len(labels):
                    labels.append(item.label or ('output' if len(parts) == 1 else f'output[{i}]'))
                for source, conditional in item.refs.items():
                    self.route(source, None, possible or conditional, i)
                self.transfer(item, (self.node['id'], i, 0), possible)
