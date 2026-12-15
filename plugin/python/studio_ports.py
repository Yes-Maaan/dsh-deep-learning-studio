"""Optional, bounded shape evidence from forward syntax. Never calls project code."""
import ast
import math
from dataclasses import dataclass

from studio_construct import EXTERNAL_BLOCKS, CallableRef, assignment, dotted

_SIZES = frozenset('''height width img_height img_width image_height image_width
    patch_size window_size stride kernel_size num_heads head_dim batch_size seq_len'''.split())
_FLAGS = frozenset('''is_causal causal need_weights average_attn_weights use_mask
    return_attention align_corners keepdim'''.split())
_MASKS = frozenset('mask attn_mask attention_mask padding_mask key_padding_mask'.split())
_NONE = object()


@dataclass(frozen=True)
class Control:
    """A typed, non-tensor argument whose value is unknown or private."""
    kind: str


@dataclass(frozen=True)
class Tensor:
    shape: tuple = ()
    root: int = None

    def ranked(self, n):
        if len(self.shape) == n:
            return self.shape
        if not self.shape and self.root is not None and 0 < n <= 12:
            return tuple(['axis', self.root, i] for i in range(n))
        return ()


def positive(x):
    return type(x) is int and 0 < x < 2**53


def dim(x):
    return positive(x) or isinstance(x, list)


def calc(op, a, b):
    if not op or not (dim(a) and dim(b)):
        return None
    if positive(a) and positive(b):
        result = {'mul': a*b, 'add': a+b, 'sub': a-b, 'floor': a//b,
                  'mod': a%b, 'ceil': (a+b-1)//b}[op]
        return result if positive(result) else None
    if op in ('mul', 'floor', 'ceil') and b == 1:
        return a
    if op == 'mul' and a == 1:
        return b
    if op == 'floor' and isinstance(a, list) and a[0] == 'mul' and a[2] == b:
        return a[1]
    return [op, a, b]


def padded(size, amount):
    if amount == 0:
        return size
    if isinstance(size, list) and size[0] == 'ifNone':
        _, root, empty, supplied = size
        left, right = padded(empty, amount), padded(supplied, amount)
        if dim(left) and dim(right):
            return ['ifNone', root, left, right]
        return None
    if isinstance(size, list) and size[0] == 'sub' and size[2] == amount:
        return size[1]
    # h + (p - h % p) % p = ceil(h / p) * p, including aligned inputs.
    if isinstance(amount, list) and amount[0] == 'mod':
        p = amount[2]
        if amount[1] == ['sub', p, ['mod', size, p]]:
            return calc('mul', calc('ceil', size, p), p)
    return calc('add', size, amount)


def tensor(shape):
    if 0 < len(shape) <= 12 and all(map(dim, shape)):
        return Tensor(tuple(shape))


def broadcast(a, b):
    if not isinstance(a, Tensor) or not isinstance(b, Tensor) or not a.shape or not b.shape:
        return None
    n = max(len(a.shape), len(b.shape))
    left = (1,) * (n-len(a.shape)) + a.shape
    right = (1,) * (n-len(b.shape)) + b.shape
    return tensor([x if x == y or y == 1 else y if x == 1 else None for x, y in zip(left, right)])


def elementwise(*values):
    result = None
    for value in values:
        if type(value) in (int, float):
            continue
        if not isinstance(value, Tensor):
            return None
        result = value if result is None else broadcast(result, value)
        if result is None:
            return None
    return result


def product(dims):
    value = 1
    for d in dims:
        value = calc('mul', value, d)
    return value


def reshape(base, dims):
    if not 0 < len(dims) <= 12 or not all(dim(d) or (type(d) is int and d == -1) for d in dims):
        return None
    if -1 not in dims:
        return tensor(dims)
    if not isinstance(base, Tensor) or not base.shape or dims.count(-1) != 1:
        return None
    # Cancel identical symbolic factors before dividing the integer factors.
    def factors(shape):
        for d in shape:
            if isinstance(d, list) and d[0] == 'mul':
                yield from factors(d[1:])
            else:
                yield d
    remaining = list(factors(base.shape))
    divisor = 1
    for d in factors(dims):
        if positive(d):
            divisor *= d
        elif d in remaining:
            remaining.remove(d)
        elif d != -1:
            return None
    multiple = math.prod(d for d in remaining if positive(d))
    if multiple % divisor:
        return None
    inferred = product([multiple // divisor, *(d for d in remaining if not positive(d))])
    return tensor([inferred if d == -1 else d for d in dims])


def concatenate(values, axis):
    if (not isinstance(values, tuple) or not values or type(axis) is not int
            or not all(isinstance(v, Tensor) and v.shape for v in values)):
        return None
    shape = list(values[0].shape)
    if not -len(shape) <= axis < len(shape):
        return None
    axis %= len(shape)
    for v in values[1:]:
        if len(v.shape) != len(shape) or any(d != shape[i] for i, d in enumerate(v.shape) if i != axis):
            return None
        shape[axis] = calc('add', shape[axis], v.shape[axis])
    return tensor(shape)


def spatial(shape, channels, kernel, stride, padding, dilation, output_padding=None):
    if len(shape) != 4:
        return None
    dims = [shape[0], channels]
    for i, size in enumerate(shape[2:]):
        k, s, p, d = (v[i] if isinstance(v, (list, tuple)) and len(v) == 2 else v
                      for v in (kernel, stride, padding, dilation))
        if not (positive(k) and positive(s) and type(p) is int and p >= 0 and positive(d)):
            return None
        if output_padding is not None:
            extra = output_padding[i] if isinstance(output_padding, (list, tuple)) and len(output_padding) == 2 else output_padding
            if type(extra) is not int or not 0 <= extra < max(s, d):
                return None
            # (size-1)*stride - 2*padding + dilation*(kernel-1) + output_padding + 1
            size = calc('mul', size, s)
            delta = d*(k-1) + extra + 1 - s - 2*p
            dims.append(calc('add' if delta > 0 else 'sub', size, abs(delta)) if delta else size)
            continue
        offset = 2*p - d*(k-1) - 1 + s
        if offset:
            size = calc('add' if offset > 0 else 'sub', size, abs(offset))
        dims.append(calc('floor', size, s))
    return tensor(dims)


def items(expr):
    return expr.elts if isinstance(expr, (ast.Tuple, ast.List)) else [expr]


def bind(fn, args, kwargs):
    positional = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)][1:]
    names = positional + [arg.arg for arg in fn.args.kwonlyargs]
    if len(names) > 64 or len(args) > len(positional) or not kwargs.keys() <= set(names[len(args):]):
        return {}
    return {name: args[i] if i < len(args) else kwargs.get(name) for i, name in enumerate(names)}


def port(i, name, value, dimension=False):
    result = dict(index=i)
    if name and len(name) <= 128:
        result['name'] = name
    # The type of a known argument is useful even when its value is private.
    # Python None here denotes missing evidence; only _NONE proves a literal None.
    if isinstance(value, Tensor) and value.shape:
        result['shape'] = list(value.shape)
    elif isinstance(value, list) or ((dimension or name.lower() in _SIZES) and positive(value)):
        result['value'] = value
    elif type(value) is bool and name.lower() in _FLAGS:
        result['value'] = value
    elif value is _NONE and name.lower() in _MASKS | _FLAGS:
        result['value'] = None
    elif type(value) in (int, float, bool):
        result['control'] = 'bool' if type(value) is bool else 'scalar'
    elif isinstance(value, Control):
        result['control'] = value.kind
    elif value is _NONE:
        result['isNone'] = True
    return result


def argument_ports(fn, params, supplied, dimensions):
    defaults = {}
    if fn:
        positional = (*fn.args.posonlyargs, *fn.args.args)
        defaults.update((a.arg, v) for a, v in zip(reversed(positional), reversed(fn.args.defaults)))
        defaults.update((a.arg, v) for a, v in zip(fn.args.kwonlyargs, fn.args.kw_defaults))
    rows = []
    for i, (name, value) in enumerate(params.items()):
        row = port(i, name, value, name in dimensions)
        default = defaults.get(name)
        # Use the type of an omitted literal only. An unresolved explicit
        # argument might be a tensor even if the default was None or zero.
        if name not in supplied and isinstance(default, ast.Constant):
            if default.value is None:
                row['isNone'] = True
            elif type(default.value) in (int, float, bool):
                row['control'] = 'bool' if type(default.value) is bool else 'scalar'
        rows.append(row)
    return rows


class Limit(Exception):
    pass


class Reader:
    def __init__(self, graph):
        self.g = graph
        self.children = {}
        for child in graph.nodes:
            self.children.setdefault(child['parent'], []).append(child)
        self.records = {}
        self.calls = {}
        self.returns = {}
        self.budget = 50000
        self.active = set()
        self.parameters = {}
        self.constructors = dict(graph.constructor_args)
        self.inline = {}
        self.alternates = {}
        self.supplied = {}

    def parameter_shapes(self, node):
        key = node['id']
        if key in self.parameters:
            return self.parameters[key]
        shapes = self.parameters[key] = {}
        file = node['source']['file']
        fn = self.g.project.methods.get((file, node['type']), {}).get('__init__')
        if not fn or key not in self.constructors:
            return shapes
        args, kwargs = self.constructors[key]
        params = bind(fn, args, kwargs)
        supplied = set(list(params)[:len(args)]) | set(kwargs)
        for arg, default in zip(reversed((*fn.args.posonlyargs, *fn.args.args)), reversed(fn.args.defaults)):
            if (arg.arg in params and arg.arg not in supplied and isinstance(default, ast.Constant)
                    and type(default.value) in (int, float)):
                params[arg.arg] = default.value
        # Only direct, unique stores can establish an immutable parameter axis.
        stores, repeated = set(), set()
        for part in ast.walk(fn):
            self.tick()
            if (isinstance(part, ast.Call) and dotted(part.func) == 'self.register_buffer'
                    and part.args and isinstance(part.args[0], ast.Constant) and type(part.args[0].value) is str):
                name = 'self.' + part.args[0].value
                if name in stores:
                    repeated.add(name)
                stores.add(name)
            if isinstance(part, (ast.Attribute, ast.Name)) and isinstance(part.ctx, ast.Store):
                name = dotted(part)
                if name in stores or name in params:
                    repeated.add(name)
                    params.pop(name, None)
                stores.add(name)
        for stmt in fn.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Tuple) and isinstance(stmt.value, ast.Tuple)
                    and len(stmt.targets[0].elts) == len(stmt.value.elts)):
                for lhs, rhs in zip(stmt.targets[0].elts, stmt.value.elts):
                    if isinstance(lhs, ast.Name) and lhs.id not in repeated and isinstance(rhs, ast.Attribute):
                        cfg = params.get(dotted(rhs.value))
                        if isinstance(cfg, dict) and positive(cfg.get(rhs.attr)):
                            params[lhs.id] = cfg[rhs.attr]
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                register = stmt.value
                if (dotted(register.func) == 'self.register_buffer' and len(register.args) >= 2
                        and isinstance(register.args[0], ast.Constant) and type(register.args[0].value) is str):
                    name = 'self.' + register.args[0].value
                    view = register.args[1]
                    if (name not in repeated and isinstance(view, ast.Call) and isinstance(view.func, ast.Attribute)
                            and view.func.attr in ('view', 'reshape') and not view.keywords
                            and isinstance(view.func.value, ast.Call)
                            and self.g.project.symbol(file, view.func.value.func) == 'torch.tensor'
                            and all(isinstance(a, ast.Constant) and positive(a.value) for a in view.args)):
                        shapes[name] = tensor([a.value for a in view.args])
            name, call = assignment(stmt)
            if not name.startswith('self.') or name in repeated:
                continue
            if isinstance(call, ast.Constant) and type(call.value) in (int, float):
                shapes[name] = call.value
            if isinstance(call, ast.Name) and type(params.get(call.id)) in (int, float):
                shapes[name] = params[call.id]
            # A supplied local class used as an optional factory may have no
            # graph node. Follow only the direct class(arg) if class else ...
            # arm, with no changes to the original topology or source files.
            if isinstance(call, ast.IfExp) and isinstance(call.test, ast.Name) and isinstance(call.body, ast.Call):
                factory = params.get(call.test.id)
                if (isinstance(factory, CallableRef) and not factory.args and not factory.kwargs
                        and factory.target in self.g.project.classes and factory.target[0] in self.g.used
                        and dotted(call.body.func) == call.test.id and not call.body.keywords
                        and len(call.body.args) == 1 and positive(params.get(dotted(call.body.args[0])))):
                    target_file, cls = factory.target
                    target = self.g.project.defs[factory.target]
                    if not target.decorator_list and not target.keywords:
                        virtual = -1 - len(self.inline)
                        self.inline[key, name] = dict(id=virtual, type=cls, source=dict(file=target_file), path='!')
                        self.constructors[virtual] = [params[dotted(call.body.args[0])]], {}
            if (not isinstance(call, ast.Call) or not call.args
                    or self.g.project.symbol(file, call.func) != 'torch.nn.Parameter'):
                continue
            init = call.args[0]
            if isinstance(init, ast.Call) and init.args:
                kind = self.g.project.symbol(file, init.func)
                dims = init.args[0]
                if kind == 'torch.full' and isinstance(dims, (ast.Tuple, ast.List)):
                    sizes = [a.value if isinstance(a, ast.Constant) else params.get(dotted(a)) for a in dims.elts]
                    if all(map(positive, sizes)):
                        shapes[name] = tensor(sizes)
                if (kind == 'torch.tensor' and isinstance(dims, (ast.Tuple, ast.List)) and dims.elts
                        and all(isinstance(a, ast.Constant) and type(a.value) in (int, float) for a in dims.elts)):
                    shapes[name] = Tensor((len(dims.elts),))
            if (isinstance(init, ast.Call) and self.g.project.symbol(file, init.func) in ('torch.ones', 'torch.zeros')
                    and len(init.args) == 1):
                arg = init.args[0]
                width = arg.value if isinstance(arg, ast.Constant) else params.get(dotted(arg))
                if positive(width):
                    shapes[name] = Tensor((width,))
        return shapes

    def tick(self, cost=1):
        self.budget -= cost
        if self.budget < 0:
            raise Limit

    def check(self, value, depth=0):
        # Bound expanded expressions, including repeated references such as n*n.
        self.tick()
        if depth > 20:
            raise Limit
        if isinstance(value, Tensor):
            value = value.shape
        if isinstance(value, (tuple, list)):
            for item in value:
                self.check(item, depth+1)

    def record(self, node, inputs, outputs):
        key = node['id']
        self.calls[key] = self.calls.get(key, 0) + 1
        if key in self.records:
            # A shared instance can have several call sites. Only publish facts
            # common to all of them, never a shape from the last call alone.
            for prior, new in zip(self.records[key], (inputs, outputs)):
                for old, current in zip(prior, new):
                    for field in list(old):
                        if (field not in current or type(old[field]) is not type(current[field])
                                or old[field] != current[field]):
                            del old[field]
                del prior[len(new):]
        else:
            for entry in inputs + outputs:
                self.check(entry.get('shape', entry.get('value')))
            self.records[key] = inputs, outputs

    def module(self, node, args, kwargs, dimensions=()):
        self.tick()
        key = node['id']
        chain = self.g.forwards.get(key)
        if chain:
            file, fn = chain[0]
            params = bind(fn, args, kwargs)
            value, outputs = self.forward(node, file, fn, params)
        else:
            value = args[0] if args else kwargs.get('input')
            params = {'input': value}
            op = node.get('operator', {})
            kind = op.get('kind')
            if kind == 'Sequential' and key not in self.g.incomplete:
                for child in self.children.get(key, ()):
                    value = self.module(child, [value], {})[0]
            elif kind == 'Linear' and isinstance(value, Tensor) and value.shape:
                value = tensor((*value.shape[:-1], op.get('outFeatures')))
            elif kind in ('Conv2d', 'ConvTranspose2d'):
                if (isinstance(value, Tensor) and len(value.shape) == 4 and not (
                        positive(value.shape[1]) and positive(op.get('inChannels')) and value.shape[1] != op['inChannels'])
                        and (kind == 'Conv2d' or ('outputPadding' in op and len(args) <= 1 and not kwargs.keys() - {'input'}))):
                    value = spatial(value.shape, op.get('outChannels'), op.get('kernelSize'), op.get('stride'),
                                    op.get('padding'), op.get('dilation'), op.get('outputPadding'))
                else:
                    value = None
            elif kind in ('StochasticDepth', 'ShiftedWindowAttention', 'ShiftedWindowAttentionV2'):
                source = node.get('external')
                if source not in EXTERNAL_BLOCKS and not (
                        kind == 'StochasticDepth' and source == 'torchvision.ops.stochastic_depth.StochasticDepth'):
                    return None, [], []
            elif kind not in ('Identity', 'LayerNorm', 'RMSNorm', 'SiLU', 'GELU', 'ReLU', 'Dropout'):
                return None, [], []
            outputs = [port(0, '', value)]
        supplied = set(list(params)[:len(args)]) | set(kwargs)
        inputs = argument_ports(fn if chain else None, params, supplied, dimensions)
        self.record(node, inputs, outputs)
        return value, inputs, outputs

    def forward(self, node, file, fn, params):
        if fn in self.active or len(self.active) >= 24:
            return None, []
        self.active.add(fn)
        try:
            return Frame(self, node, file, params).run(fn)
        finally:
            self.active.remove(fn)

    def run(self):
        root = self.g.nodes[0]
        if root.get('framework') or not self.g.forwards.get(root['id']):
            return
        fields = root.get('signature', {}).get('inputs', ())
        if not fields:
            return
        # Reuse only the declared constraints checked by the input validator.
        # Recommended layouts cannot establish rank or shared axes.
        shared, params = {}, {}
        for i, f in enumerate(fields):
            if f['kind'] not in ('unknown', 'tensor'):
                params[f['name']] = Control(f['kind']) if f['kind'] in ('bool', 'scalar') else None
                continue
            dims = []
            for j, label in enumerate(f.get('shape', ())):
                axis = ['axis', i, j]
                if positive(label):
                    axis = label
                elif isinstance(label, str) and label != '?' and not f.get('optional'):
                    axis = shared.setdefault(label, axis)
                dims.append(axis)
            params[f['name']] = Tensor(tuple(dims), i)
        for i, f in enumerate(fields):
            if f.get('optional') and f.get('shape'):
                self.supplied[i] = tensor([d if positive(d) else shared.get(d, ['axis', i, j])
                                           for j, d in enumerate(f['shape'])])
            alt = f.get('whenNone')
            if alt and isinstance(params.get(alt['param']), Tensor):
                self.alternates[params[alt['param']].root, i] = tensor([
                    d if positive(d) else shared.get(d, ['axis', i, j]) for j, d in enumerate(alt['shape'])])
        _, returned = self.forward(root, *self.g.forwards[root['id']][0], params)
        if len(returned) == len(root.get('outputs', ())):
            if any('shape' in p for p in returned):
                root.setdefault('derivedPorts', {})['outputs'] = [p for p in returned if 'shape' in p]
        for key, (inputs, outputs) in self.records.items():
            inputs = [p for p in inputs if len(p) > 1]
            outputs = [p for p in outputs if len(p) > 1]
            returns = self.returns.get(key)
            if returns or any(p.keys() & {'shape', 'value', 'control', 'isNone', 'residualInput'} for p in inputs + outputs):
                node = self.g.nodes[key-1]
                evidence = node.setdefault('derivedPorts', {})
                evidence.update(inputs=inputs, outputs=outputs)
                if self.calls[key] > 1 and any(p.keys() & {'shape', 'value', 'control', 'isNone'} for p in inputs + outputs):
                    evidence['commonCalls'] = self.calls[key]
                if returns:
                    evidence['returns'] = returns
                    seen = {(e['from'], e['fromPort'], e['to'], e['toPort'])
                            for e in (*node.get('portEdges', ()), *evidence.get('edges', ()))}
                    for item in returns:
                        if (item['from'], item['fromPort'], key, item['index']) not in seen:
                            evidence.setdefault('edges', []).append({
                                'from': item['from'], 'fromPort': item['fromPort'], 'fromCall': 0,
                                'to': key, 'toPort': item['index'], 'toCall': 0,
                                'conditional': False, 'modified': False})


class Frame:
    def __init__(self, reader, node, file, params):
        self.reader, self.node, self.file = reader, node, file
        self.g = reader.g
        self.env = {k: v for k, v in self.g.forward_scopes.get(node['id'], {}).items() if positive(v)}
        self.env.update(reader.parameter_shapes(node))
        self.env.update(params)
        self.origins = {name: i for i, name in enumerate(params)}
        self.residuals = set()
        self.sizes = set()

    def child(self, name):
        if name.startswith('self.'):
            return self.g.paths.get('.'.join(filter(None, (self.node['path'], name[5:]))))
        return None

    def dimensions(self, fn, call):
        args = bind(fn, call.args, {k.arg: k.value for k in call.keywords})
        return {k for k, v in args.items() if dotted(v) in self.sizes}

    def expr(self, expr):
        self.reader.tick()
        if isinstance(expr, ast.Constant) and expr.value is None:
            return _NONE
        if isinstance(expr, ast.Constant) and type(expr.value) is bool:
            return expr.value
        if isinstance(expr, ast.Constant) and type(expr.value) is float:
            return expr.value
        if isinstance(expr, ast.Constant) and type(expr.value) is int and abs(expr.value) < 2**53:
            return expr.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            n = self.expr(expr.operand)
            return -n if type(n) is int else None
        if isinstance(expr, (ast.Tuple, ast.List)) and len(expr.elts) <= 64:
            return tuple(self.expr(x) for x in expr.elts)
        if isinstance(expr, ast.Attribute) and expr.attr == 'shape':
            base = self.expr(expr.value)
            if isinstance(base, Tensor):
                return base.shape or None
        if isinstance(expr, ast.Subscript):
            if isinstance(expr.value, ast.Attribute) and expr.value.attr == 'shape' and not isinstance(expr.slice, ast.Slice):
                source = self.expr(expr.value.value)
                if isinstance(source, Tensor):
                    return self.axis(source, self.expr(expr.slice))
            base = self.expr(expr.value)
            if isinstance(base, Tensor) and base.shape and isinstance(expr.slice, ast.Tuple):
                shape, pos = [], 0
                for part in expr.slice.elts:
                    if isinstance(part, ast.Constant) and part.value is None:
                        shape.append(1)
                    elif isinstance(part, ast.Slice) and part.step is None and pos < len(base.shape):
                        width = base.shape[pos]
                        if part.lower is not None or part.upper is not None:
                            if not positive(width):
                                return None
                            lo, hi = (self.expr(x) if x is not None else default for x, default in
                                      ((part.lower, 0), (part.upper, width)))
                            if type(lo) is not int or type(hi) is not int:
                                return None
                            start, end, _ = slice(lo, hi).indices(width)
                            width = end - start
                        shape.append(width)
                        pos += 1
                    else:
                        return None
                return tensor([*shape, *base.shape[pos:]])
            if isinstance(base, tuple):
                if isinstance(expr.slice, ast.Slice):
                    parts = [self.expr(a) for a in (expr.slice.lower, expr.slice.upper, expr.slice.step) if a is not None]
                    if all(type(i) is int for i in parts) and expr.slice.step is None:
                        return base[self.expr(expr.slice.lower):self.expr(expr.slice.upper)]
                idx = self.expr(expr.slice)
                if type(idx) is int and -len(base) <= idx < len(base):
                    return base[idx]
        if (isinstance(expr, ast.Compare) and len(expr.ops) == 1
                and isinstance(expr.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq))):
            return elementwise(self.expr(expr.left), self.expr(expr.comparators[0]))
        if isinstance(expr, ast.BinOp):
            a, b = self.expr(expr.left), self.expr(expr.right)
            op = {ast.Add:'add', ast.Sub:'sub', ast.Mult:'mul', ast.FloorDiv:'floor', ast.Mod:'mod'}.get(type(expr.op))
            if op in ('floor', 'mod') and isinstance(a, list) and positive(b) and dotted(expr.right):
                self.sizes.add(dotted(expr.right))
            if (op in ('add', 'sub', 'mul') or isinstance(expr.op, ast.Div)) and (isinstance(a, Tensor) or isinstance(b, Tensor)):
                if isinstance(expr.right, ast.Attribute) and type(self.env.get(dotted(expr.right))) in (int, float):
                    return a
                return elementwise(a, b)
            result = calc(op, a, b)
            self.reader.check(result)
            return result
        if isinstance(expr, ast.Call):
            return self.call(expr)
        value = self.env.get(dotted(expr))
        return value if isinstance(value, (tuple, list, Tensor, Control, bool)) or positive(value) or value is _NONE else None

    @staticmethod
    def axis(value, index):
        if type(index) is int and -16 <= index < 16:
            if -len(value.shape) <= index < len(value.shape):
                return value.shape[index]
            if not value.shape and value.root is not None:
                return ['axis', value.root, index]
        return None

    def call(self, call):
        args = []
        for arg in call.args:
            if isinstance(arg, ast.Starred):
                if not isinstance(call.func, ast.Attribute) or call.func.attr not in ('view', 'reshape'):
                    return None
                sizes = self.expr(arg.value)
                if not isinstance(sizes, tuple) or len(sizes) > 12:
                    return None
                args.extend(sizes)
            else:
                args.append(self.expr(arg))
        kwargs = {kw.arg: self.expr(kw.value) for kw in call.keywords}
        if None in kwargs:
            return None
        if (isinstance(call.func, ast.Attribute) and call.func.attr == 'forward'
                and isinstance(call.func.value, ast.Call) and dotted(call.func.value.func) == 'super'
                and not call.func.value.args and not call.func.value.keywords):
            chain = self.g.forwards.get(self.node['id'], ())
            if len(chain) == 2 and chain[0][1] in self.reader.active:
                file, fn = chain[1]
                return self.reader.forward(self.node, file, fn, bind(fn, args, kwargs))[0]
            return None
        name = dotted(call.func)
        child = self.child(name)
        if child:
            chain = self.g.forwards.get(child['id'])
            return self.reader.module(child, args, kwargs, self.dimensions(chain[0][1], call) if chain else ())[0]
        if name.startswith('self.'):
            virtual = self.reader.inline.get((self.node['id'], name))
            if virtual:
                key = virtual['source']['file'], virtual['type']
                fn = self.g.project.methods[key].get('forward')
                if fn and not fn.decorator_list:
                    return self.reader.forward(virtual, key[0], fn, bind(fn, args, kwargs))[0]
                return None
            key = self.node['source']['file'], self.node['type']
            fn = self.g.project.methods.get(key, {}).get(name[5:])
            if fn and not fn.decorator_list:
                return self.reader.forward(self.node, key[0], fn, bind(fn, args, kwargs))[0]
            return None
        symbol = self.g.project.symbol(self.file, call.func)
        x = args[0] if args else kwargs.get('input')
        if symbol in ('torch.nn.functional.silu', 'torch.nn.functional.softplus', 'torch.rsqrt', 'torch.isfinite'):
            return x if isinstance(x, Tensor) else None
        if symbol in ('torch.where', 'torch.lerp') and len(args) == 3 and not kwargs:
            return elementwise(*args)
        if symbol == 'torch.cat' and 1 <= len(args) <= 2 and kwargs.keys() <= {'dim'}:
            return concatenate(x, args[1] if len(args) == 2 else kwargs.get('dim', 0))
        if symbol == 'torch.nn.functional.max_pool2d' and isinstance(x, Tensor) and len(x.shape) == 4:
            if len(args) > 2 or kwargs.get('return_indices', False) is not False or kwargs.get('ceil_mode', False) is not False:
                return None
            k = args[1] if len(args) > 1 else kwargs.get('kernel_size')
            return spatial(x.shape, x.shape[1], k, kwargs.get('stride', k), kwargs.get('padding', 0), kwargs.get('dilation', 1))
        if symbol == 'torch.nn.functional.grid_sample' and len(args) >= 2 and all(
                isinstance(t, Tensor) and len(t.shape) == 4 for t in args[:2]):
            grid = args[1].shape
            if grid[0] == x.shape[0] and grid[-1] == 2:
                return tensor((*x.shape[:2], *grid[1:3]))
            return None
        if symbol == 'torch.zeros':
            return tensor(args[0] if len(args) == 1 and isinstance(x, tuple) else args)
        if symbol == 'torch.nn.functional.unfold' and isinstance(x, Tensor):
            shape = x.ranked(4)
            k = args[1] if len(args) > 1 else kwargs.get('kernel_size')
            if (shape and positive(k) and len(args) <= 2 and kwargs.get('stride', 1) == k
                    and kwargs.get('dilation', 1) == 1 and kwargs.get('padding', 0) == 0):
                b, c, h, w = shape
                return tensor((b, calc('mul', c, k*k), calc('mul', calc('floor', h, k), calc('floor', w, k))))
            return None
        if symbol == 'torch.nn.functional.pad' and isinstance(x, Tensor):
            pads = args[1] if len(args) > 1 else kwargs.get('pad')
            shape = x.ranked(4)
            if shape and isinstance(pads, tuple) and len(pads) == 4 and pads[0] == pads[2] == 0:
                return tensor((*shape[:2], padded(shape[2], pads[3]), padded(shape[3], pads[1])))
            return None
        if not isinstance(call.func, ast.Attribute):
            return None
        base, method = self.expr(call.func.value), call.func.attr
        if method == 'size' and isinstance(base, Tensor) and len(args) == 1:
            return self.axis(base, x)
        if method in ('view', 'reshape'):
            dims = x if len(args) == 1 and isinstance(x, tuple) else args
            if -1 in dims:
                self.reader.check(base)
                self.reader.check(dims)
            return reshape(base, dims)
        if not isinstance(base, Tensor):
            return None
        if method in ('contiguous', 'to', 'float', 'sigmoid') or (method == 'pow' and len(args) == 1 and positive(x)):
            return base
        rank = len(base.shape)
        if method == 'flatten' and len(args) <= 2 and kwargs.keys() <= {'start_dim', 'end_dim'}:
            start = args[0] if args else kwargs.get('start_dim', 0)
            end = args[1] if len(args) > 1 else kwargs.get('end_dim', -1)
            if all(type(i) is int and -rank <= i < rank for i in (start, end)) and start % rank <= end % rank:
                a, b = start % rank, end % rank + 1
                return tensor((*base.shape[:a], product(base.shape[a:b]), *base.shape[b:]))
        if method == 'chunk' and len(args) <= 2 and kwargs.keys() <= {'chunks', 'dim'}:
            chunks = args[0] if args else kwargs.get('chunks')
            axis = args[1] if len(args) > 1 else kwargs.get('dim', 0)
            if (positive(chunks) and chunks <= 64 and type(axis) is int and -rank <= axis < rank
                    and positive(base.shape[axis]) and base.shape[axis] % chunks == 0):
                dims = list(base.shape)
                dims[axis] //= chunks
                return (tensor(dims),) * chunks
        if method == 'movedim' and len(args) == 2 and all(type(i) is int and -rank <= i < rank for i in args):
            shape = list(base.shape)
            shape.insert(args[1] % rank, shape.pop(args[0]))
            return tensor(shape)
        if method == 'mean' and type(x) is int and -len(base.shape) <= x < len(base.shape):
            if any(kw.arg == 'keepdim' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in call.keywords):
                shape = list(base.shape)
                shape[x] = 1
                return tensor(shape)
        if method == 'permute':
            dims = x if len(args) == 1 and isinstance(x, tuple) else args
            shape = base.ranked(len(dims))
            if shape and all(type(i) is int for i in dims) and sorted(dims) == list(range(len(dims))):
                return tensor([shape[i] for i in dims])
        if method == 'transpose' and len(args) == 2:
            shape = list(base.shape)
            if all(type(i) is int and -len(shape) <= i < len(shape) for i in args):
                i, j = args
                shape[i], shape[j] = shape[j], shape[i]
                return tensor(shape)
        if method == 'unsqueeze' and len(args) == 1 and type(x) is int and base.shape and -len(base.shape)-1 <= x <= len(base.shape):
            shape = list(base.shape)
            shape.insert(x % (len(shape)+1), 1)
            return tensor(shape)
        return None

    def assign(self, target, value, rhs=None):
        if isinstance(target, (ast.List, ast.Tuple)):
            origin = None
            if isinstance(rhs, ast.Attribute) and rhs.attr == 'shape':
                origin = rhs.value
            elif (isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute) and rhs.func.attr == 'size'
                  and not rhs.args and not rhs.keywords):
                origin = rhs.func.value
            if isinstance(origin, ast.Name):
                base = self.env.get(origin.id)
                if isinstance(base, Tensor) and base.ranked(len(target.elts)):
                    value = base.ranked(len(target.elts))
                    self.env[origin.id] = Tensor(value, base.root)
            if not isinstance(value, tuple) or len(target.elts) != len(value):
                value = [None] * len(target.elts)
            for t, v in zip(target.elts, value):
                self.assign(t, v)
            return
        name = dotted(target)
        if name:
            self.reader.check(value)
            self.sizes.discard(name)
            self.env[name] = value
            if (name in self.origins and isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Add)
                    and dotted(rhs.left) == name):
                self.residuals.add(name)
            else:
                self.origins.pop(name, None)

    def padding(self, stmt):
        # The guard may be elided only if its false path implies both pads
        # are zero. Require nonnegative amounts, the very same variables and
        # the same input/assignment target.
        if stmt.orelse or len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Assign):
            return False
        assign = stmt.body[0]
        call = assign.value
        if (not isinstance(call, ast.Call) or len(call.args) < 2 or len(assign.targets) != 1
                or not isinstance(assign.targets[0], ast.Name) or dotted(call.args[0]) != assign.targets[0].id
                or self.g.project.symbol(self.file, call.func) != 'torch.nn.functional.pad'):
            return False
        pieces = items(call.args[1])
        if len(pieces) != 4 or self.expr(pieces[0]) != 0 or self.expr(pieces[2]) != 0:
            return False
        if not isinstance(stmt.test, ast.BoolOp) or not isinstance(stmt.test.op, ast.Or):
            return False
        names = set()
        for test in stmt.test.values:
            if (not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Gt)
                    or self.expr(test.comparators[0]) != 0 or not isinstance(test.left, ast.Name)):
                return False
            amount = self.expr(test.left)
            if not isinstance(amount, list) or amount[0] != 'mod' or not positive(amount[2]):
                return False
            names.add(test.left.id)
        if names != {dotted(pieces[1]), dotted(pieces[3])}:
            return False
        self.assign(assign.targets[0], self.expr(call))
        return True

    def optional(self, stmt):
        test = stmt.test
        if (not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Is)
                or not isinstance(test.comparators[0], ast.Constant) or test.comparators[0].value is not None
                or len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Assign)):
            return False
        name = dotted(test.left)
        original = self.env.get(name)
        assign = stmt.body[0]
        if (not isinstance(original, Tensor) or original.root is None or len(assign.targets) != 1
                or dotted(assign.targets[0]) != name):
            return False
        # A tensor supplied by the user must reach this point unchanged.
        # Reject arbitrary alternative branches, including shape-changing ones.
        branch = stmt.orelse
        if branch:
            if len(branch) != 1 or not isinstance(branch[0], ast.If):
                return False
            cond = branch[0].test
            if isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And):
                first = cond.values[0]
                if (not isinstance(first, ast.Call) or dotted(first.func) != 'isinstance' or len(first.args) != 2
                        or dotted(first.args[0]) != name or dotted(first.args[1]) != 'dict'
                        or len(branch[0].orelse) != 1 or not isinstance(branch[0].orelse[0], ast.If)):
                    return False
                branch = branch[0].orelse
                cond = branch[0].test
            if (not isinstance(cond, ast.Call) or self.g.project.symbol(self.file, cond.func) != 'torch.is_tensor'
                    or len(cond.args) != 1 or dotted(cond.args[0]) != name or len(branch[0].body) != 1
                    or not isinstance(branch[0].body[0], ast.Pass)):
                return False
        value = self.expr(assign.value)
        if not isinstance(value, Tensor) or not value.shape:
            return False
        axes = original.ranked(len(value.shape))
        self.assign(assign.targets[0], tensor([['ifNone', original.root, a, b] for a, b in zip(value.shape, axes)]))
        return True

    def loop(self, stmt):
        group = self.child(dotted(stmt.iter))
        if (not group or group['type'] != 'ModuleList' or group['id'] in self.g.incomplete
                or not isinstance(stmt.target, ast.Name) or stmt.orelse or len(stmt.body) != 1):
            return False
        assign = stmt.body[0]
        if (not isinstance(assign, ast.Assign) or len(assign.targets) != 1 or not isinstance(assign.value, ast.Call)
                or dotted(assign.value.func) != stmt.target.id):
            return False
        call = assign.value
        targets = items(assign.targets[0])
        children = self.reader.children.get(group['id'], ())
        if not children or any(not self.g.forwards.get(n['id']) for n in children):
            return False
        origins = {}
        for idx, child in enumerate(children):
            self.reader.tick()
            fn = self.g.forwards[child['id']][0][1]
            bindings = bind(fn, call.args, {k.arg:k.value for k in call.keywords})
            if not bindings:
                return False
            args = [self.expr(a) for a in call.args]
            kwargs = {k.arg: self.expr(k.value) for k in call.keywords}
            value, inputs, outputs = self.reader.module(child, args, kwargs, self.dimensions(fn, call))
            if idx == 0:
                first = [p.copy() for p in inputs]
                origins = {dotted(a): i for i, a in enumerate(bindings.values()) if isinstance(a, ast.Name)}
            outputs = [p.copy() for p in outputs]
            prev, origins = origins, {}
            for target, out in zip(targets, outputs):
                src = out.pop('residualInput', None)
                if src is not None and src < len(bindings):
                    name = dotted(list(bindings.values())[src])
                    if name in prev and isinstance(target, ast.Name):
                        out['residualInput'] = origins[target.id] = prev[name]
            self.assign(assign.targets[0], value)
        self.reader.record(group, first, outputs)
        key = group['id']
        returns = None
        if (len(targets) == len(outputs) > 1 and isinstance(fn.body[-1], ast.Return)
                and isinstance(fn.body[-1].value, ast.Tuple) and all(isinstance(t, ast.Name) for t in targets)
                and all(not isinstance(v, ast.Starred) for v in fn.body[-1].value.elts)):
            returns = [{'index': i, 'fromPort': i, 'from': child['id']} for i in range(len(outputs))]
        self.reader.returns[key] = returns if self.reader.returns.get(key, returns) == returns else None
        return True

    def guarded_return(self, stmt):
        test = stmt.test
        if (stmt.orelse or len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Return)
                or not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Is)
                or not isinstance(test.comparators[0], ast.Constant) or test.comparators[0].value is not None
                or not isinstance(test.left, ast.Name)):
            return None
        name = test.left.id
        param = self.env.get(name)
        if not isinstance(param, Tensor) or param.root not in self.reader.supplied:
            return None
        prior = self.env.copy()
        for key, value in prior.items():
            if isinstance(value, Tensor) and (param.root, value.root) in self.reader.alternates:
                self.env[key] = self.reader.alternates[param.root, value.root]
        self.env[name] = _NONE
        first = self.expr(stmt.body[0].value)
        self.env = prior
        self.env[name] = self.reader.supplied[param.root]
        return first if isinstance(first, Tensor) and first.shape else None

    def run(self, fn):
        guarded = None
        for stmt in fn.body:
            self.reader.tick()
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                value = self.expr(stmt.value)
                for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                    self.assign(target, value, stmt.value)
            elif isinstance(stmt, ast.Return):
                value = self.expr(stmt.value)
                if guarded is not None and value != guarded:
                    return None, []
                results = value if isinstance(value, tuple) else (value,)
                outputs = []
                for i, item in enumerate(items(stmt.value)):
                    name = item.id if isinstance(item, ast.Name) else ''
                    p = port(i, name, results[i] if i < len(results) else None)
                    if (self.node['id'] == 1 and isinstance(item, ast.IfExp) and isinstance(item.test, ast.Name)
                            and isinstance(item.orelse, ast.Constant) and item.orelse.value is None
                            and item.test.id in self.origins and isinstance(item.body, ast.Call)):
                        index = self.origins[item.test.id]
                        field = self.node['signature']['inputs'][index]
                        if field['kind'] == 'bool' and field['name'] == item.test.id:
                            enabled = self.expr(item.body)
                            if isinstance(enabled, Tensor) and enabled.shape:
                                p.update(shape=list(enabled.shape), whenEnabled=index)
                    if name in self.origins and name in self.residuals:
                        p['residualInput'] = self.origins[name]
                    outputs.append(p)
                return value, outputs
            elif isinstance(stmt, ast.For) and self.loop(stmt):
                continue
            elif isinstance(stmt, ast.If) and (self.padding(stmt) or self.optional(stmt)):
                continue
            elif isinstance(stmt, ast.If) and guarded is None and (guarded := self.guarded_return(stmt)) is not None:
                continue
            elif not isinstance(stmt, (ast.Assert, ast.Pass)):
                # Do not carry stale assignments past unsupported control flow.
                for part in ast.walk(stmt):
                    self.reader.tick()
                    if isinstance(part, ast.Return):
                        return None, []
                    if isinstance(part, (ast.Name, ast.Attribute)) and isinstance(part.ctx, (ast.Store, ast.Del)):
                        self.assign(part, None)
        return None, []


def derive_ports(graph):
    try:
        Reader(graph).run()
    except (Limit, RecursionError):
        # Optional evidence is all-or-nothing when an analysis budget expires.
        pass
