"""Bounded syntax evidence for a selected entry. Never instantiate a project object."""
import ast
import math
from dataclasses import dataclass
from studio_construct import UNKNOWN, assignment, binary, config_factory, dotted, location, numeric, Truncated
from studio_recommend import InputHints, attention_hint, folded_output


def parameters(fn, method):
    args = fn.args
    pos = args.posonlyargs + args.args
    defaults = [None] * (len(pos) - len(args.defaults)) + args.defaults
    for arg, default in list(zip(pos, defaults))[int(method):]:
        yield arg, default, False
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        yield arg, default, True


def entry_point(project, key, config):
    file, name = key
    if key not in project.defs:
        return dict(kind='instance', name=name, **location(file, project.values[key]))
    obj = project.defs[key]
    cls = key in project.classes
    entry = dict(name=name, kind='class' if cls else 'factory', **location(file, obj))
    fn = next((project.methods[k]['__init__'] for k in project.lineage(key)
               if '__init__' in project.methods[k]), None) if cls else obj
    if fn:
        required = [a.arg for a, default, _ in parameters(fn, cls) if default is None]
        if config:
            param, (source, preset) = config
            entry.update(kind='preset', preset=dict(name=preset, param=param, file=source))
            required = [n for n in required if n != param]
        elif not cls and config_factory(fn):
            entry['kind'] = 'configFactory'
            required = []
        if len(required) > 64 or any(len(name) > 128 for name in required):
            raise Truncated
        if required:
            entry['required'] = required
    return entry


def positive(n):
    return type(n) is int and 0 < n <= 2**31


def literal(expr):
    return expr.value if isinstance(expr, ast.Constant) else UNKNOWN


def items(expr):
    return expr.elts if isinstance(expr, (ast.List, ast.Tuple)) else ()


def mapping(expr):
    if isinstance(expr, ast.Dict):
        return {literal(k): v for k, v in zip(expr.keys, expr.values) if isinstance(literal(k), str)}
    return {}


def sample_shape(expr, env, graph, file):
    """Read sizes only. No tensor data or arbitrary string values leave this pass."""
    graph.step()
    read = lambda e: sample_shape(e, env, graph, file)
    if isinstance(expr, ast.Name):
        return env.get(expr.id)
    if isinstance(expr, ast.IfExp):
        yes, no = read(expr.body), read(expr.orelse)
        return yes if yes == no else None
    if isinstance(expr, ast.UnaryOp):
        return read(expr.operand)
    if isinstance(expr, ast.Compare):
        return read(expr.left)
    if isinstance(expr, ast.BinOp):
        a, b = read(expr.left), read(expr.right)
        if numeric(literal(expr.left)):
            return b
        if numeric(literal(expr.right)):
            return a
        if a and b:
            n = max(len(a), len(b))
            pairs = list(zip([1] * (n-len(a)) + a, [1] * (n-len(b)) + b))
            if all(i == j or 1 in (i, j) for i, j in pairs):
                return [max(i, j) for i, j in pairs]
    if not isinstance(expr, ast.Call):
        return None
    args = expr.args
    op = graph.project.symbol(file, expr.func)
    if op == 'torch.tensor' and args:
        shape, value = [], args[0]
        while items(value) and len(shape) < 12:
            shape.append(len(items(value)))
            value = items(value)[0]
        return shape if shape and numeric(literal(value)) else None
    if op == 'torch.arange' and len(args) == 1 and positive(literal(args[0])):
        return [literal(args[0])]
    if op == 'torch.randint' and args:
        args = args[-1:]
    elif op not in ('torch.randn', 'torch.ones', 'torch.zeros', 'torch.empty', 'torch.rand'):
        if not isinstance(expr.func, ast.Attribute):
            return None
        if expr.func.attr in ('masked_fill', 'to', 'long', 'bool', 'float', 'sin', 'cos', 'clone'):
            return read(expr.func.value)
        if expr.func.attr == 'unsqueeze' and len(args) == 1:
            shape, dim = read(expr.func.value), literal(args[0])
            if shape and len(shape) < 12 and type(dim) is int and -len(shape)-1 <= dim <= len(shape):
                i = dim % (len(shape) + 1)
                return shape[:i] + [1] + shape[i:]
        if expr.func.attr not in ('view', 'reshape'):
            return None
    if len(args) == 1 and items(args[0]):
        args = items(args[0])
    if 0 < len(args) <= 12 and all(positive(literal(a)) for a in args):
        return [literal(a) for a in args]


def examples(graph, file, inputs):
    project = graph.project
    key = file, 'build_input'
    seen = set()
    while key in project.defs and key not in seen and len(seen) < 8:
        seen.add(key)
        fn = project.defs[key]
        if not isinstance(fn, ast.FunctionDef):
            return
        file, env = key[0], {}
        graph.used.add(file)
        for stmt in fn.body:
            graph.step()
            name, value = assignment(stmt)
            if name:
                env[name] = sample_shape(value, env, graph, file)
            if not isinstance(stmt, ast.Return):
                continue
            value = stmt.value
            if isinstance(value, ast.Call):
                key = project.resolve(file, value.func)
                break
            data = mapping(value)
            if data:
                args, kwargs = data.get('args'), data.get('kwargs')
            elif len(items(value)) == 2 and isinstance(value.elts[1], ast.Dict):
                args, kwargs = value.elts
            else:
                return
            named = mapping(kwargs)
            for i, field in enumerate(inputs):
                expr = named.get(field['name'])
                if i < len(items(args)) and not field.get('keywordOnly'):
                    expr = items(args)[i]
                shape = sample_shape(expr, env, graph, file)
                if shape and field['kind'] in ('unknown', 'tensor'):
                    field.update(example=shape, kind='tensor')
            return
        else:
            return


@dataclass(eq=False)
class Axis:
    label: str
    size: int = 0
    multiple: int = 1
    conflict: bool = False
    minimum: int = 1

    def fix(self, n):
        if positive(n):
            if self.size and self.size != n:
                self.conflict = True
            self.size = n


SYMBOLS = {'batch': 'B', 'batch_size': 'B', 'bs': 'B', 'height': 'H', 'width': 'W', 'orig_h': 'H', 'orig_w': 'W',
           'channels': 'C', 'seq_len': 'S', 'length': 'L', 'time': 'T', 'features': 'F'}
DTYPES = {name: name for name in ('float32', 'float64', 'float16', 'bfloat16', 'int64', 'int32',
                                  'int16', 'int8', 'uint8', 'bool')}
DTYPES.update(float='float32', double='float64', half='float16', long='int64', int='int32')


def symbol(name):
    return SYMBOLS.get(name.lower(), name.capitalize() if len(name) <= 16 and name.isascii() else 'D')


def tensor_of(expr):
    if isinstance(expr, ast.Attribute) and expr.attr == 'shape':
        return dotted(expr.value)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == 'size' and not expr.args:
        return dotted(expr.func.value)
    return ''


class Constraints:
    """Propagate input identities down unmodified argument ports and read guards in scope."""
    def __init__(self, graph, fields):
        self.graph, self.fields = graph, fields
        self.axes, self.conditions, self.notes = {}, {}, {}
        self.pending, self.minimums, self.warnings = [], [], []
        self.masks = []
        self.shared = []
        self.projections = []

    def note(self, index, text):
        notes = self.notes.setdefault(index, [])
        if len(notes) < 5 and text not in notes:
            notes.append(text)

    def declare(self, index, names, evidence):
        if index is None or not 0 < len(names) <= 12:
            return []
        self.fields[index]['kind'] = 'tensor'
        axes = self.axes.setdefault(index, [Axis(s) for s in names])
        if len(axes) != len(names):
            self.note(index, '不同路径的轴数有差异')
            return []
        self.note(index, evidence)
        for j, axis in enumerate(axes):
            if axis.label == 'D'+str(j):
                axis.label = names[j]
        return axes

    def inspect(self, node, bindings):
        file, fn = self.graph.forwards[node['id']][0]
        env = self.graph.forward_scopes[node['id']].copy()
        self.graph.step(len(env))
        ports = {arg.arg: bindings[i] for i, (arg, _, _) in enumerate(parameters(fn, True)) if i in bindings}
        hints = InputHints(self, node, file, fn, ports, env, symbol) if node['id'] == 1 else None

        def value(expr):
            self.graph.step()
            if isinstance(expr, ast.BinOp):
                return binary(expr.op, value(expr.left), value(expr.right))
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub) and type(literal(expr.operand)) is int:
                return -literal(expr.operand)
            if isinstance(expr, ast.Subscript):
                key, sub = tensor_of(expr.value), expr.slice
            elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == 'size' and len(expr.args) == 1:
                key, sub = dotted(expr.func.value), expr.args[0]
            else:
                return env.get(dotted(expr), literal(expr))
            axes, i = self.axes.get(ports.get(key), []), value(sub)
            if type(i) is int and -len(axes) <= i < len(axes):
                return axes[i]
            return UNKNOWN

        def equal(left, right, condition):
            self.graph.step()
            if isinstance(left, ast.Attribute) and left.attr == 'dtype' and condition is None:
                index = ports.get(dotted(left.value))
                module, _, name = self.graph.project.symbol(file, right).rpartition('.')
                if index is not None and module == 'torch' and name in DTYPES:
                    self.fields[index].update(kind='tensor', dtype=DTYPES[name], dtypeFixed=True)
                    self.note(index, 'dtype 校验')
                return
            if items(left) and len(items(left)) == len(items(right)):
                for a, b in zip(items(left), items(right)):
                    equal(a, b, condition)
                return
            if condition is not None and not tensor_of(left):
                # A conditional constraint on just one dimension cannot be
                # promoted to a global requirement for every branch.
                return
            if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod) and literal(right) == 0:
                axis, divisor = value(left.left), value(left.right)
                if isinstance(axis, Axis) and positive(divisor):
                    n = math.lcm(axis.multiple, divisor)
                    if positive(n):
                        axis.multiple = n
                return
            index = ports.get(tensor_of(left))
            other = ports.get(tensor_of(right))
            if index is not None and other is not None and condition is None:
                self.shared.append((index, other))
                return
            if index is not None and 0 < len(items(right)) <= 12:
                dims = [value(a) for a in items(right)]
                if condition is not None and condition != index:
                    self.conditions[index] = (condition, dims)
                    return
                axes = self.declare(index, ['D'+str(i) for i in range(len(dims))], 'shape 校验')
                for i, (axis, dim) in enumerate(zip(axes, dims)):
                    if isinstance(dim, Axis):
                        axes[i] = dim
                    else:
                        axis.fix(dim)
                return
            if (isinstance(left, ast.Attribute) and left.attr == 'ndim' or isinstance(left, ast.Call)
                    and isinstance(left.func, ast.Attribute) and left.func.attr == 'dim'):
                obj = left.value if isinstance(left, ast.Attribute) else left.func.value
                n = value(right)
                if positive(n) and n <= 12:
                    self.declare(ports.get(dotted(obj)), ['D'+str(i) for i in range(n)], '秩校验')
            a, b = value(left), value(right)
            if isinstance(a, Axis):
                a.fix(b)
            elif positive(b) and isinstance(left, (ast.Subscript, ast.Call)):
                if isinstance(left, ast.Subscript):
                    key, dim = tensor_of(left.value), value(left.slice)
                elif isinstance(left.func, ast.Attribute) and left.func.attr == 'size' and len(left.args) == 1:
                    key, dim = dotted(left.func.value), value(left.args[0])
                else:
                    return
                if key in ports and type(dim) is int:
                    self.pending.append((ports[key], dim, b))

        def lower_bound(expr, bound, strict):
            limit = value(bound)
            if type(limit) is not int or not positive(limit + int(strict)):
                return
            limit += int(strict)
            axis = value(expr)
            if isinstance(axis, Axis):
                axis.minimum = max(axis.minimum, limit)
                return
            # A direct x.size(i) check can precede a convolution or a shape
            # unpacking that establishes the rank. Apply only after that is known.
            if isinstance(expr, ast.Subscript):
                key, dim = tensor_of(expr.value), value(expr.slice)
            elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == 'size' and len(expr.args) == 1:
                key, dim = dotted(expr.func.value), value(expr.args[0])
            else:
                return
            if key in ports and type(dim) is int:
                self.minimums.append((ports[key], dim, limit))

        def guard(test, success, condition):
            self.graph.step()
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And if success else ast.Or):
                for clause in test.values:
                    guard(clause, success, condition)
            elif isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.Is) if success else (ast.NotEq, ast.IsNot)):
                a, b = test.left, test.comparators[0]
                if items(a) and tensor_of(b) or isinstance(a, ast.Constant):
                    a, b = b, a
                equal(a, b, condition)
            elif condition is None and isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                op, a, b = test.ops[0], test.left, test.comparators[0]
                if isinstance(op, (ast.Gt, ast.GtE)) != success:
                    a, b = b, a
                lower_bound(a, b, isinstance(op, (ast.Gt, ast.Lt)) == success)
            elif not success and isinstance(test, ast.BinOp) and isinstance(test.op, ast.Mod):
                equal(test, ast.Constant(value=0), condition)

        def body(stmts, condition=None):
            for stmt in stmts:
                self.graph.step()
                if hints and stmts is fn.body:
                    hints.statement(stmt, value)
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target, expr = stmt.targets[0], stmt.value
                    index = ports.get(tensor_of(expr))
                    if index is not None and items(target) and all(isinstance(t, ast.Name) for t in target.elts):
                        axes = self.declare(index, [symbol(t.id) for t in target.elts], 'shape 解包')
                        env.update((t.id, a) for t, a in zip(target.elts, axes))
                    elif isinstance(target, ast.Name):
                        env[target.id] = value(expr)
                        if dotted(expr) in ports:
                            ports[target.id] = ports[dotted(expr)]
                        else:
                            ports.pop(target.id, None)
                elif isinstance(stmt, ast.Assert):
                    guard(stmt.test, True, condition)
                elif isinstance(stmt, ast.If):
                    test = stmt.test
                    if isinstance(stmt.body[0], ast.Raise):
                        guard(test, False, condition)
                    elif isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot)) and literal(test.comparators[0]) is None:
                        index = ports.get(dotted(test.left))
                        if index is not None:
                            if 'default' not in self.fields[index]:
                                self.fields[index].update(optional=True, default=None)
                                self.note(index, '可显式传入 None')
                            yes, no = (stmt.body, stmt.orelse) if isinstance(test.ops[0], ast.Is) else (stmt.orelse, stmt.body)
                            body(yes, index)
                            body(no)
        for part in ast.walk(fn):
            self.graph.step()
            if isinstance(part, ast.Call):
                attention_hint(self, file, fn, part, ports)
            if isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr == 'masked_fill' and part.args:
                mask = part.args[0]
                if isinstance(mask, ast.UnaryOp) and isinstance(mask.op, ast.Invert):
                    mask = mask.operand
                expanded = (isinstance(mask, ast.Call) and isinstance(mask.func, ast.Attribute)
                            and mask.func.attr == 'unsqueeze' and len(mask.args) == 1 and value(mask.args[0]) == -1)
                idx = ports.get(dotted(mask.func.value if expanded else mask))
                if idx is not None:
                    self.fields[idx].update(kind='tensor', dtype='bool')
                    self.note(idx, 'masked_fill 布尔掩码')
                    base = part.func.value
                    if expanded and isinstance(base, ast.Call) and base.args and dotted(base.args[0]) in ports:
                        name = dotted(base.func).removeprefix('self.')
                        dest = self.graph.paths.get('.'.join(filter(None, [node['path'], name])))
                        if dest and dest.get('operator', {}).get('kind') == 'Embedding':
                            self.masks.append((idx, ports[dotted(base.args[0])]))
        body(fn.body)

    def operator(self, node, port, index, transforms):
        op = node.get('operator', {})
        kind = op.get('kind', '')
        field = self.fields[index]
        if field['kind'] in ('bool', 'scalar'):
            return
        length = len(self.axes.get(index, []))
        if kind.startswith(('Conv', 'ConvTranspose')) and kind[-2:] in ('1d', '2d', '3d') and port == 0:
            n = int(kind[-2])
            names = ['B', 'C', *['D', 'H', 'W'][-n:]]
            if length == n+1:
                names = names[1:]
            axis, fixed = -n-1, op.get('inChannels')
        elif kind == 'MultiheadAttention' and port < 3:
            names = ['B', 'T' if index == 1 else 'S', 'E']
            if not op.get('batchFirst'):
                names[:2] = names[1::-1]
            axis, fixed = -1, op.get(('embedDim', 'kdim', 'vdim')[port])
        elif kind == 'Embedding' and port == 0:
            names = ['B', 'S']
            if length and length != 2:
                names = ['D'+str(i) for i in range(length)]
            field.setdefault('dtype', 'int64')
            axis, fixed = -1, None
        elif kind == 'Linear' and port == 0:
            names = ['B', 'F']
            if any(s['kind'] == 'Permute' for s in transforms) and length:
                names = ['D'+str(i) for i in range(length)]
            elif length == 3:
                names = ['B', 'T' if index == 1 else 'S', 'F']
            elif length and length != 2:
                names = ['D'+str(i) for i in range(length)]
            axis, fixed = -1, op.get('inFeatures')
        else:
            return
        position = list(range(len(names)))
        for step in reversed(transforms):
            if step['kind'] == 'Identity':
                continue
            if step['kind'] == 'SpatialPad':
                if len(names) != 4 or position.index(axis % len(names)) != 1:
                    return
                continue
            if step['kind'] == 'Transpose':
                a, b = step['dims']
                if not all(-len(names) <= i < len(names) for i in (a, b)):
                    return
                position[a], position[b] = position[b], position[a]
            elif step['kind'] == 'Permute' and len(step['dims']) == len(names):
                position = [position[step['dims'].index(i)] for i in range(len(names))]
            else:
                return
        dims = [names[i] for i in position]
        axes = self.declare(index, dims, kind + ' 输入推导')
        if axes:
            axes[position.index(axis % len(names))].fix(fixed)
            if kind in ('Conv1d', 'Conv2d', 'Conv3d') and not any(s['kind'] == 'SpatialPad' for s in transforms):
                def spatial(key):
                    nums = op.get(key)
                    if key == 'padding' and nums == 'valid':
                        nums = 0
                    return [nums] * n if type(nums) is int else nums if isinstance(nums, list) and len(nums) == n else [None] * n

                for j, (kernel, pad, dilation) in enumerate(zip(spatial('kernelSize'), spatial('padding'), spatial('dilation'))):
                    if positive(kernel) and positive(dilation) and type(pad) is int and pad >= 0:
                        dest = axes[position.index(len(names) - n + j)]
                        dest.minimum = max(dest.minimum, 1 + dilation * (kernel - 1) - 2 * pad)
        if transforms:
            self.note(index, ' → '.join(step['kind'] for step in transforms))

    def walk(self, root):
        # A transfer belongs to its owner. An owner on the right is an output,
        # never another input. Keep call sites separate across indexed containers.
        queue = [(root, {i: i for i in range(len(self.fields))}, {})]
        while queue:
            node, bindings, paths = queue.pop()
            self.graph.step(1 + len(bindings))
            if node.get('framework'):
                continue
            if self.graph.forwards.get(node['id']):
                self.inspect(node, {p: i for p, i in bindings.items()
                                    if all(s['kind'] == 'Identity' for s in paths.get(p, ()))})
                if node is root:
                    queue.extend(self.projections)
            for port, index in bindings.items():
                self.operator(node, port, index, paths.get(port, ()))
            children = {}
            for e in node.get('portEdges', []):
                self.graph.step()
                port = e['fromPort']
                if e['from'] != node['id'] or e['to'] == node['id'] or port not in bindings:
                    continue
                if e['modified'] and not e.get('transforms'):
                    continue
                chain = (*paths.get(port, ()), *e.get('transforms', ()))
                if len(chain) > 12:
                    continue
                refs, transforms = children.setdefault((e['to'], e['toCall']), ({}, {}))
                refs[e['toPort']] = bindings[port]
                transforms[e['toPort']] = chain
            queue.extend((self.graph.nodes[k-1], refs, transforms) for (k, _), (refs, transforms) in children.items())

    def finish(self):
        for i, other in self.shared:
            if i not in self.axes:
                i, other = other, i
            if i in self.axes and other not in self.axes:
                self.axes[other] = self.axes[i]
                self.fields[other]['kind'] = 'tensor'
                self.note(other, f"与 {self.fields[i]['name']} 同形状校验")
        for i, base in self.masks:
            if base in self.axes and i not in self.axes:
                self.axes[i] = self.axes[base]
                self.note(i, '与嵌入输入对齐的建议布局')
        for i, index, n in self.pending:
            axes = self.axes.get(i, [])
            if -len(axes) <= index < len(axes):
                axes[index].fix(n)
        for i, index, n in self.minimums:
            axes = self.axes.get(i, [])
            if -len(axes) <= index < len(axes):
                axes[index].minimum = max(axes[index].minimum, n)
        labels, allocated = {}, set()

        def render(axis):
            if axis.size and not axis.conflict and axis.size % axis.multiple == 0:
                return axis.size
            if axis not in labels:
                name = axis.label
                if name != 'B' and name in allocated:
                    k = 2
                    while name + str(k) in allocated:
                        k += 1
                    name += str(k)
                labels[axis] = name
                allocated.add(name)
            return labels[axis]

        for i, field in enumerate(self.fields):
            axes = self.axes.get(i, [])
            if axes:
                for key in ('recommendedShape', 'recommendedDtype', 'recommendation'):
                    field.pop(key, None)
                field['shape'] = [render(a) for a in axes]
                if any(a.conflict or a.size % a.multiple or (a.size and a.size < a.minimum) for a in axes):
                    self.warnings.append(f"{field['name']} 的静态维度约束冲突，请核对模型。")
                minimums = {str(j): a.minimum for j, a in enumerate(axes) if a.minimum > 1}
                if minimums:
                    field['minimum'] = minimums
                    self.note(i, '尺寸下限 ' + '、'.join(f'{render(axes[int(k)])} ≥ {v}' for k, v in minimums.items()))
                divisors = {str(j): a.multiple for j, a in enumerate(axes) if a.multiple > 1}
                if divisors:
                    field['divisible'] = divisors
                    self.note(i, '整除校验 ' + '、'.join(f'{render(axes[int(k)])} % {v} = 0' for k, v in divisors.items()))
                if i in self.conditions:
                    p, dims = self.conditions[i]
                    if len(axes) == len(dims):
                        param = self.fields[p]['name']
                        shape = [render(d) if isinstance(d, Axis) else d if positive(d) else render(a) for a, d in zip(axes, dims)]
                        field['whenNone'] = dict(param=param, shape=shape)
                        self.note(i, f'{param}=None 时要求 [{", ".join(map(str, shape))}]')
            if field['kind'] == 'tensor' and i in self.axes:
                field.setdefault('dtype', 'float32')
            if field.get('example'):
                self.note(i, 'build_input 示例仅供参考')
                sample = field['example']
                if axes and (len(sample) != len(axes) or any(a.size and a.size != n or n % a.multiple for a, n in zip(axes, sample))):
                    self.warnings.append(f"{field['name']} 的示例与推导形状不符，请核对入口。")
            if i in self.notes:
                field['evidence'] = '，'.join(self.notes[i])


def signature(graph, key, config):
    entry = entry_point(graph.project, key, config)
    root = graph.nodes[0]
    fields = []
    result = dict(entry=entry, inputs=fields)
    if root.get('framework'):
        entry.update(kind='unsupported', reason='合成调试仅支持 PyTorch 入口')
    if graph.forwards.get(1):
        file, fn = graph.forwards[1][0]
        if fn.args.vararg or fn.args.kwarg:
            entry.update(kind='unsupported', reason='前向包含未确定的可变参数')
        for arg, default, keyword in parameters(fn, True):
            if len(fields) >= 64 or len(arg.arg) > 128:
                raise Truncated
            v = literal(default)
            annotation = arg.annotation
            if isinstance(annotation, ast.Subscript) and dotted(annotation.value).split('.')[-1] == 'Optional':
                annotation = annotation.slice
            if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr) and literal(annotation.right) is None:
                annotation = annotation.left
            annotation = dotted(annotation).split('.')[-1]
            kind = 'unknown'
            if annotation == 'bool' or type(v) is bool:
                kind = 'bool'
            elif annotation in ('int', 'float') or numeric(v):
                kind = 'scalar'
            elif annotation == 'Tensor':
                kind = 'tensor'
            field = dict(name=arg.arg, source=location(file, arg), kind=kind)
            if keyword:
                field['keywordOnly'] = True
            if default is not None:
                field['optional'] = True
                if v is None or type(v) is bool or numeric(v):
                    field['default'] = v
            fields.append(field)
    elif root['type'] == 'MultiheadAttention' and root.get('operator'):
        fields.extend(dict(name=name, kind='tensor', source=root['source']) for name in ('query', 'key', 'value'))
    elif root.get('operator') or root.get('inputs') == ['input']:
        fields.append(dict(name='input', kind='unknown', source=root['source']))
    else:
        entry.update(kind='unsupported', reason='未能定位前向参数')
    examples(graph, key[0], fields)
    constraints = Constraints(graph, fields)
    constraints.walk(root)
    constraints.finish()
    if graph.forwards.get(1) and not root.get('framework'):
        output = folded_output(graph, fields)
        if output:
            result['outputs'] = [output]
    if constraints.warnings:
        result['warnings'] = constraints.warnings
    return result
