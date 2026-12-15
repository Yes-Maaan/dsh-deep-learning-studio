"""Bounded AST reduction. All objects here are analysis records, never project objects."""
import ast
from dataclasses import dataclass
import math
from studio_frameworks import CONTAINERS, SEQUENCES, LAYER_BASES, class_api, layer_api

DYNAMIC = '含动态分支或无法静态确定的表达式，仅展示可确认的源码引用。'
LIMIT = '已达到静态分析上限，结果可能不完整。请缩小项目范围后重试。'
UNKNOWN = object()
NO_RETURN = object()
OWNER = object()
EXTERNAL_BLOCKS = {'torchvision.models.swin_transformer.' + name for name in ('SwinTransformerBlock', 'SwinTransformerBlockV2')}
EXTERNAL_OPS = {'ops.misc.MLP', 'ops.misc.Permute', 'ops.stochastic_depth.StochasticDepth'}
EXTERNAL_OPS |= {'torchvision.' + op for op in EXTERNAL_OPS}
PARAMS = {
    'MultiheadAttention': [('embed_dim', 'embedDim'), ('num_heads', 'numHeads')],
    'Linear': [('in_features', 'inFeatures'), ('out_features', 'outFeatures')],
    'Embedding': [('num_embeddings', 'numEmbeddings'), ('embedding_dim', 'embeddingDim')],
    'Softmax': [('dim', 'dim')], 'LogSoftmax': [('dim', 'dim')],
    'LayerNorm': [('normalized_shape', 'normalizedShape')],
    'RMSNorm': [('normalized_shape', 'normalizedShape')],
}
for dimension in (1, 2, 3):
    for prefix in ('Conv', 'ConvTranspose'):
        PARAMS[f'{prefix}{dimension}d'] = [('in_channels', 'inChannels'), ('out_channels', 'outChannels'),
                                           ('kernel_size', 'kernelSize'), ('stride', 'stride')]


class Truncated(Exception):
    pass


@dataclass(eq=False)
class CallableRef:
    target: object  # (source file, declaration) or an imported symbol
    args: tuple = ()
    kwargs: dict = None


@dataclass(eq=False)
class Module:
    target: object
    file: str
    expr: ast.AST
    args: list
    kwargs: dict
    external: str = ''


def dotted(expr):
    parts = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return ''
    return '.'.join([expr.id, *reversed(parts)])


def assignment(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return dotted(stmt.targets[0]), stmt.value
    if isinstance(stmt, ast.AnnAssign):
        return dotted(stmt.target), stmt.value
    return '', None


def location(file, expr):
    return {'file': file, 'line': expr.lineno}


def numeric(value):
    return type(value) in (int, float) and abs(value) <= 2**31


def config_factory(fn):
    """Static analysis uses an empty mapping. Experiment runs pass checked settings."""
    if not isinstance(fn, ast.FunctionDef):
        return False
    pos = fn.args.posonlyargs + fn.args.args
    return (len(pos) - len(fn.args.defaults) == 1 and pos[0].arg == 'config'
            and None not in fn.args.kw_defaults)


def sequence(value):
    return isinstance(value, (list, tuple, range))


def member_name(value):
    return type(value) is str and 0 < len(value) <= 64 and (value.isidentifier() or value.isdecimal())


def truth(value):
    if value is None or type(value) in (bool, int, float) or sequence(value):
        return bool(value)
    return UNKNOWN


def binary(op, a, b):
    if not numeric(a) or not numeric(b):
        return UNKNOWN
    try:
        if isinstance(op, ast.Add):
            result = a + b
        elif isinstance(op, ast.Sub):
            result = a - b
        elif isinstance(op, ast.Mult):
            result = a * b
        elif isinstance(op, ast.Div):
            result = a / b
        elif isinstance(op, ast.FloorDiv):
            result = a // b
        elif isinstance(op, ast.Mod):
            result = a % b
        elif isinstance(op, ast.Pow) and type(b) is int and 0 <= b <= 31:
            result = a ** b
        else:
            return UNKNOWN
        return result if numeric(result) else UNKNOWN
    except ArithmeticError:
        return UNKNOWN


def compare(op, a, b):
    if a is UNKNOWN or b is UNKNOWN:
        return UNKNOWN
    if isinstance(op, (ast.Is, ast.IsNot)) and (a is None or b is None):
        return (a is b) == isinstance(op, ast.Is)
    if isinstance(a, str) or isinstance(b, str):
        if not all(type(v) in (str, int, bool) for v in (a,b)): return UNKNOWN
        if isinstance(op, ast.Eq): return a == b
        if isinstance(op, ast.NotEq): return a != b
    if numeric(a) and numeric(b) or type(a) is type(b) is bool:
        if isinstance(op, ast.Eq): return a == b
        if isinstance(op, ast.NotEq): return a != b
        if isinstance(op, ast.Gt): return a > b
        if isinstance(op, ast.GtE): return a >= b
        if isinstance(op, ast.Lt): return a < b
        if isinstance(op, ast.LtE): return a <= b
    return UNKNOWN


def builtin(symbol, args):
    # Never dispatch using getattr or a callable supplied by the source tree.
    if symbol == 'range' and 1 <= len(args) <= 3 and all(type(x) is int for x in args):
        if len(args) != 3 or args[2]:
            return range(*args)
    if symbol == 'len' and len(args) == 1 and sequence(args[0]):
        return len(args[0])
    if symbol == 'enumerate' and 1 <= len(args) <= 2 and sequence(args[0]) and type(args[-1] if len(args) == 2 else 0) is int:
        return enumerate(*args)
    if symbol in ('tuple', 'list') and not args:
        return [] if symbol == 'list' else ()
    if len(args) == 1 and numeric(args[0]):
        if symbol == 'int': return int(args[0])
        if symbol == 'float': return float(args[0])
        if symbol == 'math.ceil': return math.ceil(args[0])
        if symbol == 'math.floor': return math.floor(args[0])
    if symbol in ('sum', 'max', 'min'):
        items = args[0] if len(args) == 1 and sequence(args[0]) else args
        if items and len(items) <= 2048 and all(numeric(x) for x in items):
            value = sum(items) if symbol == 'sum' else max(items) if symbol == 'max' else min(items)
            return value if numeric(value) else UNKNOWN
    return UNKNOWN


def metadata(kind, values):
    fields = {'kind': kind}
    for key, label in [('num_heads', 'numHeads'), ('embed_dim', 'embedDim'), ('dim', 'embedDim')]:
        value = values.get(key)
        if type(value) is int and value > 0:
            fields[label] = value
    for key, label in [('window_size', 'windowSize'), ('shift_size', 'shiftSize')]:
        value = values.get(key)
        if sequence(value) and 0 < len(value) <= 4 and all(type(i) is int and i >= 0 for i in value):
            fields[label] = list(value)
    return fields


def window_contract(graph, file, fn, op):
    """Recognize a projection-based window helper that explicitly restores NHWC."""
    if not all(k in op for k in ('numHeads', 'windowSize', 'shiftSize')) or not isinstance(fn.body[-1], ast.Return):
        return False
    call = fn.body[-1].value
    if (not isinstance(call, ast.Call) or len(call.args) < 3 or len(fn.args.args) < 2
            or dotted(call.args[0]) != fn.args.args[1].arg
            or not all(dotted(a).endswith('.weight') for a in call.args[1:3])):
        return False
    helper = graph.project.defs.get((file, dotted(call.func)))
    if not isinstance(helper, ast.FunctionDef) or not helper.args.args or len(helper.body) < 4:
        return False
    crop, result = helper.body[-2:]
    key, value = assignment(crop)
    if (not key or not isinstance(result, ast.Return) or dotted(result.value) != key
            or not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute)
            or value.func.attr != 'contiguous' or not isinstance(value.func.value, ast.Subscript)):
        return False
    cut = value.func.value
    if dotted(cut.value) != key or not isinstance(cut.slice, ast.Tuple) or len(cut.slice.elts) != 4:
        return False
    if not all(isinstance(t, ast.Slice) and t.lower is None and t.step is None for t in cut.slice.elts):
        return False
    first, rows, cols, last = cut.slice.elts
    if first.upper is not None or last.upper is not None:
        return False
    shape = next((s.targets[0] for s in helper.body if isinstance(s, ast.Assign) and len(s.targets) == 1
                  and dotted(s.value) == helper.args.args[0].arg + '.shape'), None)
    if not isinstance(shape, ast.Tuple) or len(shape.elts) != 4 or not all(isinstance(a, ast.Name) for a in shape.elts):
        return False
    b, h, w, c = (a.id for a in shape.elts)
    if (dotted(rows.upper), dotted(cols.upper)) != (h, w):
        return False
    restored = softmax = False
    projections = 0
    for part in ast.walk(helper):
        graph.step()
        if not isinstance(part, ast.Call):
            continue
        symbol = graph.project.symbol(file, part.func)
        softmax |= symbol == 'torch.nn.functional.softmax'
        projections += symbol == 'torch.nn.functional.linear'
        if isinstance(part.func, ast.Attribute) and part.func.attr == 'reshape' and len(part.args) == 4:
            restored |= dotted(part.args[0]) == b and dotted(part.args[-1]) == c
    return restored and softmax and projections >= 2


def dimensions(operator, module):
    """Read only numeric constructor declarations and known PyTorch defaults."""
    kind = operator['kind']

    def arg(index, name, default=None):
        return module.args[index] if index < len(module.args) else module.kwargs.get(name, default)

    def size(field, value, minimum=1):
        if type(value) is int and value >= minimum:
            operator[field] = value
        elif sequence(value) and 0 < len(value) <= 3 and all(type(i) is int and i >= minimum for i in value):
            operator[field] = list(value)

    if kind == 'MultiheadAttention':
        batch = arg(9, 'batch_first', False)
        if type(batch) is bool:
            operator['batchFirst'] = batch
        for i, field in enumerate(('kdim', 'vdim'), 7):
            value = arg(i, field)
            size(field, operator.get('embedDim') if value is None else value)
    elif kind == 'Flatten':
        for i, (name, field, default) in enumerate((('start_dim', 'startDim', 1), ('end_dim', 'endDim', -1))):
            value = arg(i, name, default)
            if type(value) is int:
                operator[field] = value
    elif kind[-2:] in ('1d', '2d', '3d'):
        prefix = kind[:-2]
        if prefix in ('Conv', 'ConvTranspose'):
            size('stride', arg(3, 'stride', 1))
            padding = arg(4, 'padding', 0)
            if prefix == 'Conv' and padding in ('same', 'valid'):
                operator['padding'] = padding
            else:
                size('padding', padding, 0)
            size('dilation', arg(8 if prefix == 'ConvTranspose' else 5, 'dilation', 1))
            if prefix == 'ConvTranspose':
                size('outputPadding', arg(5, 'output_padding', 0), 0)
        elif prefix in ('MaxPool', 'AvgPool'):
            kernel, stride = arg(0, 'kernel_size'), arg(1, 'stride')
            size('kernelSize', kernel)
            size('stride', kernel if stride is None else stride)
            size('padding', arg(2, 'padding', 0), 0)
            size('dilation', arg(3, 'dilation', 1) if prefix == 'MaxPool' else 1)
            ceil = arg(5 if prefix == 'MaxPool' else 3, 'ceil_mode', False)
            if type(ceil) is bool:
                operator['ceilMode'] = ceil
        elif prefix in ('AdaptiveAvgPool', 'AdaptiveMaxPool'):
            size('outputSize', arg(0, 'output_size'))


class Construction:
    """Reduce expressions to scalars, sequences, configuration records and module declarations.

    Delay materialising modules until assigned a final path. This preserves list
    order, constructor forwarding and subclass overrides without duplicate nodes.
    """
    def __init__(self, project):
        self.project = project
        self.globals = {}
        self.forwards = {}
        self.forward_constants = {}
        self.forward_scopes = {}
        self.window_helpers = {}
        self.active = set()

    def construct(self, key, config, variant=None):
        if key not in self.project.defs and key in self.project.values:
            self.expand(None, '', self.constant(key), ())
            return
        kwargs = dict(variant['params']) if variant else {}
        if config:
            param, preset = config
            record = self.constant(preset)
            if variant:
                fields = variant['fields']
                if not isinstance(record, dict) or not fields.keys() <= record.keys():
                    raise ValueError('无法静态核验预设字段')
                record = {**record, **fields}
            kwargs[param] = record
        declaration = self.project.defs[key]
        args = [{}] if config_factory(declaration) else []
        root = self.invoke(CallableRef(key), args, kwargs, key[0], declaration)
        self.expand(None, '', root, ())

    def constant(self, key):
        if key not in self.globals:
            self.used.add(key[0])
            self.globals[key] = UNKNOWN
            self.globals[key] = self.value(self.project.values[key], key[0], {})
        return self.globals[key]

    def value(self, expr, file, env):
        self.step()
        read = lambda e: self.value(e, file, env)
        if isinstance(expr, ast.Constant):
            v = expr.value
            return v if v is None or type(v) is bool or numeric(v) or member_name(v) else UNKNOWN
        if isinstance(expr, ast.JoinedStr):
            parts = []
            for part in expr.values:
                if isinstance(part, ast.Constant) and member_name(part.value):
                    parts.append(part.value)
                elif isinstance(part, ast.FormattedValue) and not part.format_spec and part.conversion == -1:
                    v = read(part.value)
                    if type(v) is not int: return UNKNOWN
                    parts.append(str(v))
                else:
                    return UNKNOWN
            value = ''.join(parts)
            return value if member_name(value) else UNKNOWN
        if isinstance(expr, ast.Dict):
            result = {}
            for key, item in zip(expr.keys, expr.values):
                name = read(key)
                if not member_name(name) or len(result) >= 2048: return UNKNOWN
                result[name] = read(item)
            return result
        if isinstance(expr, (ast.Name, ast.Attribute)):
            key = dotted(expr)
            if key in env:
                return env[key]
            if isinstance(expr, ast.Attribute):
                base = read(expr.value)
                if isinstance(base, dict):
                    return base.get(expr.attr, UNKNOWN)
                if isinstance(base, CallableRef) and base.target in self.project.classes:
                    for cls in self.project.lineage(base.target):
                        for stmt in self.project.defs[cls].body:
                            self.step()
                            name, value = assignment(stmt)
                            if name == expr.attr and isinstance(value, ast.Constant) and numeric(value.value):
                                self.used.add(cls[0])
                                return value.value
                if key.partition('.')[0] in env:
                    return UNKNOWN
            target = self.project.resolve(file, expr)
            if target in self.project.values:
                return self.constant(target)
            if target in self.project.defs:
                return CallableRef(target)
            symbol = self.project.symbol(file, expr)
            if key.partition('.')[0] in self.project.names[file] or symbol in (
                    'len', 'enumerate', 'range', 'max', 'min', 'sum', 'int', 'float', 'list', 'tuple'):
                return CallableRef(symbol)
        elif isinstance(expr, ast.Subscript):
            base, index = read(expr.value), read(expr.slice)
            if isinstance(base, dict) and member_name(index):
                return base.get(index, UNKNOWN)
            if sequence(base) and type(index) is int and -len(base) <= index < len(base):
                return base[index]
        elif isinstance(expr, ast.UnaryOp):
            v = read(expr.operand)
            if isinstance(expr.op, ast.Not) and truth(v) is not UNKNOWN:
                return not truth(v)
            if numeric(v) and isinstance(expr.op, (ast.USub, ast.UAdd)):
                return -v if isinstance(expr.op, ast.USub) else v
        elif isinstance(expr, ast.BinOp):
            a, b = read(expr.left), read(expr.right)
            if isinstance(expr.op, ast.Mod) and isinstance(expr.left, ast.Constant) and type(b) is int:
                template = expr.left.value
                if isinstance(template,str) and template.endswith('%d') and member_name(template[:-2]):
                    name = template[:-2] + str(b)
                    return name if member_name(name) else UNKNOWN
            if isinstance(expr.op, ast.Add) and type(a) is type(b) and type(a) in (list, tuple):
                self.step(len(a) + len(b))
                if len(a) + len(b) <= 2048:
                    return a + b
            if isinstance(expr.op, ast.Mult) and type(a) in (list, tuple) and type(b) is int and 0 <= b <= 2048:
                self.step(len(a) * b)
                if len(a) * b <= 2048:
                    return a * b
            return binary(expr.op, a, b)
        elif isinstance(expr, ast.Compare) and len(expr.ops) == 1:
            return compare(expr.ops[0], read(expr.left), read(expr.comparators[0]))
        elif isinstance(expr, ast.BoolOp):
            for clause in expr.values:
                value = read(clause)
                state = truth(value)
                if state is UNKNOWN or state == isinstance(expr.op, ast.Or):
                    return value if state is not UNKNOWN else UNKNOWN
            return value
        elif isinstance(expr, ast.IfExp):
            state = truth(read(expr.test))
            if state is not UNKNOWN:
                return read(expr.body if state else expr.orelse)
        elif isinstance(expr, (ast.List, ast.Tuple)):
            items = self.arguments(expr.elts, file, env)
            if items is not UNKNOWN:
                return tuple(items) if isinstance(expr, ast.Tuple) else items
        elif isinstance(expr, (ast.ListComp, ast.GeneratorExp)):
            items = []
            def collect(index, scope):
                self.step()
                if index == len(expr.generators):
                    items.append(self.value(expr.elt, file, scope))
                    return True
                gen = expr.generators[index]
                seq = self.value(gen.iter, file, scope)
                if gen.is_async or not (sequence(seq) or isinstance(seq, enumerate)):
                    return False
                for item in seq:
                    self.step()
                    self.assign(gen.target, item, scope)
                    tests = [truth(self.value(t, file, scope)) for t in gen.ifs]
                    if UNKNOWN in tests:
                        return False
                    if all(tests) and not collect(index + 1, scope):
                        return False
                    if len(items) >= 2048:
                        self.project.warn(LIMIT)
                        break
                return True
            self.step(len(env))
            if collect(0, env.copy()):
                return items
            self.project.warn(DYNAMIC)
        elif isinstance(expr, ast.Call):
            if (isinstance(expr.func, ast.Attribute) and expr.func.attr == 'get'
                    and 1 <= len(expr.args) <= 2 and not expr.keywords):
                base, name = read(expr.func.value), read(expr.args[0])
                if isinstance(base, dict) and member_name(name):
                    return base.get(name, read(expr.args[1]) if len(expr.args) == 2 else None)
                return UNKNOWN
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ('eval', 'to', 'cpu', 'cuda'):
                base = read(expr.func.value)
                return base if isinstance(base, Module) else UNKNOWN
            ref = read(expr.func)
            if ref is UNKNOWN and OWNER in env and isinstance(expr.func,ast.Attribute) and dotted(expr.func.value)=='self':
                # Method-local bindings are isolated. Only the owner's declared
                # attributes carry over between constructor helpers.
                for cls in self.project.lineage(env[OWNER]):
                    fn = self.project.methods[cls].get(expr.func.attr)
                    if not fn: continue
                    if fn in self.active or len(self.active)>=32 or fn.decorator_list or fn.name.startswith('__'):
                        self.project.warn(DYNAMIC)
                        return UNKNOWN
                    args, kwargs = self.call_args(expr,file,env)
                    if args is UNKNOWN or kwargs is UNKNOWN: return UNKNOWN
                    self.used.add(cls[0])
                    local = self.bind(fn,cls[0],args,kwargs,True)
                    local['self'],local[OWNER]=env['self'],env[OWNER]
                    self.active.add(fn)
                    try:
                        return self.block(fn.body,cls[0],local,cls)
                    finally:
                        self.active.remove(fn)
            if isinstance(ref, CallableRef):
                args, kwargs = self.call_args(expr, file, env)
                if args is not UNKNOWN and kwargs is not UNKNOWN:
                    return self.invoke(ref, args, kwargs, file, expr)
                self.project.warn(DYNAMIC)
        return UNKNOWN

    def arguments(self, expressions, file, env):
        result = []
        for expr in expressions:
            if isinstance(expr, ast.Starred):
                values = self.value(expr.value, file, env)
                if not sequence(values):
                    return UNKNOWN
                self.step(len(values))
                result.extend(values)
            else:
                result.append(self.value(expr, file, env))
        return result

    def call_args(self, expr, file, env):
        args = self.arguments(expr.args, file, env)
        kwargs = {}
        for kw in expr.keywords:
            value = self.value(kw.value, file, env)
            if kw.arg:
                kwargs[kw.arg] = value
            elif isinstance(value, dict):
                self.step(len(value))
                kwargs.update(value)
            else:
                return args, UNKNOWN
        return args, kwargs

    def bind(self, fn, file, args, kwargs, method):
        params = (fn.args.posonlyargs + fn.args.args)[int(method):]
        self.step(len(params) + len(fn.args.kwonlyargs) + len(args) + len(kwargs))
        names = [p.arg for p in params + fn.args.kwonlyargs]
        env = dict.fromkeys(names, UNKNOWN)
        for p, default in zip(reversed(params), reversed(fn.args.defaults)):
            env[p.arg] = self.value(default, file, {})
        for p, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            if default:
                env[p.arg] = self.value(default, file, {})
        env.update((p.arg, v) for p, v in zip(params, args))
        if fn.args.vararg:
            env[fn.args.vararg.arg] = tuple(args[len(params):])
        if fn.args.kwarg:
            env[fn.args.kwarg.arg] = {k: v for k, v in kwargs.items() if k not in env}
        env.update((k, v) for k, v in kwargs.items() if k in env)
        return env

    def invoke(self, ref, args, kwargs, file, expr):
        target = ref.target
        if ref.args or ref.kwargs:
            self.step(len(ref.args) + len(ref.kwargs or {}))
            args = [*ref.args, *args]
            kwargs = {**(ref.kwargs or {}), **kwargs}
        if target in self.project.classes:
            return Module(target, file, expr, args, kwargs)
        if target in self.project.defs:
            obj = self.project.defs[target]
            self.used.add(target[0])
            if target in self.active or len(self.active) >= 32:
                self.project.warn(DYNAMIC)
                return UNKNOWN
            self.active.add(target)
            try:
                if isinstance(obj, ast.FunctionDef):
                    # Only module-producing factories are reduced. Never follow
                    # general Python calls, decorators, hooks or tensor methods.
                    scope = self.bind(obj, target[0], args, kwargs, False)
                    refs = {name: v.target for name, v in scope.items() if isinstance(v, CallableRef)}
                    if self.project.factory_target(target, refs) is None:
                        return UNKNOWN
                    return self.block(obj.body, target[0], scope)
                fields = [(s.target.id, s.value) for s in obj.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
                if fields and '__init__' not in self.project.methods[target]:
                    record = {name: self.value(default, target[0], {}) for name, default in fields}
                    record.update((name, v) for (name, _), v in zip(fields, args))
                    record.update((name, v) for name, v in kwargs.items() if name in record)
                    return record
            finally:
                self.active.remove(target)
            return UNKNOWN
        if target == 'functools.partial' and args and isinstance(args[0], CallableRef):
            fn = args[0]
            self.step(len(fn.args) + len(fn.kwargs or {}))
            return CallableRef(fn.target, (*fn.args, *args[1:]), {**(fn.kwargs or {}), **kwargs})
        if target == 'typing.cast' and len(args) == 2:
            return args[1]
        if target == 'collections.OrderedDict' and not kwargs:
            if not args: return {}
            if len(args)==1 and sequence(args[0]) and len(args[0])<=2048:
                data = {}
                for item in args[0]:
                    self.step()
                    if not sequence(item) or len(item)!=2 or not member_name(item[0]): return UNKNOWN
                    data[item[0]]=item[1]
                return data
        kind = target.split('.')[-1]
        if layer_api(target):
            return Module(target, file, expr, args, kwargs)
        if target in EXTERNAL_OPS:
            return Module(target, file, expr, args, kwargs, target)
        return builtin(target, args) if not kwargs else UNKNOWN

    def assign(self, target, value, env):
        if isinstance(target, (ast.Tuple, ast.List)):
            values = value if sequence(value) and len(value) == len(target.elts) else [UNKNOWN] * len(target.elts)
            self.step(len(target.elts))
            for part, item in zip(target.elts, values):
                self.assign(part, item, env)
        elif isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, ast.Attribute) and dotted(target.value) == 'self' and 'self' in env:
            env['self'][target.attr] = value

    def block(self, body, file, env, owner=None):
        for stmt in body:
            self.step()
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                value = self.value(stmt.value, file, env)
                for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                    if isinstance(target,ast.Subscript):
                        dest = self.value(target.value,file,env)
                        key = self.value(target.slice,file,env)
                        if isinstance(dest,dict) and member_name(key) and len(dest)<2048:
                            dest[key]=value
                        elif isinstance(value,Module): self.project.warn(DYNAMIC)
                    else:
                        self.assign(target, value, env)
            elif isinstance(stmt, ast.AugAssign):
                left, right = self.value(stmt.target,file,env), self.value(stmt.value,file,env)
                if isinstance(stmt.op,ast.Add) and isinstance(left,list) and sequence(right):
                    if len(left)+len(right)>2048: raise Truncated
                    self.step(len(right))
                    left.extend(right)
                else:
                    self.assign(stmt.target, binary(stmt.op,left,right),env)
            elif isinstance(stmt, ast.Return):
                return self.value(stmt.value, file, env)
            elif isinstance(stmt, ast.If):
                state = truth(self.value(stmt.test, file, env))
                if state is UNKNOWN:
                    self.uncertain(stmt, env)
                    if any(isinstance(part, ast.Return) for part in ast.walk(stmt)):
                        return UNKNOWN
                    continue
                result = self.block(stmt.body if state else stmt.orelse, file, env, owner)
                if result is not NO_RETURN:
                    return result
            elif isinstance(stmt, ast.For):
                seq = self.value(stmt.iter, file, env)
                if not (sequence(seq) or isinstance(seq, enumerate)) or stmt.orelse:
                    self.uncertain(stmt, env)
                    continue
                for item in seq:
                    self.step()
                    self.assign(stmt.target, item, env)
                    result = self.block(stmt.body, file, env, owner)
                    if result is not NO_RETURN:
                        return result
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if not isinstance(call.func, ast.Attribute):
                    continue
                base = call.func.value
                if owner and call.func.attr == '__init__' and isinstance(base, ast.Call) and dotted(base.func) == 'super':
                    args, kwargs = self.call_args(call, file, env)
                    if args is not UNKNOWN and kwargs is not UNKNOWN:
                        self.parent_init(owner, args, kwargs, env['self'], call)
                elif call.func.attr in ('add_module','register_module') and len(call.args)==2:
                    dest = self.value(base,file,env)
                    name, child = (self.value(v,file,env) for v in call.args)
                    if isinstance(dest,Module) and dest.target in ('torch.nn.Sequential','torch.nn.ModuleDict'):
                        if not dest.args: dest.args.append({})
                        elif not isinstance(dest.args[0],dict):
                            self.step(len(dest.args))
                            dest.args=[{str(i):v for i,v in enumerate(dest.args)}]
                        dest=dest.args[0]
                    if isinstance(dest,dict) and member_name(name) and isinstance(child,Module) and len(dest)<2048:
                        dest[name]=child
                    else:
                        self.project.warn(DYNAMIC)
                elif call.func.attr in ('append', 'extend') and len(call.args) == 1:
                    items = self.value(base, file, env)
                    if isinstance(items, Module) and isinstance(items.target,str) and items.target.rsplit('.',1)[-1] in CONTAINERS-SEQUENCES:
                        if not items.args:
                            items.args.append([])
                        items = items.args[0]
                    if isinstance(items, list):
                        value = self.value(call.args[0], file, env)
                        added = [value] if call.func.attr == 'append' else value
                        if sequence(added) and len(items) + len(added) <= 2048:
                            self.step(len(added))
                            items.extend(added)
                        else:
                            self.project.warn(LIMIT if sequence(added) else DYNAMIC)
            elif isinstance(stmt, (ast.Try, ast.While, ast.With)):
                self.uncertain(stmt, env)
            elif isinstance(stmt, (ast.Break, ast.Continue, ast.Raise)):
                self.project.warn(DYNAMIC)
                return UNKNOWN
        return NO_RETURN

    def uncertain(self, stmt, env):
        # Invalidate bindings touched by an unknown branch. Do not pick one
        # branch or silently retain the value from before an unknown write.
        for part in ast.walk(stmt):
            self.step()
            if isinstance(part, (ast.Name, ast.Attribute)) and isinstance(part.ctx, ast.Store):
                self.assign(part, UNKNOWN, env)
            if isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr in ('append', 'extend'):
                self.assign(part.func.value, UNKNOWN, env)
        self.project.warn(DYNAMIC)

    def init(self, key, args, kwargs, attrs, expr):
        self.used.add(key[0])
        if key in self.active or len(self.active) >= 32:
            self.project.warn(DYNAMIC)
            return {}
        self.active.add(key)
        try:
            fn = self.project.methods[key].get('__init__')
            if not fn:
                self.parent_init(key, args, kwargs, attrs, expr)
                return {}
            env = self.bind(fn, key[0], args, kwargs, True)
            env['self'] = attrs
            env[OWNER] = key
            self.block(fn.body, key[0], env, key)
            return env
        finally:
            self.active.remove(key)

    def parent_init(self, key, args, kwargs, attrs, expr):
        bases = self.project.bases[key]
        if len(bases) != 1:
            self.project.warn(DYNAMIC)
            return
        base = bases[0]
        if base in self.project.classes:
            self.init(base, args, kwargs, attrs, expr)
        elif base == 'torch.nn.Sequential':
            members = args[0] if len(args)==1 and isinstance(args[0],dict) else {str(i):v for i,v in enumerate(args)}
            attrs.update(members)
        elif base in EXTERNAL_BLOCKS:
            # Import-qualified torchvision contract, SwinTransformerBlock and
            # SwinTransformerBlockV2.__init__. Attributes can be overridden by
            # subsequent local assignments. No external forward is assumed.
            names = ['dim', 'num_heads', 'window_size', 'shift_size', 'mlp_ratio', 'dropout',
                     'attention_dropout', 'stochastic_depth_prob', 'norm_layer', 'attn_layer']
            values = {**dict(zip(names, args)), **kwargs}
            dim = values.get('dim', UNKNOWN)
            norm = values.get('norm_layer', CallableRef('torch.nn.LayerNorm'))
            attn = values.get('attn_layer', CallableRef('ShiftedWindowAttentionV2' if base.endswith('V2') else 'ShiftedWindowAttention'))
            for name, ref in [('norm1', norm), ('attn', attn), ('stochastic_depth', CallableRef('StochasticDepth')),
                              ('norm2', norm), ('mlp', CallableRef('MLP'))]:
                if isinstance(ref, CallableRef) and (ref.target in self.project.classes or isinstance(ref.target, str)):
                    attrs[name] = Module(ref.target, key[0], expr, [dim], values if name == 'attn' else {}, base)
            self.project.warn('部分成员来自外部 torchvision 父类声明，位置指向本地父类构造调用，未读取外部实现。')
        elif base not in LAYER_BASES:
            self.project.warn('部分外部父类无法解析，仅展示本地声明。')

    def super_forward(self, node, file=None, fn=None):
        chain = self.forwards.get(node['id'], [])
        for index, (source, method) in enumerate(chain[:-1]):
            if fn is None or (source == file and method is fn):
                result = chain[index + 1]
                self.used.add(result[0])
                return result
        return None

    def expand(self, parent, name, module, stack):
        self.step()
        if not isinstance(module, Module):
            self.project.warn(DYNAMIC)
            return None
        key = module.target
        if len(stack) >= 32 or key in stack or id(module) in stack:
            self.project.warn(DYNAMIC)
            return None
        self.used.add(module.file)
        if key not in self.project.classes:
            kind = key.split('.')[-1]
            node = self.node(parent, name, kind, module.file, module.expr)
            if not node:
                return None
            if module.external:
                node['external'] = module.external
            family = layer_api(key)
            if family and family.name != 'PyTorch':
                node['framework'] = family.name
                if kind in CONTAINERS:
                    self.container(node, module, stack + (id(module),))
                # Keep framework-specific layer names. Never infer PyTorch
                # formulas, bias rules or layouts merely from a matching name.
                return node
            operator = node['operator'] = metadata(kind, module.kwargs) if 'num_heads' in module.kwargs else {'kind': kind}
            for index, (param, field) in enumerate(PARAMS.get(kind, [])):
                v = module.args[index] if index < len(module.args) else module.kwargs.get(param)
                if type(v) is int and (field == 'dim' or v > 0):
                    operator[field] = [v] if field == 'normalizedShape' else v
                elif field in ('normalizedShape', 'kernelSize', 'stride') and sequence(v) and 0 < len(v) <= 8 and all(type(i) is int and i > 0 for i in v):
                    operator[field] = list(v)
            if family:
                dimensions(operator, module)
            if module.external in EXTERNAL_OPS and kind == 'MLP':
                dim = module.args[0] if module.args else module.kwargs.get('in_channels')
                hidden = module.args[1] if len(module.args) > 1 else module.kwargs.get('hidden_channels')
                if type(dim) is int and dim > 0 and sequence(hidden) and hidden and type(hidden[-1]) is int and hidden[-1] > 0:
                    operator.update(inFeatures=dim, outFeatures=hidden[-1])
            if module.external and kind == 'Permute' and module.args:
                dims = module.args[0]
                if sequence(dims) and 0 < len(dims) <= 12 and all(type(d) is int for d in dims) and sorted(dims) == list(range(len(dims))):
                    operator['dims'] = list(dims)
            if kind in CONTAINERS:
                self.container(node, module, stack + (id(module),))
            return node
        file, kind = key
        node = self.node(parent, name, kind, file, self.project.defs[key])
        if not node:
            return None
        node['portEdges'] = []
        attrs, aliases, registered = {}, {}, {}
        env = self.init(key, module.args, module.kwargs, attrs, module.expr)
        if 'num_heads' in attrs:
            node['operator'] = metadata(kind, {**env, **attrs})
        scope = {}
        for attr, value in attrs.items():
            if isinstance(value, Module):
                if value in registered:
                    aliases[attr] = registered[value]
                else:
                    registered[value] = attr
                    self.expand(node, attr, value, stack + (key,))
            elif isinstance(value, dict):
                for field, v in value.items():
                    if numeric(v) or type(v) is bool or v is None:
                        scope[f'self.{attr}.{field}'] = v
            elif numeric(value) or type(value) is bool or value is None or sequence(value):
                scope['self.' + attr] = value
        lineage = list(self.project.lineage(key))
        if 'torch.nn.ModuleDict' in self.project.bases[lineage[-1]]:
            node['moduleDictionary']=True
        family = class_api(self.project, key)
        if family.name!='PyTorch':
            node['framework'] = family.name
            node.pop('operator',None)
        method = family.method
        chain = self.forwards[node['id']] = [(k[0], self.project.methods[k][method]) for k in lineage if method in self.project.methods[k]]
        if chain:
            source, fn = chain[0]
            self.used.add(source)
            # Preserve numeric module globals used for indexed forward loops.
            # Resolve only referenced names, never unrelated top-level calls.
            if fn not in self.forward_constants:
                constants = self.forward_constants[fn] = {}
                for part in ast.walk(fn):
                    self.step()
                    if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load):
                        ref = self.project.resolve(source, part)
                        if ref in self.project.values and not isinstance(self.project.values[ref], ast.Call):
                            value = self.constant(ref)
                            if type(value) in (int, bool):
                                constants[part.id] = value
            scope.update(self.forward_constants[fn])
            self.forward_scopes[node['id']] = scope
            op = node.get('operator', {})
            if all(k in op for k in ('numHeads', 'windowSize', 'shiftSize')):
                if fn not in self.window_helpers:
                    self.window_helpers[fn] = window_contract(self, source, fn, op)
                if self.window_helpers[fn]:
                    op['windowAttention'] = True
            methods = {n: m for k in reversed(lineage) if k[0] == source for n, m in self.project.methods[k].items()}
            self.forward_reader(self, node, source, scope, aliases, methods=methods).read(fn)
        elif 'torch.nn.Sequential' in self.project.bases[lineage[-1]]:
            children = [n for n in self.nodes if n['parent']==node['id']]
            for before, after in zip(children,children[1:]):
                self.connect(before['id'],after['id'])
            self.boundaries(node,children,True)
        else:
            self.project.warn('未找到部分模块的前向定义，无法确认源码引用。')
        return node

    def container(self, node, module, stack):
        node['portEdges'] = []
        seq = node['type'] in SEQUENCES
        if node.get('framework') and (not module.args or (len(module.args)==1 and sequence(module.args[0]))):
            items = module.args[0] if module.args else module.kwargs.get('layers', module.kwargs.get('cells', []))
        else:
            items = module.args if seq else (module.args[0] if module.args else module.kwargs.get('modules', []))
        if seq and len(module.args)==1 and isinstance(module.args[0],dict):
            items=module.args[0]
        if not sequence(items) and not isinstance(items,dict):
            self.incomplete.add(node['id'])
            self.project.warn(DYNAMIC)
            return
        children = []
        for index, item in (items.items() if isinstance(items,dict) else enumerate(items)):
            if not member_name(str(index)):
                self.project.warn(DYNAMIC)
                children.append(None)
                continue
            child = self.expand(node, str(index), item, stack)
            if seq and child and children and children[-1]:
                self.connect(children[-1]['id'], child['id'])
            children.append(child)
        self.boundaries(node,children,seq)

    def boundaries(self,node,children,seq):
        if not all(children):
            self.incomplete.add(node['id'])
        if len(children) > 1 and all(children) and len({c['type'] for c in children}) == 1:
            node['layers'] = len(children)
            for index, child in enumerate(children, 1):
                child['layerNumber'] = f'{index}/{len(children)}'
        if seq and children and all(children):
            node['inputs'], node['outputs'] = ['input'], ['output']
            self.port(node, 'inRefs', 0, children[0]['id'])
            self.port(node, 'outRefs', 0, children[-1]['id'])
            chain = [node, *children, node]
            for before, after in zip(chain, chain[1:]):
                self.transfer(node, (before['id'], 0, 0), (after['id'], 0, 0))
