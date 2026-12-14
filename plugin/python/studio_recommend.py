"""Supplement port evidence with bounded, syntax-only input recommendations."""
import ast
import re

from studio_construct import UNKNOWN, assignment, dotted


def suggest(field, shape, dtype, text):
    if field['kind'] in ('unknown', 'tensor'):
        field.update(kind='tensor', recommendedShape=shape, recommendedDtype=dtype, recommendation=text)


def folded_output(graph, fields):
    """Recognize the final fold → crop → axis restore pattern, without running it."""
    file, fn = graph.forwards[1][0]
    if len(fn.body) < 4 or not isinstance(fn.body[-1], ast.Return):
        return
    result = fn.body[-1].value
    if method(result, 'contiguous'):
        result = result.func.value
    if not method(result, 'permute') or len(result.args) != 4:
        return
    order = [getattr(i, 'value', None) for i in result.args]
    if not all(type(i) is int for i in order) or sorted(order) != [0, 1, 2, 3]:
        return
    output, crop = assignment(fn.body[-2])
    prev, fold = assignment(fn.body[-3])
    if (not output or prev != output or dotted(result.func.value) != output or
            not isinstance(crop, ast.Subscript) or dotted(crop.value) != output or
            not isinstance(fold, ast.Call) or graph.project.symbol(file, fold.func) != 'torch.nn.functional.fold'):
        return
    slices = names(crop.slice)
    if len(slices) != 4 or any(not isinstance(d, ast.Slice) or d.lower or d.step for d in slices):
        return
    if slices[0].upper or slices[1].upper or not slices[2].upper or not slices[3].upper:
        return
    height, width = (dotted(d.upper) for d in slices[2:])
    if not height or not width or not fold.args:
        return
    scope = graph.forward_scopes[1].copy()
    layout = {}
    dimensions = {}
    channels = None
    target = dotted(fold.args[0])
    # A projection is reinterpreted as [B, tiles, pixels, C], then packed as
    # [B, C*P², tiles] for fold. Require the same C in both reshape expressions.
    candidates = {}
    for stmt in fn.body[:-3]:
        graph.step()
        key, expr = assignment(stmt)
        if key:
            src = expr.func.value if method(expr, 'contiguous') else expr
            if method(src, 'permute') and len(src.args) == 4:
                ids = [-x.operand.value if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub)
                       and type(getattr(x.operand, 'value', None)) is int else getattr(x, 'value', None) for x in src.args]
                if all(type(i) is int and -4 <= i < 4 for i in ids):
                    ids = [i % 4 for i in ids]
                tensor = next((f for f in fields if f['name'] == dotted(src.func.value)), None)
                if tensor and len(tensor.get('shape', [])) == 4 and all(type(x) is int for x in ids) and sorted(ids) == [0, 1, 2, 3]:
                    layout[key] = [tensor['shape'][i] for i in ids]
            val = scope.get(dotted(expr), getattr(expr, 'value', None))
            if type(val) is int and 0 < val <= 2**30:
                scope[key] = val
            else:
                scope.pop(key, None)
            if key == target and method(expr, 'view', 'reshape'):
                if len(expr.args) == 4:
                    channel = dotted(expr.args[-1])
                    if channel and channel in scope:
                        candidates[channel] = (scope[channel], dotted(expr.args[-2]))
                if len(expr.args) == 3 and isinstance(expr.args[1], ast.BinOp) and isinstance(expr.args[1].op, ast.Mult):
                    a, b = dotted(expr.args[1].left), dotted(expr.args[1].right)
                    if a in candidates and candidates[a] == (scope.get(a), b):
                        channels = scope[a]
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Attribute) and stmt.value.attr == 'shape':
            seq = names(stmt.targets[0])
            old = layout.get(dotted(stmt.value.value))
            if old and len(seq) == 4:
                dimensions.update((dotted(k), d) for k, d in zip(seq, old))
    if type(channels) is int and height in dimensions and width in dimensions:
        axes = ['B', channels, dimensions[height], dimensions[width]]
        return dict(name=output, recommendedShape=[axes[i] for i in order],
                    recommendation='按折叠通道、原始裁剪边界与末次轴置换推导。')


def same_length(graph, fn, call):
    """Weak self-attention evidence from a common split and matching views."""
    if len(call.args) < 2:
        return False
    q, k = map(dotted, call.args[:2])
    if not q or not k:
        return False
    if q == k:
        return True
    split, layouts = False, {}
    for stmt in fn.body:
        graph.step()
        if stmt.lineno >= call.lineno:
            break
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target, expr = stmt.targets[0], stmt.value
        if [dotted(item) for item in names(target)[:2]] == [q, k] and len(names(expr)) >= 2:
            a, b = names(expr)[:2]
            split = (isinstance(a, ast.Subscript) and isinstance(b, ast.Subscript)
                     and isinstance(a.slice, ast.Constant) and isinstance(b.slice, ast.Constant)
                     and bool(dotted(a.value)) and dotted(a.value) == dotted(b.value))
        name = dotted(target)
        if name in (q, k):
            layouts.pop(name, None)
            if method(expr, 'contiguous'):
                expr = expr.func.value
            if method(expr, 'transpose') and method(expr.func.value, 'view', 'reshape'):
                view = expr.func.value
                if dotted(view.func.value) == name and len(view.args) <= 12:
                    layouts[name] = tuple(ast.dump(arg) for arg in [*view.args, *expr.args])
    return split and q in layouts and layouts[q] == layouts.get(k)


def attention_hint(constraints, file, fn, call, ports):
    if len(call.args) < 4 and not any(kw.arg == 'attn_mask' for kw in call.keywords):
        return
    if constraints.graph.project.symbol(file, call.func) != 'torch.nn.functional.scaled_dot_product_attention':
        return
    mask = next((kw.value for kw in call.keywords if kw.arg == 'attn_mask'), None)
    if mask is None and len(call.args) >= 4:
        mask = call.args[3]
    index = ports.get(dotted(mask))
    if index is not None:
        same = same_length(constraints.graph, fn, call)
        detail = '查询和键同源，建议按等长 [L,L] 填写。' if same else 'L、S 分别为查询和键长度。'
        field = constraints.fields[index]
        prefix = '仅需限制注意力范围时传入。' if field.get('default', UNKNOWN) is None else ''
        suggest(field, ['L', 'L' if same else 'S'], 'bool',
                prefix + 'scaled_dot_product_attention 掩码需能广播到注意力分数。' + detail + '也可用与查询同类型的浮点掩码。')


def method(expr, *names):
    return isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr in names


def names(expr):
    return expr.elts if isinstance(expr, (ast.Tuple, ast.List)) else ()


class InputHints:
    def __init__(self, constraints, node, file, fn, ports, env, symbol):
        self.c, self.g, self.file, self.env = constraints, constraints.graph, file, env
        self.symbol = symbol
        self.views = {key: (index, (), False) for key, index in ports.items()}
        key = (node['source']['file'], node['type'])
        self.methods = self.g.project.methods.get(key, {}) if key[0] == file else {}
        cls = self.g.project.defs.get(key)
        self.docs = [ast.get_docstring(obj, clean=False) or '' for obj in (fn, cls) if isinstance(obj, (ast.FunctionDef, ast.ClassDef))]

    def view(self, expr, value):
        self.g.step()
        if method(expr, 'contiguous', 'clone', 'detach'):
            return self.view(expr.func.value, value)
        if not method(expr, 'permute'):
            return self.views.get(dotted(expr))
        source = self.view(expr.func.value, value)
        args = names(expr.args[0]) if len(expr.args) == 1 else expr.args
        if not source or source[2] or not 1 <= len(args) <= 12:
            return
        dims = [value(arg) for arg in args]
        if not all(type(d) is int and -len(args) <= d < len(args) for d in dims):
            return
        order = source[1] or tuple(range(len(args)))
        if len(order) == len(args) and len({d % len(args) for d in dims}) == len(args):
            return source[0], tuple(order[d] for d in dims), source[2]

    def statement(self, stmt, value):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return
        target, expr = stmt.targets[0], stmt.value
        targets = names(target)
        if targets and isinstance(expr, ast.Attribute) and expr.attr == 'shape':
            view = self.view(expr.value, value)
            if view and view[1] and not view[2] and len(view[1]) == len(targets) and all(isinstance(t, ast.Name) for t in targets):
                index, order, _ = view
                labels = [self.symbol(targets[order.index(i)].id) for i in range(len(order))]
                axes = self.c.declare(index, labels, 'permute 逆序还原 shape 解包')
                if axes:
                    self.env.update((t.id, axes[d]) for t, d in zip(targets, order))
        view = self.view(expr, value)
        padded = None
        if isinstance(expr, ast.Call) and expr.args:
            self.time_hint(expr, value)
            name = dotted(expr.func)
            if name.startswith('self.'):
                source = self.view(expr.args[0], value)
                dest = self.g.paths.get(name[5:])
                if dest and source and source[2]:
                    path = ({'kind': 'Permute', 'dims': list(source[1])}, {'kind': 'SpatialPad'})
                    self.c.projections.append((dest, {0: source[0]}, {0: path}))
                helper = self.methods.get(name[5:])
                if helper:
                    self.optional_hint(helper, expr, value)
                    if targets and source and source[1] and self.spatial_pad(helper, len(source[1])):
                        padded = source[0], source[1], True
        for t in targets or [target]:
            self.views.pop(dotted(t), None)
        if view and isinstance(target, ast.Name):
            self.views[target.id] = view
        if padded and isinstance(targets[0], ast.Name):
            self.views[targets[0].id] = padded

    def spatial_pad(self, helper, rank):
        # Only propagate a channel through a tuple helper returning its first
        # argument after padding the last spatial dimensions.
        if len(helper.args.args) < 2 or rank != 4:
            return False
        key = helper.args.args[1].arg
        count = returns = 0
        for part in ast.walk(helper):
            self.g.step()
            if isinstance(part, ast.Return):
                if not names(part.value) or dotted(part.value.elts[0]) != key:
                    return False
                returns += 1
            if isinstance(part, ast.Name) and part.id == key and isinstance(part.ctx, ast.Store):
                count += 1
            name, expr = assignment(part)
            if name == key:
                if not (isinstance(expr, ast.Call) and self.g.project.symbol(self.file, expr.func) == 'torch.nn.functional.pad'
                        and len(expr.args) >= 2 and dotted(expr.args[0]) == key and len(names(expr.args[1])) == 4):
                    return False
                count -= 1
        return count == 0 and returns == 1

    def time_hint(self, expr, value):
        # A flatten alone says nothing about the original rank. Require a
        # batch-aligned result and corroboration in the signature documentation.
        if not method(expr, 'view', 'reshape') or getattr(value(expr.args[0]), 'label', None) != 'B':
            return
        inner = expr.func.value
        if not isinstance(inner, ast.Call) or len(inner.args) != 1:
            return
        arg = inner.args[0]
        if not method(arg, 'view', 'reshape') or len(arg.args) != 1 or value(arg.args[0]) != -1:
            return
        view = self.views.get(dotted(arg.func.value))
        if view and not view[1]:
            field = self.c.fields[view[0]]
            pattern = r'(?m)^[ \t]*' + re.escape(field['name']) + r'\s*[:：]\s*\[\s*B\s*\]'
            if any(re.search(pattern, doc[:8192]) for doc in self.docs):
                suggest(field, ['B'], 'float32', '展平后按批次恢复，结合文档建议每个样本传一个值。')

    def optional_hint(self, helper, call, value):
        for arg, param in zip(call.args, helper.args.args[1:]):
            self.g.step()
            source = self.views.get(dotted(arg))
            if not source or source[1]:
                continue
            field = self.c.fields[source[0]]
            if field.get('default', UNKNOWN) is not None:
                continue
            for stmt in helper.body:
                self.g.step()
                if not isinstance(stmt, ast.If) or not isinstance(stmt.test, ast.Compare):
                    continue
                test = stmt.test
                if (len(test.ops) != 1 or not isinstance(test.ops[0], ast.Is) or dotted(test.left) != param.arg
                        or not isinstance(test.comparators[0], ast.Constant) or test.comparators[0].value is not None):
                    continue
                key, zeros = assignment(stmt.body[0])
                if (key != param.arg or not isinstance(zeros, ast.Call)
                        or self.g.project.symbol(self.file, zeros.func) != 'torch.zeros'):
                    continue
                dims = names(zeros.args[0]) if len(zeros.args) == 1 else zeros.args
                if not 1 <= len(dims) <= 12:
                    continue
                shape = []
                for dim in dims:
                    n = value(dim) if isinstance(dim, (ast.Attribute, ast.Constant)) else UNKNOWN
                    base = dim.left if isinstance(dim, ast.BinOp) and isinstance(dim.op, ast.Sub) else dim
                    if type(n) is int and 0 < n <= 2**31:
                        shape.append(n)
                    elif isinstance(base, ast.Name) and base.id.upper() in ('B', 'H', 'W', 'C', 'T', 'S', 'L'):
                        shape.append(base.id.upper())
                if len(shape) != len(dims):
                    continue
                accepts = dictionary = False
                raw_guard = ''
                for part in ast.walk(stmt):
                    self.g.step()
                    if isinstance(part, ast.Call) and part.args and dotted(part.args[0]) == key:
                        if dotted(part.func) == 'isinstance' and len(part.args) == 2 and dotted(part.args[1]) == 'dict':
                            dictionary = True
                    if (isinstance(part, ast.If) and isinstance(part.test, ast.Call) and part.test.args
                            and dotted(part.test.args[0]) == key and isinstance(part.body[0], ast.Pass)
                            and self.g.project.symbol(self.file, part.test.func) == 'torch.is_tensor'):
                        accepts = True
                    if (isinstance(part, ast.If) and isinstance(part.body[0], ast.Raise) and isinstance(part.test, ast.Compare)
                            and len(part.test.ops) == 1 and isinstance(part.test.ops[0], ast.Is)
                            and isinstance(part.test.comparators[0], ast.Constant) and part.test.comparators[0].value is None):
                        attr = dotted(part.test.left)
                        if attr.startswith('self.') and self.env.get(attr, UNKNOWN) is None:
                            raw_guard = f'当前构造的 {attr[5:]} 为 None，原始字典分支会报错。'
                if accepts:
                    detail = raw_guard if dictionary else ''
                    suggest(field, shape, 'float32', '可留空，也可传入预计算张量。形状参考 torch.zeros 的默认分支。' + detail)
