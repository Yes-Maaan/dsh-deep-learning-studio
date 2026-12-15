"""Read loss definitions as data. Emit bounded terms, never Python text or markup."""
import ast
import re


STANDARD = {
    'MSELoss': 'mse', 'mse_loss': 'mse', 'L1Loss': 'mae', 'l1_loss': 'mae',
    'CrossEntropyLoss': 'ce', 'cross_entropy': 'ce', 'BCELoss': 'bce',
    'binary_cross_entropy': 'bce', 'BCEWithLogitsLoss': 'logits',
    'binary_cross_entropy_with_logits': 'logits',
}


def standard_loss(node, name, role):
    """The caller has resolved a real PyTorch import, not just a matching class name."""
    leaf = name.rsplit('.', 1)[-1]
    if not name.startswith('torch.nn.') or leaf not in STANDARD:
        return
    functional = name.startswith('torch.nn.functional.')
    if role != ('call' if functional else 'construct') or len(node.args) > (2 if functional else 0):
        return
    if any(isinstance(a, ast.Starred) for a in node.args):
        return
    reduction = 'mean'
    for kw in node.keywords:
        if kw.arg == 'reduction' and isinstance(kw.value, ast.Constant) and kw.value.value in ('mean', 'sum', 'none'):
            reduction = kw.value.value
        elif not (functional and kw.arg in ('input', 'target')):
            return  # A weight, legacy reduction, ignore_index, smoothing or **kwargs may change the math.
    return dict(kind=STANDARD[leaf], reduction=reduction, line=node.lineno)


def loss_body(node):
    if not isinstance(node, ast.ClassDef):
        return node
    methods = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == 'forward']
    return methods[0] if len(methods) == 1 else None


def target_slots(fn):
    if not fn:
        return None
    names = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)]
    if names and names[0] in ('self', 'cls'):
        names.pop(0)
    matches = [i for i, name in enumerate(names) if name.lower() in ('target', 'targets', 'truth', 'label', 'labels', 'y_true', 'gt')]
    if len(matches) == 1:
        return (0 if matches[0] else 1, matches[0])
    return (0, 1) if len(names) == 2 else None


def _variable(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and isinstance(expr.slice, ast.Constant):
        return expr.value.id, expr.slice.value


def _mapping(expr):
    if isinstance(expr, ast.Dict):
        return [(k.value, v) for k, v in zip(expr.keys, expr.values) if isinstance(k, ast.Constant)]
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == 'dict':
        return [(kw.arg, kw.value) for kw in expr.keywords]
    return []


def _parts(expr, known, aliases, safe, optional=False):
    result, pending = [], [expr]
    while pending:
        term = pending.pop()
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Add):
            pending.extend((term.right, term.left))
            if len(pending) + len(result) > 12:
                return
            continue
        weight = 1
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
            factor, term = (term.left, term.right) if isinstance(term.left, ast.Constant) else (term.right, term.left)
            if not isinstance(factor, ast.Constant) or type(factor.value) not in (int, float) or not 0 <= factor.value <= 1e6:
                return
            weight = factor.value
        key = _variable(term)
        if key not in known:
            return
        name = aliases.get(key, key[1] if isinstance(key, tuple) else key)
        if not isinstance(name, str) or not safe(name) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,31}', name):
            return
        result.append(dict(name=name, weight=weight, optional=optional))
    return result


def _append(node, name):
    if isinstance(node, ast.AugAssign) and _variable(node.target) == name and isinstance(node.op, ast.Add):
        return node.value
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and _variable(node.targets[0]) == name:
        expr = node.value
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add) and _variable(expr.left) == name:
            return expr.right


def _local_nodes(stmt):
    # A helper nested inside a branch has its own return and local scope.
    stack = [stmt]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _writes(stmt, name):
    return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del))
               for n in _local_nodes(stmt))


def loss_sum(fn, safe):
    """Recognize a straight-line total plus guarded additive updates only."""
    if not fn or not fn.body or not isinstance(fn.body[-1], ast.Return) or fn.decorator_list:
        return
    end = fn.body[-1].value
    if isinstance(end, (ast.Tuple, ast.List)):
        if len(end.elts) != 2 or not isinstance(end.elts[1], (ast.Name, ast.Dict)):
            return
        end = end.elts[0]
    total = end.id if isinstance(end, ast.Name) else None
    known, aliases, terms = set(), {}, None
    line = fn.body[-1].lineno

    def remember(stmt):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return
        key = _variable(stmt.targets[0])
        if key is None:
            return
        known.add(key)
        aliases.pop(key, None)
        for label, expr in _mapping(stmt.value):
            if isinstance(label, str):
                known.add((key, label))
                if isinstance(expr, ast.Name):
                    aliases[expr.id] = label

    for stmt in fn.body[:-1]:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if any(isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom)) for n in _local_nodes(stmt)):
            return
        if total and _writes(stmt, total):
            if terms is None:
                if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or _variable(stmt.targets[0]) != total:
                    return
                terms = _parts(stmt.value, known, aliases, safe)
                line = stmt.lineno
                if not terms:
                    return
                continue
            conditional = isinstance(stmt, ast.If)
            if conditional:
                if stmt.orelse or not stmt.body or not isinstance(stmt.test, (ast.Name, ast.Attribute, ast.Compare)):
                    return
                for prior in stmt.body[:-1]:
                    if _writes(prior, total) or not isinstance(prior, ast.Assign):
                        return
                    remember(prior)
            expr = _append(stmt.body[-1] if conditional else stmt, total)
            extra = _parts(expr, known, aliases, safe, conditional) if expr else None
            if not extra:
                return
            terms.extend(extra)
        else:
            if total and terms and any(isinstance(n, ast.Name) and n.id == total for n in _local_nodes(stmt)):
                return  # A possible in-place update outside the accepted grammar.
            remember(stmt)
    if not total:
        terms = _parts(end, known, aliases, safe)
    if terms and 2 <= len(terms) <= 12 and len({t['name'] for t in terms}) == len(terms):
        return dict(kind='sum', terms=terms, line=line)
