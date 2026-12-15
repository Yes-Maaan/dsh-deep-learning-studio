"""Bounded source candidates for the training cards. Never import the project."""
import argparse
import ast
import base64
from collections import ChainMap
import hashlib
import json
from pathlib import Path
import re
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio_static import sources, dotted, identifier
from studio_loss_formula import loss_body, loss_sum, standard_loss, target_slots

PREFIX = 'DLSTUDIO_TRAINING_V1 '
PRIVATE = re.compile(r'password|passwd|private|secret|credential|token|api[._-]?key|access[._-]?key|auth|'
                     r'bearer|cookie|密钥|口令|密码|凭据|令牌|(?:^|[./_-])(?:sk|ghp|hf|key)[_-]|'
                     r'[a-f0-9]{24}|[a-z0-9]{40}|[0-9]{12}', re.I)
OPTIMIZERS = set('Adam AdamW Adamax SGD ASGD Adadelta Adagrad Adafactor RAdam Rprop NAdam RMSprop SparseAdam LBFGS'.split())
SCHEDULERS = set('StepLR MultiStepLR LambdaLR MultiplicativeLR ExponentialLR CosineAnnealingLR '
                 'CosineAnnealingWarmRestarts ReduceLROnPlateau CyclicLR OneCycleLR ConstantLR LinearLR '
                 'PolynomialLR SequentialLR ChainedScheduler'.split())
FUNCTIONS = set('l1_loss mse_loss huber_loss smooth_l1_loss binary_cross_entropy binary_cross_entropy_with_logits '
                'cross_entropy nll_loss gaussian_nll_loss poisson_nll_loss kl_div ctc_loss margin_ranking_loss '
                'hinge_embedding_loss multilabel_margin_loss soft_margin_loss multilabel_soft_margin_loss '
                'cosine_embedding_loss multi_margin_loss triplet_margin_loss triplet_margin_with_distance_loss'.split())
PARAMS = set('lr weight_decay eps momentum dampening nesterov amsgrad maximize alpha beta gamma delta margin '
             'label_smoothing ignore_index reduction weight weights pos_weight step_size T_max T_0 T_mult eta_min '
             'factor patience threshold cooldown min_lr max_lr base_lr total_steps epochs steps_per_epoch pct_start '
             'start_factor end_factor total_iters power last_epoch num_warmup_steps num_training_steps mode '
             'threshold_mode anneal_strategy div_factor final_div_factor'.split())
ENUMS = {'reduction': {'none', 'sum', 'mean', 'batchmean'}, 'mode': {'min', 'max'},
         'threshold_mode': {'rel', 'abs'}, 'anneal_strategy': {'cos', 'linear'}}
POSITIONAL = {'StepLR': ('step_size', 'gamma'), 'MultiStepLR': ('milestones', 'gamma'),
              'CosineAnnealingLR': ('T_max', 'eta_min'), 'CosineAnnealingWarmRestarts': ('T_0', 'T_mult', 'eta_min'),
              'ExponentialLR': ('gamma',), 'OneCycleLR': ('max_lr', 'total_steps'), 'ReduceLROnPlateau': ('mode', 'factor', 'patience')}
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def safe(name):
    return isinstance(name, str) and len(name) <= 128 and not PRIVATE.search(name) and all(map(identifier, name.split('.')))


def safe_file(file):
    return (isinstance(file, str) and len(file) <= 256 and file.endswith('.py') and not PRIVATE.search(file)
            and all(re.fullmatch(r'[\w -][\w .-]*', part) for part in file.split('/')))


def targets(token):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError
        return dict(items)

    if len(token) > 65536 or not re.fullmatch('[A-Za-z0-9_-]+', token):
        raise ValueError
    raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b'=') != token.encode():
        raise ValueError
    rows = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    if type(rows) is not list or len(rows) > 32:
        raise ValueError
    result = {}
    for row in rows:
        if (type(row) is not dict or row.keys() != {'kind', 'file', 'symbol'} or
                row['kind'] not in ('loss', 'optimizer', 'scheduler') or not safe_file(row['file']) or not safe(row['symbol'])):
            raise ValueError
        result.setdefault((row['file'], row['symbol']), set()).add(row['kind'])
    return result


def value(node, key=''):
    if isinstance(node, ast.Constant):
        v = node.value
        if type(v) in (int, float, bool) and abs(v) <= 2**31 - 1:
            return str(v)
        if type(v) is str and v in ENUMS.get(key, ()):
            return v
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if type(node.operand.value) in (float, int) and abs(node.operand.value) <= 2**31 - 1:
            return str(-node.operand.value)
    name = dotted(node)
    if safe(name):
        return name


def group_details(arg):
    if not isinstance(arg, (ast.List, ast.Tuple)) or not arg.elts:
        return {}
    groups = {}
    for i, item in enumerate(arg.elts, 1):
        if isinstance(item, ast.Dict):
            pairs = ((k.value, v) for k, v in zip(item.keys, item.values) if isinstance(k, ast.Constant))
        elif isinstance(item, ast.Call) and dotted(item.func) == 'dict':
            pairs = ((k.arg, k.value) for k in item.keywords)
        else:
            return {}
        fields = {k: v for k, v in pairs if k in ('params', 'lr', 'weight_decay')}
        if 'params' not in fields:
            return {}
        for key in ('lr', 'weight_decay'):
            if i <= 4 and key in fields:
                groups[f'组 {i} {key}'] = value(fields[key])
    return {'参数组': str(len(arg.elts)), **groups}


def details(node, kind, name, role, groups, slots=None):
    fields = {kw.arg: kw.value for kw in node.keywords}
    extra = {}
    if role == 'call' and kind == 'loss':
        if slots is None:
            slots = (0, 1) if len(node.args) <= 2 or name.startswith('torch.nn.') else (0, None)
        for i, key in zip(slots, ('input', 'target')):
            if i is not None and i < len(node.args) and not any(isinstance(n, ast.Starred) for n in node.args[:i+1]):
                fields[key] = node.args[i]
        extra = {'输出': value(fields.get('input')), '目标': value(fields.get('target'))}
    if role == 'construct':
        if kind == 'optimizer':
            arg = node.args[0] if node.args else fields.get('params')
            extra = groups.get(dotted(arg)) or group_details(arg)
            if not extra:
                extra = {'参数来源': value(arg.func if isinstance(arg, ast.Call) else arg)}
        leaf = name.split('.')[-1]
        positional = ('lr',) if leaf in OPTIMIZERS else POSITIONAL.get(leaf, ())
        if not any(isinstance(item, ast.Starred) for item in node.args):
            fields.update(zip(positional, node.args[1:]))
    result = {key: value(arg, key) for key, arg in fields.items() if key in PARAMS}
    for key in ('betas', 'milestones', 'weights'):
        if isinstance(fields.get(key), (ast.List, ast.Tuple)):
            for i, arg in enumerate(fields[key].elts[:4], 1):
                result[f'{key} {i}'] = value(arg)
    return {**result, **extra}


def loss_name(name):
    return name.endswith(('Loss', 'Criterion', 'Objective')) or re.fullmatch(
        r'(?:\w+_)?(?:loss|objective|criterion)(?:_fn|_func|_function)?', name)


def library(name):
    module, _, leaf = name.rpartition('.')
    if module in ('torch.nn', 'torch.nn.modules.loss') and leaf.endswith('Loss'):
        return 'loss', name, 'construct'
    if module == 'torch.nn.functional' and leaf in FUNCTIONS:
        return 'loss', name, 'call'
    if module == 'torch.optim' and leaf in OPTIMIZERS:
        return 'optimizer', name, 'construct'
    if (module == 'torch.optim.lr_scheduler' and leaf in SCHEDULERS) or name == 'torch.optim.swa_utils.SWALR':
        return 'scheduler', name, 'construct'
    if module in ('transformers', 'transformers.optimization') and re.fullmatch(r'get_\w+_schedule_with_warmup', leaf):
        return 'scheduler', name, 'construct'


class Scan(ast.NodeVisitor):
    def __init__(self, requested):
        self.requested = requested
        self.partial = False
        self.symbols, self.files, self.sites = {}, {}, {}
        self.loss_slots = {}

    def warn(self, *_):
        self.partial = True

    def emit(self, node, ref, fields, formula=None):
        kind, name, role = ref
        if not safe(name):
            return
        key = (self.file, node.lineno, kind, name, role)
        if len(self.sites) >= 96:
            self.warn()
            return
        items = [dict(label=k, value=v) for k, v in fields.items() if v is not None]
        self.sites[key] = dict(kind=kind, name=name, role=role, file=self.file, line=node.lineno,
                               sha256=self.files[self.file], details=items[:12])
        if formula:
            self.sites[key]['formula'] = formula

    def declarations(self, body, prefix=''):
        for node in body:
            if not isinstance(node, DEFINITIONS):
                continue
            name = prefix + node.name
            if not safe(name):
                continue
            key = self.file, name
            kinds = self.requested.get(key, set()).copy()
            cls = isinstance(node, ast.ClassDef)
            if loss_name(node.name):
                kinds.add('loss')
            if cls:
                for base in node.bases:
                    kind = {'Optimizer': 'optimizer', 'LRScheduler': 'scheduler', '_LRScheduler': 'scheduler',
                            '_Loss': 'loss'}.get(dotted(base).split('.')[-1])
                    if kind:
                        kinds.add(kind)
            if len(kinds) > 1:
                self.warn()
            elif kinds:
                kind = next(iter(kinds))
                formula = None
                if kind == 'loss':
                    fn = loss_body(node)
                    self.loss_slots[name] = target_slots(fn) if name not in self.loss_slots else (0, None)
                    formula = loss_sum(fn, safe)
                self.emit(node, (kind, name, 'definition'), {}, formula)
                ref = (kind, name, 'construct' if cls else 'call')
                mod = self.file[:-3].replace('/', '.').removesuffix('.__init__')
                for alias in {key, mod + '.' + name, mod.removeprefix('src.') + '.' + name}:
                    if alias in self.symbols and self.symbols[alias] != ref:
                        self.warn()
                        self.symbols[alias] = None
                    else:
                        self.symbols[alias] = ref
            if cls:
                self.declarations(node.body, name + '.')

    def resolve(self, name):
        if not safe(name):
            return None
        if name in self.refs:
            return self.refs[name]
        root, dot, tail = name.partition('.')
        if root in self.refs and root != 'self':
            return None
        if root in self.imports:
            symbol = self.imports[root] + dot + tail
            return self.symbols.get(symbol) or library(symbol)
        return self.symbols.get((self.file, name)) or library(name)

    def visit_Import(self, node):
        for item in node.names:
            root = item.name.split('.')[0]
            self.imports[item.asname or root] = item.name if item.asname else root

    def visit_ImportFrom(self, node):
        parent = self.file.split('/')[:-node.level] if node.level else []
        for item in node.names:
            self.imports[item.asname or item.name] = '.'.join(filter(None, [*parent, node.module, item.name]))

    def visit_FunctionDef(self, node):
        args = node.args
        self.refs, self.imports, self.groups = self.refs.new_child(), self.imports.new_child(), self.groups.new_child()
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
            name = arg.arg
            kind = {'optimizer': 'optimizer', 'lr_scheduler': 'scheduler', 'criterion': 'loss', 'loss_fn': 'loss'}.get(name)
            self.refs[name] = (kind, name, 'instance') if kind and not arg.annotation else None
            self.groups[name] = {}
        old, self.loop = self.loop, ''
        self.generic_visit(node)
        self.loop = old
        self.refs, self.imports, self.groups = self.refs.parents, self.imports.parents, self.groups.parents

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.refs = self.refs.new_child()
        self.generic_visit(node)
        self.refs = self.refs.parents

    def visit_For(self, node):
        old = self.loop
        names = {n.id.lower() for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        self.loop = 'epoch' if names & {'epoch', 'epoch_idx'} else 'batch' if names & {'batch', 'batch_idx', 'minibatch', 'step'} else ''
        self.generic_visit(node)
        self.loop = old

    def visit_If(self, node):
        self.visit(node.test)
        changed = set()
        for body in (node.body, node.orelse):
            self.refs, self.imports, self.groups = self.refs.new_child(), self.imports.new_child(), self.groups.new_child()
            for stmt in body:
                self.visit(stmt)
            changed.update(self.refs.maps[0])
            changed.update(self.imports.maps[0])
            self.refs, self.imports, self.groups = self.refs.parents, self.imports.parents, self.groups.parents
        for name in changed:
            self.refs[name] = None  # A branch does not establish the instance used after it.
            self.groups[name] = {}

    def visit_Assign(self, node):
        rhs = node.value
        if not rhs:
            return
        self.visit(rhs)
        call = isinstance(rhs, ast.Call)
        ref = self.resolve(dotted(rhs.func if call else rhs))
        if call:
            ref = (ref[0], ref[1], 'instance') if ref and ref[2] == 'construct' else None
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            name = dotted(target)
            if not safe(name):
                continue
            self.refs[name] = ref
            if name.startswith('self.') and len(self.refs.maps) == 3:
                self.refs.maps[1][name] = ref
            self.groups[name] = group_details(rhs)

    visit_AnnAssign = visit_Assign

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        direct = isinstance(func, ast.Call)
        name = dotted(func.func if direct else func)
        ref = self.resolve(name)
        receiver, _, method = name.rpartition('.')
        if not direct and method == 'step' and receiver:
            obj = self.resolve(receiver)
            if obj and obj[2] == 'instance' and obj[0] in ('optimizer', 'scheduler'):
                kind, symbol, _ = obj
            elif receiver not in self.refs and receiver not in self.imports and receiver in ('lr_scheduler', 'scheduler', 'optimizer') and len(node.args) <= 1 and not node.keywords:
                kind, symbol = ('optimizer' if receiver == 'optimizer' else 'scheduler'), receiver
            else:
                return
            self.emit(node, (kind, symbol, 'call'), {'调用': 'step', '所在循环': self.loop or None,
                                                    '传入参数': value(node.args[0]) if node.args else None})
            return
        if direct or (ref and ref[2] == 'instance'):
            if not ref or ref[0] != 'loss' or ref[2] != ('construct' if direct else 'instance'):
                return
            ref = ('loss', ref[1], 'call')
        if (not ref and receiver in ('', 'self') and loss_name(method) and name not in self.imports
                and len(node.args) + len(node.keywords) >= 2):
            ref = ('loss', name, 'call')
        if ref:
            formula = standard_loss(node, ref[1], ref[2]) if ref[0] == 'loss' else None
            self.emit(node, ref, details(node, *ref, self.groups, self.loss_slots.get(ref[1])), formula)

    def run(self, root):
        budget, trees = 400000, {}
        for file, raw in sources(root, self.warn, None, []):
            if not safe_file(file):
                continue
            try:
                tree = ast.parse(raw.decode('utf-8-sig'))
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                self.warn()
                continue
            budget -= sum(1 for _ in ast.walk(tree))
            if budget < 0:
                self.warn()
                break
            self.files[file] = hashlib.sha256(raw).hexdigest()
            trees[file] = tree
        # Targets are lookup keys only. Never open a path supplied in the request.
        wanted = {file for file, _ in self.requested}
        order = sorted(trees, key=lambda file: file not in wanted)
        for self.file in order:
            self.declarations(trees[self.file].body)
        if self.requested.keys() - self.symbols.keys():
            self.warn()
        for self.file in order:
            self.refs, self.imports, self.groups, self.loop = ChainMap(), ChainMap(), ChainMap(), ''
            try:
                self.visit(trees[self.file])
            except RecursionError:
                self.warn()
        return dict(partial=self.partial, sites=list(self.sites.values()))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--targets', default='W10')
    args = parser.parse_args()
    result = Scan(targets(args.targets)).run(args.project)
    while True:
        text = PREFIX + json.dumps(result, ensure_ascii=True, separators=(',', ':'))
        if len(text) <= (256 << 10) - 2:
            return text
        result['partial'] = True
        result['sites'].pop()


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    try:
        print(main())
    except Exception:
        print(PREFIX + '{"partial":true,"sites":[]}')
        sys.exit(1)
