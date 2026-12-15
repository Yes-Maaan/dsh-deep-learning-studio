"""Bounded, syntax-only project reader. Run with python -I -B -S."""
import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import warnings

# -I -S excludes the project, PYTHONPATH, site hooks and the script directory.
# Restore only our bundled modules. The scan root is never on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio_construct import Construction, DYNAMIC, LIMIT, Truncated, dotted, assignment, location, EXTERNAL_BLOCKS, EXTERNAL_OPS
from studio_flow import Forward
from studio_signature import signature, entry_point
from studio_quick import identifier, validate_preset_fields, verify_preset
from studio_ports import derive_ports
from studio_frameworks import LAYER_BASES, CONTAINERS, layer_api

MIB = 1 << 20
SKIP = set('venv env envs virtualenv conda miniconda3 anaconda3 site-packages dist-packages __pycache__ node_modules build dist data dataset datasets checkpoints weights outputs runs logs artifacts wandb private secrets credentials'.split())
FACTORIES = {'build_model', 'create_model', 'make_model', 'get_model'}


def linked(info):
    return stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400


def sources(root, warn, only, imports):
    if not root.is_absolute() or any(linked(p.lstat()) for p in (*root.parents, root)) or not root.is_dir():
        raise ValueError
    todo = [root]
    entries = dirs = count = size = 0
    # Vendor code is opt-in by explicit import. Queue individual paths, never
    # recursively enumerate vendor trees or relax the shared read budget.
    seen = set()
    while todo or imports:
        paths = []
        folder = None
        if todo:
            folder = todo.pop()
            dirs += 1
            if dirs > 1024:
                warn(LIMIT)
                break
            try:
                if linked(folder.lstat()):
                    continue
                with os.scandir(folder) as listing:
                    for entry in listing:
                        entries += 1
                        if entries > 32768:
                            warn(LIMIT)
                            break
                        if entry.name.startswith('.') or entry.name.lower() in SKIP:
                            continue
                        path = Path(entry.path)
                        if only is not None and path.relative_to(root).as_posix() not in only:
                            continue
                        if entry.name.lower() == 'vendor':
                            continue
                        paths.append(path)
            except OSError:
                warn('部分目录无法读取。')
                continue
        else:
            relative = imports.pop()
            if relative in seen or (only is not None and relative not in only):
                continue
            seen.add(relative)
            parts = relative.split('/')
            entries += len(parts)
            if entries > 32768:
                warn(LIMIT)
                return
            if not all(p.isidentifier() and p.lower() not in SKIP for p in parts[:-1]) or not parts[-1][:-3].isidentifier():
                continue
            path = root / relative
            try:
                for ancestor in reversed(tuple(path.relative_to(root).parents)):
                    base = root / ancestor
                    info = base.lstat()
                    if linked(info) or getattr(info, 'st_file_attributes', 0) & 2 or (base / 'pyvenv.cfg').exists():
                        break
                else:
                    paths.append(path)
            except OSError:
                continue
        for path in sorted(paths):
            try:
                info = path.lstat()
                if linked(info) or getattr(info, 'st_file_attributes', 0) & 2:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    if folder is not None and path.parent == folder and not (path / 'pyvenv.cfg').exists():
                        todo.append(path)
                    continue
                if path.suffix != '.py' or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    continue
                if count >= 512:
                    warn(LIMIT)
                    return
                if info.st_size > MIB or size + info.st_size > 12 * MIB:
                    warn('已跳过超出源码大小限制的文件。')
                    continue
                fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0))
                with os.fdopen(fd, 'rb') as stream:
                    current = os.fstat(fd)
                    if not os.path.samestat(info, current) or current.st_nlink != 1:
                        continue
                    raw = stream.read(min(MIB, 12 * MIB - size) + 1)
                if len(raw) != info.st_size:
                    warn('跳过扫描期间变化的文件，请重新扫描。')
                    continue
                count += 1
                size += len(raw)
                yield path.relative_to(root).as_posix(), raw
            except FileNotFoundError:
                continue
            except OSError:
                warn('部分源码无法读取。')
        if entries > 32768:
            return


def returned(fn):
    """Trace a returned local through simple assignments for entry discovery."""
    local = {}
    for stmt in fn.body:
        key, value = assignment(stmt)
        if key:
            local[key] = local.get(dotted(value), value)
        if isinstance(stmt, ast.Return):
            expr = stmt.value
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr in ('eval', 'to', 'cpu', 'cuda'):
                expr = expr.func.value
            return local.get(dotted(expr), expr)
    return None


class Project:
    def __init__(self, root, only=None, *, keep_trees=False):
        self.files, self.names, self.defs, self.values = {}, {}, {}, {}
        self.trees = {}
        self.entries, self.bases, self.methods = {}, {}, {}
        self.warnings = []
        self.scanned = 0
        budget = 400000
        imports = []
        if only is not None:
            only = {p.as_posix() for item in only for p in (Path(item), *Path(item).parents)}
        for file, raw in sources(root, self.warn, only, imports):
            self.scanned += 1
            try:
                tree = ast.parse(raw.decode('utf-8-sig'))
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                self.warn('部分 Python 文件解析失败，请检查语法、编码和解释器版本。')
                continue
            budget -= sum(1 for _ in ast.walk(tree))
            if budget < 0:
                self.warn(LIMIT)
                break
            if keep_trees:
                self.trees[file] = tree
            self.files[file] = hashlib.sha256(raw).hexdigest()
            names = self.names[file] = {}
            parts = file.split('/')[:-1]
            for stmt in tree.body:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    for item in stmt.names:
                        if isinstance(stmt, ast.Import):
                            first = item.name.split('.')[0]
                            names[item.asname or first] = item.name if item.asname else first
                            module = item.name
                        else:
                            prefix = parts[:max(0, len(parts) + 1 - stmt.level)] if stmt.level else []
                            module = '.'.join(filter(None, [*prefix, stmt.module]))
                            names[item.asname or item.name] = '.'.join(filter(None, [module, item.name]))
                        if 'vendor' in module.lower().split('.'):
                            if len(imports) > 32768 or len(module) > 1024:
                                self.warn(LIMIT)
                                continue
                            imports.extend(self.module_paths(file, module))
                            if isinstance(stmt, ast.ImportFrom) and item.name.isidentifier() and len(item.name) < 256:
                                imports.extend(self.module_paths(file, module + '.' + item.name))
                elif isinstance(stmt, (ast.ClassDef, ast.FunctionDef)):
                    self.defs[file, stmt.name] = stmt
                    names.pop(stmt.name, None)
                else:
                    key, value = assignment(stmt)
                    if key and value:
                        self.values[file, key] = value
                        names.pop(key, None)
        self.classes = set()
        for key, obj in self.defs.items():
            if isinstance(obj, ast.ClassDef):
                self.methods[key] = {m.name: m for m in obj.body if isinstance(m, ast.FunctionDef)}
                self.bases[key] = []
                for base in obj.bases:
                    ref = self.resolve(key[0], base)
                    imported = dotted(base).partition('.')[0] in self.names[key[0]]
                    self.bases[key].append(ref or (self.symbol(key[0], base) if imported else None))
        for _ in range(32):
            additional = {key for key, bases in self.bases.items() if key not in self.classes and any(
                b in self.classes or b in LAYER_BASES or b in EXTERNAL_BLOCKS or b in EXTERNAL_OPS for b in bases)}
            if not additional:
                break
            self.classes.update(additional)

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def symbol(self, file, expr):
        name, dot, rest = dotted(expr).partition('.')
        return self.names[file].get(name, name) + dot + rest

    @staticmethod
    def module_paths(file, module):
        path = module.replace('.', '/')
        for prefix in ('', 'src/', file.rpartition('/')[0] + '/' if '/' in file else ''):
            for suffix in ('.py', '/__init__.py'):
                yield prefix + path + suffix

    def resolve(self, file, expr):
        target = self.symbol(file, expr)
        module, _, name = target.rpartition('.')
        for path in self.module_paths(file, module) if module else (file,):
            key = path, name
            if key in self.defs or key in self.values:
                return key
        return None

    def lineage(self, key):
        seen = set()
        while key in self.classes and key not in seen and len(seen) < 32:
            seen.add(key)
            yield key
            key = next((b for b in self.bases[key] if b in self.classes), None)

    def factory_target(self, key, bindings=None):
        """Follow only a syntactic return chain ending in a module constructor.

        Forward callable arguments separately from their scalar values so a
        private helper returning cls(...) is discoverable across files.
        """
        bindings = bindings or {}
        seen = set()
        while key in self.defs and key not in seen and len(seen) < 32:
            if key in self.classes:
                return key
            obj = self.defs[key]
            if not isinstance(obj, ast.FunctionDef):
                break
            seen.add(key)
            expr = returned(obj)
            if not isinstance(expr, ast.Call):
                break
            def reference(item):
                if isinstance(item, ast.Call) and self.symbol(key[0], item.func) == 'functools.partial' and item.args:
                    item = item.args[0]
                if not isinstance(item, (ast.Name, ast.Attribute)):
                    return None
                if dotted(item) in bindings:
                    return bindings[dotted(item)]
                symbol = self.symbol(key[0], item)
                if dotted(item).partition('.')[0] in self.names[key[0]] and layer_api(symbol):
                    return symbol
                return self.resolve(key[0], item)

            target = reference(expr.func)
            if isinstance(target, str) or target in self.classes:
                return target
            helper = self.defs.get(target)
            if not isinstance(helper, ast.FunctionDef):
                break
            params = helper.args.posonlyargs + helper.args.args
            forwarded = {p.arg: reference(v) for p, v in zip(params, expr.args)}
            forwarded.update((kw.arg, reference(kw.value)) for kw in expr.keywords if kw.arg)
            bindings, key = forwarded, target
        return None

    def presets(self, key):
        init = next((self.methods[k]['__init__'] for k in self.lineage(key) if '__init__' in self.methods[k]), None)
        if not init:
            return
        params = init.args.posonlyargs + init.args.args
        fields = {p.arg: set() for p in params[1:] + init.args.kwonlyargs}
        for expr in ast.walk(init):
            if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in fields:
                fields[expr.value.id].add(expr.attr)
        visible = self.imported_files(key[0]) | {key[0]}
        for param, attrs in fields.items():
            if not attrs:
                continue
            for preset, record in self.records:
                if attrs <= record and preset[0] in visible:
                    yield param, preset

    def imported_files(self, file):
        return {path for target in self.names[file].values() for module in (target, target.rpartition('.')[0])
                for path in self.module_paths(file, module) if path in self.files}

    def candidates(self):
        referenced, built, standalone = set(), {}, set()
        unknown_factory = False
        richness, children = {}, {}
        self.records = []
        schemas = {}
        for key, value in self.values.items():
            if not isinstance(value, ast.Call) or not key[1].isupper():
                continue
            record = self.resolve(key[0], value.func)
            if record in self.methods and record not in self.classes:
                if record not in schemas:
                    schemas[record] = {assignment(s)[0] for s in self.defs[record].body if isinstance(s, ast.AnnAssign)}
                attrs = schemas[record]
                if attrs:
                    self.records.append((key, attrs))
        for key, obj in self.defs.items():
            file, name = key
            if key in self.classes:
                richness[key] = 0
                children[key] = set()
                for item in ast.walk(obj):
                    if isinstance(item, (ast.Name, ast.Attribute)):
                        ref = self.resolve(file, item)
                        if ref in self.defs and ref != key:
                            referenced.add(ref)
                            if ref in self.classes:
                                children[key].add(ref)
                                richness[key] += 3
                    if isinstance(item, ast.Call) and layer_api(self.symbol(file, item.func)):
                        richness[key] += 10 if self.symbol(file, item.func).split('.')[-1] in CONTAINERS else 1
            elif isinstance(obj, ast.FunctionDef) and not name.startswith('_'):
                ref = self.factory_target(key)
                if ref in self.classes:
                    built.setdefault(ref, []).append(key)
                elif ref:
                    standalone.add(key)
                elif name in FACTORIES:
                    unknown_factory = True
        roots = (self.classes - referenced) | set(built) | (standalone - referenced)
        if unknown_factory and not roots:
            self.warn('部分工厂返回外部或未知模型，无法展开其定义。')

        def priority(key):
            file = key[0].lower()
            parts = file.split('/')
            folders = set(parts[:-1])
            test = bool(folders & {'test', 'tests', 'testing'}) or parts[-1].startswith('test_') or file.endswith('_test.py')
            group = 2 if test else int(bool(folders & {'examples', 'example', 'demos', 'demo'}))
            score = richness.get(key, 0) + sum(richness[ref] for ref in children.get(key, ()))
            return group, key not in built, -score, len(parts), key[0], self.defs[key].lineno

        self.entries.clear()
        for key in sorted(roots or self.classes, key=priority):
            factories = built.get(key, [])
            variants = []
            if factories:
                for factory in factories:
                    legacy = len(factories) == 1 and factory[1] in FACTORIES
                    variants.append((key if legacy else factory, factory, None))
            elif key in self.classes:
                for config in self.presets(key):
                    variants.append((key, key, config))
                    if len(variants) > 512:
                        break
            for source, entry, config in variants or [(key, key, None)]:
                if len(self.entries) >= 512:
                    self.warn(LIMIT)
                    return
                file, name = source
                if config:
                    name += f' [{config[1][1]}]'
                obj = self.defs[source]
                ident = hashlib.sha256(f'{file}\0{name}\0{obj.lineno}'.encode()).hexdigest()[:16]
                if config and ident in self.entries:
                    name += f' ({config[0]} · {config[1][0]})'
                    ident = hashlib.sha256(f'{file}\0{name}\0{obj.lineno}'.encode()).hexdigest()[:16]
                self.entries[ident] = entry, config
                item = dict(id=ident, name=name, **location(file, obj))
                # Preserve the stable public class name/id and separately identify
                # the actual callable, which may live in another source file.
                if source != entry:
                    item['factory'] = dict(file=entry[0], name=entry[1])
                yield item

        # A standalone network is often assigned in a training script without
        # a named factory. Static reduction still never runs the script.
        for key, expr in sorted(self.values.items()):
            if len(self.entries) >= 512:
                self.warn(LIMIT)
                break
            file, name = key
            if not isinstance(expr, ast.Call) or not name.isidentifier():
                continue
            tag = self.symbol(file, expr.func)
            if (dotted(expr.func).split('.')[0] not in self.names[file] or not layer_api(tag)
                    or tag.split('.')[-1] not in CONTAINERS):
                continue
            ident = hashlib.sha256(f'{file}\0{name}\0{expr.lineno}'.encode()).hexdigest()[:16]
            self.entries[ident] = key, None
            yield dict(id=ident, name=name, **location(file, expr))


class Graph(Construction):
    forward_reader = Forward

    def __init__(self, project):
        super().__init__(project)
        self.nodes, self.paths, self.edges = [], {}, {}
        self.used = set()
        self.budget = 100000
        self.transfers = set()
        self.bridges = {}
        self.joined = []
        self.call_bindings = {}
        self.incomplete = set()
        self.tuple_outputs = {}
        self.constructor_args = {}

    def expand(self, parent, name, module, stack):
        node = super().expand(parent, name, module, stack)
        if node and node['id'] in self.forwards:
            self.constructor_args[node['id']] = module.args, module.kwargs
        return node

    def step(self, cost=1):
        self.budget -= cost
        if self.budget < 0:
            raise Truncated

    def node(self, parent, name, kind, file, expr):
        path = '.'.join(filter(None, (parent['path'] if parent else '', name)))
        if len(self.nodes) >= 2048 or len(path) > 512:
            raise Truncated
        if path in self.paths:
            self.project.warn(DYNAMIC)
            return None
        self.used.add(file)
        node = dict(id=len(self.nodes) + 1, parent=parent['id'] if parent else None,
                    path=path, type=kind, source=location(file, expr), site=None)
        self.paths[path] = node
        self.nodes.append(node)
        return node

    def connect(self, before, after, conditional=False):
        if before != after:
            if len(self.edges) >= 4096:
                raise Truncated
            self.edges[before, after] = conditional and self.edges.get((before, after), True)

    def transfer(self, owner, source, dest, conditional=False, modified=False, transforms=(), when=None):
        """Within owner, its own ID denotes an input on the left, output on the right."""
        self.step()
        key = owner['id'], source, dest, conditional, modified, str(transforms), when
        if key in self.transfers:
            return
        if len(self.transfers) >= 4096 or max(source[1], dest[1]) >= 512:
            self.project.warn(LIMIT)
            return
        self.transfers.add(key)
        a, p, i = source
        b, q, j = dest
        owner.setdefault('portEdges', []).append({
            'from': a, 'fromPort': p, 'fromCall': i, 'to': b, 'toPort': q,
            'toCall': j, 'conditional': conditional, 'modified': modified,
            **({'when': dict(port=when[0], isNone=when[1])} if when else {}),
            **({'transforms': list(transforms)} if transforms else {})})

    def bridge(self, owner, field, origin, preferred, label):
        # Indexed children may receive different values at the same positional
        # argument. Give each distinct crossing its own container port.
        slots = self.bridges.setdefault((owner['id'], field), {})
        if origin not in slots:
            names = owner.setdefault(field, [])
            slot = preferred if preferred not in slots.values() else len(names)
            if slot >= 512:
                self.project.warn(LIMIT)
                return None
            while len(names) <= slot:
                names.append(f'{field[:-1]}[{len(names)}]')
            names[slot] = label or names[slot]
            slots[origin] = slot
        return owner['id'], slots[origin], 0

    def port(self, owner, field, index, module):
        if module <= 0:
            return
        item = self.nodes[module - 1]
        while item['parent'] and item['parent'] != owner['id']:
            item = self.nodes[item['parent'] - 1]
        if item['parent'] != owner['id']:
            return
        refs = owner.setdefault(field, [])
        point = [index, item['id']]
        if len(refs) < 512 and point not in refs:
            refs.append(point)

    def joined_routes(self):
        """Collapse only slots proven to form one argument at one call site.

        Keep the original scan for existing drawing checksums. Consumers use
        the corrected projection for shapes, connections and argument labels.
        """
        pending = {}
        # The dependency reader can prove the origin of an input but lose
        # its layout through preprocessing. Restore only a unique, declared
        # tensor argument with independently established size evidence.
        root = self.nodes[0]
        destinations = {e['to'] for e in root.get('portEdges', [])}
        fields = root.get('signature', {}).get('inputs', ())
        for i, key in root.get('inRefs', ()):
            if (key in destinations or i >= len(fields) or fields[i]['kind'] != 'tensor'
                    or [i, key] in root.get('conditionalInRefs', ())):
                continue
            node = self.nodes[key-1]
            meta = node.get('derivedPorts', {})
            args = meta.get('inputs', ())
            if (node['parent'] != root['id'] or node.get('conditional') or meta.get('commonCalls')
                    or len(args) != 1 or args[0]['index'] != 0 or not args[0].get('shape')
                    or not node.get('operator', {}).get('kind', '').startswith('Conv')
                    or sum(j == key for _, j in root.get('inRefs', ())) != 1):
                continue
            if not any(isinstance(d, list) and d[:2] == ['axis', i] for d in args[0]['shape']):
                continue
            root.setdefault('derivedPorts', {}).setdefault('edges', []).append({
                'from': root['id'], 'fromPort': i, 'fromCall': 0, 'to': key, 'toPort': 0,
                'toCall': 0, 'conditional': False, 'modified': True})
        for parent, node, arg, sources, slots, chain in self.joined:
            key = node['id']
            if any(s[0] != parent['id'] and self.nodes[s[0]-1]['parent'] != parent['id'] for s in sources):
                continue
            expected = dict(zip(sources, slots or [arg]*len(sources)))
            incoming = [e for e in parent.get('portEdges', ()) if e['to'] == key and e['toPort'] in expected.values()]
            if len(incoming) != len(sources) or any(e['conditional'] or e.get('when') or e['toCall'] or
                    expected.get((e['from'],e['fromPort'],e['fromCall'])) != e['toPort'] for e in incoming):
                continue
            pending.setdefault(key, []).append((parent, node, arg, slots, chain, incoming))
        for merges in pending.values():
            parent, node = merges[0][:2]
            def routing(n):
                return n.setdefault('derivedPorts', {}).setdefault('routing', {})
            key = node['id']
            paths = routing(parent).get('portEdges', parent['portEdges'])
            if merges[0][3] is None:
                replacements = {id(e):list(chain) for _,_,_,_,chain,edges in merges for e in edges}
                routing(parent)['portEdges'] = [dict(e,transforms=replacements[id(e)]) if id(e) in replacements else e for e in paths]
                continue
            local = routing(node).get('portEdges', node.get('portEdges', ()))
            groups, names = {}, node.get('inputs', ())
            for _,_,arg,slots,chain,_ in merges:
                if not slots or not all(i < len(names) for i in slots):
                    continue
                # Do not collapse values entering different branches, calls,
                # or different positions even if their text labels coincide.
                used = [{(e['to'],e['toPort'],e['toCall']) for e in local if e['from']==key and e['fromPort']==i} for i in slots]
                if not used[0] or any(s != used[0] for s in used) or any(j != arg or c for _,j,c in used[0]):
                    continue
                for i in slots:
                    groups[i] = (min(slots), chain)
            if not groups:
                continue
            keep = [i for i in range(len(names)) if i not in groups or groups[i][0] == i]
            pos = {i:k for k,i in enumerate(keep)}
            mapping = {i:pos[groups[i][0]] if i in groups else pos[i] for i in range(len(names))}
            if any(e['to']==key and e['toPort'] not in mapping for e in paths):
                continue
            def outer(e):
                if e['to'] != key:
                    return e
                i = e['toPort']
                result = dict(e, toPort=mapping[i])
                if i in groups:
                    result['transforms'] = list(groups[i][1])
                return result
            def inner(e):
                if e['from'] != key:
                    return e
                i = e['fromPort']
                if i in groups and groups[i][0] != i:
                    return None
                return dict(e, fromPort=mapping.get(i,i))
            routing(parent)['portEdges'] = [outer(e) for e in paths]
            route = routing(node)
            route['inputs'] = [names[i] for i in keep]
            route['merges'] = [dict(index=pos[i], count=chain[0].get('count', 2),
                                   operation=chain[0].get('operation', 'broadcast'),
                                   reordered=any(t['kind'] in ('Transpose', 'Permute', 'Movedim') for t in chain[1:]))
                               for i, (target, chain) in groups.items() if i == target]
            route['portEdges'] = [v for e in local if (v:=inner(e)) is not None]
            refs = list(dict.fromkeys((e['fromPort'],e['to']) for e in route['portEdges'] if e['from']==key))
            route['inRefs'] = [list(pair) for pair in refs]
            route['conditionalInRefs'] = [list(pair) for pair in refs if all(e['conditional'] for e in route['portEdges']
                                        if e['from']==key and (e['fromPort'],e['to'])==pair)]
            route['oldInputs'] = [mapping[i] for i in range(len(names))]

    def argument_routes(self):
        """Project a repeated call's formal positions onto its collection boundary.

        Keep the base scan immutable for old receipts. A local binding proves
        *where* an operand was assigned, not which tensor was used to make it.
        """
        groups = {}
        for child in self.nodes:
            if child['parent']:
                groups.setdefault(child['parent'], []).append(child)

        def origin(arg, operand):
            if arg.ports or arg.details or isinstance(operand, ast.Constant):
                return None
            if arg.assignment and isinstance(operand, ast.Name):
                return dict(kind='local', **arg.assignment)
            return dict(kind='unresolved')

        for key, call in self.call_bindings.items():
            if not call:
                continue
            owner, _, bound = call
            node = self.nodes[key-1]
            if node['parent'] == owner['id']:
                sources = [dict(index=i, **src) for i, pair in bound.items() if (src:=origin(*pair))]
                if sources:
                    node.setdefault('derivedPorts', {})['origins'] = sources

        for key, children in groups.items():
            node = self.nodes[key-1]
            if node['type'] != 'ModuleList' or key in self.incomplete:
                continue
            uses = [self.call_bindings.get(n['id']) for n in children]
            if not all(uses):
                continue
            owner, expr, bound = uses[0]
            names = children[0]['inputs']
            if owner['id'] != node['parent'] or any(
                    o is not owner or site is not expr or b.keys() != bound.keys() or child['inputs'] != names
                    for child, (o, site, b) in zip(children, uses)):
                continue
            meta = node.setdefault('derivedPorts', {})
            route = meta.get('routing', {})
            old = route.get('inputs', node.get('inputs', []))
            # Independent values entering different iterations can need more
            # slots than the signature. Do not collapse those distinct inputs.
            if not bound or len(old) > len(names):
                continue
            outer = owner.get('derivedPorts', {}).get('routing', {}).get('portEdges', owner.get('portEdges', []))
            inner = route.get('portEdges', node.get('portEdges', []))
            self.step(len(inner)+len(outer)+len(uses)*len(bound))
            incoming = {e['toPort'] for e in outer if e['to'] == key}
            incoming.update(e['toPort'] for e in owner.get('derivedPorts', {}).get('edges', ()) if e['to']==key)
            feeds = {}
            for e in inner:
                if e['from'] == key:
                    feeds.setdefault(e['toPort'], set()).add(e['fromPort'])
            if any(len(v)>1 or i not in bound for i,v in feeds.items()):
                continue
            # If one external value is read in two roles the old bridge may
            # have allocated just one port. Split only a proven fan-out.
            aliases = {i:next(iter(v)) for i,v in feeds.items() if i not in v}
            if any(i in incoming or feeds.get(p)!={p} or p not in incoming for i,p in aliases.items()):
                continue
            if aliases:
                copies = []
                for i, p in aliases.items():
                    edges = [e for e in outer if e['to']==key and e['toPort']==p]
                    if len(edges)!=1 or edges[0]['conditional'] or edges[0].get('when'):
                        break
                    copies.append(dict(edges[0], toPort=i))
                if len(copies)!=len(aliases):
                    continue
                owner.setdefault('derivedPorts', {}).setdefault('edges', []).extend(copies)
                inner = [dict(e, fromPort=e['toPort']) if e['from']==key and e['toPort'] in aliases else e for e in inner]
                incoming.update(aliases)

            origins, local_edges, shared = [], [], {}
            known = {p['index']:p for p in meta.get('inputs', ())}
            for i, pair in bound.items():
                if i in incoming or i in feeds:
                    continue
                arg, operand = pair
                src = origin(arg, operand)
                if not src:
                    continue
                if src['kind']=='local' and any(b[i][0].assignment is not arg.assignment for _, _, b in uses):
                    src = dict(kind='unresolved')
                if src['kind']=='local':
                    first = shared.setdefault(id(arg.assignment), i)
                    if first != i:
                        src['sharedWith'] = first
                origins.append(dict(index=i, **src))
                if src['kind']!='local' or known.get(i, {}).keys() & {'value','control','isNone'}:
                    continue
                # The same assignment must reach every layer without a write
                # between them. Record each real input even if shapes are absent.
                for child in children:
                    local_edges.append({'from':key, 'fromPort':i, 'fromCall':0, 'to':child['id'],
                                        'toPort':i, 'toCall':0, 'conditional':False, 'modified':False})
            if origins:
                meta['origins'] = origins
            route = meta.setdefault('routing', route)
            route['inputs'] = names[:max(len(old),max(bound)+1)]
            if aliases or local_edges:
                edges = route['portEdges'] = inner + local_edges[:max(0,4096-len(inner))]
                refs = dict.fromkeys((e['fromPort'],e['to']) for e in edges if e['from']==key)
                route['inRefs'] = [list(pair) for pair in refs]
                sure = {(e['fromPort'],e['to']) for e in edges if e['from']==key and not e['conditional']}
                route['conditionalInRefs'] = [list(pair) for pair in refs if pair not in sure]

    def build(self, model, variant=None):
        self.used.add(model['file'])
        try:
            self.construct(*self.project.entries[model['id']], variant)
        except (Truncated, RecursionError):
            self.project.warn(LIMIT)
        if not self.nodes:
            return {'error': '无法确认模型定义，请重新扫描。'}
        try:
            self.nodes[0]['signature'] = signature(self, *self.project.entries[model['id']])
            derive_ports(self)
            self.joined_routes()
            self.argument_routes()
        except (Truncated, RecursionError):
            self.project.warn(LIMIT)
        return dict(model, nodes=self.nodes, files={f: self.project.files[f] for f in sorted(self.used)},
                    edges=[{'from': i, 'to': j, **({'conditional': True} if c else {})}
                           for (i, j), c in sorted(self.edges.items())], warnings=self.project.warnings)


def variant_graph(project, models, ident, token):
    def check(condition, message):
        if not condition:
            raise ValueError(message)

    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), '实验映射字段重复')
        return obj

    check(ident and re.fullmatch('[0-9a-f]{16}', ident) and ident not in project.entries, '派生模型编号非法或重复')
    check(len(token) <= MIB and re.fullmatch('[A-Za-z0-9_-]+', token), '实验映射编码非法')
    raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
    check(base64.urlsafe_b64encode(raw).rstrip(b'=') == token.encode(), '实验映射编码非法')
    variant = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    check(type(variant) is dict and variant.keys() == {'file', 'name', 'preset', 'fields', 'params'}
          and type(variant['file']) is str and identifier(variant['name']) and identifier(variant['preset']),
          '实验映射格式非法')
    validate_preset_fields(variant['fields'], check)
    key = variant['file'], variant['name']
    matches = []
    for model in models:
        entry, config = project.entries[model['id']]
        if entry == key and config and config[1][1] == variant['preset']:
            matches.append((model, config))
    check(len(matches) == 1, '找不到唯一的实验预设')
    model, config = matches[0]
    verify_preset(project.trees[config[1][0]], variant['preset'], variant['fields'], check)
    params = variant['params']
    entry = entry_point(project, key, config)
    check(type(params) is dict and len(params) <= 32 and params.keys() == set(entry.get('required', ()))
          and all(identifier(k) and (type(v) is bool or type(v) is int and abs(v) < 2**31)
                  for k, v in params.items()), '实验必需构造参数不匹配')
    result = Graph(project).build(model, variant)
    check(result.get('nodes') and 'signature' in result['nodes'][0], '无法核验实验入口签名')
    return dict(result, id=ident)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--model')
    parser.add_argument('--variant')
    args = parser.parse_args()
    project = Project(args.project, keep_trees=args.variant is not None)
    models = list(project.candidates())
    if args.variant is not None:
        try:
            return variant_graph(project, models, args.model, args.variant)
        except (ValueError, RecursionError, Truncated):
            return {'error': '实验映射或预设字段无法核验，请核对入口、预设与构造参数。'}
    if args.model is None:
        return dict(models=models, warnings=project.warnings, scanned=project.scanned)
    for model in models:
        if model['id'] == args.model:
            return Graph(project).build(model)
    return {'error': '模型已变化或不存在，请重新扫描。'}


def encode(result, limit):
    text = json.dumps(result, ensure_ascii=True, separators=(',', ':'))
    if len(text) > limit and result.get('nodes'):
        for node in result['nodes']:
            node.pop('derivedPorts', None)
        text = json.dumps(result, ensure_ascii=True, separators=(',', ':'))
    if len(text) > limit and result.get('nodes'):
        result['nodes'][0].pop('signature', None)
        for node in result['nodes']:
            for edge in node.get('portEdges', []):
                edge.pop('transforms', None)
        if LIMIT not in result['warnings']:
            result['warnings'].append(LIMIT)
        text = json.dumps(result, ensure_ascii=True, separators=(',', ':'))
    if len(text) > limit:
        raise Truncated
    return text


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    prefix = 'DLSTUDIO_STATIC_V1 '
    try:
        result = main()
        text = encode(result, 2 * MIB - len(prefix) - 2)
    except Exception:
        result = {'error': '源码分析失败，请检查项目路径、权限或缩小分析范围。'}
        text = json.dumps(result)
    print(prefix + text)
    sys.exit(int('error' in result))
