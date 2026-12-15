"""Host-derived synthetic forward. No torch or project import during preflight."""
import ast
import base64
from collections import namedtuple
import dataclasses
import importlib
import importlib.util
import inspect
from importlib.machinery import ModuleSpec
import json
import keyword
import os
from pathlib import Path
import re
import sys


def identifier(name):
    return (type(name) is str and len(name) <= 128 and name.isidentifier() and not keyword.iskeyword(name)
            and name not in ('__proto__', 'constructor', 'prototype'))


def declaration(tree, name, kind, line=None):
    for node in tree.body:
        if kind in ('instance', 'variable'):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            elif isinstance(node, ast.AnnAssign):
                target = node.target
            else:
                continue
            if not isinstance(target, ast.Name) or target.id != name or node.value is None:
                continue
            if kind == 'variable' or (isinstance(node.value, ast.Call) and node.value.lineno == line):
                return node
        else:
            expected = ast.ClassDef if kind in ('class', 'preset') else ast.FunctionDef
            if isinstance(node, expected) and node.name == name and node.lineno == line:
                return node


ExperimentArgs = namedtuple('ExperimentArgs', 'params experiment')
EXPERIMENT_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')
CONTROL_KEY = re.compile(
    r'path|file|directory|folder|root|url|uri|password|passwd|secret|credential|apikey|accesstoken|'
    r'authtoken|privatekey|accesskey|authkey|cookie|dataset|loader|load|save|download|weight|'
    r'checkpoint|ckpt|pretrain|resume|factory|callback|script|command|exec|eval|shell|import|plugin|'
    r'target|device|cuda|prototype|constructor|dir$|train|optimizer|scheduler|logging|database|'
    r'datamodule|datapipeline|dataprefix|cache|dispatch|instantiate|token$|'
    r'^(data|token|key|auth|cmd|code|run|env|config|preset|params|kwargs|seed|python|module)$')


PRESET_NAME = re.compile(r'(?:[A-Za-z][A-Za-z0-9_]*_)?channels|width|depth|hidden_dim|embed_dim|num_heads|num_layers|num_classes')


def validate_preset_fields(fields, check):
    check(type(fields) is dict and 1 <= len(fields) <= 8, '预设覆盖须包含 1 至 8 个字段')
    for name, value in fields.items():
        prefix = name.removesuffix('_channels').lower().replace('_', '')
        check(len(name) <= 96 and PRESET_NAME.fullmatch(name)
              and not CONTROL_KEY.search(prefix), '预设覆盖仅支持安全的模型维度字段')
        check(type(value) is int and 1 <= value <= 65536, '预设覆盖须为 1 至 65536 的整数')


def verify_preset(tree, name, fields, check):
    """Check direct dataclass presets from syntax alone, before any project import."""
    imports = {}
    bindings = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if isinstance(stmt, ast.Import):
                    local = alias.asname or alias.name.partition('.')[0]
                    symbol = '' if alias.name == 'dataclasses' else None
                else:
                    local = alias.asname or alias.name
                    symbol = alias.name if not stmt.level and stmt.module == 'dataclasses' else None
                imports[local] = symbol if local not in imports else None
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                if isinstance(target, ast.Name) and stmt.value is not None:
                    bindings.setdefault(target.id, []).append(stmt.value)
        elif isinstance(stmt, (ast.ClassDef, ast.FunctionDef)):
            bindings.setdefault(stmt.name, []).append(stmt)

    def dataclass_symbol(node, symbol):
        if isinstance(node, ast.Attribute) and node.attr == symbol and isinstance(node.value, ast.Name):
            return node.value.id not in bindings and imports.get(node.value.id) == ''
        return isinstance(node, ast.Name) and node.id not in bindings and imports.get(node.id) == symbol

    calls = bindings.get(name, [])
    check(len(calls) == 1 and isinstance(calls[0], ast.Call) and isinstance(calls[0].func, ast.Name),
          '无法核验预设构造')
    call = calls[0]
    classes = bindings.get(call.func.id, [])
    check(len(classes) == 1 and isinstance(classes[0], ast.ClassDef) and call.func.id not in imports
          and name not in imports and 'int' not in imports and 'int' not in bindings, '无法核验预设类型')
    cls = classes[0]
    check(len(cls.decorator_list) == 1 and not cls.bases and not cls.keywords, '无法核验预设数据类')
    decorator = cls.decorator_list[0]
    if isinstance(decorator, ast.Call):
        check(not decorator.args and all(k.arg and (k.arg != 'init' or isinstance(k.value, ast.Constant)
              and k.value.value is True) for k in decorator.keywords), '无法核验数据类构造函数')
        check(not call.args or not any(k.arg == 'kw_only' for k in decorator.keywords), '无法核验预设位置参数')
        decorator = decorator.func
    check(dataclass_symbol(decorator, 'dataclass'), '预设必须是数据类')
    declared = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef):
            check(stmt.name not in ('__init__', '__post_init__', '__new__') and stmt.name not in fields,
                  '无法核验自定义数据类构造')
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            check(stmt.target.id not in declared, '预设字段重复')
            declared[stmt.target.id] = stmt
        if isinstance(stmt, ast.Assign):
            check(not any(isinstance(t, ast.Name) and t.id in fields for t in stmt.targets), '预设字段重复')
    check(fields.keys() <= declared.keys(), '预设覆盖字段未声明')
    # ClassVar, InitVar, KW_ONLY and field(init=False) can change positional binding.
    if call.args:
        check(all(isinstance(s.annotation, ast.Name) and s.annotation.id in ('int', 'float', 'bool', 'str')
                  and not isinstance(s.value, ast.Call) for s in declared.values()), '无法核验预设位置参数')
    check(len(call.args) <= len(declared) and not any(isinstance(a, ast.Starred) for a in call.args)
          and all(k.arg in declared for k in call.keywords), '无法核验预设参数')
    values = dict(zip(declared, call.args))
    for kw in call.keywords:
        check(kw.arg not in values, '预设参数重复')
        values[kw.arg] = kw.value
    for key in fields:
        stmt = declared[key]
        annotation = stmt.annotation
        check(isinstance(annotation, ast.Name) and annotation.id == 'int' or
              isinstance(annotation, ast.Constant) and annotation.value == 'int', '预设字段须声明为 int')
        default = stmt.value
        if isinstance(default, ast.Call):
            check(dataclass_symbol(default.func, 'field') and not default.args
                  and all(k.arg and k.arg not in ('init', 'default_factory')
                  for k in default.keywords), '无法核验数据类字段初始化')
            default = next((k.value for k in default.keywords if k.arg == 'default'), None)
        value = values.get(key, default)
        check(isinstance(value, ast.Constant) and type(value.value) is int and value.value > 0,
              '预设原字段须为可核验的正整数')


def validate_experiment(experiment, kind, api):
    check = api.check
    api.fields(experiment, ('head', 'digest', 'mode', 'config', 'kwargs'), ('presetFields',))
    if 'presetFields' in experiment:
        check(kind == 'preset', '仅实验预设入口可覆盖预设字段')
        validate_preset_fields(experiment['presetFields'], check)
    for name, lengths in (('head', (40, 64)), ('digest', (64,))):
        value = experiment[name]
        check(type(value) is str and len(value) in lengths and re.fullmatch('[0-9a-fA-F]+', value),
              '实验版本或摘要非法')
    check(experiment['mode'] in ('original', 'light'), '实验规模非法')
    config, kwargs = experiment['config'], experiment['kwargs']
    check(type(config) is dict and type(kwargs) is dict, '实验配置与可选参数须为对象')
    check(not config or kind == 'configFactory', '只有配置工厂允许传入实验配置')
    check(not kwargs or kind in ('class', 'preset', 'factory'), '此入口不接受可选构造参数')

    def visit(value, depth=0):
        nonlocal count
        count += 1
        check(depth <= 6 and count <= 512, '实验配置过深或过大')
        if type(value) is dict:
            check(len(value) <= 128, '实验配置字段过多')
            for key, item in value.items():
                normalized = key.lower().replace('_', '')
                check(EXPERIMENT_NAME.fullmatch(key) and (normalized in ('droppath', 'droppathrate')
                      or not CONTROL_KEY.search(normalized)),
                      '实验配置字段非法或涉及受限操作')
                visit(item, depth + 1)
        elif type(value) is list:
            check(len(value) <= 128, '实验配置列表过长')
            for item in value:
                visit(item, depth + 1)
        elif type(value) is str:
            check(EXPERIMENT_NAME.fullmatch(value) and value.lower() not in ('constructor', 'prototype'),
                  '实验配置字符串须为简短标识符')
        else:
            check(type(value) is bool or (type(value) in (int, float) and abs(value) <= 2**31 - 1),
                  '实验配置数值或类型非法')

    check(all(type(value) in (int, float, bool) for value in kwargs.values()), '可选构造参数须为数字或布尔值')
    count = 0
    visit(config or kwargs)


def validate_constructor(node, entry, params, check, kwargs):
    method = isinstance(node, ast.ClassDef)
    if method:
        node = next((item for item in node.body if isinstance(item, ast.FunctionDef)
                     and item.name == '__init__'), None)
    if not isinstance(node, ast.FunctionDef):
        check(not kwargs, '无法核验可选构造参数')
        return  # Inherited constructor or existing instance. Check the live signature later.
    args = node.args
    positional = args.posonlyargs + args.args
    required = {arg.arg for arg in positional[int(method):len(positional) - len(args.defaults)]}
    required.update(arg.arg for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is None)
    first_optional = max(int(method), len(args.posonlyargs), len(positional) - len(args.defaults))
    optional = {arg.arg for arg in positional[first_optional:]}
    optional.update(arg.arg for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is not None)
    if entry['kind'] == 'configFactory':
        check(positional and positional[0].arg == 'config' and required == {'config'}, '配置工厂须接受 config')
        required.clear()
    elif entry['kind'] == 'preset':
        param = entry['preset']['param']
        check(param in {arg.arg for arg in positional[1:] + args.kwonlyargs}, '预设参数与构造函数不匹配')
        required.discard(param)
        optional.discard(param)
    check(kwargs.keys() <= optional, '只允许传入已声明且有默认值的非预设参数')
    missing = required - params.keys()
    if missing:
        check(False, '缺少必需构造参数 ' + sorted(missing)[0])
    check(params.keys() == required, '只允许填写必需构造参数')


def prepare(project, token, api):
    check, fields = api.check, api.fields
    root = Path(project).resolve()
    check(project and root.is_dir(), '项目目录不存在')
    check(len(token) <= api.MIB and re.fullmatch('[A-Za-z0-9_-]+', token), '合成输入编码非法')
    try:
        raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
        check(base64.urlsafe_b64encode(raw).rstrip(b'=') == token.encode(), '合成输入编码非法')
        request = json.loads(raw.decode('utf-8'), object_pairs_hook=api.unique)
        api.encode(request)
    except api.Invalid:
        raise
    except (ValueError, RecursionError):
        raise api.Invalid('合成输入须为无填充 base64url 编码的 UTF-8 JSON') from None
    fields(request, ('entry', 'inputs', 'params', 'seed'), ('experiment',))
    api.integer(request['seed'], 17, 17, 'seed')
    entry, params, items = request['entry'], request['params'], request['inputs']
    fields(entry, ('file', 'name', 'line', 'kind'), ('required', 'preset'))
    kind = entry['kind']
    check(kind in ('factory', 'configFactory', 'class', 'instance', 'preset'), '不支持的入口类型')
    check(('preset' in entry) == (kind == 'preset'), '入口与预设不匹配')
    api.integer(entry['line'], 1, api.MAX_SOURCE, 'line')
    required = entry.get('required', [])
    check(type(required) is list and len(required) <= 128 and all(map(identifier, required)) and len(set(required)) == len(required)
          and (not required or kind != 'instance'), '构造参数声明非法')
    fields(params, required)
    for value in params.values():
        if type(value) is not bool:
            api.integer(value, -(2**31 - 1), 2**31 - 1, '构造参数')
    check(type(items) is list and 1 <= len(items) <= 128, '输入须有 1 至 128 项')
    names, tensors = set(), []
    for item in items:
        fields(item, ('name', 'kind'), ('value', 'shape', 'dtype', 'fill'))
        name = item['name']
        check(identifier(name) and name not in names, '输入名称非法或重复')
        names.add(name)
        if item['kind'] == 'tensor':
            fields(item, ('name', 'kind', 'shape', 'dtype', 'fill'))
            shape = item['shape']
            check(type(shape) is list and 1 <= len(shape) <= 16 and all(type(n) is int and n > 0 for n in shape),
                  '张量形状须有 1 至 16 个正整数')
            tensors.append({k: item[k] for k in ('shape', 'dtype', 'fill')})
        else:
            fields(item, ('name', 'kind', 'value'))
            value = item['value']
            check((item['kind'] == 'none' and value is None) or
                  (item['kind'] == 'bool' and type(value) is bool) or
                  (item['kind'] == 'scalar' and type(value) in (int, float)), '非张量输入类型错误')
    api.check_tensors(tensors, synthetic=True)
    sources = {}

    def source(name):
        path = api.local_file(root, name, '入口')
        check(path.suffix == '.py' and path.relative_to(root).as_posix() == name, '需要项目内 Python 源文件')
        if name not in sources:
            check(sum(map(len, sources.values())) + path.stat().st_size <= 16 * api.MIB, '入口及包源码总量超限')
            sources[name] = api.read_limited(path, api.MAX_SOURCE)
        return path

    def verify(ref, category):
        check(identifier(ref['name']), '入口或预设名称非法')
        path = source(ref['file'])
        try:
            tree = ast.parse(sources[ref['file']].decode('utf-8-sig'))
        except (SyntaxError, UnicodeError, RecursionError):
            raise api.Invalid('无法解析入口源文件') from None
        node = declaration(tree, ref['name'], category, ref.get('line'))
        check(node, '入口或预设与源文件不匹配')
        if category == 'variable' and 'presetFields' in experiment:
            verify_preset(tree, ref['name'], experiment['presetFields'], check)
        for parent in path.relative_to(root).parents:
            init = parent / '__init__.py'
            if parent.parts and (root / init).is_file():
                source(init.as_posix())
        return node

    experiment = request.get('experiment', {})
    if 'experiment' in request:
        validate_experiment(experiment, kind, api)
    node = verify(entry, kind)
    if kind == 'preset':
        preset = entry['preset']
        fields(preset, ('file', 'name', 'param'))
        check(identifier(preset['param']) and preset['param'] not in params, '预设参数非法或重复')
        verify(preset, 'variable')
    validate_constructor(node, entry, params, check, experiment.get('kwargs', {}))
    files = {name: api.digest(data) for name, data in sorted(sources.items())}
    evidence = dict(files=files, codeDigest=api.digest(api.encode(files)), configDigest=api.digest(raw),
                    weightsDigest=None)
    project_id = api.digest(os.fsencode(os.path.normcase(str(root))))
    options = api.capture_options({'trace': False})
    launch = api.digest(api.encode(['quick-v1', project_id, evidence, sys.executable, sys.version, options]))
    preview = dict(schemaVersion=1, status='ready', projectId=project_id, source=evidence,
                   launchDigest=launch, model=entry, input=dict(inputs=items, params=params), weights=None,
                   seed=request['seed'], device='cpu', capture=options,
                   warnings=['仅核对声明的入口、预设和包初始化文件，动态依赖及项目代码自行读取的数据无法完全确认。'])
    construction = ExperimentArgs(params, experiment) if experiment else params
    return preview, root, sources, None, construction


class FrozenModules:
    """Use verified bytes even for a package re-export or an existing stale pyc."""
    def __init__(self, root, sources, check):
        self.sources = {}
        self.names = {}
        self.namespaces = {'_studio_root': root}
        self.check = check
        for file, data in sources.items():
            path = Path(file)
            package = path.name == '__init__.py'
            parts = path.parent.parts if package else path.with_suffix('').parts
            name = '.'.join(parts) or '_studio_root'
            if len(parts) == 1 and not package:
                name = '_studio_root.' + name
            for i in range(1, len(parts)):
                self.namespaces['.'.join(parts[:i])] = root.joinpath(*parts[:i])
            check(all('.' not in p for p in parts) and name not in self.sources and name not in sys.modules,
                  '入口模块名重复或与运行环境冲突')
            self.names[file] = name
            self.sources[name] = (root / file, data, package)

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.sources:
            file, _, package = self.sources[fullname]
            return importlib.util.spec_from_file_location(fullname, file, loader=self,
                submodule_search_locations=[str(file.parent)] if package else None)
        if fullname in self.namespaces:
            spec = ModuleSpec(fullname, None, is_package=True)
            spec.submodule_search_locations = [str(self.namespaces[fullname])]
            return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        path, data, _ = self.sources[module.__name__]
        exec(compile(data, str(path), 'exec', dont_inherit=True), vars(module))

    def resolve(self, ref):
        module = importlib.import_module(self.names[ref['file']])
        self.check(module.__loader__ is self, '未加载已核对的项目入口')
        return vars(module).get(ref['name'])


def arguments(function, values, check, *, explicit_none=()):
    signature = inspect.signature(function)
    args, kwargs = [], {}
    for index, (name, param) in enumerate(signature.parameters.items()):
        if name not in values:
            continue
        check(values[name] is not None or param.default is None or name in explicit_none,
              '仅声明可空的参数允许传入 None')
        if param.kind == param.POSITIONAL_ONLY:
            while len(args) < index:
                default = list(signature.parameters.values())[len(args)].default
                check(default is not param.empty, '缺少必需的位置参数')
                args.append(default)
            args.append(values[name])
        elif param.kind == param.POSITIONAL_OR_KEYWORD and len(args) == index:
            args.append(values[name])
        elif param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            kwargs[name] = values[name]
        else:
            check(False, '不支持可变参数入口')
    check(values.keys() <= signature.parameters.keys(), '参数名与真实签名不匹配')
    try:
        signature.bind(*args, **kwargs)
    except TypeError:
        check(False, '缺少必需参数或调用方式与真实签名不匹配')
    return tuple(args), kwargs


def replace_preset(value, changes, check):
    validate_preset_fields(changes, check)
    check(dataclasses.is_dataclass(value) and not inspect.isclass(value), '运行时预设不是数据类实例')
    declared = {f.name for f in dataclasses.fields(value) if f.init and f.type in (int, 'int')}
    check(changes.keys() <= declared and all(type(getattr(value, k)) is int and getattr(value, k) > 0
          for k in changes), '运行时预设字段或类型已变化')
    updated = dataclasses.replace(value, **changes)
    check(updated is not value and all(type(getattr(updated, k)) is int and getattr(updated, k) == v
          for k, v in changes.items()), '运行时预设覆盖未生效')
    return updated


def construct(root, sources, entry, params, torch, check):
    experiment = {}
    if isinstance(params, ExperimentArgs):
        params, experiment = params
    loader = FrozenModules(root, sources, check)
    sys.meta_path.insert(0, loader)
    try:
        target = loader.resolve(entry)
        kind = entry['kind']
        if kind == 'instance':
            return target
        check(getattr(target, '__module__', None) == loader.names[entry['file']]
              and getattr(target, '__name__', None) == entry['name'], '运行时入口已被替换')
        values = dict(params)
        if kind in ('class', 'preset'):
            check(inspect.isclass(target) and issubclass(target, torch.nn.Module), '入口须为 PyTorch 模型类')
            if kind == 'preset':
                preset = entry['preset']
                value = loader.resolve(preset)
                check(value is not None, '未找到声明的预设')
                if 'presetFields' in experiment:
                    value = replace_preset(value, experiment['presetFields'], check)
                values[preset['param']] = value
        else:
            check(inspect.isfunction(target), '未找到声明的工厂函数')
            if kind == 'configFactory':
                values['config'] = experiment.get('config', {})
        if experiment:
            signature = inspect.signature(target).parameters
            required = ('config',) if kind == 'configFactory' else params
            for name in required:
                check(name in signature and signature[name].default is inspect.Parameter.empty,
                      '必需构造参数与真实签名不匹配')
            for name, value in experiment['kwargs'].items():
                param = signature.get(name)
                check(name not in values and param is not None and param.default is not param.empty
                      and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY),
                      '可选构造参数与真实签名不匹配')
                values[name] = value
        args, kwargs = arguments(target, values, check)
        return target(*args, **kwargs)
    finally:
        sys.meta_path.remove(loader)


def inputs(torch, model, items, check):
    values = {}
    for item in items:
        if item['kind'] != 'tensor':
            values[item['name']] = item['value']
            continue
        dims, dtype = tuple(item['shape']), getattr(torch, item['dtype'])
        if item['fill'] == 'small':
            values[item['name']] = torch.empty(dims, dtype=dtype, device='cpu').uniform_(0.01, 0.1)
        else:
            values[item['name']] = getattr(torch, item['fill'])(dims, dtype=dtype, device='cpu')
    # A required parameter may still accept None via `if parameter is None`.
    # The host checks the selected signature before issuing its single-use ticket.
    optional = {item['name'] for item in items if item['kind'] == 'none'}
    return arguments(model.forward, values, check, explicit_none=optional)
