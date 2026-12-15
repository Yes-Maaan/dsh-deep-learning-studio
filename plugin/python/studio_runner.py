"""Version 1 CPU diagnostics. Only --run imports trusted project code.

The embedding host owns authorization, OS confinement, cancellation and timeout.
Use a fresh isolated interpreter (-I -B) for each request.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import sys
import time
import uuid

MIB = 1 << 20
MAX_RECORD = 32 * MIB
MAX_INPUT = 64 * MIB  # Ordinary config diagnostics, metadata and optional state evidence only.
MAX_SAFE_INTEGER = 2**53 - 1  # The host exchanges exact JSON numbers.
DIGEST_CHUNK = 4 * MIB
MAX_SOURCE = 2 * MIB
MAX_WEIGHTS = 256 * MIB
DEFAULTS = dict(maxCalls=10000, maxBytes=MAX_RECORD, maxElements=65536,
                sliceBytes=0, slices=[], trace=True)
DTYPES = dict(float16=2, bfloat16=2, float32=4, float64=8, int8=1, uint8=1,
              int16=2, int32=4, int64=8, bool=1)


class Invalid(ValueError):
    """Public explanation. Never include arbitrary project values or traceback."""


def check(ok, message):
    if not ok:
        raise Invalid(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    result = dict(pairs)
    check(len(pairs) == len(result), '配置含重复字段')
    return result


def fields(obj, required, optional=()):
    check(type(obj) is dict, '配置项须为对象')
    missing = sorted(set(required) - obj.keys())
    if missing:
        raise Invalid('缺少字段 ' + missing[0])
    check(not obj.keys() - set(required) - set(optional), '存在未支持的配置字段')


def integer(n, low, high, label):
    check(type(n) is int and low <= n <= high, f'{label} 须为 {low} 至 {high} 的整数')


def local_file(root, name, label):
    check(type(name) is str and 0 < len(name) <= 1024 and ':' not in name and
          not PureWindowsPath(name).anchor and not any(ord(c) < 32 for c in name),
          label + ' 需要项目相对路径')
    parts = name.replace('\\', '/').split('/')
    check(all(part and part.rstrip(' .') == part and part.lower() != '.dlstudio'
              and not PureWindowsPath(part).is_reserved() for part in parts),
          label + ' 路径非法或涉及记录目录')
    try:
        path = root.joinpath(*parts).resolve(strict=True)
        check(path.is_relative_to(root) and '.dlstudio' not in path.relative_to(root).as_posix().lower().split('/')
              and path.is_file(), label + ' 越界或不是普通文件')
        return path
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, Invalid):
            raise
        raise Invalid(label + ' 文件不存在或不可访问') from None


def read_limited(path, limit):
    check(path.stat().st_size <= limit, '文件超出大小限制')
    with path.open('rb') as stream:
        content = stream.read(limit + 1)
    check(len(content) <= limit, '文件超出大小限制')
    return content


def capture_options(raw):
    fields(raw, (), DEFAULTS)
    opts = {**copy.deepcopy(DEFAULTS), **raw}
    for key in ('maxCalls', 'maxBytes', 'maxElements'):
        integer(opts[key], 1, DEFAULTS[key], key)
    integer(opts['sliceBytes'], 0, MIB, 'sliceBytes')
    check(type(opts['trace']) is bool, 'trace 须为布尔值')
    choices = opts['slices']
    check(type(choices) is list and len(choices) <= 1024, '切片选择超限')
    selected = set()
    for item in choices:
        fields(item, ('module', 'io', 'index', 'start', 'count', 'occurrence'))
        check(type(item['module']) is str and len(item['module']) <= 1024 and
              item['io'] in ('inputs', 'outputs'), '切片目标非法')
        integer(item['index'], 0, 2**31 - 1, 'index')
        integer(item['start'], 0, 2**53 - 1, 'start')
        integer(item['count'], 1, MIB, 'count')
        integer(item['occurrence'], 1, DEFAULTS['maxCalls'], 'occurrence')
        key = tuple(item[k] for k in ('module', 'occurrence', 'io', 'index'))
        check(key not in selected, '同一字段只能选择一个切片')
        selected.add(key)
    return opts


def check_tensors(tensors, *, synthetic=False):
    check(type(tensors) is list and 1 <= len(tensors) <= 128, '构造输入须有 1 至 128 个张量')
    total, names = 0, set()
    for item in tensors:
        fields(item, ('shape', 'dtype', 'fill'), ('name',))
        shape, dtype, fill = item['shape'], item['dtype'], item['fill']
        check(type(shape) is list and len(shape) <= 16, '张量维度超限')
        for size in shape:
            integer(size, 1 if synthetic else 0, MAX_SAFE_INTEGER if synthetic else MAX_INPUT, 'shape')
        check(type(dtype) is str and dtype in DTYPES, '不支持的输入类型')
        check(fill in ('zeros', 'ones') or ('float' in dtype and (fill == 'randn' or (synthetic and fill == 'small'))),
              '不支持的填充方式')
        total += math.prod(max(size, 1) for size in shape) * DTYPES[dtype]
        if synthetic:
            check(total <= MAX_SAFE_INTEGER, '无法精确计算合成输入字节数，请核对各轴尺寸')
        else:
            check(total <= MAX_INPUT, '构造输入超过 64 MiB')
        if 'name' in item:
            name = item['name']
            check(type(name) is str and name.isidentifier() and name not in names, '命名参数非法或重复')
            names.add(name)


def prepare(project, config):
    """Read declared files as data. Keep exactly the bytes verified for execution."""
    root = Path(project).resolve()
    check(project and root.is_dir(), '项目目录不存在')
    raw = read_limited(local_file(root, config, 'config'), MIB)
    try:
        spec = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique)
        encode(spec)  # Reject non-finite numbers and invalid Unicode before execution.
    except Invalid:
        raise
    except (ValueError, RecursionError):
        raise Invalid('配置必须是有效的 UTF-8 JSON') from None
    fields(spec, ('version', 'model', 'input'), ('config', 'weights', 'seed', 'device', 'capture'))
    integer(spec['version'], 1, 1, 'version')
    check(spec.get('device', 'cpu') == 'cpu', '仅支持 CPU')
    check(type(spec.get('config', {})) is dict, 'config 须为对象')
    seed = spec.get('seed', 17)
    integer(seed, 0, 2**32 - 1, 'seed')
    options = capture_options(spec.get('capture', {}))
    sources = {}
    for label in ('model', 'input'):
        entry = spec[label]
        if label == 'input' and type(entry) is dict and 'tensors' in entry:
            fields(entry, ('tensors',))
            check_tensors(entry['tensors'])
            continue
        fields(entry, ('file', 'factory'))
        check(type(entry['factory']) is str and entry['factory'].isidentifier(), label + ' 工厂名非法')
        path = local_file(root, entry['file'], label)
        check(path.suffix == '.py', label + ' 须指向 Python 源文件')
        entry['file'] = path.relative_to(root).as_posix()
        if entry['file'] not in sources:
            sources[entry['file']] = read_limited(path, MAX_SOURCE)
    weights = None
    if 'weights' in spec:
        path = local_file(root, spec['weights'], 'weights')
        spec['weights'] = path.relative_to(root).as_posix()
        weights = read_limited(path, MAX_WEIGHTS)
    files = {name: digest(data) for name, data in sorted(sources.items())}
    source = dict(files=files, codeDigest=digest(encode(files)), configDigest=digest(raw),
                  weightsDigest=None if weights is None else digest(weights))
    project_id = digest(os.fsencode(os.path.normcase(str(root))))
    launch = digest(encode([1, project_id, str(config), source, sys.executable, sys.version, options]))
    preview = dict(schemaVersion=1, status='ready', projectId=project_id, source=source,
                   launchDigest=launch, model=spec['model'], input=spec['input'], weights=spec.get('weights'),
                   seed=seed, device='cpu', capture=options,
                   warnings=['仅核对已声明文件，动态依赖、工厂自行读取的数据与未提交状态无法完全确认。'])
    return preview, root, sources, weights, spec.get('config', {})


def _hash_tensor(result, tensor, torch):
    """Stream logical row-major bytes, bounding copies for strided or lazy views."""
    if not tensor.numel():
        return
    direct = tensor.is_contiguous() and not tensor.is_conj() and not tensor.is_neg()
    if direct or tensor.numel() * tensor.element_size() <= DIGEST_CHUNK:
        data = tensor.resolve_conj().resolve_neg().contiguous().reshape(-1)
        # PyTorch considers a one-element strided tail contiguous, but its
        # byte reinterpretation still requires unit stride.
        if data.stride(0) != 1:
            data = data.reshape(()).reshape(1)
        result.update(data.view(torch.uint8).numpy())
        return
    # Split on the first non-singleton axis. A single row may itself be too
    # large, so descend into that row before materializing any contiguous data.
    axis = next(i for i, n in enumerate(tensor.shape) if n > 1)
    row_bytes = tensor.numel() // tensor.size(axis) * tensor.element_size()
    rows = max(1, DIGEST_CHUNK // row_bytes)
    for start in range(0, tensor.size(axis), rows):
        block = tensor.narrow(axis, start, min(rows, tensor.size(axis) - start))
        _hash_tensor(result, block, torch)


def tensor_digest(value, *, synthetic=False):
    """Hash typed nested content in iteration order before any in-place updates."""
    import torch
    result = hashlib.sha256()
    remaining, nodes = MAX_INPUT, 10000

    def visit(obj, depth):
        nonlocal remaining, nodes
        nodes -= 1
        check(depth <= 64 and nodes >= 0, '输入输出结构超限')
        if isinstance(obj, torch.Tensor):
            check(obj.device.type == 'cpu' and obj.layout == torch.strided and not obj.is_quantized,
                  '摘要仅支持 CPU 稠密非量化张量')
            if not synthetic:
                remaining -= obj.numel() * obj.element_size()
                check(remaining >= 0, '输入输出张量超过 64 MiB')
            result.update(encode(['tensor', str(obj.dtype), list(obj.shape)]))
            _hash_tensor(result, obj.detach(), torch)
        elif isinstance(obj, (tuple, list, dict)):
            result.update(encode([type(obj).__name__, len(obj)]))
            for key in obj:
                visit(key, depth + 1)
                if isinstance(obj, dict):
                    visit(obj[key], depth + 1)
        else:
            check(obj is None or type(obj) in (str, int, float, bool), '不支持的输入输出字段类型')
            token = encode([type(obj).__name__, obj.hex() if type(obj) is float else obj])
            remaining -= len(token)
            check(remaining >= 0, '输入输出内容超限')
            result.update(token)
    visit(value, 0)
    return result.hexdigest()


def build_input(torch, entry, factory):
    if 'tensors' not in entry:
        obj = factory(entry)
        if isinstance(obj, dict):
            fields(obj, ('args', 'kwargs'))
            obj = (obj['args'], obj['kwargs'])
        check(isinstance(obj, tuple) and len(obj) == 2, '输入工厂须返回 args 和 kwargs')
        args, kwargs = obj
        check(isinstance(args, (tuple, list)) and isinstance(kwargs, dict)
              and all(isinstance(key, str) for key in kwargs), '输入工厂的参数结构错误')
        return tuple(args), kwargs
    args, kwargs = [], {}
    for item in entry['tensors']:
        tensor = getattr(torch, item['fill'])(tuple(item['shape']), dtype=getattr(torch, item['dtype']), device='cpu')
        if 'name' in item:
            kwargs[item['name']] = tensor
        else:
            args.append(tensor)
    return tuple(args), kwargs


def load_weights(torch, model, raw):
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    expected = model.state_dict()
    check(isinstance(state, dict) and state.keys() == expected.keys(), '权重键与模型不一致')
    for name, tensor in state.items():
        check(isinstance(name, str) and isinstance(tensor, torch.Tensor)
              and tensor.device.type == 'cpu' and tensor.shape == expected[name].shape
              and tensor.dtype == expected[name].dtype, '权重须为匹配模型形状与类型的 CPU 参数字典')
    model.load_state_dict(state, strict=True)


def state_digest(torch, model):
    """Avoid invoking custom state exporters or hooks just to collect evidence."""
    base = torch.nn.Module
    remaining = MAX_INPUT
    for module in model.modules():
        for name in ('state_dict', '_save_to_state_dict', 'get_extra_state'):
            if inspect.getattr_static(module, name) is not getattr(base, name):
                return None
        if module._state_dict_pre_hooks or module._state_dict_hooks:
            return None
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is not None:
                remaining -= tensor.numel() * tensor.element_size()
                if remaining < 0:
                    return None
    return tensor_digest(dict(model.state_dict()))


def collect_sources(root, record, before):
    files = record['source']['files']
    total = 0
    complete = True
    for name in sorted(set(sys.modules) - before):
        file = vars(sys.modules[name]).get('__file__') if isinstance(sys.modules[name], type(sys)) else None
        if not isinstance(file, str) or not file.endswith('.py') or not Path(file).is_relative_to(root):
            continue
        try:
            relative = Path(file).relative_to(root).as_posix()
            path = local_file(root, relative, '依赖')
            total += path.stat().st_size
            check(total <= 16 * MIB and len(files) <= 1024, '依赖文件过多')
            checksum = digest(read_limited(path, MAX_SOURCE))
            check(files.setdefault(relative, checksum) == checksum, '运行期间入口源码变化')
        except (OSError, Invalid):
            complete = False
            record['warnings'].append('部分本地源文件变化、越界或超限，无法完整核对。')
            if record['status'] == 'completed':
                record['status'] = 'partial'
            break
    record['source']['codeDigest'] = digest(encode(dict(sorted(files.items()))))
    return complete


def run(preview, root, sources, weights, config, quick=None, *, debug=None):
    started = time.monotonic()
    options, seed = preview['capture'], preview['seed']
    record = dict(schemaVersion=1, runId=uuid.uuid4().hex, parentRunId=None,
                  createdAt=datetime.now(timezone.utc).isoformat(), status='failed',
                  projectId=preview['projectId'], launchDigest=preview['launchDigest'],
                  source=copy.deepcopy(preview['source']), seed=seed, capture=options,
                  inputDigest=None, outputDigest=None, modules=[], events=[], edges=[],
                  graph=dict(status='skipped', nodes=[], edges=[]), warnings=list(preview['warnings']),
                  environment=dict(python=sys.version.split()[0], platform=sys.platform, device='cpu'))
    stage = '加载 PyTorch 与采集模块'
    probe = None
    record['source']['stateDigest'] = None
    try:
        library = Path(sys.prefix) / 'Library' / 'bin'
        if os.name == 'nt' and library.is_dir():
            dll_handle = os.add_dll_directory(str(library))  # Retain for this run.
            try:
                from PIL import Image  # Conda image DLLs must resolve before Torch loads its own.
            except ImportError:
                pass  # Optional for non-image models.
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        record['environment'].update(torch=str(torch.__version__), threads=torch.get_num_threads())
        probe_spec = importlib.util.spec_from_file_location('_studio_probe', Path(__file__).with_name('studio_probe.py'))
        probe = importlib.util.module_from_spec(probe_spec)
        sys.modules[probe_spec.name] = probe
        probe_spec.loader.exec_module(probe)
        before = set(sys.modules)
        sys.path.insert(0, str(root))
        modules = {}

        def factory(entry):
            file = entry['file']
            if file not in modules:
                path = root / file
                spec = importlib.util.spec_from_file_location('_studio_entry_' + str(len(modules)), path)
                module = importlib.util.module_from_spec(spec)
                modules[file] = sys.modules[spec.name] = module
                exec(compile(sources[file], str(path), 'exec', dont_inherit=True), vars(module))
            func = vars(modules[file]).get(entry['factory'])
            check(callable(func), '未找到声明的工厂函数')
            return func(copy.deepcopy(config))

        def make_model():
            obj = (quick.construct(root, sources, preview['model'], config, torch, check)
                   if quick else factory(preview['model']))
            check(isinstance(obj, torch.nn.Module), '模型工厂须返回 torch.nn.Module')
            check(all(t.device.type == 'cpu' for t in (*obj.parameters(), *obj.buffers())), '模型须位于 CPU')
            return obj

        stage = '构建模型'
        def reset_seed():
            random.seed(seed)
            torch.manual_seed(seed)
            if 'numpy' in sys.modules:
                sys.modules['numpy'].random.seed(seed)

        reset_seed()
        model = make_model()
        if weights is not None:
            stage = '受限加载权重'
            load_weights(torch, model, weights)
        try:
            record['source']['stateDigest'] = state_digest(torch, model)
        except Exception:
            pass  # Optional evidence must not prevent the actual forward.
        if record['source']['stateDigest'] is None:
            record['warnings'].append('模型状态自定义、超出 64 MiB 或不支持摘要，无法核对实际参数和持久缓冲区。')
        stage = '构建输入'
        if quick:
            args, kwargs = quick.inputs(torch, model, preview['input']['inputs'], check)
        else:
            args, kwargs = build_input(torch, preview['input'], factory)
        record['inputDigest'] = tensor_digest((args, kwargs), synthetic=quick is not None)
        stage = '前向采集'
        record['mode'] = dict(trainingBefore=model.training, evaluation=True, gradEnabled=False)
        failure_frames = []
        output, evidence = probe.observe(model, args, kwargs, options, root, synthetic=quick is not None,
                                         debug=debug, failure_frames=failure_frames)
        record['mode']['trainingAfter'] = model.training
        record['warnings'].extend(evidence['warnings'])
        for key in ('status', 'modules', 'events', 'edges', 'error', 'mode', 'coverage', 'budget'):
            if key in evidence:
                record[key] = evidence[key]
        if record['status'] != 'failed':
            try:
                record['outputDigest'] = tensor_digest(output, synthetic=quick is not None)
            except (ValueError, RuntimeError, MemoryError) as exc:
                record['status'] = 'partial'
                if quick is not None and probe.is_memory_error(exc):
                    record['warnings'].append('前向已返回，校验输出时内存不足。')
                else:
                    if isinstance(exc, MemoryError):
                        raise
                    record['warnings'].append('输出类型或大小不支持完整校验。')
            if options['trace']:
                try:
                    reset_seed()
                    other = make_model()
                    check(not set(map(id, model.modules())).intersection(map(id, other.modules())), '符号追踪实例共享模块')
                    if weights is not None:
                        load_weights(torch, other, weights)
                    record['graph'] = probe.trace_graph(other, root, options)
                except Exception:
                    record['graph'] = dict(status='failed', nodes=[], edges=[], reason='无法构造或追踪独立实例')
                if record['graph']['status'] != 'completed':
                    record['status'] = 'partial'
                    record['warnings'].append('符号图不完整，保留实际调用。')
        sources_complete = collect_sources(root, record, before)
        if quick is not None and record['status'] == 'failed' and 'failure' in evidence:
            record['failure'] = evidence['failure']
            if sources_complete:
                for frame in reversed(failure_frames):
                    if frame['file'] in record['source']['files'] and frame['line'] > 0:
                        record['failure']['source'] = frame
                        break
        if (quick is not None and not options['trace'] and sources_complete and record['outputDigest']
                and record['status'] == 'partial' and evidence.get('statsGap') == 'complex'):
            record['statsGap'] = 'complex'
    except ModuleNotFoundError as exc:
        name = '' if quick is not None else exc.name or ''
        detail = name if len(name) < 80 and all(part.isidentifier() for part in name.split('.')) else '未知模块'
        record.update(status='failed', error=stage + '失败 · 缺少依赖 ' + detail)
    except (Exception, SystemExit) as exc:
        detail = '' if quick is not None else ' · ' + str(exc if isinstance(exc, Invalid) else type(exc).__name__)
        if quick is not None and (type(exc) is MemoryError or
                                  (hasattr(probe, 'is_memory_error') and probe.is_memory_error(exc))):
            detail = ' · 内存不足'
        record.update(status='failed', error=stage + '失败' + detail)
    record['elapsedMs'] = round((time.monotonic() - started) * 1000)
    return record


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Invalid('启动参数错误')


def request(argv, protocol=None):
    parser = Parser(add_help=False, allow_abbrev=False)
    parser.add_argument('--project', required=True)
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument('--config')
    entry.add_argument('--quick')
    parser.add_argument('--output')
    parser.add_argument('--expect-digest')
    parser.add_argument('--debug', action='store_true')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    if args.debug:
        check(args.quick is not None and args.run and protocol is not None and argv.count('--debug') == 1,
              '调试仅支持一次合成前向执行')
    if args.quick is None:
        prepared = prepare(args.project, args.config)
    else:
        check(not args.run or args.expect_digest, '执行合成前向需要预检摘要')
        spec = importlib.util.spec_from_file_location('_studio_quick', Path(__file__).with_name('studio_quick.py'))
        quick = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(quick)
        prepared = (*quick.prepare(args.project, args.quick, sys.modules[__name__]), quick)
    preview, root = prepared[:2]
    if args.expect_digest is not None:
        check(args.expect_digest == preview['launchDigest'], '预检摘要变化，拒绝执行，请重新预检')
    if args.output is not None:
        target = Path(args.output)
        check(target.parent.is_dir() and not target.exists() and not target.is_symlink()
              and not target.resolve().is_relative_to(root) and ':' not in target.name
              and not PureWindowsPath(target.name).is_reserved(), '输出须为项目外的新文件')
    if args.debug:
        spec = importlib.util.spec_from_file_location('_studio_debug', Path(__file__).with_name('studio_debug.py'))
        live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live)
        # Reserve the pipe before importing any project code, including native readers of fd 0.
        with os.fdopen(os.dup(0), 'rb') as commands, open(os.devnull, 'rb') as empty:
            os.dup2(empty.fileno(), 0)
            debug = live.Debugger(commands, protocol, sys.modules[__name__])
            result = run(*prepared, debug=debug)
    else:
        result = run(*prepared) if args.run else preview
    data = encode(result)
    if len(data) > MAX_RECORD - 64 and args.run and result['graph']['nodes']:
        result['graph'] = dict(status='skipped', nodes=[], edges=[], reason='输出超限，舍弃符号图')
        result['warnings'].append('输出超限，优先保留实际事件。')
        if result['status'] == 'completed':
            result['status'] = 'partial'
        data = encode(result)
    if len(data) > MAX_RECORD - 64:
        raise Invalid('诊断记录超过输出上限，减少采集后重试')
    if args.output is not None:
        with target.open('xb') as stream:
            stream.write(data)
    return data, int(result['status'] == 'failed')


def main():
    # Project print(), native logs, stderr and exit handlers cannot mix with protocol output.
    with os.fdopen(os.dup(1), 'wb') as protocol, open(os.devnull, 'wb') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            data, code = request(sys.argv[1:], protocol)
        except (Exception, SystemExit) as exc:
            reason = str(exc) if isinstance(exc, Invalid) else '诊断请求失败 · ' + type(exc).__name__
            data, code = encode(dict(schemaVersion=1, status='failed', error=reason)), 1
        protocol.write(b'DLSTUDIO_V1 ' + data + b'\n')
        return code


if __name__ == '__main__':
    sys.exit(main())
