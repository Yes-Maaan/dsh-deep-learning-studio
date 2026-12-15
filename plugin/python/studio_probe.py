"""Bounded CPU observations. The caller supplies a fresh instance for FX."""
import inspect
import json
import math
import re
import sys
import weakref
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn


_MAX_BYTES = 32 << 20
_MAX_CALLS = 10_000
_MAX_ELEMENTS = 65_536
_MAX_SLICE = 1 << 20


class _Limit(Exception):
    pass


_EXCEPTIONS = (RuntimeError, ValueError, TypeError, IndexError, KeyError, AttributeError,
               AssertionError, NotImplementedError, ZeroDivisionError, OverflowError,
               MemoryError, ImportError, ModuleNotFoundError, FileNotFoundError, OSError)


def _exception_name(exc):
    if type(exc) is getattr(torch, 'OutOfMemoryError', None):
        return 'OutOfMemoryError'
    return next((kind.__name__ for kind in _EXCEPTIONS if type(exc) is kind), 'Exception')


# Match complete, bounded PyTorch messages only. Never stringify arbitrary
# exceptions or arguments (which can include tensors or custom objects).
_SIZE = r'[0-9]{1,9}'
_TENSOR = rf'\[{_SIZE}(?:, {_SIZE}){{2,4}}\]'
_CONFLICTS = (
    ('matrix', rf'mat1 and mat2 shapes cannot be multiplied \(({_SIZE})x({_SIZE}) and ({_SIZE})x({_SIZE})\)'),
    ('channels', rf'Given groups={_SIZE}, weight of size {_TENSOR}, expected input{_TENSOR} to have ({_SIZE}) channels, but got ({_SIZE}) channels instead'),
    ('broadcast', rf'The size of tensor a \(({_SIZE})\) must match the size of tensor b \(({_SIZE})\) at non-singleton dimension ([0-9]{{1,2}})'),
    ('reshape', rf"shape '\[((?:-1|{_SIZE})(?:, (?:-1|{_SIZE})){{0,11}})\]' is invalid for input of size ({_SIZE})"),
)


def is_memory_error(exc):
    if type(exc) is MemoryError or type(exc) is getattr(torch, 'OutOfMemoryError', None):
        return True
    if type(exc) is not RuntimeError or len(exc.args) != 1 or type(exc.args[0]) is not str or len(exc.args[0]) > 1024:
        return False
    return bool(re.search(r"DefaultCPUAllocator: (?:not enough memory|can't allocate memory): "
                          r"you tried to allocate [0-9]{1,20} bytes\.(?: Error code 12 \(Cannot allocate memory\))?\Z",
                          exc.args[0]))


def _failure(exc):
    result = dict(stage='前向采集', exception=_exception_name(exc), code='unknown', dimensions=[])
    if is_memory_error(exc):
        result['code'] = 'memory'
        return result
    if type(exc) is RuntimeError and len(exc.args) == 1 and type(exc.args[0]) is str and len(exc.args[0]) <= 512:
        for code, pattern in _CONFLICTS:
            match = re.fullmatch(pattern, exc.args[0])
            if match:
                result.update(code=code, dimensions=[int(n) for part in match.groups() for n in part.split(', ')])
                break
    return result


def _failure_frames(trace, root):
    # Keep only relative candidates in memory. The runner checks them against
    # the completed source manifest, which can include newly imported helpers.
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.suffix == '.py' and path.is_relative_to(root) and '..' not in path.parts:
            yield dict(file=path.relative_to(root).as_posix(), line=trace.tb_lineno)
        trace = trace.tb_next


def _bytes(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False,
                          separators=(',', ':')).encode('utf-8'))


def _definition(cls, root):
    try:
        file = Path(inspect.getfile(cls)).resolve().relative_to(root)
        return {'file': file.as_posix(), 'line': inspect.getsourcelines(cls)[1]}
    except (OSError, ValueError, TypeError, IndexError):
        return None


def _call_site(root, cache):
    """First caller outside PyTorch's dispatch. Never substitute an outer user
    frame for a call inside a dependency, and never retain Python frames.
    """
    try:
        frame = sys._getframe(2)
        for _ in range(32):
            if frame is None:
                return None
            if frame.f_globals.get('__name__') == 'torch.nn.modules.module':
                frame = frame.f_back
                continue
            name = frame.f_code.co_filename
            if name not in cache:
                path = Path(name)
                cache[name] = None
                if path.is_absolute() and path.suffix == '.py' and path.is_file():
                    cache[name] = path.resolve().relative_to(root).as_posix()
            return {'file': cache[name], 'line': frame.f_lineno} if cache[name] else None
    except (AttributeError, OSError, ValueError):
        return None
    finally:
        frame = None


_OPERATORS = (
    (nn.Softmax, ('dim',)),
    (nn.MultiheadAttention, ('num_heads', 'embed_dim', 'batch_first', 'dropout', 'kdim', 'vdim')),
    (nn.Linear, ('in_features', 'out_features')),
    (nn.ReLU, ()), (nn.GELU, ('approximate',)),
    (nn.LayerNorm, ('eps', 'normalized_shape')),
    (nn.Sigmoid, ()), (nn.Tanh, ()), (nn.Dropout, ('p',)),
    (nn.Embedding, ('num_embeddings', 'embedding_dim')),
    (nn.Conv2d, ('in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dilation', 'groups')),
)


def _operator(module):
    # Exact class identity only. Never ask an unknown module for a property,
    # stringify arbitrary config objects or include parameter values.
    for cls, fields in _OPERATORS:
        if type(module) is not cls:
            continue
        result = {'kind': cls.__name__}
        state = vars(module)
        for field in fields:
            value = state.get(field)
            if type(value) is tuple or type(value) is torch.Size or type(value) is list:
                if len(value) > 64 or not all(type(n) is int and abs(n) < 2**53 for n in value):
                    continue
                value = list(value)
            elif not (type(value) is bool or (type(value) is int and abs(value) < 2**53)
                      or (type(value) is float and math.isfinite(value))
                      or (type(value) is str and value in ('none', 'tanh', 'same', 'valid'))):
                continue
            first, *rest = field.split('_')
            result[first + ''.join(word.capitalize() for word in rest)] = value
        params = state.get('_parameters')
        bias = 'in_proj_bias' if cls is nn.MultiheadAttention else 'bias'
        if type(params) is dict and bias in params:
            result['bias'] = params[bias] is not None
        return result


def _hierarchy(model, root):
    # Traverse registered paths, not just unique children. Guard against a DAG
    # with exponentially many aliases before calling recursive PyTorch APIs.
    entries, sources, active = {}, {}, set()
    visits = path_bytes = 0

    def visit(module, path):
        nonlocal visits, path_bytes
        key = id(module)
        visits += 1
        path_bytes += len(path.encode('utf-8'))
        if key in active:
            raise _Limit('模块存在循环注册')
        if (len(active) >= 128 or visits > 20_000 or path_bytes > _MAX_BYTES // 4
                or len(path.encode('utf-16-le')) > 2048 or '\0' in path):
            raise _Limit('模块层级、注册路径数或路径长度超限')
        if key in entries:
            item = entries[key][1]
            item['aliases'].append(path)
        else:
            cls = type(module)
            if cls not in sources:
                sources[cls] = _definition(cls, root)
            item = dict(id=len(entries) + 1, path=path, aliases=[path], type=cls.__name__,
                        source=sources[cls], calls=0)
            operator = _operator(module)
            if operator:
                item['operator'] = operator
            entries[key] = module, item
        active.add(key)
        direct = {id(p): p for p in module.parameters(recurse=False)}
        item['directParams'] = sum(p.numel() for p in direct.values())
        for name, child in module._modules.items():
            if child is not None:
                direct.update(visit(child, f'{path}.{name}' if path else name))
        active.remove(key)
        item['params'] = sum(p.numel() for p in direct.values())
        item['trainable'] = sum(p.numel() for p in direct.values() if p.requires_grad)
        return direct

    visit(model, '')
    return entries


@contextmanager
def _evaluation(model, entries):
    modes = [(m, m.training) for m, _ in entries.values()]
    try:
        with torch.no_grad():
            model.eval()
            yield
    finally:
        for module, training in modes:
            module.training = training


def _flatten(value, path, budget, depth=0):
    budget[0] -= 1
    if depth > 32 or budget[0] < 0 or len(path.encode('utf-16-le')) > 2048:
        raise _Limit('嵌套输入输出的深度、字段数或路径超限')
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, (tuple, list)):
        for i, child in enumerate(value):
            yield from _flatten(child, f'{path}[{i}]', budget, depth + 1)
    elif isinstance(value, dict):
        for i, (key, child) in enumerate(value.items()):
            if isinstance(key, str) and len(key) > 1024:
                raise _Limit('字段名超限')
            label = repr(key) if type(key) in (str, int, bool) else f'<key {i}>'
            yield from _flatten(child, f'{path}[{label}]', budget, depth + 1)


def _select(tensor, start, count, step=1):
    # Never reshape a non-contiguous tensor into a temporary full-size copy.
    if tensor.is_contiguous():
        return tensor.view(-1)[start:start + count * step:step]
    index = torch.arange(count, device='cpu') * step + start
    coords = []
    for size in reversed(tensor.shape):
        coords.append(index % size)
        index = index // size
    return tensor[tuple(reversed(coords))]


def _statistics(tensor, limit):
    n = tensor.numel()
    stats = dict(mode='missing', total=n, sampled=0, finite=None, nan=None, posInf=None,
                 negInf=None, min=None, max=None, mean=None, std=None, constant=None)
    if (tensor.device.type != 'cpu' or tensor.layout != torch.strided or tensor.is_complex()
            or tensor.is_quantized or tensor.is_nested or not limit):
        return stats
    step = max(1, (n + limit - 1) // limit)
    count = (n + step - 1) // step
    stats.update(mode='sampled' if n > limit else 'exact', sampled=count,
                 finite=0, nan=0, posInf=0, negInf=0)
    if count and not tensor.is_floating_point():
        # Exact integer moments preserve differences smaller than a double's ULP.
        total = squares = 0
        for offset in range(0, count, 4096):
            values = _select(tensor, offset * step, min(4096, count - offset), step).tolist()
            total += sum(values)
            squares += sum(x * x for x in values)
            low, high = int(min(values)), int(max(values))
            stats['min'] = min(stats['min'], low) if offset else low
            stats['max'] = max(stats['max'], high) if offset else high
        stats.update(finite=count, mean=total / count, constant=(stats['min'] == stats['max']
                     if count >= 2 and count == n else None),
                     std=math.sqrt(count * squares - total ** 2) / count)
        return stats
    # Merge chunk moments in scaled units to avoid overflow even on float64.
    scale = mean = m2 = 0.0
    for offset in range(0, count, 4096):
        values = _select(tensor, offset * step, min(4096, count - offset), step).double()
        stats['nan'] += int(values.isnan().sum())
        stats['posInf'] += int(values.isposinf().sum())
        stats['negInf'] += int(values.isneginf().sum())
        finite = values[values.isfinite()]
        size = finite.numel()
        if not size:
            continue
        old = stats['finite']
        stats['finite'] += size
        low, high = float(finite.min()), float(finite.max())
        stats['min'] = min(stats['min'], low) if old else low
        stats['max'] = max(stats['max'], high) if old else high
        new_scale = max(scale, abs(low), abs(high))
        if not new_scale:
            continue
        ratio = scale / new_scale
        scale = new_scale
        mean *= ratio
        m2 *= ratio ** 2
        variance, center = torch.var_mean(finite / scale, correction=0)
        delta = float(center) - mean
        mean += delta * size / (old + size)
        m2 += float(variance) * size + delta ** 2 * old * size / (old + size)
    if stats['finite']:
        stats.update(mean=max(-1., min(1., mean)) * scale,
                     std=min(1., math.sqrt(m2 / stats['finite'])) * scale,
                     constant=(stats['min'] == stats['max'] if stats['finite'] == count == n and n >= 2 else None))
    return stats


# Mirrored in core/records.js. Only explicit scalar arguments of synthetic
# calls are eligible. Never coerce tensors, user-defined numbers or containers.
_DIMENSIONS = frozenset('''img_height image_height img_width image_width height width h w
    img_size image_size patch_size window_size shift_size kernel_size stride size
    num_heads head_dim embed_dim dim channels in_channels out_channels batch_size
    seq_len sequence_length'''.split())
_SWITCHES = frozenset('''training is_causal causal need_weights average_attn_weights
    use_mask use_cache return_dict return_attention output_attentions output_hidden_states
    batch_first align_corners keepdim'''.split())
_MASKS = frozenset('mask attn_mask attention_mask key_padding_mask padding_mask'.split())


def _parameters(module, args, kwargs):
    if len(args) + len(kwargs) > 128:
        return []
    try:
        forward = module.forward
        function = forward.__func__ if inspect.ismethod(forward) else forward
        if not inspect.isfunction(function) or '__signature__' in vars(function):
            return []
        signature = inspect.signature(forward, follow_wrapped=False)
        if len(signature.parameters) > 128:
            return []
        bound = signature.bind(*args, **kwargs).arguments
        rows = []
        for index, (name, param) in enumerate(signature.parameters.items()):
            if name not in bound or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            value = bound[name]
            key = name.lower()
            if name.isascii() and (
                    (key in _DIMENSIONS and type(value) is int and abs(value) < 2**53) or
                    (key in _SWITCHES and (type(value) is bool or value is None)) or
                    (key in _MASKS and value is None)):
                rows.append(dict(name=name, index=index, value=value))
                if len(rows) == 32:
                    break
        return rows
    except Exception:
        # A signature unavailable to inspect must not interrupt tensor capture.
        return []


class _Recorder:
    def __init__(self, entries, options, root, synthetic=False, debug=None):
        self.debug = debug
        self.synthetic = synthetic
        self.entries = entries
        self.root, self.paths = root, {}
        self.data = dict(status='completed', modules=[m for _, m in entries.values()],
                         events=[], edges=[], warnings=[])
        self.partial_reasons = set()
        self.stack = []
        self.origins = {}
        self.tensor_ids = {}
        self.next_tensor_id = 1
        self.stopped = False
        self.calls = 0
        self.remaining = min(_MAX_BYTES, options.get('maxBytes', _MAX_BYTES))
        self.limit = min(_MAX_CALLS, options.get('maxCalls', _MAX_CALLS))
        self.elements = min(_MAX_ELEMENTS, options.get('maxElements', _MAX_ELEMENTS))
        self.slice_bytes = min(_MAX_SLICE, options.get('sliceBytes', 0))
        self.requests = {}
        for choice in options.get('slices', []):
            key = tuple(choice[k] for k in ('module', 'occurrence', 'io', 'index'))
            if key in self.requests:
                self.warn('同一字段仅采集第一个切片')
                continue
            self.requests[key] = choice

    def warn(self, text, partial=True, *, reason='other'):
        if text not in self.data['warnings']:
            self.data['warnings'].append(text)
        if partial:
            # Shared warning text can cover several different unsupported types.
            self.partial_reasons.add(reason)
            if self.data['status'] == 'completed':
                self.data['status'] = 'partial'

    def _slice(self, tensor, choice):
        start, count = choice['start'], choice['count']
        size = count * tensor.element_size()
        if start < 0 or count <= 0 or start + count > tensor.numel():
            self.warn('切片超出张量范围，未保存')
            return None
        if size > self.slice_bytes:
            self.warn('sliceBytes 预算不足，未保存超限切片')
            return None
        values = []
        for offset in range(0, count, 4096):
            part = _select(tensor, start + offset, min(4096, count - offset))
            for v in part.tolist():
                if math.isfinite(v):
                    values.append(v)
                else:
                    values.append('NaN' if math.isnan(v) else ('+Inf' if v > 0 else '-Inf'))
        self.slice_bytes -= size
        return dict(start=start, values=values)

    def _identity(self, tensor, call, incoming, parents):
        # Weak references prevent both retaining activations and matching a
        # recycled Python id. External inputs and ambiguous returns stay unknown.
        key = id(tensor)
        previous = self.origins.get(key)
        if previous and previous[0]() is not tensor:
            previous = None
        try:
            version = torch.Tensor._version.__get__(tensor)
        except RuntimeError:
            version = None
        # Boundary identity is independent of whether a unique producer can
        # be inferred. A view or a new version always gets its own number.
        token = None
        if version is not None and (type(tensor) is torch.Tensor or type(tensor) is nn.Parameter):
            known = self.tensor_ids.get(key)
            if known and known[0]() is tensor and known[1] == version:
                token = known[2]
            else:
                token = self.next_tensor_id
                self.next_tensor_id += 1
                self.tensor_ids[key] = weakref.ref(tensor), version, token
        if incoming and previous:
            _, producer, saved = previous
            if producer and saved == version and version is not None:
                parents.add(producer)
            return token
        if previous and previous[1] == call:
            return token
        producer = None if incoming or previous else call
        self.origins[key] = weakref.ref(tensor), producer, version
        return token

    def _collect(self, fields, module, frame, io):
        rows, parents = [], set()
        budget = [16_384]
        for name, field in fields:
            for path, tensor in _flatten(field, name, budget):
                token = self._identity(tensor, frame['callId'], io == 'inputs', parents)
                stats = _statistics(tensor, self.elements)
                if stats['mode'] == 'sampled':
                    self.warn('抽样从展平索引 0 开始，步长为总数除以 maxElements 向上取整，覆盖率为 sampled/total', False)
                if stats['mode'] == 'missing':
                    complex_only = (self.synthetic and self.elements > 0 and tensor.is_complex()
                                    and tensor.device.type == 'cpu' and tensor.layout == torch.strided
                                    and not tensor.is_nested and not tensor.is_quantized)
                    self.warn('部分张量不支持统计或未启用统计', reason='complex' if complex_only else 'other')
                row = dict(path=path, shape=list(tensor.shape), dtype=str(tensor.dtype),
                           device=str(tensor.device), stats=stats)
                if token is not None:
                    row['tensorId'] = token
                if self.requests:
                    for alias in module['aliases']:
                        key = alias, frame['occurrence'], io, len(rows)
                        choice = self.requests.pop(key, None)
                        if choice and stats['mode'] != 'missing':
                            selected = self._slice(tensor, choice)
                            if selected:
                                row['slice'] = selected
                            break
                self._charge(row)
                rows.append(row)
        return rows, parents

    def _charge(self, item):
        self.remaining -= _bytes(item) + 1
        if self.remaining < 0:
            raise _Limit('maxBytes 事件与依赖预算超限，采集截断')

    def _emit(self, kind, frame, fields=(), error=None, parameters=None):
        event = dict(frame, kind=kind, seq=len(self.data['events']) + 1)
        if parameters:
            event['parameters'] = parameters
        module = self.data['modules'][frame['moduleId'] - 1]
        parents = set()
        if error:
            event['error'] = error
            self._charge(event)
        else:
            io = 'inputs' if kind == 'enter' else 'outputs'
            event[io] = []
            self._charge(event)
            event[io], parents = self._collect(fields, module, frame, io)
        edges = [{'from': source, 'to': frame['callId']} for source in sorted(parents)]
        for edge in edges:
            self._charge(edge)
        # Keep the final record aligned with published boundaries even if the
        # next command fails or the metadata exceeds the live channel budget.
        paused = self.debug and not error and self.debug.publish(event, module['path'], len(self.stack), event[io])
        self.data['events'].append(event)
        self.data['edges'].extend(edges)
        if paused:
            self.debug.wait(event, len(self.stack))

    def _stop(self, exc):
        self.stopped = True
        self.warn(str(exc) if isinstance(exc, _Limit) else f'采集中断（{type(exc).__name__}）')
        if self.debug:
            self.debug.abort('采集中断，无法继续调试')

    def enter(self, module, args, kwargs):
        if self.stopped:
            return
        try:
            if self.calls >= self.limit:
                raise _Limit('maxCalls 调用预算超限，采集截断')
            item = self.entries[id(module)][1]
            self.calls += 1
            frame = dict(callId=self.calls, moduleId=item['id'], occurrence=item['calls'] + 1,
                         parentCallId=self.stack[-1]['callId'] if self.stack else None)
            if self.stack:
                frame['source'] = _call_site(self.root, self.paths)
            parameters = _parameters(module, args, kwargs) if self.synthetic else None
            self._emit('enter', frame, [('args', args), ('kwargs', kwargs)], parameters=parameters)
            item['calls'] += 1
            self.stack.append(frame)
        except Exception as exc:
            self._stop(exc)

    def success(self, module, args, output):
        if not self.stopped and self.stack:
            self.stack[-1]['success'] = True

    def leave(self, module, args, output):
        if self.stopped:
            return
        try:
            if not self.stack or self.stack[-1]['moduleId'] != self.entries[id(module)][1]['id']:
                raise _Limit('调用栈不完整，采集截断')
            frame = self.stack.pop()
            # An ordinary hook distinguishes a valid None return from an
            # exception, even if the caller is inside an unrelated except block.
            if frame.pop('success', False):
                self._emit('exit', frame, [('outputs', output)])
            else:
                exc = sys.exc_info()[1]
                self._emit('error', frame, error=_exception_name(exc) if self.synthetic else type(exc).__name__)
                self.warn('模块调用异常，详见 error 事件')
        except Exception as exc:
            self._stop(exc)


def observe(model, args, kwargs, options, root, *, synthetic=False, debug=None, failure_frames=None):
    """Run one eager forward and return its unchanged output and JSON evidence."""
    handles = []
    output = None
    data = dict(status='failed', modules=[], events=[], edges=[], warnings=[])
    try:
        directory = Path(root).resolve()
        entries = _hierarchy(model, directory)
        recorder = _Recorder(entries, options, directory, synthetic, debug)
        data = recorder.data
        if debug:
            debug.bind(torch, entries, _Limit)
        recorder.warn('仅记录模块钩子可见调用。直接调用 forward、函数式及融合操作可能缺失。依赖仅含可确认的张量对象传递。', False)
        with _evaluation(model, entries):
            for module, _ in entries.values():
                handles.append(module.register_forward_pre_hook(recorder.enter, with_kwargs=True))
                handles.append(module.register_forward_hook(recorder.success))
                handles.append(module.register_forward_hook(recorder.leave, always_call=True))
            if debug:
                output = debug.execute(model, args, kwargs, recorder)
            else:
                output = model(*args, **kwargs)
        if not data['events'] or recorder.stack:
            recorder.warn('实际调用记录缺失或不完整')
        if recorder.requests:
            recorder.warn('部分切片选择未匹配可见调用或字段')
        if recorder.partial_reasons == {'complex'}:
            data['statsGap'] = 'complex'
    except Exception as exc:
        name = _exception_name(exc) if synthetic else type(exc).__name__
        data.update(status='failed', error=str(exc) if isinstance(exc, _Limit)
                    else f'模型诊断失败（{name}）')
        if synthetic and is_memory_error(exc):
            data['error'] = '前向采集失败 · 内存不足'
        if synthetic and data['events'] and not isinstance(exc, _Limit):
            data['failure'] = _failure(exc)
            if failure_frames is not None:
                failure_frames.extend(_failure_frames(sys.exc_info()[2], directory))
    finally:
        for handle in reversed(handles):
            handle.remove()
    return output, data


def trace_graph(model, root, options):
    """Trace an independent model. FX node identifiers never denote calls."""
    graph = dict(status='skipped', nodes=[], edges=[])
    if not options.get('trace', True):
        graph['reason'] = '已关闭 FX 符号追踪'
        return graph
    remaining = min(_MAX_BYTES, options.get('maxBytes', _MAX_BYTES))
    limit = min(_MAX_CALLS, options.get('maxCalls', _MAX_CALLS))
    ids = {}

    class Tracer(torch.fx.Tracer):
        def create_node(self, *args, **kwargs):
            nonlocal remaining
            if len(ids) >= limit:
                raise _Limit('FX 节点预算超限')
            node = super().create_node(*args, **kwargs)
            target = node.target
            if not isinstance(target, str):
                target = getattr(target, '__qualname__', type(target).__name__)
            if len(target.encode('utf-16-le')) > 8192 or '\0' in target:
                raise _Limit('FX 节点名称超限')
            row = dict(id=len(ids) + 1, op=node.op, target=target)
            edges = [{'from': ids[parent], 'to': row['id']} for parent in node.all_input_nodes]
            if len(graph['edges']) + len(edges) > 200_000:
                raise _Limit('FX 边数超限')
            remaining -= _bytes(row) + 1 + sum(_bytes(e) + 1 for e in edges)
            if remaining < 0:
                raise _Limit('FX 图字节预算超限')
            ids[node] = row['id']
            graph['nodes'].append(row)
            graph['edges'].extend(edges)
            return node

    try:
        entries = _hierarchy(model, Path(root).resolve())
        with _evaluation(model, entries):
            Tracer().trace(model)
        graph['status'] = 'completed'
    except _Limit as exc:
        graph.update(status='partial', reason=str(exc))
    except Exception as exc:
        graph.update(status='failed', reason=f'FX 符号追踪失败（{type(exc).__name__}）')
    return graph
