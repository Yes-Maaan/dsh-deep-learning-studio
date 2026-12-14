"""One synchronous, metadata-only control channel for a synthetic eager forward."""
import json
import os
import threading


class _Abort(BaseException):
    # Neither the best-effort recorder nor a model's `except Exception` may resume execution.
    pass


def _path(value):
    return (type(value) is str and len(value.encode('utf-16-le', 'surrogatepass')) <= 2048
            and all(c >= ' ' and c != '\x7f' and not '\ud800' <= c <= '\udfff' for c in value))


class Debugger:
    def __init__(self, commands, protocol, api):
        self.commands, self.protocol, self.api = commands, protocol, api
        self.pid, self.thread = os.getpid(), threading.get_ident()
        self.seq = self.sent = 0
        self.step = self.failure = None
        self.points, self.hits = [], set()
        setup = self._read(256 << 10)
        api.fields(setup, ('breakpoints',), ('stopOnEntry',))
        self.stop_on_entry = setup.get('stopOnEntry', False)
        api.check(type(self.stop_on_entry) is bool, '入口暂停选项无效')
        points = setup['breakpoints']
        api.check(type(points) is list and len(points) <= 32, '调试最多设置 32 个断点')
        for point in points:
            api.fields(point, ('path', 'kind', 'occurrence'))
            api.check(_path(point['path']) and point['kind'] in ('enter', 'exit'), '断点路径或边界无效')
            api.integer(point['occurrence'], 0, 10000, 'occurrence')
            self.points.append((point['path'], point['kind'], point['occurrence']))

    def _read(self, limit):
        try:
            line = self.commands.readline(limit + 1)
            self.api.check(line.endswith(b'\n'), '调试控制通道已关闭或消息不完整、超限')
            return json.loads(line.decode('utf-8'), object_pairs_hook=self.api.unique)
        except self.api.Invalid:
            raise
        except (ValueError, OSError, RecursionError):
            raise self.api.Invalid('调试控制消息须为 UTF-8 JSON') from None

    def bind(self, torch, entries, error):
        self.torch, self.error = torch, error
        self.modules = {item['id']: module for module, item in entries.values()}
        aliases = {}
        for module, item in entries.values():
            if (isinstance(module, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel,
                                    torch.jit.ScriptModule))
                    or getattr(module, '_compiled_call_impl', None) is not None
                    or hasattr(module.forward, '_torchdynamo_orig_callable')
                    or any(cls.__module__.startswith(('torch._dynamo.', 'torch.distributed.'))
                           for cls in type(module).__mro__)):
                raise error('调试不支持并行、编译或分布式模块')
            for path in item['aliases']:
                aliases[path] = item['path']
        if any(path not in aliases for path, _, _ in self.points):
            raise error('断点路径未注册为实际模块，请检查入口与模块路径')
        # Hooks see the object, not which attribute was used to reach it.
        self.points = [(aliases[path], kind, n) for path, kind, n in self.points]

    def abort(self, reason):
        self.failure = reason
        raise _Abort(reason)

    def execute(self, model, args, kwargs, recorder):
        try:
            self._runtime()
            output = model(*args, **kwargs)
            if self.failure:
                self.abort(self.failure)
            if not self.seq or recorder.stack:
                self.abort('调试未观察到完整的根模块调用')
            return output
        except _Abort as exc:
            raise self.error(str(exc)) from None
        finally:
            missed = [str(i + 1) for i in range(len(self.points)) if i not in self.hits]
            if missed:
                recorder.warn('未命中断点（按设置顺序编号）' + '、'.join(missed) + '。请检查调用次数或是否绕过模块钩子。', False)

    def _runtime(self):
        torch = self.torch
        if self.failure:
            self.abort(self.failure)
        if (os.getpid() != self.pid or threading.get_ident() != self.thread or torch.get_num_threads() != 1
                or torch.get_num_interop_threads() != 1 or torch.is_grad_enabled()
                or (torch.distributed.is_available() and torch.distributed.is_initialized())
                or torch.jit.is_tracing() or torch.jit.is_scripting()
                or getattr(getattr(torch, 'compiler', None), 'is_compiling', lambda: False)()):
            self.abort('调试仅支持单进程单线程、无梯度的即时执行')

    def _reason(self, event, path, depth):
        matches = {i for i, (name, kind, n) in enumerate(self.points)
                   if name == path and kind == event['kind'] and n in (0, event['occurrence'])}
        if matches:
            self.hits.update(matches)
            return 'breakpoint'
        if self.seq == 1 and (self.stop_on_entry or not self.points):
            return 'entry'
        if self.step:
            action, kind, call, level = self.step
            # A single result is the next completed module, including a child.
            # Step over instead waits for the matching frame to return.
            if action == 'next':
                return 'step' if event['kind'] == 'exit' else ''
            if (action == 'into' or (kind == 'exit' and depth <= level)
                    or (kind == 'enter' and event['kind'] == 'exit' and event['callId'] == call)):
                return 'step'
        return ''

    def publish(self, event, path, depth, rows):
        self._runtime()
        if self.modules[event['moduleId']].training:
            self.abort('调试仅支持评估模式')
        if not self.seq and (path or event['kind'] != 'enter'):
            self.abort('调试未观察到根模块输入')
        if not _path(path) or len(rows) > 256:
            self.abort('模块路径无效或调试张量数量超限')
        tensors = []
        for row in rows:
            if (row['device'] != 'cpu' or not _path(row['path']) or len(row['shape']) > 64
                    or any(not 0 <= n < 2**53 for n in row['shape'])):
                self.abort('调试只支持 CPU 张量及可表示的字段和形状')
            tensors.append({key: row[key] for key in ('path', 'dtype', 'device', 'shape')})
        self.seq += 1
        reason = self._reason(event, path, depth)
        message = dict(seq=self.seq, kind=event['kind'], path=path, callId=event['callId'],
                       parentCallId=event['parentCallId'], occurrence=event['occurrence'], depth=depth,
                       tensors=tensors, paused=bool(reason), reason=reason)
        line = b'DLSTUDIO_DEBUG_V1 ' + self.api.encode(message) + b'\n'
        self.sent += len(line)
        if len(line) > (1 << 20) + 1 or self.sent > 40 << 20:
            self.abort('调试事件输出超限')
        try:
            self.protocol.write(line)
            self.protocol.flush()
        except OSError:
            self.abort('调试控制通道已断开')
        return bool(reason)

    def wait(self, event, depth):
        try:
            cmd = self._read(1024)
            self.api.fields(cmd, ('seq', 'action'))
        except self.api.Invalid as exc:
            self.abort(str(exc))
        action = cmd['action']
        if type(cmd['seq']) is not int or cmd['seq'] != self.seq or action not in ('into', 'over', 'next', 'continue'):
            self.abort('调试命令无效或与当前停点不匹配')
        self.step = None if action == 'continue' else (action, event['kind'], event['callId'], depth)
