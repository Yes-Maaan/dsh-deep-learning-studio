"""A-23. Run with python -I -B tests/test_live_debug.py."""
import base64
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import unittest

RUNNER = Path(__file__).resolve().parents[1] / 'plugin' / 'python' / 'studio_runner.py'
LIVE = b'DLSTUDIO_DEBUG_V1 '
FINAL = b'DLSTUDIO_V1 '
MODEL = '''import os, sys, torch
from torch import nn
from pathlib import Path
print('project output')
os.write(2, b'native output')
class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = nn.Identity()
    def forward(self, x):
        with Path(__file__).with_name('counter').open('a') as f:
            f.write('S')
        return self.child(x + 1)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = self.别名 = Shared()
        self.tail = nn.Identity()
        self.unused = nn.ModuleList()
    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        assert sys.stdin.read(1) == ''
        x = self.shared(x)
        try:
            x = self.别名(x)
        except Exception:
            pass
        with Path(__file__).with_name('counter').open('a') as f:
            f.write('T')
        return self.tail(x)
'''


def wire(obj):
    return json.dumps(obj, ensure_ascii=False).encode() + b'\n'


def point(path, kind='enter', n=0):
    return dict(path=path, kind=kind, occurrence=n)


class LiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.counter = self.root / 'counter'
        self.counter.write_text('')
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        self.base = [sys.executable, '-I', '-B', str(RUNNER), '--project', str(self.root)]
        self.prepare(MODEL)

    def prepare(self, source):
        (self.root / 'net.py').write_text(source, encoding='utf-8')
        entry = dict(file='net.py', kind='class', name='Net', line=source.splitlines().index('class Net(nn.Module):') + 1)
        x = dict(name='x', kind='tensor', shape=[2, 3], dtype='float32', fill='randn')
        token = base64.urlsafe_b64encode(wire(dict(entry=entry, params={}, inputs=[x], seed=17))).rstrip(b'=').decode()
        self.quick = self.base + ['--quick', token]
        preview = self.batch(self.quick + ['--preflight'])
        self.cmd = self.quick + ['--run', '--expect-digest', preview['launchDigest']]

    def batch(self, cmd, data=b'', fail=False):
        proc = subprocess.run(cmd, input=data, capture_output=True, env=self.env, timeout=60)
        self.assertEqual(proc.stderr, b'')
        self.assertTrue(proc.stdout.startswith(FINAL))
        result = json.loads(proc.stdout[len(FINAL):])
        self.assertEqual(proc.returncode, int(fail), result.get('error'))
        self.assertEqual(result['status'] == 'failed', fail)
        return result

    def start(self, *points, stop_on_entry=False):
        proc = self.proc = subprocess.Popen(self.cmd + ['--debug'], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env)
        lines = self.lines = queue.Queue()
        self.events = []

        def read():
            for line in proc.stdout:
                lines.put(line)
            lines.put(b'')

        reader = threading.Thread(target=read, daemon=True)
        reader.start()

        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            reader.join(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                stream.close()
        self.addCleanup(cleanup)
        setup = dict(breakpoints=points)
        if stop_on_entry:
            setup['stopOnEntry'] = True
        self.send(wire(setup))

    def send(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def next_stop(self, action=None, fail=False):
        if action:
            self.send(wire(dict(seq=self.events[-1]['seq'], action=action)))
        while True:
            line = self.lines.get(timeout=45)
            if line.startswith(FINAL):
                data = json.loads(line[len(FINAL):])
                self.assertEqual(self.proc.wait(timeout=10), int(fail), data.get('error'))
                self.assertEqual(self.lines.get(timeout=5), b'')
                self.assertEqual(self.proc.stderr.read(), b'')
                self.assertEqual(data['status'] == 'failed', fail, data.get('error'))
                self.assertEqual([(e['kind'], e['callId']) for e in self.events],
                                 [(e['kind'], e['callId']) for e in data['events'] if e['kind'] != 'error'])
                return data
            self.assertTrue(line.startswith(LIVE), line[:80])
            event = json.loads(line[len(LIVE):])
            self.assertEqual(set(event), set('seq kind path callId parentCallId occurrence depth tensors paused reason'.split()))
            self.assertEqual(event['seq'], len(self.events) + 1)
            self.assertIn(event['kind'], ('enter', 'exit'))
            self.assertIs(event['paused'], bool(event['reason']))
            for row in event['tensors']:
                self.assertEqual(row, dict(path=row['path'], dtype='torch.float32', device='cpu', shape=[2, 3]))
            self.events.append(event)
            if event['paused']:
                return event['path'], event['kind'], event['occurrence'], event['reason']

    def frozen(self, expected):
        self.assertEqual(self.counter.read_text(), expected)
        with self.assertRaises(queue.Empty):
            self.lines.get(timeout=.25)
        self.assertIsNone(self.proc.poll())
        self.assertEqual(self.counter.read_text(), expected)

    def test_shared_alias_real_pause_and_identical_output(self):
        plain = self.batch(self.cmd)
        self.assertEqual(self.counter.read_text(), 'SST')
        self.counter.write_text('')
        self.start(point('别名', n=2), point('shared', 'exit', 2), point('unused'))
        self.assertEqual(self.next_stop(), ('shared', 'enter', 2, 'breakpoint'))
        self.frozen('S')
        self.assertEqual(self.next_stop('into'), ('shared.child', 'enter', 2, 'step'))
        self.assertEqual(self.events[-1]['parentCallId'], self.events[-2]['callId'])
        self.assertEqual(self.events[-1]['depth'], 2)
        self.assertEqual(self.next_stop('over'), ('shared.child', 'exit', 2, 'step'))
        self.assertEqual(self.next_stop('over'), ('shared', 'exit', 2, 'breakpoint'))
        self.frozen('SS')
        self.assertEqual(self.next_stop('over'), ('tail', 'enter', 1, 'step'))
        result = self.next_stop('continue')
        self.assertEqual(self.counter.read_text(), 'SST')
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(any('未命中断点' in w and '3' in w for w in result['warnings']))
        self.assertTrue(plain['outputDigest'])
        self.assertEqual(result['outputDigest'], plain['outputDigest'])
        self.assertEqual(result['events'], plain['events'])
        self.assertEqual(len(self.events), 12)
        self.assertNotIn('"values"', json.dumps(result))

    def test_entry_and_over_nested(self):
        self.start()
        self.assertEqual(self.next_stop(), ('', 'enter', 1, 'entry'))
        self.frozen('')
        self.assertEqual(self.next_stop('into'), ('shared', 'enter', 1, 'step'))
        self.assertEqual(self.next_stop('over'), ('shared', 'exit', 1, 'step'))
        self.assertEqual(self.next_stop('continue')['status'], 'completed')

    def test_root_output_breakpoint_does_not_prevent_starting_at_entry(self):
        self.start(point('', 'exit'), stop_on_entry=True)
        self.assertEqual(self.next_stop(), ('', 'enter', 1, 'entry'))
        self.frozen('')
        self.assertEqual(self.next_stop('next'), ('shared.child', 'exit', 1, 'step'))
        self.frozen('S')
        self.assertEqual(self.next_stop('next'), ('shared', 'exit', 1, 'step'))
        self.assertEqual(self.next_stop('into'), ('shared', 'enter', 2, 'step'))
        self.assertEqual(self.next_stop('over'), ('shared', 'exit', 2, 'step'))
        self.assertEqual(self.next_stop('continue'), ('', 'exit', 1, 'breakpoint'))
        self.frozen('SST')
        self.assertEqual(self.next_stop('continue')['status'], 'completed')

    def test_next_honors_intervening_input_breakpoint(self):
        self.start(point('shared.child'), stop_on_entry=True)
        self.assertEqual(self.next_stop(), ('', 'enter', 1, 'entry'))
        self.assertEqual(self.next_stop('next'), ('shared.child', 'enter', 1, 'breakpoint'))
        self.assertEqual(self.next_stop('continue'), ('shared.child', 'enter', 2, 'breakpoint'))
        self.assertEqual(self.next_stop('continue')['status'], 'completed')

    def test_invalid_command_or_eof_cannot_run_downstream(self):
        for command in (None, wire(dict(seq=1, action='continue')), b'{"seq":6,"action":"stop"}\n'):
            with self.subTest(command=command):
                self.counter.write_text('')
                self.start(point('shared', n=2))
                self.assertEqual(self.next_stop(), ('shared', 'enter', 2, 'breakpoint'))
                if command is None:
                    self.proc.stdin.close()
                else:
                    self.send(command)
                result = self.next_stop(fail=True)
                self.assertIn('调试', result['error'])
                self.assertEqual(self.counter.read_text(), 'S')

    def test_model_exception_stays_in_record(self):
        self.prepare(MODEL.replace('return self.tail(x)', 'raise RuntimeError("secret")'))
        self.start(point('shared'))
        for n in (1, 2):
            self.assertEqual(self.next_stop(None if n == 1 else 'continue'), ('shared', 'enter', n, 'breakpoint'))
        result = self.next_stop('continue', fail=True)
        self.assertEqual(result['events'][-1]['kind'], 'error')
        self.assertNotIn('secret', json.dumps(result))

    def test_oversized_boundary_aborts_before_tail(self):
        self.prepare(MODEL.replace('x = self.shared(x)', 'x = self.tail([x] * 257)'))
        self.start()
        self.assertEqual(self.next_stop(), ('', 'enter', 1, 'entry'))
        result = self.next_stop('continue', fail=True)
        self.assertIn('超限', result['error'])
        self.assertEqual(self.counter.read_text(), '')

    def test_reject_unregistered_parallel_and_compiled(self):
        result = self.batch(self.cmd + ['--debug'], wire(dict(breakpoints=[point('missing')])), True)
        self.assertIn('未注册', result['error'])
        # This CUDA build indexes an empty device list when CUDA is hidden.
        # Exercise wrapper detection without invoking device discovery or parallel work.
        parallel = '''class Parallel(nn.DataParallel):
    def __init__(self):
        nn.Module.__init__(self)
'''
        for wrapper in ('Parallel()', 'torch.jit.script(nn.Identity())'):
            with self.subTest(wrapper=wrapper):
                self.prepare(MODEL.replace('nn.ModuleList()', wrapper) + parallel)
                result = self.batch(self.cmd + ['--debug'], wire(dict(breakpoints=[])), True)
                self.assertIn('并行、编译或分布式', result['error'])
        self.assertEqual(self.counter.read_text(), '')

    def test_reject_flags_and_protocol(self):
        for args in (self.quick + ['--preflight'], self.base + ['--config', 'x', '--run'],
                     self.cmd + ['--debug'], self.cmd + ['unexpected']):
            self.batch(args + ['--debug'], fail=True)
        for data in (b'', b'\xff\n', b'{"breakpoints":[]}', b'{"breakpoints":[],"breakpoints":[]}\n',
                     wire(dict(breakpoints=[], extra=1)), wire(dict(breakpoints=[], stopOnEntry=1)),
                     wire(dict(breakpoints=[point('')] * 33)),
                     *(wire(dict(breakpoints=[p])) for p in (point('x', 'error'), point('x', n=True),
                       point('x', n=-1), point('x', n=10001), point('\n'), point('x' * 1025)))):
            self.batch(self.cmd + ['--debug'], data, True)
        self.assertEqual(self.counter.read_text(), '')


if __name__ == '__main__':
    unittest.main()
