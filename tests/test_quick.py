"""Isolated CPU fixtures. Run with python -I -B tests/test_quick.py."""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[1] / 'plugin' / 'python' / 'studio_runner.py'
sys.path.insert(0, str(RUNNER.parent))
import studio_runner as runner
import studio_quick as quick

MODEL = '''from .presets import SMALL
from pathlib import Path
import torch
from torch import nn
Path(__file__).with_name('loaded').touch()
class Net(nn.Module):
    def __init__(self, channels, *, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 1, bias=bias)
    def forward(self, image, /, grid=None, *, mask, flip=False, scale=0.5):
        assert not self.training and not torch.is_grad_enabled() and grid is None
        assert flip is True and scale == 2.5 and mask.dtype == torch.bool
        with Path(__file__).with_name('calls').open('a') as stream:
            stream.write('1')
        return self.conv(image * mask) * scale

def build_model(config):
    assert config == {}
    return Net(SMALL)

def make():
    return Net(SMALL)

network = nn.Sequential(nn.ReLU())
'''


def entry(name='Net', kind='class', **extra):
    line = next(i for i, text in enumerate(MODEL.splitlines(), 1)
                if text.startswith(('class ' + name + '(', 'def ' + name + '(', name + ' = ')))
    return dict(file='pkg/model.py', name=name, kind=kind, line=line, **extra)


def token(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode()


class QuickTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / '测试项目'
        pkg = self.root / 'pkg'
        pkg.mkdir(parents=True)
        (pkg / '__init__.py').write_text('from .model import Net\n')
        (pkg / 'model.py').write_text(MODEL, encoding='utf-8')
        (pkg / 'presets.py').write_text('SMALL = 2\nBIG = 4\n')
        self.request = dict(entry=entry(required=['channels']), params={'channels': 2}, seed=17,
            inputs=[dict(name='image', kind='tensor', shape=[1, 3, 224, 224], dtype='float32', fill='randn'),
                    dict(name='mask', kind='tensor', shape=[1, 1, 224, 224], dtype='bool', fill='ones'),
                    dict(name='flip', kind='bool', value=True), dict(name='scale', kind='scalar', value=2.5),
                    dict(name='grid', kind='none', value=None)])

    def cli(self, *extra, run=False, fail=False):
        cmd = [sys.executable, '-I', '-B'] + ([] if run else ['-S'])
        cmd += [str(RUNNER), '--project', str(self.root), '--quick', token(self.request),
                '--run' if run else '--preflight', *extra]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        result = subprocess.run(cmd, capture_output=True, timeout=120, env=env)
        self.assertEqual(result.stderr, b'')
        self.assertTrue(result.stdout.startswith(b'DLSTUDIO_V1 '))
        data = json.loads(result.stdout[12:])
        self.assertEqual(result.returncode, int(fail), data.get('error'))
        self.assertEqual(data['status'] == 'failed', fail)
        return data

    def forward(self, fail=False):
        ready = self.cli()
        self.assertEqual(ready['status'], 'ready')
        record = self.cli('--expect-digest', ready['launchDigest'], run=True, fail=fail)
        self.assertEqual(record['launchDigest'], ready['launchDigest'])
        self.assertEqual(record['source']['configDigest'], ready['source']['configDigest'])
        self.assertIsNone(record['source']['weightsDigest'])
        self.assertEqual(record['environment']['threads'], 1)
        self.assertFalse(record['capture']['trace'])
        self.assertEqual(record['graph']['status'], 'skipped')
        self.assertEqual(record['capture']['sliceBytes'], 0)
        return record

    def test_freeze_and_refuse_before_import(self):
        self.cli('--config', 'x.json', fail=True)
        self.cli(run=True, fail=True)
        ready = self.cli()
        digest = ready['launchDigest']
        for file, sha in ready['source']['files'].items():
            path = self.root / file
            data = path.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            path.write_bytes(data + b'\n')
            self.assertIn('摘要变化', self.cli('--expect-digest', digest, run=True, fail=True)['error'])
            path.write_bytes(data)
        self.request['params']['channels'] = 3
        self.cli('--expect-digest', digest, run=True, fail=True)
        self.assertFalse((self.root / 'pkg/loaded').exists())

    def test_validation(self):
        obj = self.request
        bad = [token(obj) + '=', '!!', 'e30', token(dict(obj, weights='file.pt')), token(dict(obj, seed=18)),
               token(dict(obj, entry=entry(), params={})),
               token(dict(obj, entry=entry(required=['channels', 'bias']), params={'channels': 1, 'bias': True})),
               token(dict(obj, params={})), token(dict(obj, params={'channels': 2, 'other': 1}))]
        for changes in [dict(file='../model.py'), dict(name='make()'), dict(kind='factory'), dict(line=1),
                        dict(preset={'name': 'BIG', 'param': 'channels', 'file': 'pkg/presets.py'})]:
            bad.append(token(dict(obj, entry={**obj['entry'], **changes})))
        for changes in [dict(shape=[]), dict(shape=[True]), dict(shape=[0]), dict(shape=[-1]),
                        dict(shape=[2**26, 2**25]), dict(shape=[2**53]), dict(dtype='complex64'), dict(dtype='bool', fill='randn'),
                        dict(fill='load'), dict(value=1), dict(name='mask'), dict(name='class')]:
            other = copy.deepcopy(obj)
            other['inputs'][0].update(changes)
            bad.append(token(other))
        for text in bad:
            with self.subTest(token=text[:32]), self.assertRaises(runner.Invalid):
                quick.prepare(self.root, text, runner)

    def test_large_synthetic_preflight_and_total_overflow(self):
        obj = self.request
        obj['inputs'][0]['shape'] = [4096, 4096]
        self.assertEqual(self.cli()['status'], 'ready')  # Plus the second tensor.
        obj['inputs'][0]['shape'] = [2**27]
        self.assertEqual(self.cli()['status'], 'ready')  # Former per-axis cap.
        obj['inputs'][0]['shape'] = [2**51 - 1]
        self.assertIn('精确计算', self.cli(fail=True)['error'])
        self.assertFalse((self.root / 'pkg/loaded').exists())

    def test_out_of_memory_before_forward_does_not_disclose_details(self):
        (self.root / 'pkg/model.py').write_text(MODEL.replace('super().__init__()',
            "raise MemoryError('private-key')"), encoding='utf-8')
        failed = self.forward(fail=True)
        self.assertEqual(failed['error'], '构建模型失败 · 内存不足')
        self.assertFalse(failed['events'])
        self.assertNotIn('private-key', json.dumps(failed))

    def test_flat_relative_import_and_optional_omission(self):
        (self.root / 'model.py').write_text(MODEL, encoding='utf-8')
        (self.root / 'presets.py').write_text('SMALL = 5\n')
        self.request['entry'] = dict(entry('make', 'factory'), file='model.py')
        self.request['params'] = {}
        self.request['inputs'].pop()
        record = self.forward()
        self.assertEqual(record['events'][-1]['outputs'][0]['shape'], [1,5,224,224])
        self.assertIn('presets.py', record['source']['files'])

    def test_binding_rejects_invalid_names_and_none(self):
        def fn(x, *, mask=None):
            pass
        for values in [dict(x=None), dict(z=1), dict(x=1, wrong=True), dict(mask=1)]:
            with self.assertRaises(runner.Invalid):
                quick.arguments(fn, values, runner.check)
        self.assertEqual(quick.arguments(fn, {'x': None}, runner.check, explicit_none={'x'}), ((None,), {}))

    def test_two_inputs_failure_correction_and_evidence(self):
        shape = self.request['inputs'][0]['shape']
        shape[1] = 2
        failed = self.forward(fail=True)
        self.assertIn('RuntimeError', failed['error'])
        self.assertEqual(failed['failure'], dict(stage='前向采集', exception='RuntimeError',
            code='channels', dimensions=[3, 2], source=dict(file='pkg/model.py', line=15)))
        self.assertTrue(any(e['kind'] == 'error' and e['source']['file'] == 'pkg/model.py'
                            for e in failed['events'] if e.get('source')))
        shape[1] = 3
        self.cli('--expect-digest', failed['launchDigest'], run=True, fail=True)
        success = self.forward()
        self.assertEqual(success['status'], 'completed')
        self.assertNotEqual(success['runId'], failed['runId'])
        self.assertEqual([row['shape'] for row in success['events'][0]['inputs']], [shape, [1,1,224,224]])
        self.assertEqual(success['events'][-1]['outputs'][0]['shape'], [1,2,224,224])
        self.assertEqual((self.root / 'pkg/calls').read_text(), '11')
        self.assertIn('pkg/presets.py', success['source']['files'])
        self.assertFalse((self.root / 'pkg/__pycache__').exists())

    def test_root_failure_in_imported_helper(self):
        file = self.root / 'pkg/model.py'
        file.write_text(MODEL.replace('return self.conv(image * mask) * scale',
                                      'from .helper import bad\n        return bad(image)'), encoding='utf-8')
        (file.parent / 'helper.py').write_text('def bad(x):\n    return x.reshape(5, 7)\n')
        failed = self.forward(fail=True)
        self.assertEqual([(e['kind'], e['callId']) for e in failed['events']], [('enter', 1), ('error', 1)])
        self.assertEqual(failed['failure'], dict(stage='前向采集', exception='RuntimeError',
            code='reshape', dimensions=[5, 7, 150528], source=dict(file='pkg/helper.py', line=2)))
        self.assertIn('pkg/helper.py', failed['source']['files'])
        self.assertNotIn(self.root.name, json.dumps(failed, ensure_ascii=False))

    def test_no_events_on_construction_failure(self):
        (self.root / 'pkg/model.py').write_text(MODEL.replace('super().__init__()',
            "raise type('PrivateName', (RuntimeError,), {})('private-key')"), encoding='utf-8')
        failed = self.forward(fail=True)
        self.assertEqual(failed['error'], '构建模型失败')
        self.assertFalse(failed['events'])
        self.assertNotIn('failure', failed)
        self.assertNotIn('private', json.dumps(failed).lower())

    def test_complex_marker_requires_output_digest_and_unchanged_sources(self):
        file = self.root / 'pkg/model.py'
        # Declare the preset so its initial checksum is part of the preflight.
        self.request['params'] = {}
        self.request['entry'] = entry(kind='preset', preset=dict(name='SMALL', param='channels', file='pkg/presets.py'))
        # A registered child captures a complex input. Vary only the later limitation.
        source = MODEL.replace('self.conv =', 'self.ident = nn.Identity()\n        self.conv =')
        prefix = 'z = self.ident(torch.complex(image, image))\n        '
        for tail, expected in [('return z.real', True), ('return object()', False),
                               ("Path(__file__).with_name('presets.py').write_text('SMALL = 3')\n        return z.real", False)]:
            with self.subTest(tail=tail):
                file.write_text(source.replace('return self.conv(image * mask) * scale', prefix + tail), encoding='utf-8')
                result = self.forward()
                self.assertEqual(result['status'], 'partial')
                self.assertEqual(result.get('statsGap'), 'complex' if expected else None)
                self.assertEqual(result['events'][-1]['kind'], 'exit')
                if 'write_text' in tail:
                    self.assertTrue(any('部分本地源文件变化' in text for text in result['warnings']))
                if 'object()' in tail:
                    self.assertIsNone(result['outputDigest'])

    def test_factories_and_instance(self):
        self.request['params'] = {}
        for name, kind in [('make', 'factory'), ('build_model', 'configFactory')]:
            self.request['entry'] = entry(name, kind)
            self.assertEqual(self.forward()['events'][-1]['outputs'][0]['shape'], [1,2,224,224])
        self.request['entry'] = entry('network', 'instance')
        self.request['inputs'] = [dict(self.request['inputs'][0], name='input')]
        self.assertEqual(self.forward()['events'][-1]['outputs'][0]['shape'], [1,3,224,224])

    def test_preset_switch(self):
        self.request['params'] = {}
        preset = dict(name='SMALL', param='channels', file='pkg/presets.py')
        self.request['entry'] = entry(kind='preset', preset=preset)
        small = self.forward()
        self.assertEqual(small['events'][-1]['outputs'][0]['shape'][1], 2)
        preset['name'] = 'BIG'
        self.cli('--expect-digest', small['launchDigest'], run=True, fail=True)
        self.assertEqual(self.forward()['events'][-1]['outputs'][0]['shape'][1], 4)


if __name__ == '__main__':
    unittest.main()
