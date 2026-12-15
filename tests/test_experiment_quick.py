"""Experiment quick protocol. Run with python -I -B tests/test_experiment_quick.py."""
import base64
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
import studio_quick as quick
import studio_runner as runner

MODEL = '''from pathlib import Path
from torch import nn
Path(__file__).with_name('imported').touch()
SMALL = 4
class Net(nn.Module):
    def __init__(self, width, factor=1, *, bias=True, weights=None, **extras):
        super().__init__()
        assert bias is False and weights is None and not extras
        self.proj = nn.Linear(2, int(width * factor), bias=bias)
    def forward(self, x):
        return self.proj(x)
class Child(Net):
    pass
def make(width, /, factor=1, *, bias=True):
    return Net(width, factor, bias=bias)
def configured(config):
    assert config['block']['activation'] == 'relu'
    return Net(config['block']['dims'][-1], bias=config['bias'])
def positional(factor=1, /):
    return Net(3, factor, bias=False)
def dynamic(factor=1):
    Path(__file__).with_name('called').touch()
    return Net(3, factor, bias=False)
dynamic.__defaults__ = None
network = nn.Identity()
'''


def entry(name='configured', kind='configFactory', **extra):
    line = next(i for i, text in enumerate(MODEL.splitlines(), 1)
                if text.startswith(('class ' + name + '(', 'def ' + name + '(', name + ' = ')))
    return dict(file='model.py', line=line, name=name, kind=kind, **extra)


def encode(request):
    raw = json.dumps(request, indent=1).encode()
    return raw, base64.urlsafe_b64encode(raw).rstrip(b'=').decode()


class ExperimentQuickTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'model.py').write_text(MODEL, encoding='utf-8')
        self.spec = dict(entry=entry(), params={}, seed=17,
                         inputs=[dict(name='x', kind='tensor', shape=[1, 2], dtype='float32', fill='ones')])
        self.exp = dict(head='a' * 40, digest='b' * 64, mode='original', config={}, kwargs={})
        self.spec['experiment'] = self.exp

    def prepare(self):
        raw, token = encode(self.spec)
        preview = quick.prepare(self.root, token, runner)[0]
        self.assertEqual(preview['source']['configDigest'], hashlib.sha256(raw).hexdigest())
        self.assertFalse((self.root / 'imported').exists())
        return preview

    def run_model(self, digest, fail=False):
        cmd = [sys.executable, '-I', '-B', str(RUNNER), '--project', str(self.root), '--quick',
               encode(self.spec)[1], '--run', '--expect-digest', digest]
        result = subprocess.run(cmd, capture_output=True, timeout=120,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        self.assertTrue(result.stdout.startswith(b'DLSTUDIO_V1 '), result.stderr)
        record = json.loads(result.stdout[12:])
        self.assertEqual(result.returncode, int(fail), record.get('error'))
        self.assertEqual(record['status'], 'failed' if fail else 'completed')
        return record

    def test_config_factory_and_full_request_digest(self):
        self.exp['config'] = dict(block=dict(activation='relu', dims=[2, 5]), bias=False, drop_path_rate=0.1)
        ready = self.prepare()
        self.exp.update(head='c' * 64, mode='light')
        updated = self.prepare()
        self.assertNotEqual(ready['launchDigest'], updated['launchDigest'])
        self.assertIn('摘要变化', self.run_model(ready['launchDigest'], fail=True)['error'])
        self.assertFalse((self.root / 'imported').exists())
        record = self.run_model(updated['launchDigest'])
        self.assertEqual(record['events'][-1]['outputs'][0]['shape'], [1, 5])
        self.assertEqual(record['source']['configDigest'], updated['source']['configDigest'])

    def test_optional_arguments_reach_models(self):
        self.exp['kwargs'] = dict(factor=1.5, bias=False)
        preset = dict(file='model.py', name='SMALL', param='width')
        for model, params, expected in [(entry('Net', 'class', required=['width']), {'width': 2}, 3),
                                        (entry('Net', 'preset', preset=preset), {}, 6),
                                        (entry('make', 'factory', required=['width']), {'width': 6}, 9)]:
            with self.subTest(kind=model['kind']):
                self.spec.update(entry=model, params=params)
                record = self.run_model(self.prepare()['launchDigest'])
                self.assertEqual(record['events'][-1]['outputs'][0]['shape'], [1, expected])
                (self.root / 'imported').unlink()

    def test_runtime_rechecks_optional_default(self):
        self.spec['entry'] = entry('dynamic', 'factory')
        self.exp['kwargs'] = dict(factor=2)
        record = self.run_model(self.prepare()['launchDigest'], fail=True)
        self.assertEqual(record['error'], '构建模型失败')
        self.assertTrue((self.root / 'imported').exists())
        self.assertFalse((self.root / 'called').exists())

    def test_reject_invalid_envelope_and_config(self):
        for invalid in [None, {}, dict(self.exp, extra=True), dict(self.exp, head='a'*41),
                        dict(self.exp, digest='z'*64), dict(self.exp, mode='debug'),
                        dict(self.exp, kwargs=[]), dict(self.exp, kwargs={'width': 2})]:
            self.spec['experiment'] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(runner.Invalid):
                self.prepare()
        self.spec['experiment'] = self.exp
        for bad in [None, [], {'bad-key': 1}, {'x': '../file'}, {'x': 'a.py'}, {'x': 'f()'},
                    {'x': None}, {'x': 2**31}, {'x': float('nan')}, {'x': [[[[[[1]]]]]]},
                    {'x': [0]*129}, {'x': [[0]*128]*4}, {f'n{i}': 1 for i in range(129)}]:
            self.exp['config'] = bad
            with self.subTest(bad=bad), self.assertRaises(runner.Invalid):
                self.prepare()
        for key in ('data', 'data_loader', 'inputFactory', 'weights', 'configPath', 'api_key', 'Secret',
                    'authToken', 'my_token', 'drop_path_file', 'checkpoint', 'pretrained', 'load_data',
                    'exec', 'callback', '__proto__'):
            self.exp['config'] = {'block': [{key: True}]}
            with self.subTest(key=key), self.assertRaises(runner.Invalid):
                self.prepare()

    def test_reject_unverified_or_reserved_kwargs(self):
        model = entry('Net', 'class', required=['width'])
        self.spec.update(entry=model, params={'width': 2})
        for kwargs in (dict(width=4), dict(weights=1), dict(unknown=1), dict(extras=3), dict(factor='relu'),
                       dict(factor=[3]), dict(factor=2**31), dict(factor={})):
            self.exp['kwargs'] = kwargs
            with self.subTest(kwargs=kwargs), self.assertRaises(runner.Invalid):
                self.prepare()
        self.exp.update(kwargs={}, config=dict(width=3))
        with self.assertRaises(runner.Invalid):
            self.prepare()
        self.exp['config'] = {}
        preset = dict(file='model.py', name='SMALL', param='factor')
        self.exp['kwargs'] = dict(factor=3)
        for model in (entry('Net', 'preset', preset=preset, required=['width']), entry('Child', 'class'),
                      entry('network', 'instance'), entry('positional', 'factory')):
            self.spec.update(entry=model, params={'width': 2} if 'required' in model else {})
            with self.subTest(model=model), self.assertRaises(runner.Invalid):
                self.prepare()
        self.assertFalse((self.root / 'imported').exists())


if __name__ == '__main__':
    unittest.main()
