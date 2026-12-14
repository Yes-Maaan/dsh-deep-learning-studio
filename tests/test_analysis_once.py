"""One local quick analysis, with a counter independent of the probe hooks."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


RUNNER = Path(__file__).resolve().parents[1] / 'plugin' / 'python' / 'studio_runner.py'
MODEL = '''from pathlib import Path
log = Path(__file__).with_name('calls')
def mark(action):
    with log.open('a', encoding='ascii') as stream:
        print(action, file=stream)

mark('import')
import torch
from torch import nn

class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        mark('construct')
        self.shared = nn.Linear(3, 2)
        self.selected = nn.ReLU()
        self.other = nn.Sigmoid()

    def forward(self, left, right):
        # Count before any tensor operations, including an attempted FX trace.
        mark('forward')
        assert log.read_text().splitlines().count('forward') == 1
        assert not any(m.training for m in self.modules()) and not torch.is_grad_enabled()
        assert torch.initial_seed() == 17 and torch.get_num_threads() == torch.get_num_interop_threads() == 1
        assert left.device.type == right.device.type == 'cpu'
        assert torch.all((left >= 0.01) & (left <= 0.1)) and not torch.any(right)
        a = self.shared(left)
        b = self.shared(right)
        if left.sum() > right.sum():
            return self.selected(b), a
        return self.other(a), b
'''


DIMENSION_MODEL = '''from pathlib import Path
from torch import nn

class Layer(nn.Module):
    def forward(self, x, img_height, /, other, img_width, *, mask=None, is_causal=False,
                user_id=None, password=None, label=None, width=None, patch_size=None,
                height=None, num_heads=99, **extras):
        return x + other

class Unknown(nn.Module):
    def forward(self, x, size):
        return x + 1
    forward.__signature__ = 'unavailable'

class Example(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = Layer()
        self.unknown = Unknown()

    def forward(self, x, H=5, *, image_width=7):
        with Path(__file__).with_name('calls').open('x') as log:
            log.write('once')
        a = self.layer(x, H, x, image_width, is_causal=False, mask=None, user_id=9812345,
                       label=4234567, password='private-text', width=1.5, height=2**53,
                       patch_size=(1, 2), stride=8460023)
        b = self.layer(a, H+1, img_width=image_width+2, other=x, is_causal=True, num_heads=4)
        return self.unknown(b, 500)

def build(config):
    return Example()
'''


class AnalysisOnceTest(unittest.TestCase):
    def cli(self, digest=None, *, quick=True):
        args = [sys.executable, '-I', '-B']
        if digest is None:
            args.append('-S')
        args += [str(RUNNER), '--project', str(self.root)]
        args += ['--quick', self.token] if quick else ['--config', 'config.json']
        args += ['--preflight'] if digest is None else ['--run', '--expect-digest', digest]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        result = subprocess.run(args, cwd=self.root, capture_output=True, timeout=120, env=env)
        self.assertEqual(result.stderr, b'')
        prefix, _, payload = result.stdout.partition(b' ')
        self.assertEqual(prefix, b'DLSTUDIO_V1')
        data = json.loads(payload)
        self.assertEqual(result.returncode, 0, data.get('error'))
        return data

    def dimensions(self, quick):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'sample.py').write_text(DIMENSION_MODEL, encoding='utf-8')
        tensor = dict(shape=[1, 3], dtype='float32', fill='ones')
        if quick:
            line = DIMENSION_MODEL.splitlines().index('class Example(nn.Module):') + 1
            request = dict(entry=dict(file='sample.py', name='Example', kind='class', line=line),
                           params={}, seed=17, inputs=[dict(name='x', kind='tensor', **tensor),
                                                      dict(name='H', kind='scalar', value=8),
                                                      dict(name='image_width', kind='scalar', value=11)])
            self.token = base64.urlsafe_b64encode(json.dumps(request).encode()).rstrip(b'=').decode()
        else:
            config = dict(version=1, model=dict(file='sample.py', factory='build'),
                          input=dict(tensors=[tensor]), capture=dict(trace=False))
            (self.root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        preview = self.cli(quick=quick)
        self.assertFalse((self.root / 'calls').exists())
        record = self.cli(preview['launchDigest'], quick=quick)
        self.assertEqual(record['status'], 'completed', record['warnings'])
        self.assertEqual((self.root / 'calls').read_text(), 'once')
        return record

    def test_synthetic_parameters_are_per_call_and_separate_from_tensors(self):
        record = self.dimensions(True)
        self.assertNotRegex(json.dumps(record), r': (9812345|4234567|8460023)\b|private-text|"slice"')
        root, first, second, unknown = [e for e in record['events'] if e['kind'] == 'enter']
        self.assertEqual(root['parameters'], [dict(name='H', index=1, value=8),
                                              dict(name='image_width', index=2, value=11)])
        self.assertEqual(first['parameters'], [dict(name='img_height', index=1, value=8),
                                               dict(name='img_width', index=3, value=11),
                                               dict(name='mask', index=4, value=None),
                                               dict(name='is_causal', index=5, value=False)])
        self.assertEqual(second['parameters'], [dict(name='img_height', index=1, value=9),
                                                dict(name='img_width', index=3, value=13),
                                                dict(name='is_causal', index=5, value=True),
                                                dict(name='num_heads', index=12, value=4)])
        self.assertNotIn('parameters', unknown)
        self.assertTrue(all('parameters' not in e for e in record['events'] if e['kind'] != 'enter'))
        self.assertEqual([t['path'] for t in first['inputs']], ['args[0]', 'args[2]'])
        self.assertEqual([t['path'] for t in second['inputs']], ['args[0]', "kwargs['other']"])
        self.assertEqual(record['edges'], [{'from': first['callId'], 'to': second['callId']},
                                           {'from': second['callId'], 'to': unknown['callId']}])

    def test_config_diagnostics_keep_previous_capture_scope(self):
        record = self.dimensions(False)
        self.assertTrue(all('parameters' not in e for e in record['events']))

    def test_single_forward_and_call_identity(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'pair.py').write_text(MODEL, encoding='utf-8')
        log = self.root / 'calls'
        line = MODEL.splitlines().index('class Pair(nn.Module):') + 1
        inputs = [dict(name=name, kind='tensor', shape=[1, 3], dtype='float32', fill=fill)
                  for name, fill in [('left', 'small'), ('right', 'zeros')]]
        request = dict(entry=dict(file='pair.py', name='Pair', kind='class', line=line),
                       params={}, seed=17, inputs=inputs)
        self.token = base64.urlsafe_b64encode(json.dumps(request).encode()).rstrip(b'=').decode()
        preview = self.cli()
        self.assertEqual(preview['status'], 'ready')
        self.assertEqual(preview['input']['inputs'], inputs)
        self.assertFalse(log.exists())

        record = self.cli(preview['launchDigest'])
        self.assertEqual(log.read_text().splitlines(), ['import', 'construct', 'forward'])
        self.assertEqual(record['status'], 'completed', record['warnings'])
        self.assertEqual(record['launchDigest'], preview['launchDigest'])
        self.assertIsNone(record['source']['weightsDigest'])
        self.assertTrue(record['mode']['evaluation'])
        self.assertFalse(record['mode']['gradEnabled'])
        self.assertFalse(record['capture']['trace'])
        self.assertEqual(record['graph']['status'], 'skipped')
        self.assertEqual(record['capture']['sliceBytes'], 0)
        self.assertEqual(record['capture']['slices'], [])
        self.assertNotRegex(json.dumps(record), r'"(?:slice|values|raw|data)"\s*:')

        modules = {m['path']: m for m in record['modules']}
        self.assertEqual({k: m['calls'] for k, m in modules.items()},
                         {'': 1, 'shared': 2, 'selected': 1, 'other': 0})
        events = record['events']
        self.assertEqual([e['kind'] for e in events], ['enter'] + ['enter', 'exit'] * 3 + ['exit'])
        root, first, a, second, b, branch, selected, result = events
        self.assertEqual([e['moduleId'] for e in events],
                         [modules[p]['id'] for p in ('', 'shared', 'shared', 'shared', 'shared',
                                                     'selected', 'selected', '')])
        self.assertEqual([first['occurrence'], second['occurrence']], [1, 2])
        self.assertNotEqual(first['callId'], second['callId'])
        for start, end in [(root, result), (first, a), (second, b), (branch, selected)]:
            self.assertEqual(start['callId'], end['callId'])
        self.assertEqual(record['edges'], [{'from': second['callId'], 'to': branch['callId']}])

        # Same-shaped tensors deliberately cross the output boundary in reverse order.
        left, right = root['inputs']
        self.assertEqual([left['shape'], right['shape']], [[1, 3], [1, 3]])
        self.assertNotEqual(left['tensorId'], right['tensorId'])
        self.assertNotEqual(a['outputs'][0]['tensorId'], b['outputs'][0]['tensorId'])
        self.assertEqual([row['shape'] for row in result['outputs']], [[1, 2], [1, 2]])
        for source, target in [(left, first['inputs'][0]), (right, second['inputs'][0]),
                               (b['outputs'][0], branch['inputs'][0]),
                               (selected['outputs'][0], result['outputs'][0]),
                               (a['outputs'][0], result['outputs'][1])]:
            self.assertEqual(source['tensorId'], target['tensorId'])
        print(json.dumps(dict(runId=record['runId'], environment=record['environment'],
                              status=record['status'], elapsedMs=record['elapsedMs'],
                              calls=[(e['callId'], e['moduleId'], e['occurrence'])
                                     for e in events if e['kind'] == 'enter'], edges=record['edges'])))


if __name__ == '__main__':
    unittest.main()
