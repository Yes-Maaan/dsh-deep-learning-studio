"""Syntax-only entry and shape regression tests. Run with -I -B -S."""
import json
from pathlib import Path
import sys
import textwrap
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugin/python'))
import studio_static as static


class SignatureTests(unittest.TestCase):
    def analyze(self, source, name='Net', other=()):
        code = 'from torch import nn\nimport torch\nraise RuntimeError()\n' + textwrap.dedent(source)
        with patch.object(static, 'sources', return_value=[('lib.py', code.encode()), *other]):
            project = static.Project(Path('.'))
        model, = [m for m in project.candidates() if m['name'] == name]
        graph = static.Graph(project).build(model)
        self.assertNotIn('PRIVATE_LITERAL', json.dumps(graph))
        self.root = graph['nodes'][0]
        self.signature = self.root['signature']
        self.entry = self.signature['entry']
        return self.signature['inputs']

    def test_real_examples_from_repository(self):
        files = [f'examples/{name}/model.py' for name in ('stacked', 'transformer', 'sequence', 'branches', 'weather')]
        project = static.Project(ROOT, files)
        models = list(project.candidates())
        self.assertEqual(len(models), 5)
        for model in models:
            s = static.Graph(project).build(model)['nodes'][0]['signature']
            self.assertEqual(s['entry']['kind'], 'configFactory')
            self.assertEqual(s['entry']['name'], 'build_model')
            self.assertEqual(s['entry']['file'], model['file'])
            fields = s['inputs']
            if 'Transformer' in model['name']:
                self.assertEqual([f['shape'] for f in fields], [['B', 'S', 8], ['B', 'T', 8]])
                self.assertEqual([f['example'] for f in fields], [[1, 5, 8], [1, 3, 8]])
            elif model['name'] == 'TextClassifier':
                tokens, mask = fields
                self.assertEqual(tokens['shape'], ['B', 'S'])
                self.assertEqual(tokens['shape'], mask['shape'])
                self.assertEqual((tokens['dtype'], mask['dtype']), ('int64', 'bool'))
                self.assertTrue(mask['keywordOnly'])
            elif model['name'] == 'Branches':
                self.assertEqual(fields[0]['shape'], ['B', 4])
            else:
                self.assertEqual(fields[0]['example'], [1, 3, 2, 2, 8, 12])
                self.assertNotIn('shape', fields[0])

    def test_actual_factory_separate_from_candidate_and_example(self):
        x, = self.analyze('''
            class Net(nn.Module):
                def __init__(self, ch=9): self.net = nn.Sequential(nn.Conv2d(ch, 8, 3))
                def forward(self, x): return self.net(x)
        ''', other=[('factory.py', b'''from lib import Net
import torch
def build_model(config): return Net(config.get('ch', 3)).eval()
def build_input(config): return ((torch.rand(2, 5, 24, 48),), {})
''')])
        self.assertEqual(self.entry, dict(kind='configFactory', file='factory.py', line=3, name='build_model'))
        self.assertEqual(x['source'], dict(file='lib.py', line=7))
        self.assertEqual(x['example'], [2, 5, 24, 48])
        self.assertEqual(x['shape'], ['B', 3, 'H', 'W'])
        self.assertTrue(self.signature['warnings'])

    def test_reverse_layout_and_stop_at_unproven_transform(self):
        x, y, z = self.analyze('''
            class Net(nn.Module):
                def __init__(self, channels=5): self.head = nn.Conv2d(channels, 16, 3)
                def forward(self, x, y, z):
                    a = self.head(x.permute(0, 3, 1, 2).contiguous())
                    b = self.head(y[:, :5].transpose(2, 3))
                    return a, b, self.head(opaque(z).permute(0, 3, 1, 2))
        ''')
        self.assertEqual(x['shape'], ['B', 'H', 'W', 5])
        self.assertNotIn('shape', y)
        self.assertNotIn('shape', z)
        self.assertEqual([e['transforms'] for e in self.root['portEdges'] if e.get('transforms')],
                         [[dict(kind='Permute', dims=[0, 3, 1, 2]), dict(kind='Identity')]])

    def test_numeric_preset_and_shared_conditional_dimensions(self):
        source = '''
            class Options:
                tile: int = 2
                factor: int = 3
            A = Options()
            B = Options(factor=4)
            class Feature(nn.Module):
                def __init__(self, steps=2): self.steps = steps
                def forward(self, x, coords):
                    b, t, e, hc, wc = x.shape
                    assert t == self.steps
                    return x
            class Net(nn.Module):
                def __init__(self, opts, channels, *, depth=2):
                    self.opts = opts
                    self.pre = Feature(opts.tile)
                    self.fc = nn.Sequential(nn.Linear(6, 7))
                def forward(self, local, coarse, coords, stamp, *, decode=False):
                    b, f, c, h, w = local.size()
                    unit = self.opts.tile * self.opts.factor
                    if (f, c) != (2, 4) or h % unit or w % unit != 0: raise ValueError()
                    if coords is None:
                        if coarse.shape != (b, 2, self.pre.fields, h, w): raise ValueError()
                    elif coords.shape != (b, h, w, 2): raise ValueError()
                    return self.pre(coarse, coords), self.fc(stamp) if decode else None
        '''
        for preset, factor in (('A', 6), ('B', 8)):
            local, coarse, coords, stamp, decode = self.analyze(source, f'Net [{preset}]')
            self.assertEqual(self.entry['preset'], dict(name=preset, file='lib.py', param='opts'))
            self.assertEqual(self.entry['required'], ['channels'])
            self.assertEqual(local['shape'], ['B', 2, 4, 'H', 'W'])
            self.assertEqual(local['divisible'], {'3': factor, '4': factor})
            self.assertEqual(coarse['shape'], ['B', 2, 'E', 'Hc', 'Wc'])
            self.assertEqual(coarse['whenNone'], dict(param='coords', shape=['B', 2, 'E', 'H', 'W']))
            self.assertEqual(coords['shape'], ['B', 'H', 'W', 2])
            self.assertTrue(coords['optional'])
            self.assertIsNone(coords['default'])
            self.assertEqual(stamp['shape'], ['B', 6])
            self.assertEqual((decode['kind'], decode['keywordOnly'], decode['default']), ('bool', True, False))

    def test_minimum_size_guards_and_permuted_convolution(self):
        a, b = self.analyze('''
            class Net(nn.Module):
                def __init__(self): self.patch = nn.Conv2d(3, 8, (45, 5), stride=2, padding=(1, 1))
                def forward(self, a, b):
                    if a.size(-2) <= 35: raise ValueError()
                    batch, length, channels = b.shape
                    assert 8 < length and channels >= 6
                    if length > 24: b = b.clone()
                    return self.patch(a.permute(0, 3, 1, 2)), b
        ''')
        self.assertEqual(a['shape'], ['B', 'H', 'W', 3])
        self.assertEqual(a['minimum'], {'1': 43, '2': 36})
        self.assertEqual(b['minimum'], {'1': 9, '2': 6})

    def test_asserts_and_nonvalidating_branch(self):
        a, b, scale = self.analyze('''
            class Net(nn.Module):
                def forward(self, a, b, scale: float=0.5):
                    batch, seq_len, channels = a.shape
                    assert channels == 16 and seq_len % 2 == 0
                    if a.shape != b.shape: raise ValueError()
                    if batch != 1: return b
                    return a * scale
        ''')
        self.assertEqual(a['shape'], ['B', 'S', 16])
        self.assertEqual(b['shape'], a['shape'])
        self.assertEqual(b['divisible'], {'1': 2})
        self.assertEqual((scale['kind'], scale['default']), ('scalar', .5))

    def test_direct_instance_and_named_factory(self):
        x, = self.analyze('Net = nn.Sequential(nn.Linear(9, 2))')
        self.assertEqual(self.entry['kind'], 'instance')
        self.assertEqual(x['shape'], ['B', 9])
        x, = self.analyze('def Net(): return nn.Conv2d(1, 8, 3)')
        self.assertEqual(self.entry['kind'], 'factory')
        self.assertEqual(x['shape'], ['B', 1, 'H', 'W'])

    def test_hidden_literals_and_conflicts(self):
        a, b = self.analyze('''
            class Net(nn.Module):
                def __init__(self): self.linear = nn.Linear(8, 6)
                def forward(self, a, b='PRIVATE_LITERAL'):
                    assert a.ndim == 2
                    assert a.size(-1) == 10
                    return self.linear(a)
            def build_input(config): return build_input(config)
        ''')
        self.assertEqual(a['shape'][0], 'B')
        self.assertIsInstance(a['shape'][1], str)
        self.assertTrue(self.signature['warnings'])
        self.assertEqual(b['kind'], 'unknown')
        self.assertNotIn('default', b)

    def test_broadcast_requires_two_intact_operands(self):
        self.analyze('''
            class Net(nn.Module):
                def forward(self, left, right): return left+right, left+right[1:]
        ''')
        for edge in self.root['portEdges']:
            if edge['toPort'] == 0:
                self.assertEqual(edge['transforms'], [{'kind': 'Broadcast'}])
            else:
                self.assertNotIn('transforms', edge)

    def test_conditional_guard_does_not_force_a_single_branch(self):
        x, y = self.analyze('''
            class Net(nn.Module):
                def forward(self, x: torch.Tensor, *, y: torch.Tensor | None = None):
                    b, n = x.shape
                    if x.dtype != torch.int32: raise TypeError()
                    if y is None:
                        if n != 10: raise ValueError()
                    return x
        ''')
        self.assertEqual(x['shape'], ['B', 'N'])
        self.assertEqual(x['dtype'], 'int32')
        self.assertTrue(x['dtypeFixed'])
        self.assertEqual(y['kind'], 'tensor')
        self.assertTrue(y['optional'])
        self.assertNotIn('shape', y)


if __name__ == '__main__':
    unittest.main()
