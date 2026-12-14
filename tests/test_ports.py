"""Run with python -I -B -S tests/test_ports.py. No model imports or execution."""
from pathlib import Path
import sys
import textwrap
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugin/python'))
import studio_static as static


class PortTests(unittest.TestCase):
    def analyze(self, source):
        raw = ('from torch import nn\nimport torch\nraise RuntimeError()\n' + textwrap.dedent(source)).encode()
        with patch.object(static, 'sources', return_value=[('unit.py', raw)]):
            project = static.Project(Path('.'))
        model, = [m for m in project.candidates() if m['name'] == 'Net']
        self.load(static.Graph(project).build(model))

    def load(self, result):
        self.nodes = {node['path']: node for node in result['nodes']}
        self.warnings = result['warnings']
        self.assertNotIn('portEdges', result)
        for owner in result['nodes']:
            self.assertNotIn('shape', owner)
            for edge in owner.get('portEdges', ()):
                for side in ('from', 'to'):
                    endpoint = result['nodes'][edge[side] - 1]
                    self.assertIn(owner['id'], (endpoint['id'], endpoint['parent']))
                    if owner == endpoint:
                        self.assertEqual(edge[side + 'Call'], 0)
                    self.assertIn(edge[side + 'Port'], range(512))

    def edges(self, owner=''):
        paths = {n['id']: path for path, n in self.nodes.items()}
        return {(paths[e['from']], e['fromPort'], e['fromCall'], paths[e['to']], e['toPort'], e['toCall']):
                (e['conditional'], e['modified']) for e in self.nodes[owner]['portEdges']}

    def test_transformer_memory_and_target(self):
        project = static.Project(ROOT, ['examples/stacked/model.py', 'examples/transformer/model.py'])
        models = list(project.candidates())
        self.assertEqual({m['name'] for m in models}, {'StackedTransformer', 'TinyTransformer'})
        for model in models:
            self.load(static.Graph(project).build(model))
            self.assertFalse(self.warnings)
            self.assertIn(('', 0, 0, 'encoder', 0, 0), self.edges())
            self.assertIn(('', 1, 0, 'decoder', 0, 0), self.edges())
            self.assertIn(('encoder', 0, 0, 'decoder', 1, 0), self.edges())
            layers = ['decoder']
            if 'decoder.layers' in self.nodes:
                layers = ['decoder.layers.0', 'decoder.layers.1']
                self.assertIn(('decoder', 1, 0, 'decoder.layers', 1, 0), self.edges('decoder'))
                for layer in layers:
                    self.assertIn(('decoder.layers', 1, 0, layer, 1, 0), self.edges('decoder.layers'))
                self.assertIn((layers[0], 0, 0, layers[1], 0, 0), self.edges('decoder.layers'))
            for layer in layers:
                uses = {(b, q) for a, p, _, b, q, _ in self.edges(layer) if a == layer and p == 1}
                self.assertEqual(uses, {(layer + '.cross_attn', i) for i in (1, 2)})
                self.assertTrue(self.nodes[layer + '.cross_attn']['operator']['batchFirst'])
                for i in range(3):
                    self.assertIn((layer, 0, 0, layer + '.self_attn', i, 0), self.edges(layer))

    def test_reused_modules_named_inputs_and_distinct_outputs(self):
        self.analyze('''
            class Pair(nn.Module):
                def forward(self, x, *, y): return y, x
            class Net(nn.Module):
                def __init__(self):
                    self.pair = Pair()
                    self.shared = nn.Linear(3, 3)
                    self.alias = self.shared
                    self.attn = nn.MultiheadAttention(3, 1)
                def forward(self, a, b):
                    y, x = self.pair(y=b, x=a)
                    q = self.shared(x)
                    kv = self.alias(input=y)
                    return self.attn(value=kv, query=q, key=kv)[0]
        ''')
        self.assertEqual(set(self.edges()), {
            ('', 0, 0, 'pair', 0, 0), ('', 1, 0, 'pair', 1, 0),
            ('pair', 1, 0, 'shared', 0, 0), ('pair', 0, 0, 'shared', 0, 1),
            ('shared', 0, 0, 'attn', 0, 0), ('shared', 0, 1, 'attn', 1, 0),
            ('shared', 0, 1, 'attn', 2, 0), ('attn', 0, 0, '', 0, 0)})
        self.assertEqual(set(self.edges('pair')), {('pair', 1, 0, 'pair', 0, 0), ('pair', 0, 0, 'pair', 1, 0)})

    def test_branch_merge_and_sequential(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.pipe = nn.Sequential(nn.Linear(5, 4), nn.ReLU())
                    self.skip = nn.Identity()
                    self.out = nn.Linear(4, 1)
                def forward(self, x, y, flag):
                    a = self.pipe(x)
                    b = self.skip(y) if flag else y
                    return self.out(a + b)
        ''')
        edges = self.edges()
        self.assertEqual(edges['pipe', 0, 0, 'out', 0, 0], (False, True))
        self.assertEqual(edges['skip', 0, 0, 'out', 0, 0], (True, True))
        self.assertEqual(edges['', 1, 0, 'out', 0, 0], (True, True))
        self.assertEqual(edges['', 1, 0, 'skip', 0, 0], (True, False))
        self.assertFalse(any(a == '' and p == 2 for a, p, *_ in edges))
        self.assertEqual(set(self.edges('pipe')), {('pipe', 0, 0, 'pipe.0', 0, 0),
                         ('pipe.0', 0, 0, 'pipe.1', 0, 0), ('pipe.1', 0, 0, 'pipe', 0, 0)})

    def test_collection_ports_do_not_mix_independent_branches(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.bank = nn.ModuleList([nn.Identity(), nn.Identity()])
                def forward(self, a, b):
                    return self.bank[0](a), self.bank[1](b)
        ''')
        for i in range(2):
            child = 'bank.' + str(i)
            self.assertIn(('', i, 0, 'bank', i, 0), self.edges())
            self.assertIn(('bank', i, 0, child, 0, 0), self.edges('bank'))
            self.assertIn((child, 0, 0, 'bank', i, 0), self.edges('bank'))
            self.assertIn(('bank', i, 0, '', i, 0), self.edges())

    def test_unknown_calls_dynamic_collection_and_index_stop_provenance(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.unknown = nn.ModuleList(nn.Linear(2, 3) for i in range(size()))
                    self.out = nn.ReLU()
                def forward(self, a, b, i):
                    c = (a, b)[i]
                    for layer in self.unknown:
                        a = layer(a)
                    return self.out(a), self.out(opaque(b)), self.out(c), self.out(*args)
        ''')
        self.assertTrue(self.warnings)
        self.assertFalse(any(a == '' for a, *_ in self.edges()))
        self.assertEqual(self.edges('unknown'), {})
        self.assertTrue(self.nodes['']['inRefs'])  # legacy references still available

    def test_declared_sizes_and_unknown_values(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.conv = nn.Conv2d(2, 4, (3, 2), padding=(0, 1), stride=unknown())
                    self.up = nn.ConvTranspose1d(3, 5, 4, 2, 1, 1, 1, False, 3)
                    self.pool = nn.MaxPool2d(2, ceil_mode=True)
                    self.adaptive = nn.AdaptiveAvgPool2d((1, 2))
                    self.flat = nn.Flatten(0, -2)
                    self.attn = nn.MultiheadAttention(32, 4, kdim=16)
                def forward(self, x): return x
        ''')
        ops = {path: n.get('operator') for path, n in self.nodes.items()}
        self.assertNotIn('stride', ops['conv'])
        self.assertEqual(ops['conv']['padding'], [0, 1])
        self.assertEqual((ops['up']['outputPadding'], ops['up']['dilation']), (1, 3))
        self.assertEqual((ops['pool']['stride'], ops['pool']['ceilMode']), (2, True))
        self.assertEqual(ops['adaptive']['outputSize'], [1, 2])
        self.assertEqual((ops['flat']['startDim'], ops['flat']['endDim']), (0, -2))
        self.assertEqual((ops['attn']['kdim'], ops['attn']['vdim']), (16, 32))

    def test_data_arguments_exclude_shape_metadata_and_missing_weights(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.attn = nn.MultiheadAttention(3, 1)
                    self.out = nn.Identity()
                def forward(self, x, y, axis):
                    items = []
                    items.append(x)
                    items.append(y)
                    batch = torch.cat(dim=axis, tensors=items)
                    _, weights = self.attn(x, y, y, need_weights=False)
                    return self.out(batch), self.out(items[1]), self.out(weights), self.out(x.reshape(axis))
        ''')
        inputs = {(a, p, j) for a, p, _, b, _, j in self.edges() if b == 'out'}
        self.assertEqual(inputs, {('', 0, 0), ('', 1, 0), ('', 1, 1), ('', 0, 3)})

    def test_repeated_invocation_budget(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self): self.shared = nn.Identity()
                def forward(self, x):
                    for i in range(1000000000): x = self.shared(x)
                    return x
        ''')
        self.assertIn(static.LIMIT, self.warnings)
        self.assertLessEqual(len(self.edges()), 4096)
        self.assertIn(('shared', 0, 0, 'shared', 0, 1), self.edges())


if __name__ == '__main__':
    unittest.main()
