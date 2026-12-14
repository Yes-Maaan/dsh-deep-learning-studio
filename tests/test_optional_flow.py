"""Conditional provenance and operator contracts from in-memory syntax only."""
from pathlib import Path
import sys
from textwrap import dedent
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugin/python'))
import studio_static as static


RESAMPLE = '''
class Encoder(nn.Module):
    def __init__(self):
        self.proj = nn.Conv2d(210, 128, 8, stride=8)
        self.norm = nn.LayerNorm(128)
    def forward(self, cube):
        patches = self.proj(cube.flatten(1, 2))
        return self.norm(patches.movedim(1, -1)).to(patches.dtype).movedim(-1, 1)
class Net(Encoder):
    def forward(self, source, coords=None):
        if coords is None:
            return super().forward(source)
        n, s, f, y, x = source.shape
        sampled = F.grid_sample(source.reshape(n, s*f, y, x), coords, align_corners=True)
        return super().forward(sampled.reshape(n, s, f, *coords.shape[1:3]))
'''

PAD = '''
def down(z):
    a, b, _ = z.shape[-3:]
    z = F.pad(z, (0, 0, 0, b % 2, 0, a % 2))
    p = z[..., 0::2, 0::2, :]
    q = z[..., 0::2, 1::2, :]
    r = z[..., 1::2, 0::2, :]
    s = z[..., 1::2, 1::2, :]
    z = torch.cat([p, q, r, s], -1)
    return z
class Net(nn.Module):
    def __init__(self): self.post = nn.Linear(32, 16)
    def forward(self, x): return self.post(down(x))
'''


class OptionalFlowTests(unittest.TestCase):
    def graph(self, source):
        raw = ('import torch\nfrom torch import nn\nimport torch.nn.functional as F\nraise RuntimeError()\n' + dedent(source)).encode()
        with patch.object(static, 'sources', return_value=[('component.py', raw)]):
            p = static.Project(Path('.'))
        model, = [m for m in p.candidates() if m['name'] == 'Net']
        graph = static.Graph(p).build(model)
        self.nodes = {n['path']: n for n in graph['nodes']}
        return self.nodes['']['portEdges']

    def test_grid_drives_distinct_invocations_through_parent(self):
        edges = self.graph(RESAMPLE)
        self.assertEqual(len(edges), 6)
        for empty in (True, False):
            branch = [e for e in edges if e['when'] == dict(port=1, isNone=empty)]
            start, middle, end = branch
            self.assertTrue(all(e['conditional'] for e in branch))
            self.assertEqual(start['toCall'], int(not empty))
            self.assertEqual(middle['fromCall'], start['toCall'])
            self.assertEqual(end['fromCall'], middle['toCall'])
            ops = [dict(kind='Flatten', startDim=1, endDim=2)]
            if not empty:
                ops.append(dict(kind='GridSample', gridPort=1))
            self.assertEqual(start['transforms'], ops)
            self.assertEqual(middle['transforms'], [dict(kind='Movedim', dims=[1, -1])])
            self.assertEqual(end['transforms'][-1], dict(kind='Movedim', dims=[-1, 1]))

    def test_unproven_shapes_do_not_restore_a_fold(self):
        for source in (RESAMPLE.replace('s*f', 's*s'), RESAMPLE.replace('[1:3]', '[0:2]'),
                       RESAMPLE.replace('F.grid_sample', 'opaque'), RESAMPLE.replace('n, s, f, *', 'n, f, s, *')):
            edges = self.graph(source)
            proj = self.nodes['proj']['id']
            self.assertFalse(any(e['to'] == proj and not e['when']['isNone'] and e.get('transforms') for e in edges))
            self.assertTrue(any(e['to'] == proj and e['when']['isNone'] for e in edges))

    def test_positive_guard_and_early_return(self):
        edges = self.graph('''
            class Net(nn.Module):
                def __init__(self): self.op = nn.Identity()
                def forward(self, x, y=None):
                    if y is not None: return self.op(y)
                    return self.op(x)
        ''')
        self.assertEqual([e['when'] for e in edges if e['from'] == 1],
                         [dict(port=1, isNone=False), dict(port=1, isNone=True)])

    def test_prove_all_four_slices_before_halving(self):
        def recognized(source):
            return any(e.get('transforms') == [{'kind': 'PatchMergingPad'}] for e in self.graph(source))
        self.assertTrue(recognized(PAD))
        self.assertFalse(recognized(PAD.replace('1::2, 1::2', '0::2, 0::2')))
        self.assertFalse(recognized(PAD.replace('a % 2', 'b % 2')))
        self.assertFalse(recognized(PAD.replace('F.pad', 'other.pad')))

    def test_broadcast_chain_requires_all_origins(self):
        edges = self.graph('''
            class Net(nn.Module):
                def forward(self, a, b, c): return a + b + c, a + b + c[0]
        ''')
        self.assertEqual([e.get('transforms') for e in edges if e['toPort'] == 0],
                         [[dict(kind='Broadcast', count=3)]] * 3)
        self.assertFalse(any(e.get('transforms') for e in edges if e['toPort'] == 1))

    def test_external_operator_evidence_and_lookalike(self):
        self.graph('''
            from torchvision.ops.misc import MLP as External
            class ShiftedWindowAttention(nn.Module):
                def __init__(self, dim=8, num_heads=2, window_size=(2,2), shift_size=(0,0)):
                    self.num_heads = num_heads
                def forward(self, x): return x[:, 0]
            class Net(nn.Module):
                def __init__(self):
                    self.attn = ShiftedWindowAttention()
                    self.mlp = External(8, [16, 7])
                def forward(self, x): return self.mlp(self.attn(x))
        ''')
        self.assertNotIn('windowAttention', self.nodes['attn']['operator'])
        self.assertEqual(self.nodes['mlp']['operator'], dict(kind='MLP', inFeatures=8, outFeatures=7))


if __name__ == '__main__':
    unittest.main()
