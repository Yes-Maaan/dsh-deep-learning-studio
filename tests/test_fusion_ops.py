"""Independent syntax fixtures for branch fusion. No framework imports are run."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_derived_ports import analyze
from studio_ports import Reader, Tensor


SOURCE = '''
import torch
from torch import nn
from torch.nn import functional as ops
raise RuntimeError('parse only')

class Mixer(nn.Module):
    def __init__(self):
        self.offset = nn.Linear(5, 24)
        self.expand = nn.Linear(12, 20)
        self.reduce = nn.Linear(10, 12)
        self.scale = nn.Parameter(torch.full((12,), 0.1))
        self.shared = nn.RMSNorm(12)

    def forward(self, image, code):
        gain, bias = self.offset(code)[:, None, None, :].chunk(2, dim=-1)
        z = self.shared(image) * (1 + gain) + bias
        a, b = self.expand(z).chunk(2, dim=-1)
        y = self.reduce(ops.silu(a) * b)
        return image + self.scale * self.shared(y)

class Net(nn.Module):
    def __init__(self):
        self.register_buffer('level', torch.tensor([2., 1.]).view(1, 2, 1, 1))
        self.g = nn.Parameter(torch.tensor([1., 2.]))
        self.patch = nn.Conv2d(16, 12, 4, stride=4)
        self.other = nn.Conv2d(1, 12, 4, stride=4)
        self.third = nn.Conv2d(1, 12, 4, stride=4)
        self.stage = nn.ModuleList([Mixer() for _ in range(2)])
        self.head = nn.Identity()

    def forward(self, series, second, third, code):
        b, length, channels, h, w = series.shape
        if (length, channels) != (4, 2): raise ValueError()
        if second.shape != (b, 1, h, w): raise ValueError()
        if third.shape != (b, 1, h, w): raise ValueError()
        if code.shape != (b, 5): raise ValueError()
        v = series.flatten(0, 1)
        mask = torch.isfinite(v)
        clean = torch.where(mask, v, 0.)
        chosen = torch.where(clean >= self.level, clean, 0.)
        peaks = ops.max_pool2d(chosen, 3, padding=1, stride=1)
        blended = torch.where(chosen > 0, torch.lerp(peaks, clean, self.g.sigmoid().view(1,channels,1,1)), clean)
        folded = torch.cat((blended/self.level, mask.to(v.dtype)), dim=1).reshape(b, -1, h, w)
        z = (self.patch(folded) + self.other(second) + self.third(third)).permute(0,2,3,1)
        for layer in self.stage:
            z = layer(z, code)
        return self.head(z)
'''


class FusionTests(unittest.TestCase):
    def test_same_spelling_without_torchvision_origin(self):
        reader = Reader(SimpleNamespace(nodes=[], constructor_args={}, forwards={}))
        sample = Tensor((1, 2, 3, 4))
        for i, kind in enumerate(('StochasticDepth', 'ShiftedWindowAttentionV2'), 1):
            node = dict(id=i, type=kind, operator=dict(kind=kind))
            self.assertIsNone(reader.module(node, [sample], {})[0])
            node['external'] = 'other.SwinTransformerBlockV2'
            self.assertIsNone(reader.module(node, [sample], {})[0])
            node['external'] = 'torchvision.models.swin_transformer.SwinTransformerBlockV2'
            self.assertEqual(reader.module(node, [sample], {})[0], sample)

    def test_optional_grid_requires_both_returns_to_agree(self):
        source = '''
from torch import nn
from torch.nn import functional as ops
class Projection(nn.Module):
    def __init__(self):
        self.conv = nn.Conv2d(6, 9, 2, stride=2)
    def forward(self, data):
        v = self.conv(data.flatten(1,2))
        return v.movedim(1,-1).movedim(-1,1)
class Resample(Projection):
    def __init__(self):
        super().__init__()
    def forward(self, batch, sites=None):
        if sites is None:
            return super().forward(batch)
        b,t,c,h,w = batch.shape
        v = ops.grid_sample(batch.reshape(b,t*c,h,w), sites)
        return super().forward(v.reshape(b,t,c,*sites.shape[1:3]))
class Net(nn.Module):
    def __init__(self):
        self.map = Resample()
        self.after = nn.Identity()
    def forward(self, ref, signal, locations=None):
        b,c,h,w = ref.shape
        if locations is None:
            if signal.shape != (b,2,3,h,w): raise ValueError()
        elif locations.shape != (b,h,w,2): raise ValueError()
        return self.after(self.map(signal, locations))
'''
        b, h, w = (['axis', 0, i] for i in (0, 2, 3))
        self.assertEqual(analyze(source)['after']['inputs'][0]['shape'],
                         [b, 9, ['floor', h, 2], ['floor', w, 2]])
        for changed in ('super().forward(batch).transpose(2,3)', 'other(batch)'):
            nodes = analyze(source.replace('super().forward(batch)', changed))
            self.assertFalse(any('shape' in p for p in nodes['after'].get('inputs', [])))

    def test_renamed_rectangular_fusion_and_shared_calls(self):
        nodes = analyze(SOURCE.replace('patch', 'front').replace('Mixer', 'Affine'))
        b, h, w = (['axis', 0, i] for i in (0, 3, 4))
        rows, cols = ['floor', h, 4], ['floor', w, 4]
        self.assertEqual(nodes['front']['inputs'][0]['shape'], [b, 16, h, w])
        self.assertEqual(nodes['front']['outputs'][0]['shape'], [b, 12, rows, cols])
        feature = [b, rows, cols, 12]
        for name in ('stage', 'stage.0', 'stage.1'):
            self.assertEqual(nodes[name]['inputs'], [dict(index=0, name='image', shape=feature),
                                                    dict(index=1, name='code', shape=[b, 5])])
            self.assertEqual(nodes[name]['outputs'][0]['shape'], feature)
        self.assertEqual(nodes['stage.1.shared']['commonCalls'], 2)
        self.assertEqual(nodes['stage.0.reduce']['inputs'][0]['shape'], [b, rows, cols, 10])
        self.assertEqual(nodes['head']['inputs'][0]['shape'], feature)

    def test_unsupported_or_conflicting_dimensions_do_not_propagate(self):
        for old, new in [('padding=1', 'padding=0'), ('ops.max_pool2d', 'other.max_pool2d'),
                         ('b, -1, h, w', 'b, -1, h, w, 3'), ('b, -1, h, w', 'b, -1, h, -1'),
                         ('self.third(third)', 'unknown(third)'), ('Linear(12, 20)', 'Linear(12, 21)'),
                         ('self.shared(y)', 'self.shared(y.transpose(1,2))'),
                         ('return image +', 'if flag: return code\n        return image +')]:
            with self.subTest(change=new):
                nodes = analyze(SOURCE.replace(old, new))
                self.assertFalse(any('shape' in p for p in nodes['head'].get('inputs', [])))
                if 'transpose' in new:
                    self.assertNotIn('commonCalls', nodes['stage.0.shared'])

    def test_deconvolution_and_optional_outputs(self):
        from test_derived_ports import graph
        source = '''
from torch import nn
import torch
from torch.nn import functional as ops
class Net(nn.Module):
    def __init__(self):
        self.up = nn.Sequential(nn.ConvTranspose2d(6, 8, 4, stride=4), nn.GELU())
        self.first = nn.Conv2d(8, 3, 3, padding=1)
        self.other = nn.Conv2d(8, 6, 1)
    def forward(self, inputs, extra=True):
        b, c, h, w = inputs.shape
        assert c == 6
        decoded = self.up(inputs)
        y = self.first(decoded)
        z = torch.cat((y[:,:1], ops.softplus(y[:,1:2]), 5*y[:,2:]), dim=1)
        return z, self.other(decoded) if extra else None
'''
        outputs = graph(source)['nodes'][0]['derivedPorts']['outputs']
        b, h, w = (['axis',0,i] for i in (0,2,3))
        self.assertEqual([o['shape'] for o in outputs], [[b,c,['mul',h,4],['mul',w,4]] for c in (3,6)])
        self.assertEqual(outputs[1]['whenEnabled'], 1)
        altered = graph(source.replace('if extra else None','if extra else inputs'))['nodes'][0]
        self.assertFalse(any('whenEnabled' in row for row in altered['derivedPorts']['outputs']))


if __name__ == '__main__':
    unittest.main()
