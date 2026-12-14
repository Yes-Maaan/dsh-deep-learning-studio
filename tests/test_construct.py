"""Portability and negative tests using independent projects and isolated CLI runs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'plugin/python/studio_static.py'


class ConstructorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def put(self, relative, code):
        file = self.root / relative
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(code, encoding='utf-8')

    def inspect(self, model=None):
        args = [sys.executable, '-I', '-B', '-S', str(SCRIPT), '--project', str(self.root)]
        if model:
            args.extend(['--model', model])
        proc = subprocess.run(args, capture_output=True, cwd=self.root, timeout=12)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertFalse(proc.stderr)
        self.assertTrue(proc.stdout.startswith(b'DLSTUDIO_STATIC_V1 '))
        self.assertNotIn(b'SECRET_VALUE', proc.stdout)
        self.assertFalse((self.root / 'executed').exists())
        return json.loads(proc.stdout.split(b' ', 1)[1])

    def graph(self, name):
        entry, = [m for m in self.inspect()['models'] if m['name'] == name]
        self.assertRegex(entry['id'], r'^[0-9a-f]{16}$')
        g = self.inspect(entry['id'])
        self.assertEqual(g['name'], name)
        return g, {n['path']: n for n in g['nodes']}

    def test_factory_chain_loop_arguments_and_partial(self):
        self.put('collection/parts.py', '''from torch import nn
class Unit(nn.Module):
    def __init__(self, channels, groups, normalizer):
        self.pre = normalizer(channels)
        self.mix = nn.MultiheadAttention(channels, groups)
    def forward(self, x):
        y = self.pre(x)
        return self.mix(y,y,y)[0]
''')
        self.put('collection/net.py', '''from .parts import Unit as U
from torch import nn
from functools import partial as bind
class Mixer(nn.Module):
    def __init__(self, sizes, groups, unit=None, last=20):
        super().__init__()
        if unit is None:
            unit = U
        rms = bind(nn.RMSNorm, eps=1e-6)
        pipeline = []
        for level, length in enumerate(sizes):
            width = 30 * 2 ** level
            cells = []
            for i in range(length):
                cells.append(unit(width, groups[level], rms))
            pipeline.append(nn.Sequential(*cells))
            if level + 1 < len(sizes):
                pipeline.append(nn.Linear(width, width * 2))
        self.pipeline = nn.Sequential(*pipeline)
        self.final = nn.Linear(width, last)
    def forward(self, x): return self.final(self.pipeline(x))
def _compose(sizes, groups, **kw):
    obj = Mixer(sizes, groups, **kw)
    return obj
''')
        self.put('collection/exports.py', '''from .net import _compose
open('executed','w').write('SECRET_VALUE')
def azure(**options): return _compose((3, 2), [5, 10], **options)
def copper(): return _compose([1, 4, 3], (3, 6, 12), last=7)
''')
        for name, depths, heads, last in [('azure', [3, 2], [5, 10], 20), ('copper', [1, 4, 3], [3, 6, 12], 7)]:
            g, nodes = self.graph(name)
            self.assertEqual(len(g['files']), 3)
            self.assertEqual(nodes['final']['operator']['outFeatures'], last)
            for i, count in enumerate(depths):
                prefix = 'pipeline.' + str(2 * i)
                actual = [n for n in nodes.values() if n['parent'] == nodes[prefix]['id']]
                self.assertEqual(len(actual), count)
                for cell in actual:
                    self.assertEqual(nodes[cell['path'] + '.pre']['operator']['normalizedShape'], [30 * 2**i])
                    self.assertEqual(nodes[cell['path'] + '.mix']['operator']['numHeads'], heads[i])

    def test_imported_presets_vendor_super_and_override(self):
        self.put('lib/settings.py', '''from dataclasses import dataclass
@dataclass
class Options:
    units: int = 3
    groups: int = 5
    channels: int = 20

FAST = Options(1, 2, 8)
WIDE = Options()
''')
        self.put('lib/vendor/core.py', '''from torch import nn
class Backbone(nn.Module):
    def __init__(self, *, width):
        self.enter = nn.Linear(9, width)
        self.norm = nn.LayerNorm(width)
    def forward(self, x): return self.norm(self.enter(x))
''')
        self.put('lib/vendor/other.py', 'from torch import nn\nclass Hidden(nn.Module): pass')
        self.put('lib/vendor/env/forbidden.py', 'from torch import nn\nclass Forbidden(nn.Module): pass')
        self.put('lib/entry.py', '''from .settings import FAST, WIDE
from .vendor.core import Backbone as Base
from .vendor.env.forbidden import Forbidden
import torch.nn as layers
class Detector(Base):
    def __init__(self, options):
        super().__init__(width=options.channels)
        self.norm = layers.RMSNorm(options.channels)
        self.ops = layers.ModuleList()
        for i in range(options.units):
            self.ops.append(layers.MultiheadAttention(options.channels, options.groups))
''')
        scan = self.inspect()
        self.assertEqual(scan['scanned'], 3)
        self.assertEqual([x['name'] for x in scan['models']], ['Detector [FAST]', 'Detector [WIDE]'])
        for name, count, groups, width in [('FAST', 1, 2, 8), ('WIDE', 3, 5, 20)]:
            g, nodes = self.graph('Detector [' + name + ']')
            self.assertIn('lib/settings.py', g['files'])
            self.assertEqual(nodes['enter']['source']['file'], 'lib/vendor/core.py')
            self.assertEqual(nodes['enter']['operator']['outFeatures'], width)
            self.assertEqual(nodes['norm']['type'], 'RMSNorm')
            self.assertEqual(nodes['ops.' + str(count - 1)]['operator']['numHeads'], groups)
            self.assertNotIn('ops.' + str(count), nodes)

    def test_dynamic_and_non_executable(self):
        for file in ('studio_construct.py', 'studio_flow.py', 'dataclasses.py'):
            self.put(file, "open('executed','w')")
        self.put('strange.py', '''from torch import nn
class SwinTransformerBlockV2(nn.Module):
    def __init__(self, **extra): self.real = nn.Identity()
    def forward(self, x): return self.real(x)
class Other(SwinTransformerBlockV2):
    def __init__(self, maybe):
        super().__init__(dim=128, num_heads=3)
        count = 4
        if maybe:
            count = 2
        self.cells = nn.ModuleList(nn.Linear(1, 2) for _ in range(count))
        self.a = nn.Linear(2 ** (2 ** 30), 3)
        self.b = nn.Linear(open('executed', 'w'), 2)
        self.c = nn.Linear(int('SECRET_VALUE'), 2)
''')
        g, nodes = self.graph('Other')
        self.assertTrue(g['warnings'])
        self.assertNotIn('attn', nodes)
        self.assertIn('real', nodes)
        self.assertNotIn('cells.0', nodes)
        for key in ('a', 'b', 'c'):
            self.assertNotIn('inFeatures', nodes[key]['operator'])

    def test_import_qualified_external_contract(self):
        self.put('operator.py', '''from torchvision.models.swin_transformer import SwinTransformerBlockV2 as Base
from torch import nn
class Custom(Base):
    def __init__(self, width=72, heads=9):
        super().__init__(width, heads, [9, 5], [4, 2])
        self.mlp = nn.Identity()
    def forward(self, x): return self.norm1(self.attn(x))
''')
        _, nodes = self.graph('Custom')
        self.assertEqual(nodes['attn']['external'], 'torchvision.models.swin_transformer.SwinTransformerBlockV2')
        self.assertEqual(nodes['attn']['operator'], dict(kind='ShiftedWindowAttentionV2', embedDim=72, numHeads=9, windowSize=[9, 5], shiftSize=[4, 2]))
        self.assertEqual(nodes['mlp']['type'], 'Identity')
        self.assertNotIn('external', nodes['mlp'])

    def test_factory_forwarded_callable_and_shadowed_import(self):
        self.put('bundle.py', '''from torch import nn
from functools import partial
class Head(nn.Module):
    def __init__(self, size, destinations):
        self.readout = nn.Linear(size, destinations)
    def forward(self, x): return self.readout(x)
def _delegate(builder, size):
    return builder(size)
def orange():
    return _delegate(partial(Head, destinations=17), 90)
class Fake(torchvision.models.swin_transformer.SwinTransformerBlockV2): pass
''')
        self.assertEqual([m['name'] for m in self.inspect()['models']], ['orange'])
        _, nodes = self.graph('orange')
        self.assertEqual(nodes['readout']['operator'], dict(kind='Linear', inFeatures=90, outFeatures=17))


if __name__ == '__main__':
    unittest.main()
