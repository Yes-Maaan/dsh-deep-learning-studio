"""Transfer checks exercise the public syntax-only CLI, not a runtime framework."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'plugin/python/studio_static.py'


class TransferTest(unittest.TestCase):
    def inspect(self, name, file, code):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / file
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("raise RuntimeError('never import project')\n" + code, encoding='utf-8')

            def scan(*args):
                command = [sys.executable, '-I', '-B', '-S', str(SCRIPT), '--project', str(root), *args]
                data = subprocess.check_output(command, cwd=root, timeout=15)
                prefix, body = data.split(b' ', 1)
                self.assertEqual(prefix, b'DLSTUDIO_STATIC_V1')
                return json.loads(body)

            item, = [v for v in scan()['models'] if v['name'] == name]
            doc = scan('--model', item['id'])
            self.assertEqual(doc, scan('--model', item['id']))
            self.assertEqual(set(doc['files']), {file})
            self.assertFalse((root / '__pycache__').exists())
            nodes = {n['path']: n for n in doc['nodes']}
            refs = {n['id']: path for path, n in nodes.items()}
            edges = {(refs[e['from']], refs[e['to']]) for e in doc['edges']}
            return nodes, edges

    def test_renamed_projects_and_depth_changes(self):
        for cls, dirs, layers in [('EchoBand','src/signal/patches.py', 2), ('MapTiles','新目录/空间单元.py',5)]:
            source = f'''from torch import nn as modules
class {cls}(modules.Module):
    def __init__(self):
        super().__init__()
        self.bank = modules.ModuleList(modules.Conv1d(16,16,3) for _ in range({layers}))
        self.end = modules.AdaptiveAvgPool1d(1)
    def forward(self, features):
        for kernel in self.bank:
            features = kernel(features)
        return self.end(features)
'''
            n, e = self.inspect(cls, dirs, source)
            self.assertEqual(n['bank']['layers'], layers)
            self.assertEqual(n[f'bank.{layers-1}']['operator']['inChannels'],16)
            self.assertEqual(len([a for a in n if a.startswith('bank.')]), layers)
            for i in range(layers-1):
                self.assertIn((f'bank.{i}',f'bank.{i+1}'),e)
            self.assertIn(('bank','end'),e)

    def test_other_python_class_conventions_do_not_assume_torch(self):
        for package, base, entry, linear, expected in [
            ('tensorflow.keras','Model','call','layers.Dense','Keras'),
            ('keras','layers.Layer','call','layers.Dense','Keras'),
            ('paddle.nn','Layer','forward','Linear','Paddle'),
            ('mindspore.nn','Cell','construct','Dense','MindSpore')]:
            with self.subTest(api=package):
                first, last = ('16','4') if expected == 'Keras' else ('32, 16','16, 4')
                n,e = self.inspect('Spectrometer', 'optics/network.py', f'''import {package} as net
class Spectrometer(net.{base}):
    def __init__(self):
        super().__init__()
        self.left = net.{linear}({first})
        self.right = net.{linear}({first})
        self.merge = net.{linear}({last})
    def {entry}(self, spectrum):
        a = self.left(spectrum)
        b = self.right(spectrum)
        return self.merge(a + b)
''')
                self.assertEqual(n['']['framework'],expected)
                self.assertEqual(e,{('left','merge'),('right','merge')})
                self.assertEqual(n['']['inputs'],['spectrum'])
                self.assertNotIn('operator',n['left'])
                self.assertTrue(n['right']['site']['line']>0)

    def test_module_level_sequential_without_factory(self):
        for code, expected in [
            ('from torch import nn\nnet = nn.Sequential(nn.Linear(3,7),nn.ReLU(),nn.Linear(7,1))', ['Linear','ReLU','Linear']),
            ('from tensorflow import keras as k\nnet=k.Sequential([k.layers.Dense(8),k.layers.Dropout(0.1),k.layers.Dense(2)])', ['Dense','Dropout','Dense'])]:
            n,e=self.inspect('net','pipeline.py',code)
            self.assertEqual([n[str(i)]['type'] for i in range(3)],expected)
            self.assertEqual(e,{('0','1'),('1','2')})

    def test_local_builder_class_constant_named_sequence_and_branches(self):
        n,e=self.inspect('Twin','alt/mixer.py','''from torch import nn
from collections import OrderedDict
class Unit(nn.Module):
    expansion: int = 3
    def __init__(self, width):
        super().__init__()
        self.p = nn.Linear(width, width)
    def forward(self,x): return self.p(x) + x
class Twin(nn.Module):
    def __init__(self):
        super().__init__()
        self.width = 2
        self.left = self.assemble(Unit,3)
        self.right = self.assemble(Unit,2)
        self.gates = nn.ModuleDict({'blend':nn.ReLU(), 'unused':nn.Identity()})
    def assemble(self, block, count):
        units = OrderedDict()
        for i in range(count):
            units[f'unit_{i}'] = block(self.width * block.expansion)
        return nn.Sequential(units)
    def forward(self,x):
        return self.gates['blend'](self.left(x)+self.right(x))
''')
        self.assertEqual(n['right.unit_1.p']['operator']['inFeatures'],6)
        self.assertEqual(n['left']['layers'],3)
        self.assertIn(('left.unit_1','left.unit_2'),e)
        self.assertIn(('right','gates'),e)
        self.assertIsNone(n['gates.unused']['site'])
        self.assertIsNotNone(n['gates.blend']['site'])

    def test_indexed_spec_and_dynamic_module_registration(self):
        n,e=self.inspect('Readout','independent.py','''from torch import nn
class Branches(nn.ModuleDict):
    def __init__(self):
        super().__init__()
        for i in range(3):
            self.add_module('scale%d' % i,nn.Linear(4,4))
    def forward(self, value):
        features = [value]
        for name, layer in self.items():
            features.append(layer(features[-1]))
        return features[-1]
class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        options = {'clean':[4,'relu',4]}
        layers = []
        for item in options['clean']:
            if item=='relu': layers += [nn.ReLU()]
            else: layers += [nn.Linear(4,item)]
        self.parts = nn.Sequential(*layers)
        self.parts.add_module('body',Branches())
    def forward(self, x): return self.parts(x)
''')
        self.assertEqual(n['parts.1']['type'],'ReLU')
        self.assertIn(('parts.2','parts.body'),e)
        self.assertIn(('parts.body.scale1','parts.body.scale2'),e)
        self.assertNotIn(('parts.body.scale0','parts.body.scale2'),e)


if __name__=='__main__':
    unittest.main()
