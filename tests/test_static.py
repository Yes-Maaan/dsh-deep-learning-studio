"""CLI contract tests. No torch or project imports are needed."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'plugin/python/studio_static.py'
PREFIX = 'DLSTUDIO_STATIC_V1 '


class StaticTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def write(self, name, source):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding='utf-8')
        return path

    def cli(self, model=None, error=False):
        command = [sys.executable, '-I', '-B', '-S', str(SCRIPT), '--project', str(self.root)]
        if model is not None:
            command.extend(['--model', model])
        proc = subprocess.run(command, capture_output=True, cwd=self.root, timeout=12)
        self.assertEqual(proc.returncode, int(error), proc.stderr)
        self.assertEqual(proc.stderr, b'')
        self.assertLessEqual(len(proc.stdout), 2 << 20)
        line, = proc.stdout.decode('ascii').splitlines()
        self.assertTrue(line.startswith(PREFIX))
        self.assertNotIn('SECRET_VALUE', line)
        result = json.loads(line[len(PREFIX):])
        self.assertEqual('error' in result, error)
        return result

    def graph(self, name):
        model, = [m for m in self.cli()['models'] if m['name'] == name]
        self.assertRegex(model['id'], r'^[0-9a-f]{16}$')
        graph = self.cli(model['id'])
        for field, value in model.items():
            self.assertEqual(graph[field], value)
        nodes = graph['nodes']
        self.assertEqual(nodes[0]['path'], '')
        self.assertIsNone(nodes[0]['parent'])
        for i, node in enumerate(nodes, 1):
            self.assertEqual(node['id'], i)
            if i > 1:
                self.assertIn(node['parent'], range(1, i))
                self.assertEqual(nodes[node['parent'] - 1]['path'], node['path'].rpartition('.')[0])
            for key in ['site', 'source']:
                if node[key]:
                    self.assertIn(node[key]['file'], graph['files'])
                    self.assertGreater(node[key]['line'], 0)
            self.assertFalse({'shape', 'calls', 'stats', 'occurrence'} & node.keys())
        for file, digest in graph['files'].items():
            self.assertEqual(digest, hashlib.sha256((self.root / file).read_bytes()).hexdigest())
        by_path = {n['path']: n for n in nodes}
        self.assertEqual(len(nodes), len(by_path))
        edges = {(nodes[e['from']-1]['path'], nodes[e['to']-1]['path']) for e in graph['edges']}
        return graph, by_path, edges

    def test_config_factory_alias_does_not_replace_the_display_class(self):
        self.write('net.py', '''from torch import nn
class Compact(nn.Module):
    def forward(self, x): return x
''')
        self.write('entry.py', '''from net import Compact
def build_model(config): return Compact()
raise RuntimeError('SECRET_VALUE')
''')
        graph, _, _ = self.graph('Compact')
        self.assertEqual(graph['file'], 'net.py')
        self.assertEqual(graph['factory'], {'file': 'entry.py', 'name': 'build_model'})
        self.assertEqual(graph['nodes'][0]['signature']['entry']['kind'], 'configFactory')

    def test_stacked_and_transformer(self):
        for name in ['stacked', 'transformer']:
            file = f'examples/{name}/model.py'
            self.write(file, (ROOT / file).read_text(encoding='utf-8'))
        self.assertEqual([m['name'] for m in self.cli()['models']], ['StackedTransformer', 'TinyTransformer'])
        graph, nodes, edges = self.graph('StackedTransformer')
        self.assertEqual(graph['warnings'], [])
        self.assertEqual(nodes['']['inputs'], ['source', 'target'])
        self.assertEqual(nodes['']['outputs'], ['softmax'])
        self.assertEqual(nodes['']['inRefs'], [[0, nodes['encoder']['id']], [1, nodes['decoder']['id']]])
        self.assertEqual(nodes['']['outRefs'], [[0, nodes['softmax']['id']]])
        self.assertEqual(nodes['encoder']['inRefs'], [[0, nodes['encoder.layers']['id']]])
        self.assertEqual(nodes['encoder.layers']['outRefs'], [[0, nodes['encoder.layers.2']['id']]])
        for side, count in [('encoder', 3), ('decoder', 2)]:
            path = side + '.layers'
            self.assertEqual(nodes[path]['layers'], count)
            for index in range(count):
                layer = f'{path}.{index}'
                self.assertEqual(nodes[layer]['layerNumber'], f'{index+1}/{count}')
                self.assertEqual(nodes[layer+'.self_attn']['operator']['numHeads'], 4)
                self.assertEqual(nodes[layer+'.ffn.0']['source']['file'], 'examples/transformer/model.py')
                self.assertIn((layer+'.ffn.0', layer+'.ffn.1'), edges)
        self.assertIn(('encoder.layers.0', 'encoder.layers.1'), edges)
        self.assertIn(('encoder.layers.0.norm1', 'encoder.layers.0.add2'), edges)
        self.assertIn(('decoder.layers.1.self_attn', 'decoder.layers.1.add1'), edges)
        self.assertIn(('encoder', 'decoder'), edges)
        self.assertIn(('projection', 'softmax'), edges)
        self.assertEqual(nodes['softmax']['operator']['dim'], -1)
        _, tiny, _ = self.graph('TinyTransformer')
        self.assertEqual(tiny['encoder.self_attn']['operator']['numHeads'], 2)

    def test_no_execution_dynamic_and_errors(self):
        self.assertEqual(self.cli()['models'], [])
        self.write('sitecustomize.py', "open('ran', 'w')")
        self.write('ast.py', "open('ran', 'w')")
        self.write('语法.py', 'SECRET_VALUE = (')
        self.write('中文.py', '''import nonexistent_dependency
import torch.nn as layers
open('ran', 'w').write('SECRET_VALUE')
class Example(layers.Module):
    def __init__(self):
        self.layers = layers.ModuleList(layers.Linear(1,1) for i in range(unknown()))
        self.relu = layers.ReLU()
    def forward(self, x):
        if x.sum():
            return self.relu(x)
        return x
''')
        self.assertTrue(self.cli()['warnings'])
        graph, nodes, edges = self.graph('Example')
        self.assertFalse((self.root / 'ran').exists())
        self.assertFalse((self.root / '__pycache__').exists())
        self.assertNotIn('layers', nodes['layers'])
        self.assertIsNone(nodes['relu']['site'])
        self.assertFalse(edges)
        self.assertGreaterEqual(len(graph['warnings']), 2)
        self.cli('deadbeef00000000', error=True)

    def test_relative_import_alias_and_sequence(self):
        self.write('src/block.py', '''from torch.nn import Module as Base, MultiheadAttention as MHA
class Block(Base):
    def __init__(self, heads):
        self.attn = MHA(embed_dim=16, num_heads=heads)
    def forward(self, x): return self.attn(x, x, x)[0]
''')
        self.write('src/model.py', '''from .block import Block as Layer
import torch
N = 2
class Net(torch.nn.Module):
    def __init__(self):
        self.out = torch.nn.Linear(16, 2)
        self.stack = torch.nn.Sequential(*(Layer(4) for i in range(N)))
    def forward(self, x): return self.out(self.stack(x) + x)
''')
        self.assertEqual(len(self.cli()['models']), 1)
        _, nodes, edges = self.graph('Net')
        self.assertEqual(nodes['stack.1.attn']['operator']['numHeads'], 4)
        self.assertEqual(edges, {('stack.0', 'stack.1'), ('stack', 'out')})

    def test_project_priority_factory_and_template(self):
        scaffold = (ROOT / 'plugin/host/scaffold.js').read_text(encoding='utf-8')
        self.write('src/model.py', scaffold.split('const model = `', 1)[1].split('`', 1)[0])
        self.write('tests/test_net.py', 'from torch import nn\nclass TestNetwork(nn.Module): pass')
        self.write('examples/net.py', '''from torch import nn
class Example(nn.Module):
    def __init__(self, n=1, heads=4):
        self.layers = nn.ModuleList(nn.MultiheadAttention(16, heads) for _ in range(n))
    def forward(self, x): return x
def build_model(): return Example(3)
''')
        self.assertEqual([m['name'] for m in self.cli()['models']], ['StarterClassifier', 'Example', 'TestNetwork'])
        _, _, edges = self.graph('StarterClassifier')
        self.assertEqual(edges, {('hidden', 'activation'), ('activation', 'output')})
        _, nodes, _ = self.graph('Example')
        self.assertEqual(nodes['layers']['layers'], 3)
        self.assertEqual(nodes['layers.2']['operator']['numHeads'], 4)

    def test_scan_limits_and_links(self):
        content = 'import torch\nclass Hidden(torch.nn.Module): pass\n'
        for folder in ['.git', 'datasets', 'env', 'custom_env']:
            self.write(folder + '/excluded.py', content)
        self.write('custom_env/pyvenv.cfg', '')
        self.write('large.py', content + '#' * (1 << 20))
        original = self.write('data/hidden.py', content)
        try:
            os.link(original, self.root / 'hard.py')
            os.symlink(original, self.root / 'soft.py')
        except OSError:
            pass  # Windows may restrict symbolic links.
        self.assertEqual(self.cli()['scanned'], 0)
        for index in range(513):
            self.write(f'small/{index}.py', '')
        result = self.cli()
        self.assertEqual(result['scanned'], 512)
        self.assertTrue(result['warnings'])

    def test_factory_and_bounded_expansion(self):
        self.write('model.py', '''from torch import nn
def build_model(config):
    return nn.Sequential(*(nn.ReLU() for i in range(1000000000)))
''')
        graph, nodes, _ = self.graph('build_model')
        self.assertEqual(len(nodes), 2048)
        self.assertNotIn('layers', nodes[''])
        self.assertTrue(graph['warnings'])


if __name__ == '__main__':
    unittest.main()
