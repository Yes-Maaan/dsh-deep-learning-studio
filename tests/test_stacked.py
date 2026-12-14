"""Run with python -I -B tests/test_stacked.py from the workspace."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'verification' / 'stacked'
sys.path.insert(0, str(ROOT / 'plugin' / 'python'))
sys.path.insert(0, str(ROOT))
from examples.stacked.model import build_input, build_model
from studio_runner import state_digest, tensor_digest


def attention(module, query, memory, causal=False):
    """Compute four heads directly, independent of MultiheadAttention and its mask."""
    weights = module.in_proj_weight.chunk(3)
    biases = module.in_proj_bias.chunk(3)
    q, k, v = (F.linear(x, w, b).reshape(1, -1, 4, 2).transpose(1, 2)
               for x, w, b in zip((query, memory, memory), weights, biases))
    scores = q @ k.transpose(-1, -2) / 2**0.5
    if causal:
        scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    context = (scores.softmax(-1) @ v).transpose(1, 2).reshape(1, -1, 8)
    return F.linear(context, module.out_proj.weight, module.out_proj.bias)


def reference(model, source, target):
    memory = source
    for layer in model.encoder.layers:
        x = layer.norm1(memory + attention(layer.self_attn, memory, memory))
        memory = layer.norm2(x + layer.ffn(x))
    for layer in model.decoder.layers:
        x = layer.norm1(target + attention(layer.self_attn, target, target, causal=True))
        x = layer.norm2(x + attention(layer.cross_attn, x, memory))
        target = layer.norm3(x + layer.ffn(x))
    return model.projection(target).softmax(-1)


class StackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.record = json.loads((FIXTURE / 'demo.json').read_bytes())

    @torch.no_grad()
    def test_independent_forward(self):
        torch.manual_seed(17)
        model = build_model({}).eval()
        args, kwargs = build_input({})
        self.assertEqual([list(t.shape) for t in args], [[1, 5, 8], [1, 3, 8]])
        output = model(*args, **kwargs)
        self.assertEqual(list(output.shape), [1, 3, 12])
        torch.testing.assert_close(output.sum(-1), torch.ones(1, 3))
        torch.testing.assert_close(output, reference(model, *args), atol=1e-6, rtol=1e-5)
        if self.record['environment']['torch'] == torch.__version__ and sys.platform == 'win32':
            self.assertEqual(state_digest(torch, model), self.record['source']['stateDigest'])
            self.assertEqual(tensor_digest((args, kwargs)), self.record['inputDigest'])
            self.assertEqual(tensor_digest(output), self.record['outputDigest'])

    def test_record_and_sources(self):
        data = self.record
        self.assertEqual((data['status'], data['graph']['status']), ('completed', 'completed'))
        self.assertEqual((data['environment']['device'], data['environment']['threads'], data['seed']),
                         ('cpu', 1, 17))
        self.assertEqual((data['capture']['sliceBytes'], data['capture']['slices']), (0, []))
        self.assertNotIn('"slice":', json.dumps(data['events']))
        files = data['source']['files']
        self.assertEqual(set(files), {'examples/stacked/model.py', 'examples/transformer/model.py'})
        for path, digest in files.items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)
        self.assertEqual(hashlib.sha256((FIXTURE / 'config.json').read_bytes()).hexdigest(),
                         data['source']['configDigest'])

    def test_layer_calls_and_attention(self):
        modules = {m['path']: m for m in self.record['modules']}
        entries = {e['moduleId']: e for e in self.record['events'] if e['kind'] == 'enter'}
        lines = (ROOT / 'examples/stacked/model.py').read_text(encoding='utf-8').splitlines()
        for group, count, kind in [('encoder', 3, 'EncoderLayer'), ('decoder', 2, 'DecoderLayer')]:
            prefix = group + '.layers'
            self.assertEqual(modules[prefix]['type'], nn.ModuleList.__name__)
            paths = [p for p in modules if p.rpartition('.')[0] == prefix]
            self.assertEqual(paths, [f'{prefix}.{i}' for i in range(count)])
            for path in paths:
                layer = modules[path]
                self.assertEqual((layer['type'], layer['calls']), (kind, 1))
                call = entries[layer['id']]
                self.assertEqual(call['parentCallId'], entries[modules[group]['id']]['callId'])
                for name in (['self_attn'] if group == 'encoder' else ['self_attn', 'cross_attn']):
                    module = modules[f'{path}.{name}']
                    self.assertEqual((module['type'], module['operator']['numHeads'], module['calls']),
                                     ('MultiheadAttention', 4, 1))
                    entry = entries[module['id']]
                    self.assertEqual(entry['parentCallId'], call['callId'])
                    masks = [row['shape'] for row in entry['inputs'] if row['path'] == "kwargs['attn_mask']"]
                    self.assertEqual(masks, [[3, 3]] if group == 'decoder' and name == 'self_attn' else [])
                    self.assertEqual(entry['source']['file'], 'examples/stacked/model.py')
                    self.assertIn(f'self.{name}(', lines[entry['source']['line'] - 1])


if __name__ == '__main__':
    torch.set_num_interop_threads(1)
    unittest.main()
