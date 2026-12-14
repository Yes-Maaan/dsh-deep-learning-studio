"""Run with python -I -B tests/test_transformer.py on CPU."""
import json
from pathlib import Path
import sys
import unittest
import weakref

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugin' / 'python'))
sys.path.insert(0, str(ROOT))
from studio_probe import _Recorder, observe, trace_graph
from examples.transformer.model import build_input, build_model


class TransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_real_boundaries_and_fused_attention(self):
        torch.manual_seed(17)
        model = build_model({}).eval()
        args, kwargs = build_input({})
        with torch.no_grad():
            expected = model(*args, **kwargs)
        out, data = observe(model, args, kwargs, {}, ROOT)
        self.assertEqual(data['status'], 'completed')
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(out.sum(-1), torch.ones(1, 3))
        self.assertEqual(list(out.shape), [1, 3, 12])
        self.assertFalse(out.requires_grad)
        modules = {m['path']: m for m in data['modules']}
        self.assertEqual(modules['softmax']['operator'], {'kind': 'Softmax', 'dim': -1})
        self.assertEqual(modules['encoder.norm1']['operator']['normalizedShape'], [8])
        self.assertEqual(modules['projection']['operator']['outFeatures'], 12)
        for path in ('encoder.self_attn', 'decoder.self_attn', 'decoder.cross_attn'):
            op = modules[path]['operator']
            self.assertEqual((op['kind'], op['numHeads'], op['embedDim'], op['batchFirst']),
                             ('MultiheadAttention', 2, 8, True))
            self.assertEqual(modules[path]['calls'], 1)
            self.assertEqual(modules[path + '.out_proj']['calls'], 0)
        events = {(e['moduleId'], e['kind']): e for e in data['events']}

        def ids(path, kind='enter'):
            event = events[modules[path]['id'], kind]
            rows = event['inputs' if kind == 'enter' else 'outputs']
            self.assertTrue(all('slice' not in r and r['tensorId'] > 0 for r in rows))
            return [r['tensorId'] for r in rows]

        source, target = ids('')
        self.assertEqual(ids('encoder.self_attn'), [source] * 3)
        memory, = ids('encoder', 'exit')
        self.assertEqual(ids('decoder'), [target, memory])
        self.assertEqual(ids('decoder.cross_attn')[1:], [memory, memory])
        self.assertEqual(ids('projection', 'exit'), ids('softmax'))
        self.assertEqual(ids('softmax', 'exit'), ids('', 'exit'))
        self.assertIn({'from': events[modules['projection']['id'], 'enter']['callId'],
                       'to': events[modules['softmax']['id'], 'enter']['callId']}, data['edges'])
        self.assertEqual(trace_graph(build_model({}), ROOT, {})['status'], 'completed')

    def test_no_custom_operator_properties(self):
        touched = []

        class Softmax(nn.Softmax):
            def __init__(self):
                nn.Module.__init__(self)

            @property
            def dim(self):
                touched.append(True)
                raise AssertionError('unexpected access')

            def forward(self, x):
                return x

        model = nn.Sequential(Softmax(), nn.ReLU(), nn.Sigmoid(), nn.Tanh(), nn.Dropout(),
                              nn.Conv2d(1, 2, 1, bias=False))
        _, data = observe(model, (torch.ones(1, 1, 3, 3),), {}, {}, ROOT)
        self.assertEqual(data['status'], 'completed')
        self.assertNotIn('operator', data['modules'][1])
        self.assertFalse(touched)
        self.assertEqual(data['modules'][-1]['operator']['kernelSize'], [1, 1])
        self.assertFalse(data['modules'][-1]['operator']['bias'])
        self.assertEqual(data['modules'][-2]['operator']['p'], 0.5)
        _, data = observe(nn.Embedding(4, 2), (torch.arange(3),), {}, {}, ROOT)
        self.assertEqual(data['modules'][0]['operator']['numEmbeddings'], 4)
        json.dumps(data, allow_nan=False)

    def test_tensor_versions_views_and_lifetime(self):
        recorder = _Recorder({}, {}, ROOT)
        def token(x):
            return recorder._identity(x, 1, True, set())

        x = torch.ones(1)
        first = token(x)
        self.assertEqual(first, token(x))
        self.assertNotEqual(first, token(x.view(-1)))
        x.add_(1)
        self.assertNotEqual(first, token(x))
        ref = weakref.ref(x)
        del x
        self.assertIsNone(ref())
        with torch.inference_mode():
            _, data = observe(nn.Identity(), (torch.ones(1),), {}, {}, ROOT)
        self.assertEqual(data['status'], 'completed')
        self.assertNotIn('tensorId', data['events'][0]['inputs'][0])
        self.assertNotIn('tensorId', data['events'][1]['outputs'][0])


if __name__ == '__main__':
    unittest.main()
