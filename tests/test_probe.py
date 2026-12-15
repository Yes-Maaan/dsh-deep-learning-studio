"""Single-threaded synthetic CPU probes, runnable with python -I -B."""
import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugin' / 'python'))
from studio_probe import observe, trace_graph


class Join(nn.Module):
    def forward(self, left, *, payload):
        right = payload['other'][0]
        return {'both': torch.cat((left, right), -1), 'sum': left + right}


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = self.b = nn.Linear(3, 2)
        self.a.bias.requires_grad_(False)
        self.join = Join()
        self.unused = nn.Linear(3, 2, bias=False)
        self.unused.weight = self.a.weight

    def forward(self, x):
        return self.join(self.a(x), payload={'other': [self.b(x)]})


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos, self.neg = nn.ReLU(), nn.Sigmoid()

    def forward(self, x):
        return self.pos(x) if x.sum() > 0 else self.neg(x)


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def run_model(self, model, x, **options):
        output, data = observe(model, (x,), {}, options, ROOT)
        json.dumps(data, allow_nan=False)
        return output, data

    def test_shared_paths_parameters_source_and_edges(self):
        model = Shared()
        model.join.eval()
        x = torch.randn(1, 3)
        expected = model(x)
        out, data = self.run_model(model, x)
        self.assertEqual(data['status'], 'completed', data)
        self.assertFalse(out['both'].requires_grad)
        for key in out:
            self.assertTrue(torch.equal(out[key], expected[key]))
        self.assertTrue(model.training)
        self.assertFalse(model.join.training)
        root, layer, join, unused = data['modules']
        self.assertEqual(root['source']['file'], 'tests/test_probe.py')
        self.assertGreater(join['source']['line'], 0)
        self.assertIsNone(layer['source'])
        self.assertEqual(root['params'], sum(p.numel() for p in model.parameters()))
        self.assertEqual((root['directParams'], root['trainable']), (0, 6))
        self.assertEqual((layer['aliases'], layer['calls'], layer['directParams']), (['a', 'b'], 2, 8))
        self.assertEqual(unused['calls'], 0)
        self.assertEqual(data['edges'], [{'from': 2, 'to': 4}, {'from': 3, 'to': 4}])
        self.assertEqual([e['seq'] for e in data['events']], list(range(1, 9)))
        entries = [e for e in data['events'] if e['kind'] == 'enter']
        self.assertEqual(entries[1]['source']['file'], 'tests/test_probe.py')
        self.assertGreater(entries[1]['source']['line'], 0)
        self.assertEqual([e['occurrence'] for e in entries], [1, 1, 2, 1])
        self.assertEqual([e['parentCallId'] for e in entries], [None, 1, 1, 1])
        self.assertEqual(entries[-1]['inputs'][1]['path'], "kwargs['payload']['other'][0]")
        self.assertNotIn('slice', entries[-1]['inputs'][1])

    def test_dynamic_and_fx(self):
        for sign, calls in [(1, [1, 1, 0]), (-1, [1, 0, 1])]:
            _, data = self.run_model(Branch(), torch.ones(1) * sign)
            self.assertEqual([m['calls'] for m in data['modules']], calls)
        self.assertEqual(trace_graph(Branch(), ROOT, {})['status'], 'failed')
        self.assertEqual(trace_graph(Shared(), ROOT, {'trace': False})['status'], 'skipped')
        graph = trace_graph(Shared(), ROOT, {})
        self.assertEqual(graph['status'], 'completed', graph)
        cat = next(n for n in graph['nodes'] if n['target'].endswith('cat'))
        self.assertEqual(sum(e['to'] == cat['id'] for e in graph['edges']), 2)
        self.assertEqual(trace_graph(Shared(), ROOT, {'maxCalls': 1})['status'], 'partial')

    def test_synthetic_failure_allowlist(self):
        class Fail(nn.Module):
            def forward(self, x):
                return operation(x)

        x = torch.zeros(2, 3)
        for operation, code, dims in [(lambda x: x @ torch.zeros(4, 5), 'matrix', [2, 3, 4, 5]),
                                      (lambda x: x + torch.zeros(2, 4), 'broadcast', [3, 4, 1])]:
            _, result = observe(Fail(), (x,), {}, {}, ROOT, synthetic=True)
            self.assertEqual(result['failure'], dict(stage='前向采集', exception='RuntimeError',
                                                    code=code, dimensions=dims))
            self.assertNotIn('failure', self.run_model(Fail(), x)[1])

        class PrivateError(RuntimeError):
            def __str__(self):
                raise AssertionError('must not stringify')

        def operation(x):
            raise error

        for error in (MemoryError('private'), RuntimeError('DefaultCPUAllocator: not enough memory: '
                      'you tried to allocate 512 bytes.'), RuntimeError("DefaultCPUAllocator: can't allocate memory: "
                      'you tried to allocate 512 bytes. Error code 12 (Cannot allocate memory)')):
            _, result = observe(Fail(), (x,), {}, {}, ROOT, synthetic=True)
            self.assertEqual(result['failure']['code'], 'memory')
            self.assertEqual(result['error'], '前向采集失败 · 内存不足')
            self.assertNotIn('private', json.dumps(result).lower())

        for error in (PrivateError('private-key'), RuntimeError(x),
                      RuntimeError('maybe out of memory'),
                      RuntimeError('DefaultCPUAllocator: not enough memory: you tried to allocate 512 bytes. private'),
                      RuntimeError('mat1 and mat2 shapes cannot be multiplied (2x3 and 4x5)\nprivate-key'),
                      RuntimeError("shape '[2, 3]' is invalid for input of size 1000000000")):
            _, result = observe(Fail(), (x,), {}, {}, ROOT, synthetic=True)
            self.assertEqual(result['failure']['code'], 'unknown')
            self.assertEqual(result['failure']['dimensions'], [])
            self.assertNotIn('private', json.dumps(result).lower())

    def test_failure_removes_only_probe_hooks(self):
        model = nn.Sequential(nn.ReLU(), nn.Linear(4, 1))
        existing = model.register_forward_hook(lambda *args: None)
        out, data = self.run_model(model, torch.ones(1, 2))
        self.assertIsNone(out)
        self.assertEqual(data['status'], 'failed')
        self.assertEqual([e['callId'] for e in data['events'] if e['kind'] == 'error'], [3, 1])
        self.assertTrue(model.training)
        self.assertIn(existing.id, model._forward_hooks)
        existing.remove()
        for module in model.modules():
            self.assertFalse(module._forward_hooks or module._forward_pre_hooks)

    def test_no_edges_for_views_mutations_identity_or_multiple_returns(self):
        class Paths(nn.Module):
            def __init__(self):
                super().__init__()
                self.make = nn.ReLU()
                self.forwarder = nn.Identity()
                self.end = nn.Sigmoid()

            def forward(self, x):
                self.end(self.forwarder(x))
                self.end(self.make(x).view(-1))
                changed = self.make(x)
                changed.add_(2)
                self.end(changed)
                return self.end(self.forwarder(self.make(x)))

        _, data = self.run_model(Paths(), torch.ones(1, 2))
        self.assertEqual(data['status'], 'completed')
        self.assertEqual(data['edges'], [{'from': 8, 'to': 9}])

    def test_stats_and_missing(self):
        x = torch.tensor([1., 3., torch.nan, torch.inf, -torch.inf])
        _, data = self.run_model(nn.Identity(), [x, torch.empty(0), torch.ones(2),
                                                x[2:], torch.ones(2, dtype=torch.complex64)])
        stats, empty, constant, invalid, unsupported = [r['stats'] for r in data['events'][0]['inputs']]
        self.assertEqual([stats[k] for k in ('finite', 'nan', 'posInf', 'negInf')], [2, 1, 1, 1])
        self.assertAlmostEqual(stats['mean'], 2)
        self.assertAlmostEqual(stats['std'], 1)
        self.assertIsNone(empty['constant'])
        self.assertEqual(empty['total'], 0)
        self.assertTrue(constant['constant'])
        self.assertIsNone(invalid['mean'])
        self.assertEqual(unsupported['mode'], 'missing')
        self.assertEqual(data['status'], 'partial')
        self.assertNotIn('statsGap', data)

    def test_only_complex_statistics_may_leave_a_verified_structure(self):
        z = torch.ones(3, 5, dtype=torch.complex64)
        def capture(value, **options):
            return observe(nn.Identity(), (value,), {}, options, ROOT, synthetic=True)[1]

        for dtype in (torch.complex64, torch.complex128):
            data = capture(z.to(dtype))
            self.assertEqual(data['statsGap'], 'complex')
            self.assertEqual(data['status'], 'partial')
            port = data['events'][-1]['outputs'][0]
            self.assertEqual(port['shape'], [3, 5])
            self.assertEqual(port['stats']['mode'], 'missing')
            self.assertIsNone(port['stats']['mean'])
        sparse = torch.ones(2).to_sparse()
        for data in (capture([z, sparse]), capture([sparse, z]), capture(z.to_sparse()),
                     capture(z, maxElements=0), capture(z, maxBytes=1),
                     capture(z, slices=[dict(module='absent', occurrence=1, io='inputs', index=0)])):
            self.assertEqual(data['status'], 'partial')
            self.assertNotIn('statsGap', data)

        _, limited = observe(nn.Sequential(nn.Identity()), (z,), {}, {'maxCalls': 1}, ROOT, synthetic=True)
        self.assertEqual(limited['status'], 'partial')
        self.assertNotIn('statsGap', limited)

    def test_strided_sample_and_bounded_slice_before_mutation(self):
        x = torch.arange(-6., 6.).view(3, 4).T
        selection = dict(module='', occurrence=1, io='inputs', index=0, start=1, count=3)
        expected = x.flatten().clone()
        out, data = self.run_model(nn.ReLU(inplace=True), x, slices=[selection], sliceBytes=12, maxElements=4)
        self.assertIs(out, x)
        row = data['events'][0]['inputs'][0]
        self.assertEqual(row['slice']['values'], expected[1:4].tolist())
        self.assertEqual(row['stats']['mode'], 'sampled')
        self.assertEqual(row['stats']['sampled'], 4)
        self.assertAlmostEqual(row['stats']['mean'], float(expected[::3].mean()))
        _, tiny = self.run_model(nn.Identity(), x, slices=[selection], sliceBytes=11)
        self.assertEqual(tiny['status'], 'partial')
        self.assertNotIn('slice', tiny['events'][0]['inputs'][0])

    def test_truncation_does_not_change_output(self):
        model = nn.Sequential(nn.ReLU(), nn.Sigmoid())
        x = torch.tensor([-1., 3.])
        for options in ({'maxBytes': 1}, {'maxCalls': 1}):
            out, data = self.run_model(model, x, **options)
            self.assertTrue(torch.equal(model(x), out))
            self.assertEqual(data['status'], 'partial')
            self.assertLessEqual(len(data['events']), 1)
        model.loop = model
        out, data = self.run_model(model, x)
        self.assertIsNone(out)
        self.assertEqual(data['status'], 'failed')
        self.assertIn('循环', data['error'])

    def test_caught_failure_and_valid_none(self):
        class Recover(nn.Module):
            def __init__(self):
                super().__init__()
                self.bad, self.good = nn.Linear(2, 1), nn.Identity()

            def forward(self, x):
                try:
                    self.bad(x)
                except RuntimeError:
                    return self.good(None)

        _, data = self.run_model(Recover(), torch.ones(3))
        self.assertEqual(data['status'], 'partial')
        self.assertEqual([e['kind'] for e in data['events']],
                         ['enter', 'enter', 'error', 'enter', 'exit', 'exit'])
        self.assertEqual(data['events'][3]['parentCallId'], 1)

    def test_integer_and_multichunk_moments(self):
        x = torch.tensor([2 ** 60, 2 ** 60 + 1])
        y = torch.arange(9001, dtype=torch.float64)
        _, data = self.run_model(nn.Identity(), [x, y])
        first, second = [row['stats'] for row in data['events'][0]['inputs']]
        self.assertFalse(first['constant'])
        self.assertEqual(first['std'], 0.5)
        self.assertAlmostEqual(second['std'], y.std(correction=0).item())
        self.assertAlmostEqual(second['mean'], 4500.)

    def test_global_slice_budget_and_metadata(self):
        x = torch.tensor([torch.nan, torch.inf, -torch.inf])
        slices = [dict(module='', occurrence=1, io=io, index=0, start=0, count=3)
                  for io in ('inputs', 'outputs')]
        _, data = self.run_model(nn.Identity(), x, slices=slices, sliceBytes=12)
        self.assertEqual(data['status'], 'partial')
        self.assertEqual(data['events'][0]['inputs'][0]['slice']['values'], ['NaN', '+Inf', '-Inf'])
        self.assertNotIn('slice', data['events'][1]['outputs'][0])
        # Exercise the 1 MiB cap with a strided synthetic source and one byte
        # over budget. The view itself uses only a single byte of backing data.
        x = torch.ones(1, dtype=torch.uint8).expand(1_048_577)
        slices[0]['count'], slices[1]['count'] = 1_048_576, 1
        _, data = self.run_model(nn.Identity(), x, slices=slices, sliceBytes=1 << 20)
        self.assertEqual(data['status'], 'partial')
        values = data['events'][0]['inputs'][0]['slice'].pop('values')
        self.assertEqual(len(values) * x.element_size(), 1 << 20)
        self.assertNotIn('slice', data['events'][1]['outputs'][0])
        self.assertLess(len(json.dumps(data, ensure_ascii=False).encode('utf-8')), 4096)


if __name__ == '__main__':
    unittest.main()
