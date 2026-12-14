"""Run directly for native CPU checks. Add --probe to compare studio_probe."""

import json
import os
from pathlib import Path
import runpy
import sys
import unittest


_bin = Path(sys.prefix) / 'Library' / 'bin'
_dll = os.add_dll_directory(str(_bin)) if os.name == 'nt' and _bin.is_dir() else None

# On Windows Conda, load Pillow's image DLLs before PyTorch's bundled DLLs.
if _dll is not None:
    from PIL import Image

import torch


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples'
COMPARE = __name__ == '__main__' and '--probe' in sys.argv


def load(project, variant='studio'):
    folder = EXAMPLES / project
    spec = json.loads((folder / f'{variant}.json').read_text(encoding='utf8'))
    assert spec['version'] == 1 and spec['device'] == 'cpu'
    assert spec['input']['file'] == spec['model']['file']
    torch.manual_seed(spec['seed'])
    factories = runpy.run_path(str(folder / spec['model']['file']))
    model = factories[spec['model']['factory']](spec['config'])
    inputs = factories[spec['input']['factory']](spec['config'])
    return model, inputs['args'], inputs['kwargs']


def reference_calls(model, args, kwargs):
    """Independently record eager module order on a separate native forward."""
    order = []
    names = {module: name for name, module in model.named_modules()}

    def record(module, inputs):
        order.append(names[module])

    handles = [module.register_forward_pre_hook(record) for module in names]
    try:
        output = model(*args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return output, order


class Examples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.random.set_rng_state, torch.random.get_rng_state())

    @torch.no_grad()
    def test_native_reference(self):
        # Parameter count, output shape, critical repeated calls, expected NaNs.
        cases = [
            ('resnet18', 'studio', 11689512, (1, 1000), {'layer1.0.relu': 2}, 0),
            ('weather', 'studio', 3524, (1, 2, 2, 2, 8, 12), {'cell': 4, 'readout': 2}, 0),
            ('weather', 'fault', 3524, (1, 2, 2, 2, 8, 12), {'check': 2}, 1),
            ('branches', 'studio', 10, (1, 4), {'left': 2, 'positive': 1, 'negative': 0}, 0),
            ('branches', 'fault', 10, (1, 4), {'left': 2, 'scale': 1}, 4),
            ('branches', 'negative', 10, (1, 4), {'left': 2, 'positive': 0, 'negative': 1}, 0),
            ('sequence', 'studio', 110, (1, 2), {'embedding': 1}, 0),
            ('sequence', 'long', 110, (1, 2), {'embedding': 1}, 0),
        ]
        for project, variant, params, shape, counts, nans in cases:
            with self.subTest(project=project, variant=variant):
                model, args, kwargs = load(project, variant)
                self.assertFalse(model.training)
                self.assertEqual(sum(p.numel() for p in model.parameters()), params)
                expected = model(*args, **kwargs)
                self.assertEqual(expected.shape, shape)
                self.assertEqual(expected.dtype, torch.float32)
                self.assertEqual(expected.device.type, 'cpu')
                self.assertEqual(expected.isnan().sum().item(), nans)
                self.assertFalse(expected.isinf().any())
                repeat = model(*args, **kwargs)
                torch.testing.assert_close(expected, repeat, rtol=0, atol=0, equal_nan=True)
                actual, order = reference_calls(model, args, kwargs)
                torch.testing.assert_close(expected, actual, rtol=0, atol=0, equal_nan=True)
                for path, count in counts.items():
                    self.assertEqual(order.count(path), count)
                if COMPARE:
                    self.compare_probe(project, model, args, kwargs, expected, order)

    def compare_probe(self, project, model, args, kwargs, expected, order):
        from studio_probe import observe

        output, record = observe(model, args, kwargs, {}, EXAMPLES / project)
        self.assertEqual(record['status'], 'completed', record.get('warnings'))
        paths = {m['id']: m['path'] for m in record['modules']}
        entered = [e for e in record['events'] if e['kind'] == 'enter']
        self.assertEqual([paths[e['moduleId']] for e in entered], order)
        root = next(m for m in record['modules'] if m['path'] == '')
        self.assertEqual(root['params'], sum(p.numel() for p in model.parameters()))
        torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
        if expected.isnan().any():
            first = next(e for e in record['events'] if e['kind'] == 'exit'
                         and any(t['stats']['nan'] for t in e['outputs']))
            target = ('check', 2) if project == 'weather' else ('scale', 1)
            self.assertEqual((paths[first['moduleId']], first['occurrence']), target)
        if project == 'branches':
            shared = next(m for m in record['modules'] if m['path'] == 'left')
            self.assertEqual(set(shared['aliases']), {'left', 'right'})
            by_path = {path: [e['callId'] for e in entered if paths[e['moduleId']] == path]
                       for path in ('left', 'merge')}
            left, right = by_path['left']
            merge, = by_path['merge']
            edges = {(e['from'], e['to']) for e in record['edges']}
            self.assertTrue({(left, merge), (right, merge)} <= edges)
            self.assertFalse({(left, right), (right, left)} & edges)
        if project == 'sequence':
            self.assertTrue(any(t['dtype'] == 'torch.bool' and 'mask' in t['path']
                                for t in entered[0]['inputs']))
        finite = expected.isfinite()
        absolute = (output[finite] - expected[finite]).abs()
        relative = absolute / expected[finite].abs().clamp_min(torch.finfo(expected.dtype).tiny)
        print(project, 'calls', len(order), 'max_abs', absolute.max().item() if absolute.numel() else None,
              'max_rel', relative.max().item() if relative.numel() else None, 'NaN', expected.isnan().sum().item())

    @torch.inference_mode()
    def test_weather_feedback_and_repair(self):
        model, (history,), _ = load('weather')
        faulty, (same,), _ = load('weather', 'fault')
        self.assertTrue(torch.equal(history, same))
        torch.testing.assert_close(model.state_dict(), faulty.state_dict(), rtol=0, atol=0)
        fixed = model(history)
        damaged = faulty(same)
        self.assertEqual(damaged.isnan().nonzero().tolist(), [[0, 1, 0, 0, 0, 0]])
        self.assertTrue(torch.equal(damaged[damaged.isfinite()], fixed[damaged.isfinite()]))
        # Explicitly step through the history and feed the first prediction back.
        state = (torch.zeros(1, 8, 8, 12), torch.zeros(1, 8, 8, 12))
        for frame in history.unbind(1):
            state = model.cell(frame.reshape(1, 4, 8, 12), state)
        for lead in fixed.unbind(1):
            prediction = model.readout(state[0])
            self.assertTrue(torch.equal(lead.flatten(1, 2), prediction))
            state = model.cell(prediction, state)

    @torch.inference_mode()
    def test_shared_aliases_and_repair(self):
        model, (x,), _ = load('branches')
        faulty, (same,), _ = load('branches', 'fault')
        self.assertIs(model.left, model.right)
        self.assertTrue(torch.equal(x, same))
        torch.testing.assert_close(model.state_dict(), faulty.state_dict(), rtol=0, atol=0)
        self.assertTrue(faulty(same).isnan().all())
        y = torch.cat([model.left(x), model.left(-x)], dim=1)
        self.assertTrue(torch.equal(model(x), (y + x).relu() / 2))

    @torch.inference_mode()
    def test_text_mask(self):
        model, (tokens,), kwargs = load('sequence')
        mask = kwargs['mask']
        self.assertEqual(mask.tolist(), [[True, True, True, False, False]])
        self.assertEqual(load('sequence', 'long')[2]['mask'].sum().item(), 5)
        original = model(tokens, mask=mask)
        self.assertTrue(torch.equal(original, model(tokens.masked_fill(~mask, 9), mask=mask)))
        self.assertTrue(torch.equal(original, model(tokens[:, :3], mask=mask[:, :3])))


if __name__ == '__main__':
    if COMPARE:
        sys.argv.remove('--probe')
        sys.path.insert(0, str(ROOT / 'plugin' / 'python'))
    unittest.main()
