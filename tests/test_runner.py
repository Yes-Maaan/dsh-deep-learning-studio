"""Run with python -I -B tests/test_runner.py. Fixtures are synthetic and disposable."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import uuid

RUNNER = Path(__file__).resolve().parents[1] / 'plugin' / 'python' / 'studio_runner.py'
sys.path.insert(0, str(RUNNER.parent))
import studio_runner as runner

MODEL = '''
import os, sys, torch
print('DLSTUDIO_V1 fake')
os.write(1, b'fake stdout')
os.write(2, b'fake stderr')
from local_helper import value

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([value]))
        self.used = False

    def forward(self, x, *, bias):
        if self.training or torch.is_grad_enabled() or self.used:
            raise RuntimeError('bad mode or reused model')
        self.used = True
        return {'pair': [x * self.weight, x + bias]}

def build(config):
    assert config.pop('token') == 'PRIVATE_SAMPLE'
    return Model()

def sample(config):
    assert config['token'] == 'PRIVATE_SAMPLE'
    return ([torch.ones(2)], {'bias': torch.zeros(2)})
'''
BASE = dict(version=1, model=dict(file='model.py', factory='build'),
            input=dict(file='model.py', factory='sample'), config=dict(token='PRIVATE_SAMPLE'))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        # Inherit workspace permissions on Windows. TemporaryDirectory forces 0700.
        folder = Path(__file__).resolve().parent / ('runner-' + uuid.uuid4().hex)
        folder.mkdir()
        def remove_fixture():
            self.assertEqual(folder.resolve(), folder)
            self.assertEqual(folder.parent, Path(__file__).resolve().parent)
            self.assertRegex(folder.name, r'^runner-[0-9a-f]{32}$')
            shutil.rmtree(folder)
        self.addCleanup(remove_fixture)
        self.root = folder / '临时项目'
        self.root.mkdir()
        self.model = self.root / 'model.py'
        self.model.write_text(MODEL, encoding='utf-8')
        (self.root / 'local_helper.py').write_text('value = 2.0', encoding='utf-8')
        self.config = self.root / 'studio.json'
        self.configure()

    def configure(self, **changes):
        self.config.write_text(json.dumps({**BASE, **changes}), encoding='utf-8')

    def cli(self, *extra, run=False, fail=False):
        cmd = [sys.executable, '-I', '-B'] + ([] if run else ['-S'])
        cmd += [str(RUNNER), '--project', str(self.root), '--config', self.config.name,
                '--run' if run else '--preflight', *extra]
        with (self.root.parent / 'stdout').open('w+b') as out, (self.root.parent / 'stderr').open('w+b') as err:
            proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=120)
            out.seek(0)
            err.seek(0)
            line = out.read().decode('utf-8')
            self.assertEqual(err.read(), b'')
        self.assertTrue(line.startswith('DLSTUDIO_V1 '), line[:100])
        self.assertEqual(line.count('\n'), 1)
        self.assertNotIn('PRIVATE_SAMPLE', line)
        result = json.loads(line[12:])
        self.assertEqual(proc.returncode, int(fail), result.get('error'))
        if fail:
            self.assertEqual(result['status'], 'failed')
            self.assertTrue(result['error'])
        return result

    def test_static_freeze_and_reject_changes_before_import(self):
        marker = self.root / 'executed'
        source = "from pathlib import Path\nPath(__file__).with_name('executed').touch()\n"
        self.model.write_text(source, encoding='utf-8')
        params = self.root / 'weights.pt'
        params.write_bytes(b'unreadable as pickle')
        self.configure(weights=params.name)
        ready = self.cli()
        self.assertEqual(ready['status'], 'ready')
        self.assertFalse(marker.exists())
        self.assertEqual(ready['source']['files']['model.py'], hashlib.sha256(self.model.read_bytes()).hexdigest())
        for name in ('codeDigest', 'configDigest', 'weightsDigest'):
            self.assertRegex(ready['source'][name], '^[0-9a-f]{64}$')
        for path in (self.model, params, self.config):
            data = path.read_bytes()
            path.write_bytes(data + b' ')
            error = self.cli('--expect-digest', ready['launchDigest'], run=True, fail=True)
            self.assertIn('摘要变化', error['error'])
            self.assertFalse(marker.exists())
            path.write_bytes(data)

    def test_reject_bad_config_and_budgets(self):
        cases = [dict(version=True), dict(version=2), dict(device='cuda'), dict(command='exit'),
                 dict(seed=-1), dict(capture={'maxBytes': 33554433}), dict(capture={'maxCalls': True}),
                 dict(capture={'maxElements': 65537}), dict(capture={'sliceBytes': 1048577}),
                 dict(capture={'slices': [{}]}), dict(capture={'trace': 'false'}),
                 dict(input=dict(tensors=[dict(dtype='float32', fill='ones', shape=[1024, 1024, 100])])),
                 dict(input=dict(tensors=[dict(dtype='int8', fill='randn', shape=[1])])),
                 dict(model=dict(file='model.py', factory='build()'))]
        for change in cases:
            with self.subTest(change=change):
                self.configure(**change)
                with self.assertRaises(runner.Invalid):
                    runner.prepare(self.root, self.config.name)
        for text in ('{"version":1,"version":1}', '{"version":NaN}', '[]'):
            self.config.write_text(text, encoding='utf-8')
            with self.assertRaises(runner.Invalid):
                runner.prepare(self.root, self.config.name)

    def test_refuse_path_escape_and_overlap(self):
        outside = self.root.parent / 'private.py'
        outside.write_text('raise AssertionError', encoding='utf-8')
        (self.root / '.dlstudio').mkdir()
        (self.root / '.dlstudio' / 'records.py').write_text('pass', encoding='utf-8')
        for path in (str(outside), '../private.py', '..\\private.py', 'C:foo', '.dlstudio/records.py',
                     'model.py:stream', 'NUL', 'missing.py'):
            with self.subTest(path=path), self.assertRaises(runner.Invalid):
                runner.local_file(self.root, path, 'model')
        self.cli('--output', str(self.root / 'overlap.json'), fail=True)
        target = self.root.parent / 'preview.json'
        ready = self.cli('--output', str(target))
        self.cli('--output', str(target), fail=True)
        self.assertEqual(json.loads(target.read_bytes()), ready)

    def test_link_escape(self):
        outside = self.root.parent / 'outside.py'
        outside.write_text('pass', encoding='utf-8')
        try:
            (self.root / 'link.py').symlink_to(outside)
        except OSError:
            self.skipTest('当前账户不允许创建符号链接')
        with self.assertRaises(runner.Invalid):
            runner.local_file(self.root, 'link.py', 'model')

    def test_resolved_target_is_checked_even_with_ordinary_file_name(self):
        with patch.object(Path, 'resolve', return_value=self.root.parent / 'private.py'):
            with self.assertRaisesRegex(runner.Invalid, '越界'):
                runner.local_file(self.root, 'model.py', 'model')

    def test_tiny_capture_retains_output(self):
        self.configure(capture=dict(maxBytes=1, trace=False))
        actual = self.cli(run=True)
        self.assertEqual(actual['status'], 'partial')
        self.assertEqual(actual['events'], [])
        self.assertTrue(any('maxBytes' in warning for warning in actual['warnings']))
        self.assertRegex(actual['outputDigest'], '^[0-9a-f]{64}$')

    def test_cpu_run_output_and_independent_fx(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        ready = self.cli()
        target = self.root.parent / 'record.json'
        actual = self.cli('--expect-digest', ready['launchDigest'], '--output', str(target), run=True)
        self.assertEqual(actual, json.loads(target.read_bytes()))
        self.assertEqual(actual['status'], 'completed', actual['warnings'])
        self.assertEqual(actual['graph']['status'], 'completed')
        self.assertEqual(actual['mode']['trainingAfter'], True)
        self.assertEqual(actual['environment']['threads'], 1)
        self.assertEqual([e['kind'] for e in actual['events']], ['enter', 'exit'])
        self.assertIn('local_helper.py', actual['source']['files'])
        self.assertNotIn('"slice":', json.dumps(actual))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        import torch
        self.assertEqual(actual['source']['stateDigest'], runner.tensor_digest({'weight': torch.tensor([2.])}))
        self.assertEqual(actual['outputDigest'], runner.tensor_digest({'pair': [torch.full((2,), 2.), torch.ones(2)]}))
        self.assertNotEqual(runner.tensor_digest([torch.ones(2)]), runner.tensor_digest((torch.ones(2),)))

    def test_recheck_after_source_change_with_unchanged_input_and_parameters(self):
        bad_code = MODEL.replace('x * self.weight', "x * self.weight * float('nan')")
        self.model.write_text(bad_code, encoding='utf-8')
        preview = self.cli()
        first = self.cli('--expect-digest', preview['launchDigest'], run=True)
        self.assertEqual(first['events'][-1]['outputs'][0]['stats']['nan'], 2)
        self.model.write_text(MODEL, encoding='utf-8')
        self.cli('--expect-digest', preview['launchDigest'], run=True, fail=True)
        after = self.cli('--expect-digest', self.cli()['launchDigest'], run=True)
        self.assertEqual(after['events'][-1]['outputs'][0]['stats']['nan'], 0)
        self.assertEqual(first['inputDigest'], after['inputDigest'])
        self.assertEqual(first['source']['stateDigest'], after['source']['stateDigest'])
        self.assertNotEqual(first['source']['codeDigest'], after['source']['codeDigest'])
        self.assertNotEqual(first['outputDigest'], after['outputDigest'])
        self.assertNotEqual(first['runId'], after['runId'])

    def test_constructed_input_and_safe_weights(self):
        import torch
        weights = self.root / 'state.pt'
        torch.save({'weight': torch.tensor([5.])}, weights)
        self.configure(weights=weights.name, capture=dict(trace=False), input=dict(tensors=[
            dict(shape=[2], dtype='float32', fill='ones'),
            dict(shape=[2], dtype='float32', fill='zeros', name='bias')]))
        actual = self.cli(run=True)
        self.assertEqual(actual['status'], 'completed')
        self.assertEqual(actual['graph']['status'], 'skipped')
        self.assertEqual(actual['source']['stateDigest'], runner.tensor_digest({'weight': torch.tensor([5.])}))
        self.assertEqual(actual['outputDigest'], runner.tensor_digest({'pair': [torch.full((2,), 5.), torch.ones(2)]}))
        model = torch.nn.Linear(1, 1, bias=False)
        for invalid in ({'weight': torch.ones(2)}, {'key': torch.ones(1)}, {'weight': 5}):
            data = io.BytesIO()
            torch.save(invalid, data)
            with self.assertRaises(runner.Invalid):
                runner.load_weights(torch, model, data.getvalue())
        torch.save(model, weights)
        error = self.cli(run=True, fail=True)
        self.assertIn('受限加载权重', error['error'])

    def test_chunked_digest_matches_original_bytes_for_logical_views(self):
        import torch
        matrix = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
        views = [matrix, matrix.transpose(0, 3), matrix[:, :, :, ::2], matrix[:1].expand(3, -1, -1, -1),
                 torch.arange(18, dtype=torch.float32)[::2],  # Last chunk has a single strided element.
                 matrix.to(torch.bfloat16).transpose(2, 3), matrix.to(torch.complex64).conj(),
                 torch.tensor(4.), matrix[:0]]
        if hasattr(matrix, '_neg_view'):
            views.append(matrix._neg_view())
        for tensor in views:
            with self.subTest(shape=tensor.shape, dtype=tensor.dtype), patch.object(runner, 'DIGEST_CHUNK', 32):
                expected = hashlib.sha256(runner.encode(['tensor', str(tensor.dtype), list(tensor.shape)]))
                data = tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
                if data.numel():
                    expected.update(data.view(torch.uint8).numpy())
                self.assertEqual(runner.tensor_digest(tensor, synthetic=True), expected.hexdigest())
        with patch.object(runner, 'MAX_INPUT', 8):
            with self.assertRaises(runner.Invalid):
                runner.tensor_digest(matrix)
            with self.assertRaises(runner.Invalid):
                runner.tensor_digest('long-metadata', synthetic=True)
            self.assertNotEqual(runner.tensor_digest(matrix, synthetic=True),
                                runner.tensor_digest(matrix.flip(-1), synthetic=True))

    def test_optional_state_digest_respects_custom_export_and_size(self):
        import torch
        calls = []

        class Custom(torch.nn.Module):
            def state_dict(self, *args, **kwargs):
                calls.append(True)
                return {}

        self.assertIsNone(runner.state_digest(torch, torch.nn.Sequential(Custom())))
        self.assertFalse(calls)
        model = torch.nn.Module()
        model.register_buffer('persistent', torch.tensor([3.]))
        self.assertEqual(runner.state_digest(torch, model), runner.tensor_digest({'persistent': torch.tensor([3.])}))
        with patch.object(runner, 'MAX_INPUT', 1):
            self.assertIsNone(runner.state_digest(torch, model))
        model.register_state_dict_pre_hook(lambda *args: calls.append(True))
        self.assertIsNone(runner.state_digest(torch, model))
        self.assertFalse(calls)

    def test_failure_preserves_events_and_hides_exception(self):
        self.model.write_text(MODEL.replace('self.used = True', "raise RuntimeError('PRIVATE_SAMPLE')"), encoding='utf-8')
        actual = self.cli(run=True, fail=True)
        self.assertEqual(actual['events'][-1]['kind'], 'error')
        self.assertIsNone(actual['outputDigest'])
        self.assertEqual(actual['graph']['status'], 'skipped')


if __name__ == '__main__':
    unittest.main(verbosity=2)
