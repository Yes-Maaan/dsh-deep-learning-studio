"""Exercise the isolated scanner and CPU runner against temporary model sources."""
import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PYTHON = Path(__file__).resolve().parents[1] / 'plugin' / 'python'
sys.path.insert(0, str(PYTHON))
import studio_quick as quick
import studio_runner as runner
import studio_static as scanner

CONFIG = '''from dataclasses import dataclass
from pathlib import Path
Path(__file__).with_name('imported').touch()
@dataclass(frozen=True)
class Settings:
    width: int
    static_channels: int = 1
    file_channels: int = 2
    noise: int = 3
SMALL = Settings(width=32)
REGIONAL = Settings(width=48)
'''
MODEL = '''from torch import nn
from .config import SMALL, REGIONAL
class Net(nn.Module):
    def __init__(self, cfg, n_env, *, use_bias):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Conv2d(cfg.static_channels, n_env, 1, bias=use_bias)
    def forward(self, land):
        b, c, h, w = land.shape
        assert land.shape == (b, self.cfg.static_channels, h, w)
        assert SMALL.static_channels == 1 and REGIONAL.static_channels == 1
        return self.proj(land)
'''
ID = 'a123456789abcdef'


def token(data):
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b'=').decode()


class VariantTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        src = self.root / 'src'
        src.mkdir()
        (src / 'model.py').write_text(MODEL, encoding='utf-8')
        self.config = src / 'config.py'
        self.config.write_text(CONFIG, encoding='utf-8')
        self.variant = dict(file='src/model.py', name='Net', preset='SMALL', fields=dict(static_channels=17),
                            params=dict(n_env=30, use_bias=False))
        self.entry = dict(file='src/model.py', name='Net', line=3, kind='preset', required=['n_env', 'use_bias'],
                          preset=dict(file='src/config.py', name='SMALL', param='cfg'))
        self.exp = dict(head='a'*40, digest='b'*64, mode='original', config={}, kwargs={},
                        presetFields=self.variant['fields'])
        self.request = dict(entry=self.entry, params=self.variant['params'], seed=17, experiment=self.exp,
                            inputs=[dict(name='land', kind='tensor', shape=[1, 17, 4, 4], dtype='float32', fill='ones')])

    def scan(self, *args, fail=False):
        cmd = [sys.executable, '-I', '-B', '-S', str(PYTHON / 'studio_static.py'), '--project', str(self.root), *args]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, int(fail), result.stdout + result.stderr)
        self.assertTrue(result.stdout.startswith(b'DLSTUDIO_STATIC_V1 '))
        self.assertFalse((self.root / 'src/imported').exists())
        return json.loads(result.stdout.split(b' ', 1)[1])

    def test_original_and_derived_graphs(self):
        models = self.scan()['models']
        self.assertEqual({m['name'] for m in models}, {'Net [SMALL]', 'Net [REGIONAL]'})
        original = next(m for m in models if m['name'] == 'Net [SMALL]')
        derived = self.scan('--model', ID, '--variant', token(self.variant))
        self.assertEqual((derived['id'], derived['name']), (ID, original['name']))
        root, conv = derived['nodes']
        self.assertEqual(root['signature']['entry'], self.entry)
        self.assertEqual(root['signature']['inputs'][0]['shape'], ['B', 17, 'H', 'W'])
        self.assertEqual(conv['operator']['inChannels'], 17)
        self.assertEqual(conv['operator']['outChannels'], 30)
        base = self.scan('--model', original['id'])
        self.assertEqual(base['nodes'][0]['signature']['inputs'][0]['shape'], ['B', 1, 'H', 'W'])
        self.assertEqual(base['nodes'][1]['operator']['inChannels'], 1)
        self.assertEqual(self.scan()['models'], models)

    def test_checked_quick_copy(self):
        preview = quick.prepare(self.root, token(self.request), runner)[0]
        self.assertFalse((self.root / 'src/imported').exists())
        self.exp['presetFields'] = {'static_channels': 18}
        self.assertNotEqual(quick.prepare(self.root, token(self.request), runner)[0]['launchDigest'], preview['launchDigest'])
        self.exp['presetFields'] = self.variant['fields']
        cmd = [sys.executable, '-I', '-B', str(PYTHON / 'studio_runner.py'), '--project', str(self.root),
               '--quick', token(self.request), '--run', '--expect-digest', preview['launchDigest']]
        result = subprocess.run(cmd, capture_output=True, timeout=120,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads(result.stdout.split(b' ', 1)[1])
        self.assertEqual(record['events'][-1]['outputs'][0]['shape'], [1, 30, 4, 4])
        self.assertEqual(self.config.read_text(encoding='utf-8'), CONFIG)

    def test_runtime_rechecks_dataclass_and_field_types(self):
        @dataclass(frozen=True)
        class Options:
            aux_channels: int = 4
            width: int = field(init=False, default=8)

        original = Options()
        changes = {'aux_channels': 6}
        self.assertEqual(quick.replace_preset(original, changes, runner.check), Options(6))
        self.assertEqual(original.aux_channels, 4)
        for value in [Options, object(), Options(False), Options(0), Options('x')]:
            with self.assertRaises(runner.Invalid):
                quick.replace_preset(value, changes, runner.check)
        with self.assertRaises(runner.Invalid):
            quick.replace_preset(original, dict(width=4), runner.check)

    def test_alternate_profile_and_renamed_channel(self):
        for path in [self.config, self.root / 'src/model.py']:
            text = path.read_text(encoding='utf-8').replace('static_channels', 'aux_channels')
            path.write_text(text.replace('from dataclasses import dataclass', 'import dataclasses as dc')
                            .replace('@dataclass(', '@dc.dataclass('), encoding='utf-8')
        self.entry['preset']['name'] = self.variant['preset'] = 'REGIONAL'
        self.variant['fields'] = self.exp['presetFields'] = {'aux_channels': 9, 'width': 16}
        self.request['inputs'][0]['shape'][1] = 9
        derived = self.scan('--model', ID, '--variant', token(self.variant))
        self.assertEqual(derived['name'], 'Net [REGIONAL]')
        self.assertEqual(derived['nodes'][0]['signature']['inputs'][0]['shape'], ['B', 9, 'H', 'W'])
        quick.prepare(self.root, token(self.request), runner)
        self.assertFalse((self.root / 'src/imported').exists())

    def test_protocol_and_candidate_checks(self):
        self.scan('--variant', token(self.variant), fail=True)
        self.scan('--model', 'invalid', '--variant', token(self.variant), fail=True)
        project = scanner.Project(self.root, keep_trees=True)
        models = list(project.candidates())
        for overrides in [dict(extra=1), dict(name='Missing'), dict(preset='UNKNOWN'), dict(file='model.py'),
                          dict(params={}), dict(params=dict(self.variant['params'], other=1)),
                          dict(params=dict(n_env=2.0, use_bias=True))]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                scanner.variant_graph(project, models, ID, token(dict(self.variant, **overrides)))
        for invalid in [token(self.variant)+'=', '!!', base64.urlsafe_b64encode(b'{"a":1,"a":2}').rstrip(b'=').decode()]:
            with self.assertRaises(ValueError):
                scanner.variant_graph(project, models, ID, invalid)
        (self.root / 'src/extra.py').write_text(CONFIG, encoding='utf-8')
        (self.root / 'src/model.py').write_text(MODEL+'\nfrom .extra import SMALL as SECOND\n', encoding='utf-8')
        self.scan('--model', ID, '--variant', token(self.variant), fail=True)

    def test_invalid_overrides_fail_before_import(self):
        def reject():
            project = scanner.Project(self.root, keep_trees=True)
            models = list(project.candidates())
            with self.assertRaises(ValueError):
                scanner.variant_graph(project, models, ID, token(self.variant))
            with self.assertRaises(runner.Invalid):
                quick.prepare(self.root, token(self.request), runner)
            self.assertFalse((self.root / 'src/imported').exists())

        for bad in [{}, [], None, {'file_channels': 2}, {'noise': 2}, {'missing_channels': 2},
                    *[{'static_channels': v} for v in (True, 0, -1, 65537, 3.5, '17')]]:
            with self.subTest(fields=bad):
                self.variant['fields'] = self.exp['presetFields'] = bad
                reject()
        self.variant['fields'] = self.exp['presetFields'] = {'static_channels': 17}
        for invalid in [CONFIG.replace('@dataclass(frozen=True)', ''),
                        *[CONFIG.replace('int = 1', v) for v in ('int = 0', 'bool = True', 'int = unknown()')]]:
            self.config.write_text(invalid, encoding='utf-8')
            reject()
        self.config.write_text(CONFIG, encoding='utf-8')
        self.request['entry'] = dict(file='src/model.py', name='Net', line=3, kind='class',
                                     required=['cfg', 'n_env', 'use_bias'])
        self.request['params']['cfg'] = 3
        with self.assertRaises(runner.Invalid):
            quick.prepare(self.root, token(self.request), runner)
        self.request.pop('experiment')
        self.request['presetFields'] = self.variant['fields']
        with self.assertRaises(runner.Invalid):
            quick.prepare(self.root, token(self.request), runner)


if __name__ == '__main__':
    unittest.main()
