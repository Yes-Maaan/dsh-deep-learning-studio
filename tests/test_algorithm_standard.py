import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SKILL = Path(__file__).resolve().parents[1] / 'plugin/skills/algorithm-development'
CHECK = SKILL / 'scripts/check_project.py'
spec = importlib.util.spec_from_file_location('check_project', CHECK)
standard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(standard)


class StandardTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='studio-standard-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / '已有 工程'
        shutil.copytree(SKILL / 'examples/migration', self.root)
        self.index = self.root / standard.INDEX
        self.doc = json.loads(self.index.read_text('utf-8'))
        self.plan = self.doc['experiments'][0]

    def save(self):
        self.index.write_text(json.dumps(self.doc), 'utf-8')

    def rejected(self, message):
        self.save()
        result = standard.inspect_project(self.root)
        self.assertEqual(result['status'], 'invalid', result)
        self.assertIn(message, result['error'])

    def cli(self, root, status=0):
        result = subprocess.run([sys.executable, '-I', '-B', '-S', str(CHECK), str(root), '--json'],
                                capture_output=True, timeout=15)
        self.assertEqual(result.returncode, status, (result.stdout, result.stderr))
        self.assertEqual(result.stderr, b'')
        return json.loads(result.stdout)

    def test_recheck_and_no_execution(self):
        (self.root / 'legacy.py').write_text('raise RuntimeError("must not import")\n', 'utf-8')
        (self.root / 'history.json').write_bytes(b'invalid')
        (self.root / '样本.npy').write_bytes(b'opaque')
        def snapshot():
            return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}
        before = snapshot()
        report = self.cli(self.root)
        self.assertEqual(report, self.cli(self.root))
        self.assertEqual(before, snapshot())
        self.assertEqual([a['arm_id'] for a in report['arms']], ['base', 'change'])
        self.assertEqual(report['arms'][1]['differences'], ['loss'])
        self.assertEqual(report['evaluations'][0]['run_id'], report['runs'][2]['run_id'])
        self.assertTrue(report['simulated'])
        text = standard.summary(report)
        for signal in ('模拟', '多臂共用', '重复调用', '候选端口', '有效样本为 0', '外部实现'):
            self.assertIn(signal, text)

    def test_minimal_and_no_index(self):
        result = self.cli(SKILL / 'examples/minimal')
        self.assertEqual(result['arms'], [])
        self.assertEqual(result['profiles'][0]['purpose'], 'diagnostic')
        self.assertIn('trainer 尚未接入', standard.summary(result))
        self.assertIn(standard.INDEX, self.cli(self.root.parent, 2)['error'])
        self.assertFalse((self.root.parent / standard.INDEX).exists())

    def test_plan_reference_and_archived_records(self):
        self.plan.update(registration='retrospective')
        (self.root / '已有计划.json').write_text(json.dumps(self.plan), 'utf-8')
        self.doc['experiments'] = [{'plan': '已有计划.json'}, {'registration': 'template', 'experiment_id': 'todo'}]
        self.save()
        result = self.cli(self.root)
        self.assertEqual(result['arms'], [])
        self.assertEqual(len(result['runs']), 3)
        self.doc['experiments'][0]['revision'] = 2
        self.rejected('原计划冲突')

    def test_profile_purpose_and_unconnected_roles(self):
        row = self.doc['profiles'][0]
        row['purpose'] = 'benchmark'
        self.rejected('不能作为效果对照')
        row['purpose'] = 'baseline'
        row.pop('bindings')
        row.pop('select')
        self.save()
        self.assertIn('model 尚未接入', standard.summary(self.cli(self.root)))
        self.doc['records']['runs'][0]['effective_config'] = 'config.json'
        self.rejected('正式配置路径冲突')

    def test_shared_path_cannot_pick_first_profile(self):
        self.doc['profiles'].append(dict(self.doc['profiles'][0], id='other'))
        arm = self.plan['arms'][1]
        arm.pop('profile')
        arm['config'] = 'config.json'
        self.rejected('多个预设')
        arm['profile'] = 'default'
        self.save()
        self.assertEqual(len(self.cli(self.root)['arms']), 2)

    def test_binding_and_control(self):
        self.plan['arms'][1]['changes'] = ['optimizer']
        self.rejected('控制变量')
        self.doc['profiles'][0]['select']['loss'] = 'balanced'
        self.rejected('原配置与组件选择冲突')
        self.doc['profiles'][0]['select']['loss'] = 'missing'
        self.rejected('组件引用缺失')

    def test_unsupported_versions_duplicates_and_evidence(self):
        self.doc['schema_version'] = True
        self.rejected('schema_version')
        self.doc['schema_version'] = 1
        self.doc['records']['evaluations'][0]['run_id'] = 'other'
        self.rejected('运行不存在')
        self.doc['records']['runs'][0]['seed'] = 44
        self.rejected('seed 不符')
        self.plan['arms'][1]['arm_id'] = 'base'
        self.rejected('arm_id 重复')
        self.index.write_text('{"test": true, "test": true}', 'utf-8')
        self.assertIn('重复键', self.cli(self.root, 2)['error'])

    def test_nested_config_and_parameter_provenance(self):
        config = self.root / 'config.json'
        contents = json.loads(config.read_text('utf-8'))
        contents['weights']['standard'] = [1]
        config.write_text(json.dumps(contents), 'utf-8')
        self.rejected('损失权重')
        contents['weights']['standard'] = [1, 2]
        contents['groups'][1]['selector'] = 'blocks'
        config.write_text(json.dumps(contents), 'utf-8')
        self.rejected('规则为空或重复')

    def test_raw_config_with_anchor_and_prior_resolution(self):
        raw = b'name: &name other\ncopy: *name\n'
        (self.root / 'train.yaml').write_bytes(raw)
        profile = self.doc['profiles'][0]
        profile.pop('bindings')
        profile['config'] = 'train.yaml'
        arm = self.plan['arms'][0]
        arm.update(resolved='summary.json', cli_overrides=['--lr', '0.1'])
        other = self.plan['arms'][1]
        other['cli_overrides'] = arm['cli_overrides']
        evidence = dict(config_sha256=hashlib.sha256(raw).hexdigest(), cli_overrides=arm['cli_overrides'],
                        experiment_id='loss_test', revision=1, arm_id='base', resolver='demo-v1', values={'lr': 0.1})
        (self.root / 'summary.json').write_text(json.dumps(evidence), 'utf-8')
        self.save()
        self.assertNotIn('--lr', json.dumps(self.cli(self.root)))
        arm['cli_overrides'] = []
        self.rejected('解析摘要')
        arm['cli_overrides'] = other['cli_overrides']
        (self.root / 'train.yaml').write_bytes(raw + b'\n')
        self.rejected('解析摘要')

    def test_paths_content_limits_and_links(self):
        for path in ('missing.json', '../other.json', '.local/file.json', '/outside.json', 'E:/path.json',
                     'data.npy', 'file.ckpt', 'NUL.json', 'no\\backslash.json'):
            self.doc['profiles'][0]['config'] = path
            self.rejected('profiles.default')
        large = self.root / 'large.json'
        large.write_bytes(b' ' * (standard.LIMIT + 1))
        self.doc['profiles'][0]['config'] = 'large.json'
        self.rejected('256 KiB')
        (self.root / 'copy.json').hardlink_to(self.root / 'config.json')
        self.doc['profiles'][0]['config'] = 'copy.json'
        self.rejected('链接')

    def test_output_and_alias_collisions(self):
        self.doc['components'][3]['terms'][0]['output'] = 'unbound'
        self.rejected('模型未声明的输出')
        self.doc['components'][2]['slots'][0]['shared_paths'] = ['blocks.1']
        self.rejected('共享别名冲突')
