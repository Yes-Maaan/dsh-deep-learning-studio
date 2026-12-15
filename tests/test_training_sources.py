"""Static training-source CLI tests. No framework, model or config imports."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'plugin/python/studio_training.py'
PREFIX = b'DLSTUDIO_TRAINING_V1 '


class TrainingSources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, file, text):
        path = self.root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        return path

    def scan(self, targets=(), *, root=None, partial=False, error=False):
        root = root or self.root
        token = base64.urlsafe_b64encode(json.dumps(targets).encode()).rstrip(b'=').decode()
        proc = subprocess.run([sys.executable, '-I', '-B', '-S', str(SCRIPT), '--project', str(root), '--targets', token],
                              cwd=self.root, capture_output=True, timeout=12)
        self.assertEqual(proc.returncode, int(error), proc.stderr)
        self.assertEqual(proc.stderr, b'')
        self.assertLessEqual(len(proc.stdout), 256 << 10)
        line, = proc.stdout.splitlines()
        self.assertTrue(line.startswith(PREFIX))
        self.assertNotIn(b'secret', line.lower())
        data = json.loads(line[len(PREFIX):])
        self.assertEqual(data['partial'], partial or error, data)
        self.assertLessEqual(len(data['sites']), 96)
        for row in data['sites']:
            self.assertEqual(set(row)-{'formula'}, {'kind', 'role', 'name', 'file', 'line', 'sha256', 'details'})
            if 'formula' in row:
                self.assertEqual(row['kind'], 'loss')
                self.assertGreaterEqual(row['formula']['line'], row['line'])
            self.assertEqual(hashlib.sha256((root / row['file']).read_bytes()).hexdigest(), row['sha256'])
            self.assertLessEqual(len(row['details']), 12)
            for detail in row['details']:
                self.assertTrue(all(type(detail[k]) is str for k in ('label', 'value')))
        return data['sites']

    def test_weighted_return_and_conditional_update_with_three_inputs(self):
        self.write('objective.py', '''class CompositeLoss:
    def forward(self, pred, logits, target):
        if self.metric is not None:
            def transform(x): return x.flatten()
        robust = smooth(pred, target)
        balanced = weighted(pred, target)
        structure = similarity_loss(pred, target)
        focal = classify(logits, target)
        dice = overlap(logits, target)
        terms = dict(robust=robust, balanced_l1=balanced, ssim=structure, focal=focal, dice=dice)
        total = robust + .2 * balanced + structure * .05 + .1 * focal + .1 * dice
        if self.metric is not None:
            terms['lpips'] = self.metric(transform(pred), transform(target))
            total = total + .1 * terms['lpips']
        return total, terms
''')
        self.write('test_model.py', '''from objective import CompositeLoss
CompositeLoss()(pred, logits, target)
''')
        rows = [r for r in self.scan() if r['name'] == 'CompositeLoss']
        formula = next(r['formula'] for r in rows if r['role'] == 'definition')
        self.assertEqual(formula['line'], 11)
        self.assertEqual(formula['kind'], 'sum')
        self.assertEqual([(v['name'], v['weight'], v['optional']) for v in formula['terms']], [
            ('robust', 1, False), ('balanced_l1', .2, False), ('ssim', .05, False),
            ('focal', .1, False), ('dice', .1, False), ('lpips', .1, True)])
        call = next(r for r in rows if r['role'] == 'call')
        self.assertEqual({d['label']: d['value'] for d in call['details']}, {'输出': 'pred', '目标': 'target'})
        self.assertNotIn('formula', call)

    def test_unverified_totals_are_not_shown_and_optional_update_remains_optional(self):
        for stmt in ['total += weight * aux', 'total *= 2', 'total = total + unknown', 'total = -total',
                     'total.add_(aux)', 'if enabled: return aux', 'if enabled: total = aux',
                     'if enabled: total += aux\\n    else: total += other', 'total += 0.5 * secret']:
            self.write('objective.py', 'def weighted_loss(pred, y):\n    base = f(pred)\n    aux = f(y)\n'
                       '    other = g(y)\n    secret = g(pred)\n    total = base + .5 * other\n    '
                       + stmt.replace('\\n', '\n') + '\n    return total\n')
            with self.subTest(stmt=stmt):
                self.assertNotIn('formula', self.scan()[0])
        self.write('objective.py', 'def weighted_loss(pred, y):\n    base = f(pred)\n    aux = f(y)\n'
                   '    total = base\n    if enabled: total += .375 * aux\n    return total\n')
        formula = self.scan()[0]['formula']
        self.assertEqual(formula['terms'][1], dict(name='aux', weight=.375, optional=True))

    def test_standard_loss_requires_known_import_and_reduction(self):
        self.write('entry.py', '''from torch import nn as n
from torch.nn import functional as F
m = n.MSELoss()
v = n.L1Loss(reduction='sum')
b = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
a = F.mse_loss(pred, target, reduction=mode)
c = F.cross_entropy(pred, target, weight=w)
d = n.CrossEntropyLoss(label_smoothing=.2)
e = n.MSELoss(**params)
f = n.BCELoss()
g = F.cross_entropy(pred, target)
''')
        formulas = [r['formula'] for r in self.scan() if 'formula' in r]
        self.assertEqual([(r['line'], r['kind'], r['reduction']) for r in formulas], [
            (3, 'mse', 'mean'), (4, 'mae', 'sum'), (5, 'logits', 'none'), (10, 'bce', 'mean'), (11, 'ce', 'mean')])

    def test_aliases_groups_loss_and_step(self):
        self.write('train.py', '''from torch import nn as n, optim as op
from torch.nn.functional import cross_entropy as ce
from torch.optim.lr_scheduler import StepLR as Decay
class MyLoss(n.Module):
    def __init__(self): self.primary = n.L1Loss(reduction='sum')
    def forward(self, x, y): return self.primary(x, y) + ce(x, y, reduction='mean')
def train():
    criterion = MyLoss()
    groups = [{'params': a, 'lr': .01}, dict(params=b, weight_decay=1e-5)]
    opt = op.AdamW(groups, lr=.002, betas=(.9,.98))
    schedule = Decay(opt, 3, gamma=.1)
    for epoch in range(10):
        for batch in loader:
            score = criterion(pred, truth)
            opt.step()
        schedule.step()
''')
        rows = self.scan()
        results = {(r['name'], r['role']): {p['label']: p['value'] for p in r['details']} for r in rows}
        self.assertEqual(results['MyLoss', 'call'], {'输出': 'pred', '目标': 'truth'})
        self.assertEqual(results['torch.nn.L1Loss', 'construct']['reduction'], 'sum')
        self.assertIn(('torch.nn.L1Loss', 'call'), results)
        self.assertEqual(results['torch.nn.functional.cross_entropy', 'call']['reduction'], 'mean')
        self.assertEqual(results['torch.optim.AdamW', 'construct']['组 1 lr'], '0.01')
        self.assertEqual(results['torch.optim.AdamW', 'construct']['参数组'], '2')
        self.assertEqual(results['torch.optim.AdamW', 'call']['所在循环'], 'batch')
        self.assertEqual(results['torch.optim.lr_scheduler.StepLR', 'construct']['step_size'], '3')
        self.assertEqual(results['torch.optim.lr_scheduler.StepLR', 'call']['所在循环'], 'epoch')

    def test_targets_and_qualified_names(self):
        self.write('pkg/impl.py', 'class Formula:\n    def measure(x,y): return x-y\n')
        self.write('other.py', 'class Formula:\n    def measure(x,y): return x+y\n')
        self.write('pkg/train.py', 'from .impl import Formula as Alias\nAlias.measure(x,y)\n')
        ref = dict(kind='loss', file='pkg/impl.py', symbol='Formula.measure')
        self.assertEqual(self.scan(), [])
        rows = self.scan([ref, ref])
        self.assertEqual([(s['file'], s['line'], s['name'], s['role']) for s in rows], [
            ('pkg/impl.py', 2, 'Formula.measure', 'definition'), ('pkg/train.py', 2, 'Formula.measure', 'call')])
        self.assertEqual(self.scan([dict(ref, file='missing.py')], partial=True), [])
        self.assertEqual(self.scan([ref, dict(ref, kind='scheduler')], partial=True), [])
        for invalid in ([dict(ref, file='../impl.py')], [ref] * 33, [dict(ref, symbol='load()')]):
            self.assertEqual(self.scan(invalid, error=True), [])

    def test_no_import_no_literals_no_private_identifiers(self):
        self.write('train.py', '''from pathlib import Path
Path('marker').touch()
import torch.nn.functional as F
def custom_loss(x, y): return F.mse_loss(x, y, reduction='SECRET_VALUE', weight=secret_key)
class SecretLoss: pass
score = custom_loss(secret_target, '/secret/sample.pt')
''')
        self.write('secrets.py', 'class DangerLoss: pass')
        before = set(self.root.iterdir())
        rows = self.scan()
        self.assertEqual(len(rows), 3)
        self.assertFalse(rows[-1]['details'])
        self.assertEqual(set(self.root.iterdir()), before)

    def test_branches_and_non_training_methods(self):
        self.write('train.py', '''from torch.optim import SGD, Adam as A
from diffusers import DDPMScheduler
if use_sgd: opt = SGD(params, 0.01)
else: opt = A(params)
opt.step()
scheduler = DDPMScheduler()
scheduler.step(noise, t, x)
model.step()
model.loss(x, y)
''')
        self.assertEqual([(s['name'], s['role']) for s in self.scan()],
                         [('torch.optim.SGD', 'construct'), ('torch.optim.Adam', 'construct')])

    def test_explicit_training_parameters_and_alias_shadowing(self):
        self.write('train.py', '''import torch.optim as optim
from torch.nn import MSELoss as Metric
def train(criterion, optimizer, lr_scheduler):
    criterion(pred, labels)
    optimizer.step()
    lr_scheduler.step()
def inference(optim, Metric, scheduler):
    optim.Adam(x)
    Metric(x)
    scheduler.step(x, t, model)
''')
        self.assertEqual([s['name'] for s in self.scan()], ['criterion', 'optimizer', 'lr_scheduler'])

    def test_ignored_sources_and_budgets(self):
        text = 'class HiddenLoss: pass\n'
        for folder in ('data', 'vendor', '.hidden', 'runs', 'node_modules', 'weights'):
            self.write(folder + '/ignored.py', text)
        os.link(self.write('linked.py', text), self.root / 'duplicate.py')
        self.write('big.py', text + '#' * (1 << 20))
        self.write('broken.py', 'invalid SECRET_VALUE')
        self.assertEqual(self.scan([dict(kind='loss', file='vendor/ignored.py', symbol='HiddenLoss')], partial=True), [])
        self.write('many.py', 'import torch\n' + 'torch.optim.SGD(params, lr=0.1)\n' * 120)
        self.assertEqual(len(self.scan(partial=True)), 96)

    def test_migration_fixture_without_targets(self):
        rows = self.scan(root=ROOT / 'plugin/skills/algorithm-development/examples/migration')
        self.assertTrue({('Objective', 'construct'), ('Objective', 'definition'), ('torch.optim.SGD', 'construct')}
                        <= {(r['name'], r['role']) for r in rows if r['file'] == 'legacy.py'})


if __name__ == '__main__':
    unittest.main()
