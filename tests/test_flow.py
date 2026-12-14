"""Source-only tests. The fixtures are parsed in memory, never imported."""
from pathlib import Path
import sys
import textwrap
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plugin/python'))
import studio_static as static


class FlowTests(unittest.TestCase):
    def analyze(self, source):
        raw = ('from torch import nn\n' + textwrap.dedent(source)).encode()
        with patch.object(static, 'sources', return_value=[('unit.py', raw)]):
            project = static.Project(Path('.'))
        model, = [m for m in project.candidates() if m['name'] == 'Net']
        graph = static.Graph(project).build(model)
        nodes = graph['nodes']
        self.nodes = {item['path']: item for item in nodes}
        self.root = nodes[0]
        self.edges = {}
        for edge in graph['edges']:
            a, b = nodes[edge['from'] - 1], nodes[edge['to'] - 1]
            self.assertEqual(a['parent'], b['parent'])
            self.assertNotEqual(a['id'], b['id'])
            self.edges[a['path'], b['path']] = edge.get('conditional', False)
        return graph['warnings']

    def ports(self, path, field):
        return {(i, self.by_id[key]) for i, key in self.nodes[path].get(field, [])}

    @property
    def by_id(self):
        return {node['id']: path for path, node in self.nodes.items()}

    def test_paired_streams_and_optional_output(self):
        self.analyze('''
            class Fuse(nn.Module):
                def __init__(self):
                    self.gate = nn.Linear(3, 6)
                    self.mix = nn.ReLU()
                def forward(self, h, z):
                    a, b = self.gate(z).chunk(2, dim=-1)
                    return h + self.mix(h * a + b)
            class Net(nn.Module):
                def __init__(self):
                    self.image = nn.ReLU()
                    self.token = nn.Linear(3, 3)
                    self.cells = nn.ModuleList(Fuse() for _ in range(3))
                    self.pool = nn.ReLU()
                    self.extra = nn.Sigmoid()
                def forward(self, raw, steps, *, explain=True):
                    n, c = raw.shape
                    if n:
                        if c == 0:
                            raise ValueError()
                    elif n < 0:
                        raise RuntimeError()
                    h, z = (self.image(raw),
                            self.token(steps))
                    for i, cell in enumerate(self.cells):
                        h = cell(h, z)
                    out = self.pool(h)
                    return out, self.extra(out) if explain else None
        ''')
        self.assertEqual(self.ports('', 'inRefs'), {(0, 'image'), (1, 'token')})
        self.assertEqual(self.ports('cells', 'inRefs'), {(0, 'cells.0'), (1, 'cells.0'), (1, 'cells.1'), (1, 'cells.2')})
        self.assertEqual(self.ports('cells', 'outRefs'), {(0, 'cells.2')})
        self.assertEqual(self.ports('', 'outRefs'), {(0, 'pool'), (1, 'extra')})
        self.assertEqual(self.ports('', 'conditionalOutRefs'), {(1, 'extra')})
        self.assertEqual(self.nodes['cells']['inputs'], ['h', 'z'])
        self.assertIsNone(self.nodes['extra']['site'])
        self.assertTrue(self.nodes['extra']['conditionalSite']['line'])
        self.assertTrue(self.nodes['extra']['conditional'])
        self.assertEqual(self.edges, {('image', 'cells'): False, ('token', 'cells'): False,
                                     ('cells.0', 'cells.1'): False, ('cells.1', 'cells.2'): False,
                                     ('cells', 'pool'): False, ('pool', 'extra'): True,
                                     **{(f'cells.{i}.gate', f'cells.{i}.mix'): False for i in range(3)}})

    def test_local_helper_tuple_residual_and_early_return(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.left = nn.Identity()
                    self.right = nn.Identity()
                    self.join = nn.ReLU()
                    self.small = nn.Tanh()
                    self.large = nn.Sigmoid()
                def forward(self, source, skip, fast):
                    def split(x, y):
                        return self.left(x), self.right(y)
                    a, b = split(source, y=skip)
                    if fast:
                        return self.small(a)
                    a += b
                    return self.large(self.join(a))
        ''')
        self.assertEqual(self.ports('', 'inRefs'), {(0, 'left'), (1, 'right')})
        self.assertEqual(self.edges, {('left', 'small'): True, ('left', 'join'): True,
                                     ('right', 'join'): True, ('join', 'large'): True})
        self.assertEqual(self.ports('', 'conditionalOutRefs'), {(0, 'small'), (0, 'large')})

    def test_branch_merges_do_not_leak_state(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.a = nn.Identity()
                    self.b = nn.Identity()
                    self.c = nn.Identity()
                def forward(self, x, flag):
                    t = self.a(x)
                    if flag:
                        t = self.b(t)
                    return self.c(t)
        ''')
        self.assertEqual(self.edges, {('a', 'b'): True, ('a', 'c'): True, ('b', 'c'): True})
        self.assertTrue(self.nodes['c']['site'])
        self.assertFalse(self.ports('', 'conditionalOutRefs'))

    def test_weight_usage_in_free_function_is_not_a_module_call(self):
        self.analyze('''
            from torch.nn import functional as F
            def project(x, w, w2):
                n = x.size(0)
                mask = x.new_zeros((n,))
                return F.linear(weight=w2, input=F.linear(x, w).view(n, -1) + mask)
            class Net(nn.Module):
                def __init__(self):
                    self.first = nn.Linear(2, 2)
                    self.second = nn.Linear(2, 2)
                def run(self, x):
                    return project(x, self.first.weight, self.second.weight)
                def forward(self, x):
                    return self.run(x)
        ''')
        self.assertEqual(self.edges, {('first', 'second'): False})
        self.assertTrue(self.nodes['first']['functionalSite'])
        self.assertIsNone(self.nodes['first']['site'])
        self.assertEqual(self.ports('', 'inRefs'), {(0, 'first')})
        self.assertEqual(self.ports('', 'outRefs'), {(0, 'second')})

    def test_module_passed_to_local_function_and_statically_disabled_branch(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.do_skip = False
                    self.extract = nn.Identity()
                    self.skip = nn.Identity()
                    self.reduce = nn.ReLU()
                def forward(self, x):
                    def transform(fn, h):
                        return fn(h)
                    if self.do_skip:
                        return self.skip(x)
                    return self.reduce(transform(self.extract, x))
        ''')
        self.assertEqual(self.edges, {('extract', 'reduce'): False})
        self.assertEqual(self.ports('', 'inRefs'), {(0, 'extract')})
        self.assertEqual(self.ports('', 'outRefs'), {(0, 'reduce')})
        self.assertFalse(self.nodes['skip'].get('conditionalSite'))
        self.assertIsNone(self.nodes['skip']['site'])

    def test_inherited_call_is_conditional_and_uses_parent_location(self):
        self.analyze('''
            class Base(nn.Module):
                def __init__(self):
                    self.map = nn.ReLU()
                    self.clip = nn.Tanh()
                def forward(self, h):
                    return self.clip(self.map(h))
            class Net(Base):
                def forward(self, x, flag):
                    if flag:
                        return super().forward(x)
                    return x
        ''')
        self.assertEqual(self.edges, {('map', 'clip'): True})
        self.assertEqual(self.nodes['map']['conditionalSite']['line'], 8)
        self.assertEqual(self.ports('', 'conditionalInRefs'), {(0, 'map')})
        self.assertEqual(self.ports('', 'conditionalOutRefs'), {(0, 'clip')})

    def test_indexed_recurrent_stack_and_nested_calls(self):
        self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.pipe = nn.ModuleList([nn.Tanh(), nn.Sigmoid()])
                    self.final = nn.Identity()
                def forward(self, data):
                    for i in range(len(self.pipe)):
                        data = self.pipe[i](data)
                    return self.final(data.reshape(-1))
        ''')
        self.assertEqual(self.edges, {('pipe.0', 'pipe.1'): False, ('pipe', 'final'): False})
        self.assertEqual(self.ports('pipe', 'outRefs'), {(0, 'pipe.1')})

    def test_recursion_unknown_iteration_and_huge_range_are_bounded(self):
        self.assertTrue(self.analyze('''
            class Net(nn.Module):
                def __init__(self):
                    self.unused = nn.Identity()
                def forward(self, x):
                    def recurse(y):
                        return recurse(y)
                    for k in unknown(x):
                        x = self.unused(x)
                    return recurse(x)
        '''))
        self.assertIsNone(self.nodes['unused']['site'])
        self.assertFalse(self.edges)
        self.assertTrue(self.analyze('''
            class Net(nn.Module):
                def forward(self, x):
                    for i in range(1000000000):
                        pass
                    return x
        '''))


if __name__ == '__main__':
    unittest.main()
