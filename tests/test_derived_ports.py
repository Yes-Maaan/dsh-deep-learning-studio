"""Syntax-only fixtures. Run with python -I -B -S tests/test_derived_ports.py."""
from pathlib import Path
import sys
import json
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plugin/python'))
import studio_static as static


SOURCE = '''
from torch import nn
import torch.nn.functional as ops
import torch
raise RuntimeError('never import')

class Pair(nn.Module):
    def forward(self, left, right, hint):
        left = left + hint
        right = right + self.unknown(hint)
        return left, right

class Embed(nn.Module):
    def forward(self, data, rows, cols, span):
        n, d, h, w = data.shape
        result = data.reshape(n*(h//span)*(w//span), span*span, d)
        return result

class Tail(nn.Module):
    def forward(self, tiles, feature, height, width, factor, mask=None):
        return tiles

class Net(nn.Module):
    def __init__(self, block=3, width=7):
        super().__init__()
        self.k = int(block)
        self.d = width
        self.proj = nn.Linear(block*block*2, width)
        self.ref = nn.Linear(block*block*2, width)
        self.layers = nn.ModuleList([Pair() for i in range(3)])
        self.emb = Embed()
        self.tail = nn.ModuleList([Tail() for i in range(2)])

    def adjust(self, y):
        a,b = y.shape[-2:]
        dh = (self.k - a % self.k) % self.k
        dw = (self.k - b % self.k) % self.k
        if dh > 0 or dw > 0:
            y = ops.pad(y, (0,dw,0,dh), mode='replicate')
        return y,dh,dw

    def other(self, z, image, dh, dw):
        n,_,a,b = image.shape
        if z is None:
            z = torch.zeros(n, 2, a-dh, b-dw)
        else:
            if isinstance(z, dict) and 'data' in z:
                z = z['data']
            elif torch.is_tensor(z):
                pass
            else:
                z = self.convert(z)
        if dh > 0 or dw > 0:
            z = ops.pad(z, (0,dw,0,dh))
        return z

    def forward(self, time, data, aux=None):
        data = data.permute(0,3,1,2).contiguous()
        n,_,_,_ = data.shape
        data,dh,dw = self.adjust(data)
        aux = self.other(aux,data,dh,dw)
        _,_,a,b = data.shape
        count = (a//self.k) * (b//self.k)
        one = self.proj(ops.unfold(data, kernel_size=self.k, stride=self.k).transpose(1,2))
        two = self.ref(ops.unfold(aux, kernel_size=self.k, stride=self.k).transpose(1,2))
        bias = time.view(n,1,self.d)
        cond = torch.nn.functional.silu(bias + bias)
        for f in self.layers:
            one,two = f(right=two, hint=cond, left=one)
        patch = ops.silu(one+bias).view(n*count,self.d)
        encoded = self.emb(data, cols=b, rows=a, span=self.k)
        for f in self.tail:
            encoded = f(encoded, patch, a, b, self.k, None)
        return encoded
'''


def graph(source):
    with patch.object(static, 'sources', return_value=[('unit.py', source.encode())]):
        project = static.Project(Path('.'))
    model, = [m for m in project.candidates() if m['name'] == 'Net']
    return static.Graph(project).build(model)


def analyze(source=SOURCE):
    return {node['path']: node.get('derivedPorts', {}) for node in graph(source)['nodes']}


class DerivedTests(unittest.TestCase):
    def test_no_topology_change_or_expansion_bomb(self):
        with patch.object(static, 'derive_ports'):
            baseline = graph(SOURCE)
        actual = graph(SOURCE)
        for result in (baseline, actual):
            for node in result['nodes']:
                node.pop('derivedPorts', None)
        self.assertEqual(baseline, actual)
        large = SOURCE.replace('return encoded', 'n = n*n\n        '*32 + 'return encoded')
        self.assertNotIn('inputs', analyze(large)['emb'])

    def test_derived_ports_dropped_before_signature(self):
        result = graph(SOURCE)
        group = next(n for n in result['nodes'] if n['path'] == 'layers')
        edges = group.get('portEdges', []) + group['derivedPorts'].get('edges', [])
        for item in group['derivedPorts']['returns']:
            self.assertEqual(sum(e['from'] == item['from'] and e['to'] == group['id'] and
                                 e['fromPort'] == item['fromPort'] and e['toPort'] == item['index']
                                 for e in edges), 1)
        text = static.encode(result, 2 * static.MIB)
        trimmed = json.loads(static.encode(result, len(text)-1))
        self.assertIn('signature', trimmed['nodes'][0])
        self.assertFalse(any('derivedPorts' in node for node in trimmed['nodes']))

    def test_inconsistent_unpack_does_not_create_returns(self):
        bad = SOURCE.replace('one,two = f(', 'one = f(')
        self.assertNotIn('returns', analyze(bad)['layers'])

    def test_reverse_or_second_only_consumer_uses_the_correct_slot(self):
        for expr, expected in [('two', [(1, 0)]), ('two, one', [(1, 0), (0, 1)])]:
            root = graph(SOURCE.split('        patch = ops.silu')[0]+'        return '+expr+'\n')
            group = next(n for n in root['nodes'] if n['path'] == 'layers')
            edges = group['portEdges'] + group['derivedPorts'].get('edges', [])
            self.assertEqual(sorted((e['fromPort'], e['toPort']) for e in edges if e['to'] == group['id']),
                             [(0, 0), (1, 1)])
            self.assertEqual([(e['fromPort'], e['toPort']) for e in root['nodes'][0]['portEdges']
                              if e['from'] == group['id']], expected)

    def test_formulas(self):
        nodes = analyze()
        n, a, b, d = (['axis',1,i] for i in range(4))
        rows, cols = ['ceil',a,3], ['ceil',b,3]
        h, w = ['mul',rows,3], ['mul',cols,3]
        count = ['mul', rows, cols]
        self.assertEqual(nodes['emb']['inputs'], [
            dict(index=0,name='data',shape=[n,d,h,w]), dict(index=1,name='rows',value=h),
            dict(index=2,name='cols',value=w), dict(index=3,name='span',value=3)])
        self.assertEqual(nodes['tail']['inputs'][1:5], [
            dict(index=1,name='feature',shape=[['mul',n,count],7]), dict(index=2,name='height',value=h),
            dict(index=3,name='width',value=w), dict(index=4,name='factor',value=3)])
        self.assertEqual(nodes['tail']['inputs'], nodes['tail.1']['inputs'])
        self.assertEqual(nodes['layers']['inputs'][2], dict(index=2,name='hint',shape=[n,1,7]))
        self.assertEqual(nodes['layers']['inputs'][1]['shape'][0], ['ifNone',2,n,['axis',2,0]])
        self.assertEqual(nodes['layers']['outputs'], [dict(index=0,name='left',shape=[n,count,7],residualInput=0),
                                                     dict(index=1,name='right',residualInput=1)])
        self.assertNotIn('shape', nodes['layers.1']['inputs'][1])
        self.assertEqual(nodes['layers']['returns'], [{'from':7,'fromPort':0,'index':0}, {'from':7,'fromPort':1,'index':1}])
        self.assertNotIn('returns', nodes['tail'])

    def test_wrong_guard_or_padding_return(self):
        for bad in (SOURCE.replace('or dw > 0', 'and dw > 0'),
                    SOURCE.replace('return y,dh,dw', 'return self.transform(y),dh,dw')):
            inputs = analyze(bad)['emb'].get('inputs', [])
            self.assertFalse(any('shape' in p or 'value' in p for p in inputs[:2]))

    def test_normalized_projection(self):
        source = SOURCE.replace('class Pair', '''
class Scale(nn.Module):
    def __init__(self, features, epsilon=1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(features))
        self.eps = epsilon
    def forward(self, data):
        dtype = data.dtype
        data = data.to(torch.float32)
        square = data.pow(2).mean(-1, keepdim=True)
        data = data * torch.rsqrt(square + self.eps)
        return self.scale * data.to(dtype)

class Projection(nn.Module):
    def __init__(self, d, out, normalizer=None):
        super().__init__()
        self.map = nn.Linear(d, out)
        self.scale = normalizer(out) if normalizer else nn.Identity()
    def forward(self, x):
        x = self.map(x)
        x = self.scale(x)
        return x

class Pair''').replace('self.ref = nn.Linear(block*block*2, width)', 'self.ref = Projection(block*block*2, width, normalizer=Scale)')
        nodes = analyze(source)
        shape = nodes['ref.map']['outputs'][0]['shape']
        self.assertEqual(nodes['ref']['outputs'][0]['shape'], shape)
        self.assertEqual(nodes['layers']['inputs'][1]['shape'], shape)
        self.assertEqual(shape[0], ['ifNone',2,['axis',1,0],['axis',2,0]])
        bad = analyze(source.replace('keepdim=True','keepdim=False'))
        self.assertNotIn('shape', bad['layers']['inputs'][1])

    def test_non_size_integer(self):
        tail = analyze(SOURCE.replace('self.k, None)', 'self.k, 49)'))['tail']
        self.assertNotIn('value', tail['inputs'][5])

    def test_omitted_and_unknown_arguments_are_distinct(self):
        source = '''
from torch import nn
class Combine(nn.Module):
    def forward(self, features, extra=None, *, logging=False, passes=93721): return features
class Net(nn.Module):
    def __init__(self): self.mix = Combine()
    def forward(self, x):
        return self.mix(x)
'''
        defaults = analyze(source)['mix']['inputs']
        self.assertTrue(defaults[1]['isNone'])
        self.assertEqual(defaults[2]['control'], 'bool')
        self.assertEqual(defaults[3]['control'], 'scalar')
        self.assertNotIn('93721', json.dumps(defaults))
        explicit = analyze(source.replace('self.mix(x)', 'self.mix(x, unknown(x), logging=x)'))['mix']['inputs']
        self.assertNotIn('isNone', explicit[1])
        self.assertNotIn('control', explicit[2])

    def test_shared_argument_changes_role(self):
        source = '''
from torch import nn
class Pair(nn.Module):
    def forward(self, first, gate, mask=None, *, scale=1): return first
class Net(nn.Module):
    def __init__(self): self.combine = Pair()
    def forward(self, x):
        y = self.combine(x, True, None)
        return self.combine(y, x, x)
'''
        args = analyze(source)['combine']['inputs']
        self.assertNotIn('control', args[1])
        self.assertNotIn('isNone', args[2])
        self.assertNotIn('value', args[2])
        self.assertEqual(args[3]['control'], 'scalar')

    def test_direct_axes_and_explicit_controls(self):
        node = analyze('''
from torch import nn
class Layer(nn.Module):
    def forward(self, x, height, width, patch_size, mask, is_causal, seed): return x
class Net(nn.Module):
    def __init__(self): self.read = Layer()
    def forward(self, x):
        return self.read(x, x.shape[-2], x.size(-1), 4, None, False, 12345678)
''')['read']
        args = node['inputs']
        self.assertEqual([p['value'] for p in args[1:6]], [['axis', 0, -2], ['axis', 0, -1], 4, None, False])
        self.assertNotIn('value', args[6])

    def test_reused_and_conflicting(self):
        nodes = analyze(SOURCE.replace('return encoded', 'encoded = self.emb(data, b, a, self.k)\n        return encoded'))
        self.assertNotIn('value', nodes['emb']['inputs'][1])
        self.assertIn('shape', nodes['emb']['inputs'][0])

    def test_conflicting_return(self):
        nodes = analyze(SOURCE.replace('right = right + self.unknown(hint)', 'right = self.unknown(hint)'))
        self.assertEqual(nodes['layers']['outputs'][1], dict(index=1, name='right'))

    def test_plain_return_and_multiple_of_one(self):
        nodes = analyze(SOURCE.replace('block=3', 'block=1').replace('return left, right','return right, left'))
        self.assertEqual([p['name'] for p in nodes['layers']['outputs']], ['right','left'])
        self.assertEqual(nodes['layers']['outputs'][0]['residualInput'], 1)
        self.assertEqual(nodes['emb']['inputs'][1]['value'], ['axis',1,1])


if __name__ == '__main__':
    unittest.main()
