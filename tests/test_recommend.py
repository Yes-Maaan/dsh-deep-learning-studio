import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plugin' / 'python'))
from studio_static import Graph, Project


MODEL = '''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as attend

class Pixels(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, 31)
    def forward(self, data):
        return self.proj(data.permute(0,2,3,1).contiguous())

class Mixer(nn.Module):
    def forward(self, query, allowed):
        return attend(query, query, query, attn_mask=allowed)

class Scene(nn.Module):
    """
    image: [B,999,H,W]
    clock: [B]
    aux: [B, 999, H, W]
    tag: [B, 999]
    """
    def __init__(self, channels=2, extra=3, features=5, encoder=None):
        super().__init__()
        self.width = int(extra)
        self.encoder = encoder
        self.pixels = Pixels(channels)
        self.labels = nn.Linear(features, 31)
        self.mix = Mixer()
    def border(self, z):
        if z.shape[2] % 2:
            z = F.pad(z, (0,1,0,1))
        return z, 1, 1
    def prepare(self, data, img, dh, dw):
        B, _, H, W = img.shape
        if data is None:
            data = torch.zeros(B, self.width, H-dh, W-dw)
        else:
            if isinstance(data, dict) and 'cached' in data:
                data = data['cached']
            elif torch.is_tensor(data):
                pass
            else:
                if self.encoder is None:
                    raise ValueError()
                data = self.encoder(data)
        return data
    def forward(self, image, clock, tag, aux=None, visible=None):
        image = image.permute(0, -1, 1, 2).contiguous()
        B, C, H, W = image.shape
        image, dh, dw = self.border(image)
        aux = self.prepare(aux, image, dh, dw)
        x = self.pixels(image)
        t = torch.sin(clock.view(-1)).view(B, 1, 1)
        y = self.labels(tag)
        return self.mix(x, visible) + t + y

def build():
    return Scene(11, 17, 7)
'''


def inputs(source):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'scene.py').write_text(source, encoding='utf-8')
        project = Project(root, only=['scene.py'])
        models = list(project.candidates())
        graph = Graph(project).build(next(m for m in models if m['name'] == 'build'))
        return {f['name']: f for f in graph['nodes'][0]['signature']['inputs']}


class TestRecommendations(unittest.TestCase):
    def test_folded_crop_and_layout(self):
        source = MODEL.split('        image, dh, dw = self.border(image)')[0] + '''
        tile = self.pixels(image)
        out = 13
        area = 16
        tile = tile.view(B, length, area, out)
        tile = tile.permute(0,3,2,1).contiguous()
        tile = tile.view(B, out * area, length)
        values = F.fold(tile, (hpad,wpad), kernel_size=4, stride=4)
        values = values[:, :, :H, :W]
        return values.permute(0,2,3,1).contiguous()

def build():
    return Scene(11, 17, 7)
'''
        for s, axes in [(source, ['B','H','W',13]),
                        (source.replace(':H, :W', ':W, :H'), ['B','W','H',13]),
                        (source.replace('F.fold(', 'other('), None)]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'model.py').write_text(s, encoding='utf-8')
                project = Project(root, only=['model.py'])
                m = next(m for m in project.candidates() if m['name'] == 'build')
                sig = Graph(project).build(m)['nodes'][0]['signature']
                self.assertEqual(sig.get('outputs', [{}])[0].get('recommendedShape'), axes)

    def test_constructor_and_layout_not_doc_literals(self):
        for channels, extra, features in [(11, 17, 7), (23, 9, 13)]:
            fields = inputs(MODEL.replace('11, 17, 7', f'{channels}, {extra}, {features}'))
            self.assertEqual(fields['image']['shape'], ['B', 'H', 'W', channels])
            self.assertEqual(fields['tag']['shape'], ['B', features])
            self.assertEqual(fields['aux']['recommendedShape'], ['B', extra, 'H', 'W'])
            self.assertIn('encoder', fields['aux']['recommendation'])
            self.assertEqual(fields['clock']['recommendedShape'], ['B'])
            self.assertEqual(fields['visible']['recommendedShape'], ['L', 'L'])
            self.assertIn('scaled_dot_product_attention', fields['visible']['recommendation'])
            for name in ('clock', 'visible', 'aux'):
                self.assertNotIn('shape', fields[name])
                self.assertEqual(fields[name]['kind'], 'tensor')
                self.assertEqual(fields[name]['recommendedDtype'], 'bool' if name == 'visible' else 'float32')
            for name in ('aux', 'visible'):
                self.assertIsNone(fields[name]['default'])
                self.assertTrue(fields[name]['optional'])

    def test_swapped_axes_and_constructed_encoder(self):
        fields = inputs(MODEL.replace('0, -1, 1, 2', '0, 2, 3, 1').replace('11, 17, 7', '11, 17, 7, nn.Identity()'))
        self.assertEqual(fields['image']['shape'], ['B', 'W', 11, 'H'])
        self.assertNotIn('会报错', fields['aux']['recommendation'])

    def test_no_inference_from_stale_docs_or_changed_data(self):
        fields = inputs(MODEL.replace('clock.view(-1)', 'clock.view(-1, 3)')
                       .replace('torch.is_tensor(data)', 'isinstance(data, list)')
                       .replace('attn_mask=allowed', 'attn_mask=None')
                       .replace('z = F.pad(z, (0,1,0,1))', 'z = z[:, :3]'))
        for name in ('clock', 'aux', 'visible'):
            self.assertNotIn('recommendedShape', fields[name])
        self.assertEqual(fields['image']['shape'], ['B', 'H', 'W', 'C'])

    def test_invalid_permutation_is_not_a_shape(self):
        field = inputs(MODEL.replace('0, -1, 1, 2', '0, 1, 1, 2'))['image']
        self.assertNotIn('shape', field)

    def test_shape_guard_after_permutation(self):
        source = MODEL.split('        image, dh, dw = self.border(image)')[0] + '''
        assert C == 19
        return image

def build():
    return Scene(11, 17, 7)
'''
        self.assertEqual(inputs(source)['image']['shape'], ['B', 'H', 'W', 19])

    def test_cross_attention_does_not_require_square_mask(self):
        fields = inputs(MODEL.replace('attend(query, query, query', 'attend(query, self.memory, self.memory'))
        self.assertEqual(fields['visible']['recommendedShape'], ['L', 'S'])

    def test_matching_views_after_common_split(self):
        source = MODEL.replace('return attend(query, query, query', '''q, k, v = query[0], query[1], query[2]
        q = q.view(B, -1, heads, width).transpose(1, 2)
        k = k.view(B, -1, heads, width).transpose(1, 2).contiguous()
        return attend(q, k, v''')
        self.assertEqual(inputs(source)['visible']['recommendedShape'], ['L', 'L'])
        changed = source.replace('k.view(B, -1', 'k.view(B, 7')
        self.assertEqual(inputs(changed)['visible']['recommendedShape'], ['L', 'S'])

    def test_padded_width_is_not_original_width(self):
        source = MODEL.replace('data.permute(0,2,3,1).contiguous()', 'data')
        self.assertEqual(inputs(source)['image']['shape'], ['B', 'H', 'W', 'C'])

    def test_explicit_shape_overrides_recommendation(self):
        source = MODEL.replace('t = torch.sin', 'assert clock.shape == (B, 1)\n        t = torch.sin')
        field = inputs(source)['clock']
        self.assertEqual(field['shape'], ['B', 1])
        self.assertNotIn('recommendedShape', field)


if __name__ == '__main__':
    unittest.main()
