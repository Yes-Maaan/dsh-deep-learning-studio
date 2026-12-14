"""Three encoder layers and two causal decoder layers on synthetic features."""
import torch
from torch import nn

from examples.transformer.model import ResidualAdd, build_input as synthetic_input, feed_forward


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(8, 4, batch_first=True)
        self.add1 = ResidualAdd()
        self.norm1 = nn.LayerNorm(8)
        self.ffn = feed_forward()
        self.add2 = ResidualAdd()
        self.norm2 = nn.LayerNorm(8)

    def forward(self, x):
        context = self.self_attn(x, x, x, need_weights=False)[0]
        x = self.norm1(self.add1(x, context))
        return self.norm2(self.add2(x, self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mask', torch.ones(3, 3, dtype=torch.bool).triu(1))
        self.self_attn = nn.MultiheadAttention(8, 4, batch_first=True)
        self.add1 = ResidualAdd()
        self.norm1 = nn.LayerNorm(8)
        self.cross_attn = nn.MultiheadAttention(8, 4, batch_first=True)
        self.add2 = ResidualAdd()
        self.norm2 = nn.LayerNorm(8)
        self.ffn = feed_forward()
        self.add3 = ResidualAdd()
        self.norm3 = nn.LayerNorm(8)

    def forward(self, x, memory):
        context = self.self_attn(x, x, x, attn_mask=self.mask, need_weights=False)[0]
        x = self.norm1(self.add1(x, context))
        context = self.cross_attn(x, memory, memory, need_weights=False)[0]
        x = self.norm2(self.add2(x, context))
        return self.norm3(self.add3(x, self.ffn(x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(3))

    def forward(self, source):
        for layer in self.layers:
            source = layer(source)
        return source


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(2))

    def forward(self, target, memory):
        for layer in self.layers:
            target = layer(target, memory)
        return target


class StackedTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.projection = nn.Linear(8, 12)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, source, target):
        memory = self.encoder(source)
        decoded = self.decoder(target, memory)
        return self.softmax(self.projection(decoded))


def build_model(config):
    return StackedTransformer()


def build_input(config):
    return synthetic_input(config)
