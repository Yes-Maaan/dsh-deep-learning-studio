"""One encoder and one causal decoder over synthetic sequence features."""
import torch
from torch import nn


class ResidualAdd(nn.Module):
    def forward(self, features, update):
        return features + update


def feed_forward():
    return nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.add1 = ResidualAdd()
        self.norm1 = nn.LayerNorm(8)
        self.ffn = feed_forward()
        self.add2 = ResidualAdd()
        self.norm2 = nn.LayerNorm(8)

    def forward(self, source):
        context = self.self_attn(source, source, source, need_weights=False)[0]
        x = self.norm1(self.add1(source, context))
        return self.norm2(self.add2(x, self.ffn(x)))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mask', torch.ones(3, 3, dtype=torch.bool).triu(1))
        self.self_attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.add1 = ResidualAdd()
        self.norm1 = nn.LayerNorm(8)
        self.cross_attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.add2 = ResidualAdd()
        self.norm2 = nn.LayerNorm(8)
        self.ffn = feed_forward()
        self.add3 = ResidualAdd()
        self.norm3 = nn.LayerNorm(8)

    def forward(self, target, memory):
        context = self.self_attn(target, target, target, attn_mask=self.mask, need_weights=False)[0]
        x = self.norm1(self.add1(target, context))
        context = self.cross_attn(x, memory, memory, need_weights=False)[0]
        x = self.norm2(self.add2(x, context))
        return self.norm3(self.add3(x, self.ffn(x)))


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.projection = nn.Linear(8, 12)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, source, target):
        memory = self.encoder(source)
        decoded = self.decoder(target, memory)
        logits = self.projection(decoded)
        return self.softmax(logits)


def build_model(config):
    return TinyTransformer()


def build_input(config):
    return (torch.randn(1, 5, 8), torch.randn(1, 3, 8)), {}
