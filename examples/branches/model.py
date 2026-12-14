"""Two calls to a shared projection, followed by an input-dependent branch."""

import torch
from torch import nn


class Merge(nn.Module):
    def forward(self, left, right, residual):
        return torch.cat((left, right), dim=-1) + residual


class Scale(nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.fault = fault

    def forward(self, values):
        return values * (float('nan') if self.fault else 0.5)


class Branches(nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.left = nn.Linear(4, 2)
        self.right = self.left
        self.merge = Merge()
        self.positive = nn.ReLU()
        self.negative = nn.Tanh()
        self.scale = Scale(fault)

    def forward(self, x):
        left = self.left(x)
        right = self.right(-x)
        combined = self.merge(left, right, x)
        if x.sum() > 0:
            return self.scale(self.positive(combined))
        return self.scale(self.negative(combined))


def build_model(config):
    return Branches(config.get('fault', False)).eval()


def build_input(config):
    x = torch.tensor([[1., 2., 3., 4.]])
    return {"args": [-x if config.get('negative') else x], "kwargs": {}}
