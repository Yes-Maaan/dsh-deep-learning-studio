"""Untrained ConvLSTM on synthetic normalized fields. No forecast skill implied."""

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.gates = nn.Conv2d(channels + hidden, 4 * hidden, 3, padding=1)

    def forward(self, field, state):
        h, c = state
        gates = self.gates(torch.cat((field, h), dim=1))
        i, f, g, o = gates.chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * c.tanh(), c


class OutputCheck(nn.Module):
    """Inject a single nonfinite value at the second lead for replay tests."""

    def __init__(self, fault):
        super().__init__()
        self.fault = fault

    def forward(self, field, step):
        if self.fault and step == 2:
            mask = torch.arange(4 * 8 * 12).reshape(1, 4, 8, 12) == 0
            return field.masked_fill(mask, float('nan'))
        return field


class Forecast(nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.cell = ConvLSTMCell(4, 8)
        self.readout = nn.Conv2d(8, 4, 1)
        self.check = OutputCheck(fault)

    def forward(self, history):
        # Fold variable and pressure dimensions into four convolution channels.
        fields = history.flatten(2, 3)
        zeros = torch.zeros_like(fields[:, 0]).repeat(1, 2, 1, 1)
        state = (zeros, zeros)
        for t in range(3):
            state = self.cell(fields[:, t], state)
        first = self.check(self.readout(state[0]), step=1)
        state = self.cell(first, state)
        second = self.check(self.readout(state[0]), step=2)
        return torch.stack((first, second), dim=1).unflatten(2, (2, 2))


def build_model(config):
    return Forecast(config.get('fault', False)).eval()


def build_input(config):
    # Separate time, variable, pressure, row and column effects for axis checks.
    t = torch.arange(3).reshape(1, 3, 1, 1, 1, 1)
    v = torch.arange(2).reshape(1, 1, 2, 1, 1, 1)
    p = torch.arange(2).reshape(1, 1, 1, 2, 1, 1)
    y = torch.linspace(-1, 1, 8).reshape(1, 1, 1, 1, 8, 1)
    x = torch.linspace(-1, 1, 12).reshape(1, 1, 1, 1, 1, 12)
    history = (x + y * (1 + v) + 0.3 * t - 0.5 * p).sin()
    return {"args": [history], "kwargs": {}}
