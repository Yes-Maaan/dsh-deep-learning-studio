"""四维合成输入的两类分类器，输出未经归一化的分数。"""

import torch
from torch import nn


class StarterClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 8)
        self.activation = nn.ReLU()
        self.output = nn.Linear(8, 2)

    def forward(self, x):
        features = self.hidden(x)
        features = self.activation(features)
        return self.output(features)


def build_model(config):
    return StarterClassifier().eval()


def build_input(config):
    x = torch.tensor([[1., 2., 3., 4.]])
    return {"args": [x], "kwargs": {}}
