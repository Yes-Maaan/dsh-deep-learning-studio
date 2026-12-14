"""One synthetic text sequence with a variable valid length and padding."""

import torch
from torch import nn


class TextClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 6, padding_idx=0)
        self.classifier = nn.Linear(6, 2)

    def forward(self, tokens, *, mask):
        features = self.embedding(tokens).masked_fill(~mask.unsqueeze(-1), 0)
        pooled = features.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.classifier(pooled)


def build_model(config):
    return TextClassifier().eval()


def build_input(config):
    length = config.get('length', 3)
    if not 0 <= length <= 5:
        raise ValueError('length must be between 0 and 5')
    tokens = torch.tensor([[2, 4, 1, 7, 3]])
    mask = torch.arange(5).unsqueeze(0) < length
    return {"args": [tokens.masked_fill(~mask, 0)], "kwargs": {"mask": mask}}
