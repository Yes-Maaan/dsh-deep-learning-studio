"""Synthetic RGB ramp for an untrained Torchvision ResNet-18."""

import torch
from torchvision.models import resnet18


def build_model(config):
    return resnet18(weights=None).eval()


def build_input(config):
    rgb = torch.linspace(-1, 1, 3 * 64 * 64).reshape(1, 3, 64, 64)
    return {"args": [rgb], "kwargs": {}}
