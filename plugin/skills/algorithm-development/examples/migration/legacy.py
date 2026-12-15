"""独立的旧入口。仅用本地配置和 CPU 合成数据做一次前向。"""

import json
from pathlib import Path

import torch
from torch import nn


def batch():
    frames = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    return {"left": frames[:-2], "right": frames[1:-1],
            "future": frames[2:], "delta": frames[2:] - frames[1:-1]}


class Pair(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width, width)

    def forward(self, left, right):
        return left + self.mix(right), right + self.mix(left)


class Forecast(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Linear(width, width)
        self.blocks = nn.ModuleList(Pair(width) for _ in range(2))
        self.shared = nn.Linear(width, width)

    def forward(self, left, right):
        left = self.stem(left)
        for block in self.blocks:
            left, right = block(left, right)
        return {"prediction": self.shared(left), "increment": self.shared(right)}


class Objective(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, outputs, data):
        terms = []
        for key, target in (("prediction", "future"), ("increment", "delta")):
            if outputs[key].shape != data[target].shape:
                raise ValueError(f"{key} and {target} must have identical shapes")
            terms.append((outputs[key] - data[target]).square().mean())
        return self.weights[0] * terms[0] + self.weights[1] * terms[1]


def optimizer(model, config):
    for path in config["frozen"]:
        model.get_submodule(path).requires_grad_(False)
    groups = []
    seen = set()
    for group in config["groups"]:
        module = model.get_submodule(group["selector"])
        params = [p for p in module.parameters() if p.requires_grad]
        if seen.intersection(params):
            raise ValueError(f"duplicate parameters in {group['name']}")
        seen.update(params)
        groups.append(dict(name=group["name"], params=params, lr=group["lr"]))
    missing = [k for k, p in model.named_parameters() if p.requires_grad and p not in seen]
    if missing:
        raise ValueError(f"missing parameters: {missing}")
    return torch.optim.SGD(groups, lr=0.01)


def build(config=None):
    if config is None:
        config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    data = batch()
    effective = dict(config, width=data["left"].size(-1))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(effective["seed"])
        model = Forecast(effective["width"])
    loss = Objective(effective["weights"][effective["loss"]])
    return effective, data, model, loss, optimizer(model, effective)


@torch.no_grad()
def check(parts):
    _, data, model, loss, _ = parts
    outputs = model(data["left"], data["right"])
    value = loss(outputs, data)
    if not torch.isfinite(value):
        raise ValueError("non-finite loss")
    return outputs, value.item()


if __name__ == "__main__":
    print(check(build())[1])
