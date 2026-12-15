"""本样例的显式适配器。只接入旧入口支持的选择。"""

import argparse
import json
from pathlib import Path

import legacy


def read(name):
    return json.loads((Path(__file__).parent / name).read_text(encoding="utf-8"))


def one(items, **keys):
    matches = [item for item in items if all(item[k] == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"expected a unique match for {keys}")
    return matches[0]


def build(experiment_id, revision, arm_id, seed=None):
    project = read("实验项目.json")
    experiment = one(project["experiments"], experiment_id=experiment_id, revision=revision)
    arm = one(experiment["arms"], arm_id=arm_id)
    profile = one(project["profiles"], id=arm["profile"])
    selected = {**profile["select"], **arm.get("select", {})}
    loss_id = selected.pop("loss")
    if selected != dict(data="series", model="forecast", trainer="build", optimizer="sgd"):
        raise ValueError("unsupported component selection")
    if profile["config"] != "config.json":
        raise ValueError("unsupported profile config")
    config = read(profile["config"])
    objective = one(project["components"], kind="loss", id=loss_id)
    opt = one(project["components"], kind="optimizer", id=selected["optimizer"])
    if profile["select"]["loss"] != config["loss"] or objective["params_from"] != {"weights": "weights." + loss_id}:
        raise ValueError("loss source differs from original config")
    if opt["params_from"] != {"groups": "groups", "frozen": "frozen"}:
        raise ValueError("optimizer source differs from original config")
    config["loss"] = loss_id
    if seed is not None:
        config["seed"] = seed
    return legacy.build(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id")
    parser.add_argument("revision", type=int)
    parser.add_argument("arm_id")
    parser.add_argument("--seed", type=int)
    parts = build(**vars(parser.parse_args()))
    print(legacy.check(parts)[1])
