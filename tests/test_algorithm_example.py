import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1] / "plugin/skills/algorithm-development/examples/migration"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU example requires PyTorch")
class MigrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.old = load("legacy")
        with patch.dict(sys.modules, legacy=cls.old):
            cls.demo = load("example")
        cls.project = cls.demo.read("实验项目.json")
        cls.components = {c["id"]: c for c in cls.project["components"]}

    def test_original_default_and_loss_only(self):
        original = self.old.build()
        base = self.demo.build("loss_test", 1, "base")
        change = self.demo.build("loss_test", 1, "change")
        self.assertEqual(original[0], base[0])
        self.assertEqual(dict(base[0], loss="balanced"), change[0])
        self.assertEqual(base[0]["loss"], "standard")
        outputs, total = self.old.check(original)
        for parts in (base, change):
            config, data, model, loss, opt = parts
            self.torch.testing.assert_close(original[1], data, rtol=0, atol=0)
            self.torch.testing.assert_close(original[2].state_dict(), model.state_dict(), rtol=0, atol=0)
            self.assertEqual(original[4].state_dict(), opt.state_dict())
            result, value = self.old.check(parts)
            self.torch.testing.assert_close(outputs, result, rtol=0, atol=0)
            terms = self.components[config["loss"]]["terms"]
            weights = self.demo.read("config.json")["weights"][config["loss"]]
            self.assertEqual(loss.weights, weights)
            self.assertEqual(len(terms), len(weights))
            expected = sum(w * self.torch.nn.functional.mse_loss(
                result[t["output"]], data[t["target"]], reduction=t["reduction"]) for w, t in zip(weights, terms))
            self.assertEqual(value, expected.item())
        self.assertEqual(total, self.old.check(base)[1])
        self.assertGreater(self.old.check(change)[1], total)
        for args in [("loss_test", 2, "base"), ("loss_test", 1, "unknown"), ("other", 1, "base")]:
            with self.assertRaises(ValueError):
                self.demo.build(*args)

    def test_data_override_and_target_guard(self):
        config, data, model, loss, _ = parts = self.demo.build("loss_test", 1, "base")
        source, short = self.components["series"], self.components["short"]
        self.assertEqual(source["variable"], short["variable"])
        self.assertNotEqual(source["product_id"], short["product_id"])
        for product in (source, short):
            frames = product["shape"][product["axes"].index("time")]
            self.assertEqual(product["frames"], frames)
            self.assertEqual(product["samples"], max(0, frames - product["window"] + 1))
        self.assertEqual(short["samples"], 0)
        self.assertEqual(self.demo.read("config.json")["width"], 8)
        self.assertEqual(config["width"], 2)
        self.assertEqual(model.stem.in_features, config["width"])
        for tensor in data.values():
            self.assertEqual(tuple(tensor.shape), (source["samples"], config["width"]))
            self.assertEqual(tensor.device.type, "cpu")
        self.torch.testing.assert_close(data["future"] - data["right"], data["delta"])
        outputs, _ = self.old.check(parts)
        with self.assertRaisesRegex(ValueError, "increment and delta"):
            loss(outputs, dict(data, delta=data["delta"][:, :1]))

    def test_slots_and_real_groups(self):
        _, _, model, _, opt = parts = self.demo.build("loss_test", 1, "base")
        forecast = self.components["forecast"]
        slots = forecast["slots"]
        self.assertIsNot(model.blocks[0], model.blocks[1])
        self.assertIs(type(model.blocks[0]), type(model.blocks[1]))
        self.assertNotEqual(slots[0]["outputs"], slots[0]["candidates"][0]["outputs"])
        calls = []

        def record(module, args, result):
            outputs = result if isinstance(result, tuple) else (result,)
            calls.append((module, len(args), len(outputs)))
            for tensor in (*args, *outputs):
                self.assertEqual(tuple(tensor.shape), (4, 2))

        for slot in slots:
            module = model.get_submodule(slot["path"])
            self.assertEqual(type(module).__name__, slot["implementation"])
            module.register_forward_hook(record)
        result, _ = self.old.check(parts)
        self.assertEqual(list(result), forecast["outputs"])
        self.assertEqual(forecast["inputs"], ["left", "right"])
        for slot in slots:
            call = (model.get_submodule(slot["path"]), len(slot["inputs"]), len(slot["outputs"]))
            self.assertEqual(calls.count(call), slot["calls"])
        self.assertIsInstance(opt, self.torch.optim.SGD)
        self.assertEqual({n for n, p in model.named_parameters() if not p.requires_grad},
                         {"stem.weight", "stem.bias"})
        groups = self.demo.read("config.json")[self.components["sgd"]["params_from"]["groups"]]
        self.assertEqual(len(groups), len(opt.param_groups))
        for declared, actual in zip(groups, opt.param_groups):
            for key in ("name", "lr"):
                self.assertEqual(declared[key], actual[key])
            self.assertCountEqual([id(p) for p in model.get_submodule(declared["selector"]).parameters()],
                                  [id(p) for p in actual["params"]])
        self.assertCountEqual([id(p) for p in model.parameters() if p.requires_grad],
                              [id(p) for g in opt.param_groups for p in g["params"]])

    def test_invalid_groups(self):
        config = self.demo.read("config.json")
        groups = config["groups"]
        with self.assertRaisesRegex(ValueError, "duplicate parameters"):
            self.old.build(dict(config, groups=groups + [dict(groups[0], selector="blocks.0")]))
        with self.assertRaisesRegex(ValueError, "missing parameters.*shared.weight"):
            self.old.build(dict(config, groups=groups[:1]))

    def test_simulated_evaluation_and_rerun(self):
        records = self.project["records"]
        self.assertTrue(records["simulated"])
        evaluation = self.demo.one(records["evaluations"], eval_id="eval2")
        run = self.demo.one(records["runs"], run_id=evaluation["run_id"])
        first = self.demo.one(records["runs"], run_id="change1")
        self.assertEqual(run["arm_id"], first["arm_id"])
        self.assertNotEqual(run["seed"], first["seed"])
        self.assertNotEqual(run["effective_config"], first["effective_config"])
        for row in records["runs"]:
            frozen = self.demo.read(row["freeze"])
            self.assertTrue(frozen["simulated"])
            for key in ("commit", "experiment_id", "revision"):
                self.assertEqual(frozen[key], row[key])
            self.assertRegex(row["commit"], r"^[a-f0-9]{40}$")
            for name in frozen["inputs"]:
                self.assertTrue((ROOT / name).is_file())
            config, _, _, loss, opt = self.demo.build(row["experiment_id"], row["revision"],
                                                      row["arm_id"], row["seed"])
            self.assertEqual(self.demo.read(row["effective_config"]), dict(
                simulated=True, run_id=row["run_id"], config="config.json", seed=config["seed"],
                width=config["width"], loss=config["loss"], weights=loss.weights, frozen=config["frozen"],
                lr={g["name"]: g["lr"] for g in opt.param_groups}))
