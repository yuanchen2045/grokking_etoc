"""Bounded CPU checks; optional local-source oracles need no archived outputs."""

from __future__ import annotations

import ast
import json
import math
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('Optional PyTorch tests: install grokking-etoc[torch]')
from torch import nn
from torch.nn import functional as F

from examples.demo_model import DemoConfig, OneLayerTransformer, build_data, fixed_probe_tokens
from grokking_etoc import capture_qk


def observe_probe(monitor, model, probe_tensor, step):
    q, k = capture_qk(model, probe_tensor, lambda net, inputs: net(inputs)[1:])
    monitor.observe(step, q, k)


WORKSPACE = Path(__file__).resolve().parents[2]
ENGINE = WORKSPACE / "output/task-coherent-otoc-20261002/engine.py"
NOTEBOOK = WORKSPACE / "output/grokking-qk-commutators-20260929/Grokking_QK_CrossTime_EqualTime_3Seeds_10k.ipynb"


def _source_definitions(source, names):
    """Execute only requested original definitions, never a training cell."""
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise AssertionError("Missing requested original definition")
    scope = {"math": math, "random": random, "np": np, "torch": torch, "nn": nn, "F": F,
             "validate": lambda cfg: cfg.validate(), "stable_hash": lambda value: None,
             "_stable_hash": lambda value: None}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<source oracle>", "exec"), scope)
    return scope


class DemoModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_complex_capture_rejected_and_modes_restored(self):
        from grokking_etoc import capture_qk
        model = OneLayerTransformer(DemoConfig()).train()
        model.ln1.eval()
        for value in [np.ones((2,4,3,32), dtype=complex), torch.ones(2,4,3,32,dtype=torch.complex64)]:
            with self.assertRaises(ValueError):
                capture_qk(model, None, lambda net, inputs: (value,value))
            self.assertTrue(model.training)
            self.assertFalse(model.ln1.training)

    def test_shapes_and_parameter_choices(self):
        for task in ("addition", "multiplication", "copy"):
            with self.subTest(task=task):
                cfg = DemoConfig(task=task)
                model = OneLayerTransformer(cfg).eval()
                with torch.no_grad():
                    logits, q, k = model(torch.tensor([[1, 2, 113], [3, 4, 113]]))
                self.assertEqual(logits.shape, (2, cfg.num_classes))
                self.assertEqual(q.shape, (2, 4, 3, 32))
                self.assertEqual(k.shape, q.shape)
                self.assertTrue(torch.isfinite(logits).all())
                self.assertEqual(model.ln1.eps, 1e-5)
                self.assertEqual(model.ln2.eps, 1e-5)
                for name in ("W_Q", "W_K", "W_V", "W_O", "unembed"):
                    self.assertIsNone(getattr(model, name).bias)
                for name in ("W_1", "W_2"):
                    self.assertTrue(torch.equal(getattr(model, name).bias, torch.zeros_like(getattr(model, name).bias)))
                self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
                with self.assertRaises(ValueError):
                    model(torch.zeros((2, 2), dtype=torch.long))

    def test_domains_targets_and_fixed_probes(self):
        for task, total, train_size in (("addition", 12769, 3830), ("multiplication", 12544, 3763), ("copy", 12769, 3830)):
            with self.subTest(task=task):
                cfg = DemoConfig(task=task)
                data = build_data(cfg)
                self.assertEqual(data["tokens"].shape, (total, 3))
                self.assertEqual(len(data["train_tokens"]), train_size)
                self.assertEqual(len(np.unique(data["tokens"], axis=0)), total)
                self.assertTrue(np.all(data["tokens"][:, 2] == 113))
                a, b = data["tokens"][:, 0], data["tokens"][:, 1]
                target = (a + b) % 113 if task == "addition" else (a * b) % 113 - 1 if task == "multiplication" else a
                np.testing.assert_array_equal(data["targets"], target)
                self.assertGreaterEqual(int(target.min()), 0)
                self.assertLess(int(target.max()), cfg.num_classes)
                self.assertEqual(int(a.min()), 1 if task == "multiplication" else 0)
                self.assertEqual(int(a.max()), 112)
                train = set(map(tuple, data["train_tokens"]))
                test = set(map(tuple, data["test_tokens"]))
                self.assertFalse(train & test)
                probe = fixed_probe_tokens(cfg, data)
                self.assertIsInstance(probe, np.ndarray)
                self.assertEqual(probe.shape, (64, 3))
                np.testing.assert_array_equal(probe, fixed_probe_tokens(cfg, data))
                self.assertTrue(set(map(tuple, probe)).issubset(test))

    def test_observation_is_read_only_and_captures_float64_all_tokens(self):
        model = OneLayerTransformer(DemoConfig()).train()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        tokens = torch.tensor([[1, 2, 113], [3, 4, 113]])
        observed = []

        class Monitor:
            def observe(self, step, q, k):
                observed.append((step, q, k))

        def check_capture_mode(module, args):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(module.training)

        hook = model.register_forward_pre_hook(check_capture_mode)
        try:
            observe_probe(Monitor(), model, tokens, step=0)
        finally:
            hook.remove()
        self.assertTrue(model.training)
        self.assertEqual(observed[0][0], 0)
        for array in observed[0][1:]:
            self.assertEqual(array.dtype, np.float64)
            self.assertEqual(array.shape, (2, 4, 3, 32))
        self.assertTrue(all(torch.equal(before[name], value) for name, value in model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    @unittest.skipUnless(ENGINE.exists(), "Optional original multiplication source is outside this repository")
    def test_matches_original_multiplication_model_and_data(self):
        source = ENGINE.read_text(encoding="utf-8")
        original = _source_definitions(source, {"OneLayerTransformer", "task_targets", "build_data", "build_probes", "transform_inputs"})
        cfg = DemoConfig(task="multiplication")
        original_cfg = SimpleNamespace(**{name: getattr(cfg, name) for name in
            ("d_model", "n_heads", "d_head", "d_mlp", "sequence_length", "vocab_size", "num_classes", "data_seed", "probe_seed", "probe_examples")})
        original_cfg.task = "modmul"
        original_cfg.validate = lambda: original_cfg
        torch.manual_seed(420)
        expected = original["OneLayerTransformer"](original_cfg).eval()
        torch.manual_seed(420)
        actual = OneLayerTransformer(cfg).eval()
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, expected.state_dict()[name]), name)
        actual.load_state_dict(expected.state_dict(), strict=True)
        tokens = torch.tensor([[1, 2, 113], [3, 112, 113]])
        captured = {}
        hooks = [getattr(expected, name).register_forward_hook(
            lambda module, args, result, name=name: captured.__setitem__(name, result.detach()))
            for name in ("W_Q", "W_K")]
        try:
            with torch.no_grad():
                expected_logits = expected(tokens)
                logits, q, k = actual(tokens)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertTrue(torch.equal(logits, expected_logits))
        for name, coordinates in (("W_Q", q), ("W_K", k)):
            self.assertTrue(torch.equal(coordinates, captured[name].reshape(2, 3, 4, 32).transpose(1, 2)))
        data, expected_data = build_data(cfg), original["build_data"](original_cfg)
        for name, value in data.items():
            np.testing.assert_array_equal(value, expected_data[name])
        np.testing.assert_array_equal(fixed_probe_tokens(cfg, data), original["build_probes"](original_cfg, expected_data)["tokens"])

    @unittest.skipUnless(NOTEBOOK.exists(), "Optional original addition notebook is outside this repository")
    def test_matches_original_addition_model_and_data(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if cell["cell_type"] == "code" and "class OneLayerTransformer" in "".join(cell["source"]))
        original = _source_definitions(source, {"OneLayerTransformer", "build_data", "fixed_probe_data"})
        cfg = DemoConfig()
        original_cfg = SimpleNamespace(**{name: getattr(cfg, name) for name in
            ("p", "train_fraction", "d_model", "n_heads", "d_head", "d_mlp", "data_seed", "probe_seed", "probe_examples")})
        original_cfg.layer_norm_eps = 1e-5
        original_cfg.activation = "relu"
        original_cfg.forward_kernel = "softmax_reweighted"
        original_cfg.causal = False
        original_cfg.train_dtype = "float32"
        original_cfg.resolved_theta_modes = lambda: (math.sqrt(32),) * 16
        original_cfg.validate = lambda: original_cfg
        torch.manual_seed(421)
        expected = original["OneLayerTransformer"](original_cfg).eval()
        torch.manual_seed(421)
        actual = OneLayerTransformer(cfg).eval()
        original_parameters = {name: value for name, value in expected.state_dict().items()
                               if name not in ("theta_pair", "causal_mask")}
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, original_parameters[name]), name)
        actual.load_state_dict(original_parameters, strict=True)
        tokens = torch.tensor([[0, 112, 113], [3, 4, 113]])
        with torch.no_grad():
            for actual_tensor, expected_tensor in zip(actual(tokens), expected(tokens, return_qk=True)):
                self.assertTrue(torch.equal(actual_tensor, expected_tensor))
        data, expected_data = build_data(cfg), original["build_data"](original_cfg)
        for name in ("train_tokens", "train_targets", "test_tokens", "test_targets"):
            np.testing.assert_array_equal(data[name], expected_data[name].numpy())
        np.testing.assert_array_equal(fixed_probe_tokens(cfg, data), original["fixed_probe_data"](original_cfg, expected_data)["tokens"].numpy())


if __name__ == "__main__":
    unittest.main()
