"""Portable QSA projection checks; no CUDA, model weights, torch or network required."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from lora_reference import QSA, SHAPES, key, project, write_fixture


class QsaReference(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_peft_shapes_and_projection(self):
        folder = self.root / "a"
        write_fixture(folder, 13)
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        weights = load_file(folder / "adapter_model.safetensors")
        self.assertEqual(len(weights), 80)
        for layer in QSA:
            for module, (n_in, n_out) in SHAPES.items():
                self.assertEqual(weights[key(layer, module, "A")].shape, (config["r"], n_in))
                self.assertEqual(weights[key(layer, module, "B")].shape, (n_out, config["r"]))

        rng = np.random.default_rng(42)
        for module, (n_in, n_out) in SHAPES.items():
            with self.subTest(module=module):
                a, b = [weights[key(3, module, side)] for side in "AB"]
                x = rng.normal(size=(17, n_in))
                y = rng.normal(size=(17, n_out))
                # Build a few real-width dense rows only, including both halves of q.
                rows = [0, n_out // 2 - 1, n_out // 2, n_out - 1]
                codes = rng.integers(-127, 128, (len(rows), n_in), dtype=np.int8)
                w = codes * rng.uniform(0.0001, 0.001, size=(len(rows), 1))
                y[:, rows] = x @ w.T
                original = y.copy()
                result = project(x, y, a, b, config["lora_alpha"])
                ref = (w + 2.0 * b[rows].astype(np.float64) @ a.astype(np.float64)) @ x.T
                np.testing.assert_allclose(result[:, rows], ref.T, rtol=1e-11, atol=1e-12)
                for chunk in (slice(7, 8), slice(1, 9), slice(7, 16)):
                    out = project(x[chunk], y[chunk], a, b, config["lora_alpha"])
                    np.testing.assert_allclose(result[chunk], out, rtol=1e-11, atol=1e-12)
                np.testing.assert_array_equal(y, original)

    def test_switch_and_disable(self):
        x = np.ones((1, 2048))
        y = np.ones((1, 512))
        outputs = []
        for name, seed in (("a", 13), ("b", 37)):
            folder = self.root / name
            write_fixture(folder, seed, layers=[39])
            weights = load_file(folder / "adapter_model.safetensors")
            a, b = [weights[key(39, "k_proj", side)] for side in "AB"]
            outputs.append(project(x, y, a, b, 16))
            self.assertFalse(np.allclose(outputs[-1], y))
            np.testing.assert_array_equal(project(x, y, a, b, 0), y)
            with self.assertRaises(ValueError):
                project(x, y, a, b[:, :-1], 16)
        self.assertFalse(np.allclose(*outputs))
        np.testing.assert_array_equal(y, np.ones_like(y))


if __name__ == "__main__":
    unittest.main()
