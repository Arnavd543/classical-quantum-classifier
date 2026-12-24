"""Offline unit tests for simple-basis/simple-classifier.py (B2-B5)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import pennylane as qml
from pennylane import numpy as pnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER_PATH = REPO_ROOT / "simple-basis" / "simple-classifier.py"


def _load_classifier_module():
    spec = importlib.util.spec_from_file_location("simple_classifier", CLASSIFIER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestSimpleClassifier(unittest.TestCase):
    """Tests for quantum circuit gradients, bounds, batching, leakage, and training."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_classifier_module()

    def test_gradients_nonzero_for_all_weights_and_both_inputs(self):
        rng = np.random.default_rng(123)
        weights = pnp.array(rng.standard_normal((3, 2)), requires_grad=True)
        x = pnp.array([0.45, -0.75], requires_grad=True)

        grad_weights = qml.grad(self.mod.circuit, argnum=0)(weights, x)
        grad_inputs = qml.grad(self.mod.circuit, argnum=1)(weights, x)

        self.assertEqual(grad_weights.shape, (3, 2))
        self.assertEqual(grad_inputs.shape, (2,))
        self.assertTrue(
            np.all(np.abs(grad_weights) > 1e-4),
            f"Expected all 6 weight grads > 1e-4, got {grad_weights}",
        )
        self.assertTrue(
            np.all(np.abs(grad_inputs) > 1e-4),
            f"Expected both input grads > 1e-4, got {grad_inputs}",
        )

    def test_circuit_output_bounds(self):
        rng = np.random.default_rng(7)
        weights = pnp.array(rng.uniform(-np.pi, np.pi, size=(3, 2)), requires_grad=False)
        X = pnp.array(rng.uniform(-np.pi, np.pi, size=(25, 2)), requires_grad=False)

        outputs = np.asarray(self.mod.quantum_model(weights, X), dtype=float)
        self.assertEqual(outputs.shape, (25,))
        self.assertTrue(np.all(outputs >= -1.0 - 1e-9))
        self.assertTrue(np.all(outputs <= 1.0 + 1e-9))

    def test_predict_strictly_plus_minus_one_and_zero_boundary(self):
        weights = pnp.zeros((3, 2), requires_grad=False)
        X = np.array([[0.0, 0.0], [1.0, -1.0], [-0.5, 0.5]])
        preds = np.asarray(self.mod.predict(weights, X))
        self.assertTrue(set(np.unique(preds)).issubset({-1, 1}))

        boundary_raw = pnp.array([0.0, 1e-12, -1e-12, 0.8, -0.8])
        with patch.object(self.mod, "quantum_model", return_value=boundary_raw):
            boundary_preds = np.asarray(self.mod.predict(weights, X))
        np.testing.assert_array_equal(boundary_preds, np.array([1, 1, -1, 1, -1]))

    def test_batched_vs_single_equivalence(self):
        rng = np.random.default_rng(99)
        weights = pnp.array(rng.standard_normal((3, 2)), requires_grad=False)
        X_batch = rng.normal(size=(12, 2))

        batched = np.asarray(
            self.mod.quantum_model(weights, pnp.array(X_batch, requires_grad=False)),
            dtype=float,
        )
        singles = np.array(
            [
                float(self.mod.quantum_model(weights, pnp.array(x, requires_grad=False)))
                for x in X_batch
            ]
        )
        np.testing.assert_allclose(batched, singles, atol=1e-10)

    def test_load_moons_data_splits_before_scaling(self):
        X_train, X_test, y_train, y_test, scaler = self.mod.load_moons_data()
        self.assertEqual(X_train.shape, (160, 2))
        self.assertEqual(X_test.shape, (40, 2))
        self.assertEqual(y_train.shape, (160,))
        self.assertEqual(y_test.shape, (40,))
        np.testing.assert_allclose(X_train.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(X_train.std(axis=0), 1.0, atol=1e-10)
        self.assertTrue(hasattr(scaler, "mean_"))

    def test_train_validation_and_convergence_speed_and_accuracy(self):
        X_train, X_test, y_train, y_test, _ = self.mod.load_moons_data()

        with self.assertRaises(ValueError):
            self.mod.train(X_train, y_train, batch_size=0)
        with self.assertRaises(ValueError):
            self.mod.train(X_train, y_train, epochs=0)

        t0 = time.perf_counter()
        weights, loss_history = self.mod.train(X_train, y_train)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 5.0)
        self.assertEqual(len(loss_history), 50)
        self.assertLess(loss_history[-1], loss_history[0])

        preds = np.asarray(self.mod.predict(weights, X_test))
        acc = float(np.mean(preds == (2 * y_test - 1)))
        self.assertGreaterEqual(acc, 0.85)

    def test_script_subprocess_execution(self):
        proc = subprocess.run(
            [sys.executable, str(CLASSIFIER_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        match = re.search(r"Test accuracy:\s*([0-9.]+)", proc.stdout)
        self.assertIsNotNone(match, msg=f"Unexpected stdout: {proc.stdout!r}")
        self.assertGreaterEqual(float(match.group(1)), 0.85)


if __name__ == "__main__":
    unittest.main()
