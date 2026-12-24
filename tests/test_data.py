"""Offline unit tests for src/data.py (B1 & B5)."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import numpy as np
import scipy.io
from sklearn.model_selection import train_test_split
import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.data import _load_qm7_mat, load_qm7_dataset


def _write_mat_bytes(X: np.ndarray, T: np.ndarray) -> bytes:
    buf = io.BytesIO()
    scipy.io.savemat(buf, {"X": X, "T": T})
    return buf.getvalue()


class TestDataLoading(unittest.TestCase):
    """Tests for QM7 loading, caching, validation, and data-leakage prevention."""

    def test_load_local_3d_mat_fixture_and_return_scaler(self):
        rng = np.random.default_rng(0)
        X_3d = rng.normal(loc=5.0, scale=2.0, size=(50, 23, 23))
        T = rng.normal(size=(1, 50))

        with tempfile.TemporaryDirectory() as tmpdir:
            mat_path = Path(tmpdir) / "qm7.mat"
            scipy.io.savemat(mat_path, {"X": X_3d, "T": T})

            result = load_qm7_dataset(
                test_size=0.2,
                val_size=0.1,
                random_state=42,
                data_path=mat_path,
                download=False,
                return_scaler=True,
            )
            self.assertEqual(len(result), 7)
            X_train, y_train, X_val, y_val, X_test, y_test, scaler = result

            self.assertEqual(X_train.shape, (35, 529))
            self.assertEqual(X_val.shape, (5, 529))
            self.assertEqual(X_test.shape, (10, 529))
            self.assertEqual(y_train.shape, (35,))
            self.assertEqual(y_val.shape, (5,))
            self.assertEqual(y_test.shape, (10,))

            for tensor in (X_train, y_train, X_val, y_val, X_test, y_test):
                self.assertEqual(tensor.dtype, torch.float32)

            self.assertTrue(hasattr(scaler, "mean_"))

            # Default call returns 6-tuple
            six_tuple = load_qm7_dataset(
                data_path=mat_path,
                download=False,
            )
            self.assertEqual(len(six_tuple), 6)

    def test_mocked_urlopen_download_and_caching(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 10))
        T = rng.normal(size=(40, 1))
        mat_bytes = _write_mat_bytes(X, T)

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "nested" / "qm7.mat"
            call_urls = []

            def fake_urlopen(url, timeout=30.0):
                call_urls.append(url)
                if "quantum-machine.org" in url:
                    raise urllib.error.URLError("primary mirror down")
                return io.BytesIO(mat_bytes)

            with patch("src.data.urllib.request.urlopen", side_effect=fake_urlopen) as mock_open:
                res1 = load_qm7_dataset(data_path=dest, download=True)
                self.assertEqual(len(res1), 6)
                self.assertTrue(dest.exists())
                self.assertEqual(len(call_urls), 2)
                # Ensure no temporary files remain after atomic replace
                tmp_files = list(dest.parent.glob("*.tmp"))
                self.assertEqual(tmp_files, [])

                # Second call should use cached file without calling urlopen
                res2 = load_qm7_dataset(data_path=dest, download=True)
                self.assertEqual(len(res2), 6)
                self.assertEqual(mock_open.call_count, 2)

    def test_url_error_without_and_with_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "qm7.mat"

            def failing_urlopen(url, timeout=30.0):
                raise urllib.error.URLError("offline")

            with patch("src.data.urllib.request.urlopen", side_effect=failing_urlopen):
                with self.assertRaises(RuntimeError):
                    load_qm7_dataset(
                        data_path=dest,
                        download=True,
                        allow_synthetic_fallback=False,
                    )
                self.assertFalse(dest.exists())
                self.assertEqual(list(Path(tmpdir).glob("*.tmp")), [])

                with self.assertWarns(RuntimeWarning):
                    X_train, y_train, X_val, y_val, X_test, y_test = load_qm7_dataset(
                        data_path=dest,
                        download=True,
                        allow_synthetic_fallback=True,
                    )
                self.assertEqual(X_train.shape[1], 529)
                self.assertEqual(
                    X_train.shape[0] + X_val.shape[0] + X_test.shape[0], 200
                )

    def test_missing_file_and_download_false_behavior(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.mat"
            with self.assertRaises(FileNotFoundError):
                load_qm7_dataset(
                    data_path=missing,
                    download=False,
                    allow_synthetic_fallback=False,
                )

            with self.assertWarns(RuntimeWarning):
                res = load_qm7_dataset(
                    data_path=missing,
                    download=False,
                    allow_synthetic_fallback=True,
                )
            self.assertEqual(res[0].shape[1], 529)

    def test_invalid_mat_keys_shapes_and_split_sizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_keys = Path(tmpdir) / "bad_keys.mat"
            scipy.io.savemat(bad_keys, {"A": np.zeros((10, 5))})
            with self.assertRaises(ValueError):
                _load_qm7_mat(bad_keys)

            mismatch = Path(tmpdir) / "mismatch.mat"
            scipy.io.savemat(mismatch, {"X": np.zeros((10, 5)), "T": np.zeros((8,))})
            with self.assertRaises(ValueError):
                _load_qm7_mat(mismatch)

            empty_mat = Path(tmpdir) / "empty.mat"
            scipy.io.savemat(empty_mat, {"X": np.zeros((0, 5)), "T": np.zeros((0,))})
            with self.assertRaises(ValueError):
                _load_qm7_mat(empty_mat)

            valid = Path(tmpdir) / "valid.mat"
            scipy.io.savemat(valid, {"X": np.ones((20, 4)), "T": np.ones((20,))})
            for ts, vs in [(0.0, 0.1), (1.0, 0.1), (0.2, 0.0), (0.2, 0.8), (0.6, 0.5)]:
                with self.assertRaises(ValueError):
                    load_qm7_dataset(
                        test_size=ts,
                        val_size=vs,
                        data_path=valid,
                        download=False,
                    )

    def test_no_scaler_leakage_from_test_outlier(self):
        rng = np.random.default_rng(7)
        n_samples = 50
        X_clean = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 6))
        T = rng.normal(size=(n_samples,))

        # Determine exact test indices produced by train_test_split(random_state=42)
        indices = np.arange(n_samples)
        _, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

        X_outlier = X_clean.copy()
        X_outlier[test_idx] = 1e6

        with tempfile.TemporaryDirectory() as tmpdir:
            clean_path = Path(tmpdir) / "clean.mat"
            outlier_path = Path(tmpdir) / "outlier.mat"
            scipy.io.savemat(clean_path, {"X": X_clean, "T": T})
            scipy.io.savemat(outlier_path, {"X": X_outlier, "T": T})

            X_tr_c, _, X_va_c, _, _, _, scaler_c = load_qm7_dataset(
                test_size=0.2,
                val_size=0.1,
                random_state=42,
                data_path=clean_path,
                download=False,
                return_scaler=True,
            )
            X_tr_o, _, X_va_o, _, X_te_o, _, scaler_o = load_qm7_dataset(
                test_size=0.2,
                val_size=0.1,
                random_state=42,
                data_path=outlier_path,
                download=False,
                return_scaler=True,
            )

            # Scaler statistics and scaled train/val splits must be identical
            np.testing.assert_allclose(scaler_c.mean_, scaler_o.mean_, atol=1e-12)
            np.testing.assert_allclose(scaler_c.scale_, scaler_o.scale_, atol=1e-12)
            self.assertTrue(torch.allclose(X_tr_c, X_tr_o))
            self.assertTrue(torch.allclose(X_va_c, X_va_o))
            # Outlier remains unclipped/unleaked in X_test
            self.assertTrue(torch.all(X_te_o > 1e5))


if __name__ == "__main__":
    unittest.main()
