"""Data loading and preprocessing utilities for the QM7 dataset."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import urllib.request
import warnings

import numpy as np
import scipy.io
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch

QM7_URLS = (
    "https://quantum-machine.org/data/qm7.mat",
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm7.mat",
)
DEFAULT_QM7_PATH = Path(__file__).resolve().parent.parent / "data" / "qm7.mat"


def _download_qm7(
    dest_path: Path,
    urls: tuple[str, ...] = QM7_URLS,
    timeout: float = 30.0,
) -> Path:
    """Download the QM7 .mat dataset atomically to dest_path."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None

    for url in urls:
        tmp_path: Path | None = None
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                with tempfile.NamedTemporaryFile(
                    dir=dest_path.parent, delete=False, suffix=".tmp"
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    while True:
                        chunk = response.read(65536)
                        if not chunk:
                            break
                        tmp_file.write(chunk)
            os.replace(tmp_path, dest_path)
            return dest_path
        except Exception as exc:
            last_exc = exc
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Failed to download QM7 dataset from all mirrors: {urls}"
    ) from last_exc


def _load_qm7_mat(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load features X and targets y from a QM7 .mat file."""
    mat = scipy.io.loadmat(str(path))
    if "X" not in mat or "T" not in mat:
        raise ValueError("QM7 .mat file must contain 'X' and 'T' arrays.")

    X = np.asarray(mat["X"], dtype=np.float64)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    if X.ndim != 2 or X.shape[0] <= 0:
        raise ValueError(
            f"Expected 2D non-empty feature matrix 'X', got shape {X.shape}."
        )

    y = np.asarray(mat["T"], dtype=np.float64).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Sample count mismatch between 'X' ({X.shape[0]}) and 'T' ({y.shape[0]})."
        )

    return X, y


def load_qm7_dataset(
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    data_path: str | Path | None = None,
    download: bool = True,
    allow_synthetic_fallback: bool = False,
    return_scaler: bool = False,
):
    """Load QM7 (or synthetic fallback), split before scaling, and return torch tensors."""
    if not (0 < test_size < 1) or not (0 < val_size < 1) or not (test_size + val_size < 1):
        raise ValueError(
            f"Invalid split sizes: test_size={test_size}, val_size={val_size}. "
            "Require 0 < test_size < 1, 0 < val_size < 1, and test_size + val_size < 1."
        )

    target_path = Path(data_path) if data_path is not None else DEFAULT_QM7_PATH

    if target_path.exists():
        X, y = _load_qm7_mat(target_path)
    elif download:
        try:
            _download_qm7(target_path)
            X, y = _load_qm7_mat(target_path)
        except RuntimeError as exc:
            if allow_synthetic_fallback:
                warnings.warn(
                    f"QM7 download failed ({exc}); using synthetic regression fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                X, y = make_regression(
                    n_samples=200,
                    n_features=529,
                    noise=1.0,
                    random_state=random_state,
                )
            else:
                raise
    elif allow_synthetic_fallback:
        warnings.warn(
            f"QM7 file not found at {target_path} with download=False; "
            "using synthetic regression fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        X, y = make_regression(
            n_samples=200,
            n_features=529,
            noise=1.0,
            random_state=random_state,
        )
    else:
        raise FileNotFoundError(
            f"QM7 dataset not found at {target_path} and download=False."
        )

    # Split before scaling to prevent test/validation statistics leaking into training.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    val_relative = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_relative, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    if return_scaler:
        return X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t, scaler
    return X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_qm7_dataset()
    print("Train:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)
