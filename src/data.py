"""Data loading and preprocessing utilities for the QM7 dataset."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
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


def _download_qm7(dest_path: Path) -> None:
    """Download the QM7 .mat dataset atomically to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None

    for url in QM7_URLS:
        tmp_path: Path | None = None
        try:
            with urllib.request.urlopen(url, timeout=30.0) as response:
                with tempfile.NamedTemporaryFile(
                    dir=dest_path.parent, delete=False, suffix=".tmp"
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    shutil.copyfileobj(response, tmp_file)
            os.replace(tmp_path, dest_path)
            return
        except Exception as exc:
            last_exc = exc
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Failed to download QM7 dataset from all mirrors: {QM7_URLS}"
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

    try:
        if not target_path.exists():
            if not download:
                raise FileNotFoundError(
                    f"QM7 dataset not found at {target_path} and download=False."
                )
            _download_qm7(target_path)
        X, y = _load_qm7_mat(target_path)
    except (RuntimeError, FileNotFoundError) as exc:
        if not allow_synthetic_fallback:
            raise
        warnings.warn(
            f"QM7 unavailable ({exc}); using synthetic regression fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        X, y = make_regression(
            n_samples=200,
            n_features=529,
            noise=1.0,
            random_state=random_state,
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
    tensors = tuple(
        torch.tensor(arr, dtype=torch.float32)
        for arr in (
            scaler.fit_transform(X_train),
            y_train,
            scaler.transform(X_val),
            y_val,
            scaler.transform(X_test),
            y_test,
        )
    )
    return (*tensors, scaler) if return_scaler else tensors


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_qm7_dataset()
    print("Train:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)
