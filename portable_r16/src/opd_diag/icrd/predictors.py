"""Identical-capacity linear maps for q-only vs q+state."""

from __future__ import annotations

import numpy as np


def fit_ridge(x: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    xtx = x.T @ x + l2 * np.eye(x.shape[1])
    xty = x.T @ y
    return np.linalg.solve(xtx, xty)


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ w


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean(0)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)
