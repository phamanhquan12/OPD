from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(delta: np.ndarray, n_boot: int = 2000, seed: int = 13, alpha: float = 0.05) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = int(delta.shape[0])
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = float(delta[idx].mean())
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(delta.mean()), float(lo), float(hi)
