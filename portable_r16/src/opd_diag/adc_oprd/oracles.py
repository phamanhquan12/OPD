from __future__ import annotations

import numpy as np


def collision_oracle(codes: np.ndarray, values: np.ndarray, min_support: int = 8) -> tuple[np.ndarray, str]:
    """Mean of other pairs that share the code. NOT IDENTIFIABLE if support < min."""
    out = np.zeros_like(values, dtype=np.float64)
    status = "PASS"
    for i, c in enumerate(codes):
        mask = codes == c
        mask[i] = False
        if int(mask.sum()) < int(min_support) - 1:
            status = "NOT IDENTIFIABLE"
            out[i] = np.nan
        else:
            out[i] = float(values[mask].mean())
    return out, status


def additive_oracle(q_idx: np.ndarray, d_idx: np.ndarray, values: np.ndarray, n_q: int, n_d: int) -> np.ndarray:
    """Least-squares query + document additive table (overparameterized; tests hold out)."""
    n = values.shape[0]
    a = np.zeros((n, n_q + n_d), dtype=np.float64)
    a[np.arange(n), q_idx] = 1.0
    a[np.arange(n), n_q + d_idx] = 1.0
    w, *_ = np.linalg.lstsq(a, values, rcond=None)
    return a @ w


def dot_pq_oracle(q_vec: np.ndarray, recon_doc: np.ndarray) -> np.ndarray:
    return (q_vec * recon_doc).sum(-1)
