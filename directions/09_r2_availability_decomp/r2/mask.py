"""Observation masks: student Top-K pattern as in vanilla OPD."""

from __future__ import annotations

import numpy as np


def topk_mask(S: np.ndarray, k: int) -> np.ndarray:
    """Binary mask (n, m): 1 iff doc j is in query i's Top-k under student scores S.

    On the shared R1 block this is the within-panel analog of OPD's on-policy
    observation pattern (K observed teacher entries per query).
    """
    n, m = S.shape
    k = int(min(max(k, 1), m))
    idx = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]
    M = np.zeros((n, m), dtype=np.float32)
    rows = np.arange(n)[:, None]
    M[rows, idx] = 1.0
    return M


def mask_stats(M: np.ndarray, r: int) -> dict:
    n, m = M.shape
    n_obs = int(M.sum())
    dof = int(r * (n + m - r))
    return {
        "n": n,
        "m": m,
        "n_obs": n_obs,
        "obs_fraction_of_matrix": float(n_obs / (n * m)),
        "generic_rank_r_dof": dof,
        "obs_over_dof": float(n_obs / dof) if dof else float("nan"),
    }
