"""Masked rank-r matrix completion (diagnostic oracle; not a method).

Approximates
  T̂_r,Ω* = arg min_{rank(X)≤r} Σ_{(i,j)∈Ω} (T_ij − X_ij)^2
via SoftImpute-style alternating projection: enforce observations, then
truncate SVD to rank r. Evaluated afterward on the dense (hidden) teacher.
"""

from __future__ import annotations

import numpy as np


def masked_rank_als(
    T: np.ndarray,
    M: np.ndarray,
    r: int,
    *,
    n_iters: int = 40,
    ridge: float = 1e-3,
    seed: int = 0,
    row_center_first: bool = True,
) -> tuple[np.ndarray, dict]:
    """Alias kept for callers; uses SoftImpute projection (fast on 512×512)."""
    del ridge, seed  # unused in SoftImpute path
    return masked_rank_softimpute(
        T, M, r, n_iters=n_iters, row_center_first=row_center_first,
    )


def masked_rank_softimpute(
    T: np.ndarray,
    M: np.ndarray,
    r: int,
    *,
    n_iters: int = 40,
    row_center_first: bool = True,
) -> tuple[np.ndarray, dict]:
    """Return completed X in row-centered space (same convention as R1 Tr*)."""
    T64 = T.astype(np.float64)
    Tc = T64 - T64.mean(axis=1, keepdims=True) if row_center_first else T64

    n, m = Tc.shape
    r_eff = int(min(r, n, m))
    Mb = M.astype(bool)
    n_obs = int(Mb.sum())
    if n_obs == 0:
        raise ValueError("empty observation mask")

    X = np.zeros_like(Tc)
    obs_mse_hist: list[float] = []
    for _ in range(int(n_iters)):
        Z = X.copy()
        Z[Mb] = Tc[Mb]
        u, s, vt = np.linalg.svd(Z, full_matrices=False)
        X = (u[:, :r_eff] * s[:r_eff]) @ vt[:r_eff, :]
        resid = Tc[Mb] - X[Mb]
        obs_mse_hist.append(float(np.mean(resid * resid)))

    dense_rel = float(np.linalg.norm(Tc - X) / (np.linalg.norm(Tc) + 1e-12))
    obs_rel = float(np.linalg.norm(Tc[Mb] - X[Mb]) / (np.linalg.norm(Tc[Mb]) + 1e-12))
    meta = {
        "r_requested": int(r),
        "r_used": int(r_eff),
        "n_iters": int(n_iters),
        "solver": "softimpute_svd_projection",
        "n_obs": n_obs,
        "obs_mse_final": obs_mse_hist[-1] if obs_mse_hist else float("nan"),
        "obs_mse_hist_tail": obs_mse_hist[-5:],
        "obs_fro_rel": obs_rel,
        "dense_fro_rel_vs_Tc": dense_rel,
        "row_centered": bool(row_center_first),
        "claim_boundary": (
            "Masked rank-r completion oracle only. Diagnoses whether OPD "
            "observation pattern identifies a free rank-r teacher; not a "
            "distillation algorithm or neural encoder."
        ),
    }
    return X.astype(np.float32), meta


def free_rank_curve(T: np.ndarray, ranks: list[int]) -> list[dict]:
    """R1-style truncated SVD curve (diagnostic correction: report full r sweep)."""
    from opera.r1.factorize import factorized_oracle

    rows = []
    for r in ranks:
        Tr, meta = factorized_oracle(T, r)
        rows.append({"r": int(r), "svd": meta, "Tr_norm": float(np.linalg.norm(Tr))})
    return rows
