"""Ridge query-only oracles in frozen document space. Diagnostic, not a method."""

from __future__ import annotations

import numpy as np


def dense_query_ridge(T: np.ndarray, V0: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """U* = T V0 (V0ᵀ V0 + λI)^{-1}; T̂ = U* V0ᵀ. V0 is (m, d), T is (n, m)."""
    T64 = T.astype(np.float64)
    V = V0.astype(np.float64)
    gram = V.T @ V
    d = gram.shape[0]
    lam = float(ridge)
    gram_r = gram + lam * np.eye(d, dtype=np.float64)
    U = T64 @ np.linalg.solve(gram_r, V.T).T
    That = U @ V.T
    eigs = np.linalg.eigvalsh(gram)
    fro = float(np.linalg.norm(T64 - That) / (np.linalg.norm(T64) + 1e-12))
    meta = {
        "ridge": lam,
        "d": int(d),
        "n": int(T.shape[0]),
        "m": int(T.shape[1]),
        "gram_eig_min": float(eigs[0]),
        "gram_eig_max": float(eigs[-1]),
        "cond_gram": float(eigs[-1] / max(eigs[0], 1e-18)),
        "fro_rel_raw_T": fro,
        "solver": "ridge_normal_equations",
        "claim_boundary": (
            "Free query vectors in frozen MiniLM document space. Not a method. "
            "Does not imply a shared neural query encoder can produce these U*."
        ),
    }
    return That.astype(np.float32), U.astype(np.float32), meta


def dense_query_truncated(T: np.ndarray, V0: np.ndarray, rel_tol: float = 1e-4) -> tuple[np.ndarray, dict]:
    """Project each teacher row onto col(V0) via truncated SVD of V0 (stable).

    T̂ = T A_r A_rᵀ where A_r are left singular vectors of V0 with
    σ_i / σ_max ≥ rel_tol. This is the numerically honest version of
    min_U ||T − U V0ᵀ||_F when V0 is rank-deficient.
    """
    T64 = T.astype(np.float64)
    A, s, _ = np.linalg.svd(V0.astype(np.float64), full_matrices=False)
    keep = s > (float(rel_tol) * float(s[0]) + 1e-18)
    r_eff = int(keep.sum())
    Ar = A[:, keep]
    That = (T64 @ Ar) @ Ar.T
    energy = float((s[:r_eff] ** 2).sum() / ((s ** 2).sum() + 1e-12))
    fro = float(np.linalg.norm(T64 - That) / (np.linalg.norm(T64) + 1e-12))
    meta = {
        "solver": "truncated_colspace_projection",
        "rel_tol": float(rel_tol),
        "r_eff": r_eff,
        "d": int(V0.shape[1]),
        "singular_head": s[: min(16, s.size)].tolist(),
        "energy_kept": energy,
        "fro_rel_raw_T": fro,
    }
    return That.astype(np.float32), meta


def masked_query_truncated(
    T: np.ndarray,
    V0: np.ndarray,
    M: np.ndarray,
    rel_tol: float = 1e-4,
    ridge: float = 1e-3,
    center_observed: bool = False,
    zscore_observed: bool = False,
) -> tuple[np.ndarray, dict]:
    """Fit each query's scores in col(V0) from Ω only, then evaluate on all docs.

    center_observed / zscore_observed use only Ω (no leak of held-out teacher
    scores). Ranking C is invariant to per-query shift and positive scale.
    """
    del ridge  # kept for call-site compatibility; lstsq rcond is the stabilizer
    T64 = T.astype(np.float64)
    A, s, _ = np.linalg.svd(V0.astype(np.float64), full_matrices=False)
    keep = s > (float(rel_tol) * float(s[0]) + 1e-18)
    r_eff = int(keep.sum())
    Ar = A[:, keep]
    Mb = M.astype(bool)
    n = T64.shape[0]
    That = np.empty_like(T64)
    obs_sse = 0.0
    n_obs = 0
    rcond = float(rel_tol)
    for i in range(n):
        js = np.flatnonzero(Mb[i])
        if js.size == 0:
            That[i] = 0.0
            continue
        B = Ar[js]
        tj = T64[i, js].copy()
        if center_observed or zscore_observed:
            tj = tj - tj.mean()
            if zscore_observed:
                sd = float(tj.std())
                if sd > 1e-8:
                    tj = tj / sd
        coef, *_ = np.linalg.lstsq(B, tj, rcond=rcond)
        That[i] = Ar @ coef
        pred = B @ coef
        obs_sse += float(np.sum((tj - pred) ** 2))
        n_obs += int(js.size)
    meta = {
        "solver": "truncated_colspace_masked_lstsq",
        "r_eff": r_eff,
        "n_obs": int(n_obs),
        "obs_mse": obs_sse / max(n_obs, 1),
        "rcond": rcond,
        "center_observed": bool(center_observed),
        "zscore_observed": bool(zscore_observed),
    }
    return That.astype(np.float32), meta


def masked_query_ridge(
    T: np.ndarray,
    V0: np.ndarray,
    M: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, dict]:
    """Per-query u_i from Ω_i only, then score against all frozen docs."""
    T64 = T.astype(np.float64)
    V = V0.astype(np.float64)
    Mb = M.astype(bool)
    n, m = T64.shape
    d = V.shape[1]
    lam = float(ridge)
    I = np.eye(d, dtype=np.float64)
    That = np.empty_like(T64)
    obs_sse = 0.0
    n_obs = 0
    for i in range(n):
        js = np.flatnonzero(Mb[i])
        if js.size == 0:
            That[i] = 0.0
            continue
        Vj = V[js]
        tj = T64[i, js]
        gram = Vj.T @ Vj + lam * I
        u = np.linalg.solve(gram, Vj.T @ tj)
        That[i] = V @ u
        pred = Vj @ u
        obs_sse += float(np.sum((tj - pred) ** 2))
        n_obs += int(js.size)
    meta = {
        "ridge": lam,
        "n_obs": int(n_obs),
        "obs_mse": obs_sse / max(n_obs, 1),
        "claim_boundary": (
            "Per-query ridge on the OPD Top-K mask, scored on the full frozen "
            "document panel. Diagnostic availability in actual student geometry."
        ),
    }
    return That.astype(np.float32), meta
