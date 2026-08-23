"""R5 globally-good query targets z* and corrections δ* = z* − z0. Not a method."""

from __future__ import annotations

import numpy as np

from opera.r2.mask import topk_mask
from opera.r5.oracle import dense_query_truncated, masked_query_truncated


def query_vectors_from_scores(That: np.ndarray, V0: np.ndarray, rel_tol: float) -> np.ndarray:
    """Min-norm Z such that V0 Zᵀ ≈ Thatᵀ, using the truncated SVD of V0."""
    A, s, Vt = np.linalg.svd(V0.astype(np.float64), full_matrices=False)
    keep = s > (float(rel_tol) * float(s[0]) + 1e-18)
    Ar = A[:, keep]
    invs = 1.0 / np.clip(s[keep], 1e-18, None)
    return ((That.astype(np.float64) @ Ar) * invs) @ Vt[keep]


def unit_rows(Z: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.clip(nrm, 1e-12, None)


def build_oracle_targets(
    T: np.ndarray,
    S0: np.ndarray,
    V0: np.ndarray,
    Z0: np.ndarray,
    *,
    k: int,
    rel_tol: float,
) -> dict:
    """Primary z* = R5 available oracle (obs-centered, θ0 Top-K, col(V0))."""
    M = topk_mask(S0, int(k))
    That, meta = masked_query_truncated(
        T, V0, M, rel_tol=rel_tol, center_observed=True,
    )
    Z_star = query_vectors_from_scores(That, V0, rel_tol)
    recon = Z_star @ V0.T
    That_full, meta_full = dense_query_truncated(T, V0, rel_tol=rel_tol)
    Z_full = query_vectors_from_scores(That_full, V0, rel_tol)
    D_star = Z_star - Z0.astype(np.float64)
    nrm0 = np.linalg.norm(Z0, axis=1)
    nrm_s = np.linalg.norm(Z_star, axis=1)
    cos = np.einsum("nd,nd->n", Z0.astype(np.float64), Z_star) / np.clip(nrm0 * nrm_s, 1e-12, None)
    return {
        "That": np.asarray(That, dtype=np.float64),
        "Z_star": Z_star,
        "D_star": D_star,
        "Z_full": Z_full,
        "recon_fro": float(np.linalg.norm(recon - That) / (np.linalg.norm(That) + 1e-12)),
        "mean_l2_z_star": float(nrm_s.mean()),
        "mean_l2_delta": float(np.linalg.norm(D_star, axis=1).mean()),
        "mean_cos_z_star_z0": float(cos.mean()),
        "r_eff": int(meta["r_eff"]),
        "obs_mse": float(meta["obs_mse"]),
        "k": int(k),
        "rel_tol": float(rel_tol),
        "full_r_eff": int(meta_full["r_eff"]),
    }


def kfold_splits(n: int, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n))
    folds = np.array_split(perm, int(n_folds))
    out = []
    for i, te in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(int(n_folds)) if j != i])
        out.append((tr.astype(np.int64), te.astype(np.int64)))
    return out
