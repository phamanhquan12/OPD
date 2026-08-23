"""Finite-slate identifiable query subspace. Diagnostic math, not a method."""

from __future__ import annotations

import numpy as np


def center_rows(A: np.ndarray) -> np.ndarray:
    """C A with C = I - 11ᵀ/n on the row axis."""
    return A - A.mean(axis=0, keepdims=True)


def svd_space(X: np.ndarray, rcond: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (Vt_r, s_kept, rank) for row(X) via SVD of X (K, d)."""
    U, s, Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
    if s.size == 0 or float(s[0]) <= 0:
        d = int(X.shape[1])
        return np.zeros((0, d), dtype=np.float64), s, 0
    keep = s > (float(rcond) * float(s[0]) + 1e-18)
    r = int(keep.sum())
    return Vt[keep], s[keep], r


def projector_P(X: np.ndarray, rcond: float) -> tuple[np.ndarray, dict]:
    """P = X⁺ X, projector onto row(X) ⊂ R^d."""
    Vt_r, s, r = svd_space(X, rcond)
    d = int(X.shape[1])
    if r == 0:
        P = np.zeros((d, d), dtype=np.float64)
    else:
        P = Vt_r.T @ Vt_r
    meta = {
        "rank": r,
        "dim_ker": int(d - r),
        "s_max": float(s[0]) if s.size else 0.0,
        "s_min_kept": float(s[-1]) if s.size else 0.0,
        "d": d,
        "K": int(X.shape[0]),
    }
    return P, meta


def apply_pinv(X: np.ndarray, y: np.ndarray, rcond: float) -> np.ndarray:
    """X⁺ y, X (K, d), y (K,)."""
    return np.linalg.lstsq(X.astype(np.float64), y.astype(np.float64), rcond=rcond)[0]


def min_norm_from_zero(X: np.ndarray, y: np.ndarray, rcond: float) -> np.ndarray:
    """z = X⁺ y. Unidentified component is 0."""
    return apply_pinv(X, y, rcond)


def min_change_from_z0(X: np.ndarray, y: np.ndarray, z0: np.ndarray, rcond: float) -> np.ndarray:
    """Δz* = X⁺ (y − X z0); z+ = z0 + Δz* ∈ z0 + row(X)."""
    resid = y.astype(np.float64) - X.astype(np.float64) @ z0.astype(np.float64)
    return z0.astype(np.float64) + apply_pinv(X, resid, rcond)


def rewind_unidentified(z: np.ndarray, z0: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Keep identified component of z; restore unidentified from z0."""
    I = np.eye(P.shape[0], dtype=np.float64)
    return P @ z.astype(np.float64) + (I - P) @ z0.astype(np.float64)


def unit_rows(Z: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.clip(nrm, 1e-12, None)


def unidentified_energy(z: np.ndarray, P: np.ndarray) -> float:
    """||(I−P)z||² / ||z||²."""
    z = z.astype(np.float64)
    den = float(z @ z)
    if den < 1e-18:
        return float("nan")
    I = np.eye(P.shape[0], dtype=np.float64)
    u = (I - P) @ z
    return float((u @ u) / den)


def unsupported_fraction(z: np.ndarray, z0: np.ndarray, P: np.ndarray) -> float:
    """||(I−P)(z−z0)||² / ||z−z0||²."""
    dz = z.astype(np.float64) - z0.astype(np.float64)
    den = float(dz @ dz)
    if den < 1e-18:
        return float("nan")
    I = np.eye(P.shape[0], dtype=np.float64)
    u = (I - P) @ dz
    return float((u @ u) / den)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 5:
        return float("nan")
    ra = np.argsort(np.argsort(a[m]))
    rb = np.argsort(np.argsort(b[m]))
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def per_query_jaccard(ref: np.ndarray, other: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, ref.shape[1])
    a = np.argpartition(-ref, kth=k - 1, axis=1)[:, :k]
    b = np.argpartition(-other, kth=k - 1, axis=1)[:, :k]
    out = np.empty(ref.shape[0], dtype=np.float64)
    for i in range(ref.shape[0]):
        sa, sb = set(a[i].tolist()), set(b[i].tolist())
        out[i] = len(sa & sb) / len(sa | sb) if sa or sb else 1.0
    return out
