"""Teacher SVD modes and observability coefficients (diagnostic)."""

from __future__ import annotations

import numpy as np

from opera.r1.factorize import row_center

BANDS = (
    ("1-16", 0, 16),
    ("17-64", 16, 64),
    ("65-128", 64, 128),
    ("129-256", 128, 256),
    ("257-384", 256, 384),
    ("385-end", 384, None),
)


def teacher_svd(T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return row-centered Tc and economy SVD Tc = U diag(s) Vt."""
    Tc = row_center(T.astype(np.float64))
    U, s, Vt = np.linalg.svd(Tc, full_matrices=False)
    return Tc, U, s, Vt


def mode_recovery(That: np.ndarray, U: np.ndarray, s: np.ndarray, Vt: np.ndarray) -> np.ndarray:
    """a_ℓ = ⟨T̂, T_ℓ⟩_F / ||T_ℓ||_F² = (u_ℓᵀ T̂ v_ℓ) / σ_ℓ.

    Ideal: a_ℓ ≈ 1. Near 0 means that teacher mode is absent from T̂.
    """
    V = Vt.T
    inner = np.einsum("ir,ij,jr->r", U, That.astype(np.float64), V)
    return inner / (s + 1e-12)


def observed_mode_energy(
    M: np.ndarray, U: np.ndarray, s: np.ndarray, Vt: np.ndarray
) -> np.ndarray:
    """Solver-free: ||P_Ω T_ℓ||_F² / ||T_ℓ||_F² for each mode.

    For a mask independent of T_ℓ this is ≈ K/m. Excess/deficit vs that
    baseline is the endogenous observability of the mode under Ω.
    """
    Mb = M.astype(np.float64)
    # ||M ⊙ (σ u vᵀ)||_F² / σ² = ||(M ⊙ (u vᵀ))||_F² = Σ_{ij} M_ij u_i² v_j²
    u2 = U * U
    v2 = Vt * Vt
    # (n, r)ᵀ (n, m) (m, r) → (r,) wait: u2.T @ Mb @ v2.T
    # u2 is (n, r), v2 is (r, m) as Vt*Vt
    frac = np.einsum("ir,ij,rj->r", u2, Mb, v2)
    return frac


def band_means(a: np.ndarray, n_modes: int | None = None) -> dict[str, float]:
    n = int(n_modes if n_modes is not None else a.shape[0])
    out = {}
    for name, lo, hi in BANDS:
        h = n if hi is None else min(hi, n)
        if lo >= h:
            continue
        out[name] = float(np.mean(a[lo:h]))
    return out


def energy_weighted_recovery(a: np.ndarray, s: np.ndarray, lo: int, hi: int) -> float:
    w = s[lo:hi] ** 2
    if w.size == 0 or float(w.sum()) <= 0:
        return float("nan")
    return float((a[lo:hi] * w).sum() / w.sum())
