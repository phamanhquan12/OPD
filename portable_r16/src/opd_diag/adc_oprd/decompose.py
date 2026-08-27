from __future__ import annotations

import numpy as np


def weighted_l2(residual: np.ndarray, weight: np.ndarray) -> float:
    w = np.asarray(weight, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    return float(np.sqrt(np.nansum(w * r * r) / max(np.nansum(w), 1e-12)))


def sequential_project(y: np.ndarray, components: list[np.ndarray], weight: np.ndarray) -> list[np.ndarray]:
    """Greedy orthogonalization in the same weighted L2 inner product."""
    w = np.asarray(weight, dtype=np.float64)
    rem = np.asarray(y, dtype=np.float64).copy()
    out = []
    for c in components:
        c = np.asarray(c, dtype=np.float64)
        num = np.nansum(w * rem * c)
        den = np.nansum(w * c * c)
        coef = num / den if den > 1e-12 else 0.0
        proj = coef * c
        out.append(proj)
        rem = rem - proj
    out.append(rem)
    return out
