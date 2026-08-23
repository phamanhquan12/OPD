"""Forgetting matrix, ranking-agreement decay, correction retention.

Jaccard is |∩|/|∪| (standard). The brief's union/intersection form is inverted;
high Jaccard means the stored support is still the current Top-K.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-12


def pair_agreement(student: np.ndarray, teacher: np.ndarray) -> float:
    """P[sign(ΔS)=sign(ΔT)] on unique pairs with no ties."""
    s = np.asarray(student, dtype=np.float64)
    t = np.asarray(teacher, dtype=np.float64)
    if s.ndim == 1:
        s = s[None, :]
        t = t[None, :]
    k = s.shape[-1]
    ii, jj = np.triu_indices(k, 1)
    ds = np.sign(s[:, ii] - s[:, jj])
    dt = np.sign(t[:, ii] - t[:, jj])
    valid = (ds != 0) & (dt != 0)
    if not valid.any():
        return float("nan")
    return float((ds[valid] == dt[valid]).mean())


def pair_signs(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    k = x.shape[-1]
    ii, jj = np.triu_indices(k, 1)
    return np.sign(x[:, ii] - x[:, jj]), ii, jj


def correction_mask(s_collect: np.ndarray, s_fitted: np.ndarray,
                    teacher: np.ndarray) -> np.ndarray:
    """True where a teacher pair was inverted at collect and fixed after train."""
    dt, _, _ = pair_signs(teacher)
    sc, _, _ = pair_signs(s_collect)
    sf, _, _ = pair_signs(s_fitted)
    valid = (dt != 0) & (sc != 0) & (sf != 0)
    inverted = valid & (sc != dt)
    return inverted & (sf == dt)


def correction_retained(s_later: np.ndarray, teacher: np.ndarray,
                        corrected: np.ndarray) -> float:
    if not corrected.any():
        return float("nan")
    dt, _, _ = pair_signs(teacher)
    sl, _, _ = pair_signs(s_later)
    still = corrected & (sl == dt) & (sl != 0)
    return float(still.sum() / corrected.sum())


def f_hat(l_collect: float, l_fitted: float, l_later: float, eps: float = EPS) -> float:
    """Fraction of the original KL gain that later disappeared.

    0 = retained, 1 = full reversal to collect-time KL, >1 = worse than collect.
    """
    gain = float(l_collect) - float(l_fitted)
    if not math.isfinite(gain) or gain <= eps:
        return float("nan")
    return (float(l_later) - float(l_fitted)) / (gain + eps)


def f_agree(a_fitted: float, a_later: float) -> float:
    """Agreement drop after the bank was fitted. Positive = ranking forgot."""
    if not math.isfinite(a_fitted) or not math.isfinite(a_later):
        return float("nan")
    return float(a_fitted) - float(a_later)


def jaccard_and_overlap(old_rows: np.ndarray, new_rows: np.ndarray) -> dict:
    """Mean per-query Jaccard |∩|/|∪| and overlap |∩|/K."""
    old_rows = np.asarray(old_rows)
    new_rows = np.asarray(new_rows)
    k = int(old_rows.shape[-1])
    jacs, ovs = [], []
    for a, b in zip(old_rows, new_rows):
        sa, sb = set(int(x) for x in a), set(int(x) for x in b)
        inter = len(sa & sb)
        union = len(sa | sb)
        jacs.append(inter / union if union else 0.0)
        ovs.append(inter / k if k else 0.0)
    return {
        "jaccard": float(np.mean(jacs)) if jacs else float("nan"),
        "overlap_at_k": float(np.mean(ovs)) if ovs else float("nan"),
        "n": len(jacs),
    }
