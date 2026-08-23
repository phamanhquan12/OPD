"""Rank/classification metrics without sklearn."""

from __future__ import annotations

import numpy as np


def _mask(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(a) & np.isfinite(b)
    return np.asarray(a)[m], np.asarray(b)[m]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    x, y = _mask(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    if x.size < 5:
        return float("nan")
    ra = np.argsort(np.argsort(x))
    rb = np.argsort(np.argsort(y))
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra.astype(np.float64), rb.astype(np.float64))[0, 1])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x, y = _mask(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    if x.size < 5 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    a, b = _mask(np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64))
    if a.size < 5:
        return float("nan")
    ss_res = float(np.sum((a - b) ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    if ss_tot < 1e-18:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def _average_ranks(x: np.ndarray) -> np.ndarray:
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0 or y.size < 5:
        return float("nan")
    ranks = _average_ranks(s)
    u = float(ranks[y].sum() - n_pos * (n_pos + 1) / 2.0)
    return u / (n_pos * n_neg)


def auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(np.int32)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    n_pos = int(y.sum())
    if n_pos == 0 or y.size < 5:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y, dtype=np.float64)
    prec = tp / np.arange(1, y.size + 1, dtype=np.float64)
    rec = tp / float(n_pos)
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    trapz = getattr(np, "trapezoid", np.trapz)
    return float(trapz(prec, rec))


def brier(y_true: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    q = np.asarray(p, dtype=np.float64)
    m = np.isfinite(q) & np.isfinite(y)
    if int(m.sum()) < 5:
        return float("nan")
    return float(np.mean((q[m] - y[m]) ** 2))


def gaussian_harm_prob(mu: np.ndarray, log_var: np.ndarray) -> np.ndarray:
    """P(ρ < 0) under N(μ, σ²)."""
    mu = np.asarray(mu, dtype=np.float64)
    lv = np.clip(np.asarray(log_var, dtype=np.float64), -8.0, 4.0)
    sig = np.exp(0.5 * lv)
    z = np.zeros_like(mu)
    m = sig > 1e-12
    z[m] = -mu[m] / (sig[m] * np.sqrt(2.0))
    # 0.5 * (1 + erf(z))
    from math import erf as math_erf

    erf_np = np.vectorize(lambda t: math_erf(float(t)), otypes=[np.float64])
    return 0.5 * (1.0 + erf_np(z))


def regression_pack(y: np.ndarray, yhat: np.ndarray) -> dict:
    return {
        "spearman": spearman(y, yhat),
        "pearson": pearson(y, yhat),
        "r2": r2_score(y, yhat),
        "n": int(np.isfinite(y).sum()),
    }


def harm_pack(y_harm: np.ndarray, harm_score: np.ndarray, p_harm: np.ndarray | None = None) -> dict:
    out = {
        "auroc": auroc(y_harm, harm_score),
        "auprc": auprc(y_harm, harm_score),
        "harm_rate": float(np.mean(y_harm)) if y_harm.size else float("nan"),
    }
    if p_harm is not None:
        out["brier"] = brier(y_harm, p_harm)
    return out


def best_auroc(y_harm: np.ndarray, feat: np.ndarray) -> tuple[float, int]:
    """Best of feat vs -feat as a harm score. Returns (auroc, sign) with sign in {+1,-1}."""
    a = auroc(y_harm, feat)
    b = auroc(y_harm, -feat)
    if not np.isfinite(a) and not np.isfinite(b):
        return float("nan"), 1
    if (not np.isfinite(a)) or (np.isfinite(b) and b > a):
        return float(b), -1
    return float(a), 1
