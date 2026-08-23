"""Wilson intervals, pair expansion, risk–coverage. Qrels only on judged unequal pairs."""

from __future__ import annotations

import math

import numpy as np

from opera.r10.metrics import auprc, auroc, brier


def wilson_interval(k: np.ndarray, n: int, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=np.float64)
    n = float(n)
    if n <= 0:
        nan = np.full_like(k, np.nan)
        return nan, nan
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / den
    return center - half, center + half


def pair_index(k: int) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.triu_indices(k, k=1)
    return i.astype(np.int32), j.astype(np.int32)


def expand_pairs(
    t_det: np.ndarray,
    t_mc: np.ndarray,
    tau_t: float,
    alpha: float = 0.05,
    m_use: int | None = None,
) -> dict:
    """t_det (K,), t_mc (M, K)."""
    t_mc = np.asarray(t_mc, dtype=np.float64)
    if m_use is not None:
        t_mc = t_mc[: int(m_use)]
    m, k = t_mc.shape
    ii, jj = pair_index(k)
    d_mc = t_mc[:, ii] - t_mc[:, jj]
    n_gt = (d_mc > 0).sum(axis=0)
    p_hat = n_gt / float(m)
    z = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else _z_from_alpha(alpha)
    lo, hi = wilson_interval(n_gt, m, z=z)
    det = np.asarray(t_det, dtype=np.float64)
    d_det = det[ii] - det[jj]
    # 2-doc softmax entropy of the point estimate
    logit = np.stack([det[ii] / tau_t, det[jj] / tau_t], axis=0)
    logit = logit - logit.max(axis=0, keepdims=True)
    p2 = np.exp(logit)
    p2 = p2 / p2.sum(axis=0, keepdims=True)
    h_pair = -(p2 * np.log(np.clip(p2, 1e-12, 1.0))).sum(axis=0)
    return {
        "i": ii,
        "j": jj,
        "p_hat": p_hat.astype(np.float64),
        "n_i_gt_j": n_gt.astype(np.int16),
        "ci_low": lo,
        "ci_high": hi,
        "credible_i_gt_j": lo > 0.5,
        "credible_j_gt_i": hi < 0.5,
        "unresolved": (lo <= 0.5) & (hi >= 0.5),
        "det_margin": d_det,
        "pair_entropy": h_pair,
        "mean_mc_margin": d_mc.mean(axis=0),
        "std_mc_margin": d_mc.std(axis=0, ddof=1) if m > 1 else np.zeros(len(ii)),
    }


def _z_from_alpha(alpha: float) -> float:
    # crude inverse-erf for 0.01/0.05/0.10
    table = {0.01: 2.5758293035489004, 0.05: 1.959963984540054, 0.10: 1.6448536269514722}
    return table.get(round(alpha, 2), 1.959963984540054)


def slate_entropy(t: np.ndarray, tau: float) -> float:
    x = np.asarray(t, dtype=np.float64) / float(tau)
    x = x - x.max()
    p = np.exp(x)
    p = p / p.sum()
    return float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum())


def risk_coverage(correct: np.ndarray, score: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """Higher score = keep first (more confident). correct is 1 if teacher sign matches qrels."""
    c = np.asarray(correct).astype(np.int32)
    s = np.asarray(score, dtype=np.float64)
    m = np.isfinite(s) & np.isfinite(c)
    c, s = c[m], s[m]
    n = c.size
    if n < 10:
        return {"coverage": [], "risk": [], "n": int(n)}
    order = np.argsort(-s, kind="mergesort")
    c = c[order]
    if grid is None:
        grid = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cov, risk = [], []
    for g in grid:
        k = max(1, int(math.ceil(float(g) * n)))
        k = min(k, n)
        kept = c[:k]
        cov.append(float(k / n))
        risk.append(float(1.0 - kept.mean()))
    return {"coverage": cov, "risk": risk, "n": int(n), "grid": grid.tolist()}


def judged_correct(rel_i: np.ndarray, rel_j: np.ndarray, det_margin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs with both judged and unequal rel. teacher_correct uses point-estimate sign."""
    ok = np.isfinite(rel_i) & np.isfinite(rel_j) & (rel_i != rel_j)
    gold = np.sign(rel_i - rel_j)
    pred = np.sign(det_margin)
    # sign 0 (tie) counts as incorrect
    correct = (gold == pred) & (pred != 0)
    return ok, correct


def selector_pack(correct: np.ndarray, mask: np.ndarray, scores: dict[str, np.ndarray]) -> dict:
    y = correct[mask].astype(np.int32)
    out = {"n_judged": int(mask.sum()), "n_correct": int(y.sum()), "acc": float(y.mean()) if y.size else float("nan")}
    for name, sc in scores.items():
        s = sc[mask]
        out[name] = {
            "auroc": auroc(y, s),
            "auprc": auprc(y, s),
            "risk_coverage": risk_coverage(y, s),
        }
    # p_hat as probability of the *asserted* direction being correct:
    # if we take max(p, 1-p) as confidence that the majority sign is right
    return out
