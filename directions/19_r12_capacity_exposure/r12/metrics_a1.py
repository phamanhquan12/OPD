"""A1 metrics. Explanatory only — never used as pair weights."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def softmax_entropy_np(scores: np.ndarray, tau: float) -> np.ndarray:
    x = scores.astype(np.float64) / max(tau, 1e-12)
    x = x - x.max(axis=-1, keepdims=True)
    p = np.exp(x)
    p = p / p.sum(axis=-1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=-1)


def calibrate_tau_median(scores: np.ndarray, target_h: float, lo=1e-4, hi=1e3, iters=60) -> float:
    """Binary search τ so median slate entropy ≈ target_h."""
    def med(tau):
        return float(np.median(softmax_entropy_np(scores, tau)))

    if med(hi) < target_h:
        return float("nan")
    if med(lo) > target_h:
        return float("nan")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if med(mid) < target_h:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def pair_sign_matrix(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scores (k,) -> triu signs and validity (no ties)."""
    k = scores.shape[-1]
    ii, jj = np.triu_indices(k, 1)
    d = np.sign(scores[ii] - scores[jj])
    return d, d != 0


def novelty(s: np.ndarray, t: np.ndarray) -> float:
    ds, vs = pair_sign_matrix(s)
    dt, vt = pair_sign_matrix(t)
    m = vs & vt
    if not m.any():
        return 0.0
    return float(np.mean(ds[m] != dt[m]))


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    da, va = pair_sign_matrix(a)
    db, vb = pair_sign_matrix(b)
    m = va & vb
    if not m.any():
        return 1.0
    return float(np.mean(da[m] == db[m]))


def kendall_like(s: np.ndarray, t: np.ndarray) -> float:
    """τ_b-style: 1 - 2 * disagreement among non-tied pairs."""
    nu = novelty(s, t)
    return 1.0 - 2.0 * nu


def pairwise_acc(scores: np.ndarray, y: np.ndarray) -> float:
    """y = +1 if doc_i > doc_j else -1. scores aligned to pair list? 
    Here scores is (k,), y_pairs built externally."""
    raise NotImplementedError


def graded_ndcg(ranked_ids: list[str], qrel: dict, k: int = 10) -> float:
    dcg = 0.0
    for i, d in enumerate(ranked_ids[:k]):
        g = int(qrel.get(d, 0) or 0)
        if g > 0:
            dcg += g / math.log2(i + 2)
    gains = sorted((int(v or 0) for v in qrel.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains) if g > 0)
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at(ranked_ids: list[str], qrel: dict, k: int = 10) -> float:
    for i, d in enumerate(ranked_ids[:k]):
        if int(qrel.get(d, 0) or 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def binary_ndcg(ranked_rows: list[int], gold: set[int], k: int = 10) -> float:
    dcg = 0.0
    for i, r in enumerate(ranked_rows[:k]):
        if r in gold:
            dcg += 1.0 / math.log2(i + 2)
    n_rel = min(k, len(gold))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))
    return dcg / idcg if idcg else 0.0


def mrr_binary(ranked_rows: list[int], gold: set[int], k: int = 10) -> float:
    for i, r in enumerate(ranked_rows[:k]):
        if r in gold:
            return 1.0 / (i + 1)
    return 0.0


def recall_binary(ranked_rows: list[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    return sum(1 for r in ranked_rows[:k] if r in gold) / len(gold)


def kappa_query_emb(s: np.ndarray, t: np.ndarray, d_slate: np.ndarray) -> dict:
    """Reachability proxy: project r=t̃−s̃ onto col(centered slate doc embeddings).

    This is the query-embedding Jacobian, not ∂s/∂θ over all encoder weights.
    Explanatory only.
    """
    s = np.asarray(s, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(d_slate, dtype=np.float64)
    s_c = s - s.mean()
    t_c = t - t.mean()
    r = t_c - s_c
    d_c = d - d.mean(axis=0, keepdims=True)
    rn = float(r @ r)
    if rn < 1e-18:
        return {"kappa": 1.0, "r_perp": 0.0, "residual2": 0.0, "r2": 0.0}
    x, *_ = np.linalg.lstsq(d_c, r, rcond=1e-6)
    pr = d_c @ x
    res = r - pr
    res2 = float(res @ res)
    return {
        "kappa": float((pr @ pr) / (rn + 1e-12)),
        "r_perp": float(res2 / (rn + 1e-12)),
        "residual2": res2,
        "r2": rn,
    }


def slate_dist_stats(student_scores: np.ndarray, teacher_logits: np.ndarray,
                     tau_s: float, tau_t: float) -> dict:
    """H, max-p, reverse-KL. Used for τ preflight. Keep calibrated τ; do not set τ_S=1."""
    s = np.asarray(student_scores, dtype=np.float64)
    t = np.asarray(teacher_logits, dtype=np.float64)
    if s.ndim == 1:
        s = s[None, :]
        t = t[None, :]
    hs = softmax_entropy_np(s, tau_s)
    ht = softmax_entropy_np(t, tau_t)
    kl = reverse_kl_np(s, t, tau_s, tau_t)
    z_s = s / max(tau_s, 1e-12)
    z_s = z_s - z_s.max(axis=-1, keepdims=True)
    ps = np.exp(z_s)
    ps = ps / ps.sum(axis=-1, keepdims=True)
    z_t = t / max(tau_t, 1e-12)
    z_t = z_t - z_t.max(axis=-1, keepdims=True)
    pt = np.exp(z_t)
    pt = pt / pt.sum(axis=-1, keepdims=True)
    return {
        "H_s": float(np.mean(hs)),
        "H_t": float(np.mean(ht)),
        "max_ps": float(ps.max(axis=-1).mean()),
        "max_pt": float(pt.max(axis=-1).mean()),
        "kl": float(np.mean(kl)),
        "tau_s": float(tau_s),
        "tau_t": float(tau_t),
        "n": int(s.shape[0]),
        "log32": float(math.log(32)),
    }


def reverse_kl_np(student: np.ndarray, teacher: np.ndarray, tau_s: float, tau_t: float) -> np.ndarray:
    s = torch.from_numpy(np.asarray(student, dtype=np.float32))
    t = torch.from_numpy(np.asarray(teacher, dtype=np.float32))
    if s.ndim == 1:
        s = s.unsqueeze(0)
        t = t.unsqueeze(0)
    log_ps = F.log_softmax(s / tau_s, dim=-1)
    log_pt = F.log_softmax(t / tau_t, dim=-1)
    kl = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
    return kl.numpy()
