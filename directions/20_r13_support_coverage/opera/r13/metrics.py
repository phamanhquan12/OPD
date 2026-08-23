"""R13-A0 mechanism statistics. No training."""

from __future__ import annotations

import math

import numpy as np

from opera.r13.select import minmax


def softmax(x: np.ndarray, tau: float) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / max(tau, 1e-12)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def summarize(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "mean": float("nan"), "p10": float("nan"), "p25": float("nan"),
                "p50": float("nan"), "p75": float("nan"), "p90": float("nan")}
    qs = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "p10": float(qs[0]),
        "p25": float(qs[1]),
        "p50": float(qs[2]),
        "p75": float(qs[3]),
        "p90": float(qs[4]),
    }


def eight_bin_entropy(tilde: np.ndarray, n_bins: int = 8) -> float:
    """Shannon entropy (nats) of equal-width bins on [0,1]. SIGIR 2026 Table 3 convention."""
    t = np.clip(np.asarray(tilde, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bins[-1] = 1.0 + 1e-12
    hist, _ = np.histogram(t, bins=bins)
    p = hist.astype(np.float64)
    z = p.sum()
    if z <= 0:
        return 0.0
    p = p / z
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def sigir_diversity(pool_t: np.ndarray, idx: np.ndarray) -> dict:
    """Min-max teacher scores on the full pool, then Coverage/H/σ of the selected subset."""
    tilde_pool = minmax(pool_t)
    sel = tilde_pool[np.asarray(idx, dtype=np.int64)]
    return {
        "coverage": float(sel.max() - sel.min()) if sel.size else 0.0,
        "H_bin": eight_bin_entropy(sel),
        "sigma": float(np.std(sel)) if sel.size else 0.0,
    }


def mass_outside_top(p: np.ndarray, cut: int) -> float:
    return float(p[cut:].sum()) if p.size > cut else 0.0


def teacher_recall(t: np.ndarray, cut: int, k_t: int) -> float:
    """Fraction of teacher-top k_t (in the pool) that sit in student Top-cut."""
    k_t = min(k_t, t.size)
    top_t = set(np.argsort(-np.asarray(t))[:k_t].tolist())
    head = set(range(min(cut, t.size)))
    return len(top_t & head) / k_t


def pair_inversion_rate(t: np.ndarray, cut: int) -> float:
    """P(t_o > t_i) over i in student head, o outside. Per-query pair mean."""
    t = np.asarray(t, dtype=np.float64)
    m = t.size
    if cut <= 0 or cut >= m:
        return float("nan")
    head = t[:cut]
    tail = t[cut:]
    # mean over pairs: (1/(|H||T|)) sum 1[t_o > t_i]
    return float(np.mean(tail[:, None] > head[None, :]))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    def ranks(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(x.size, dtype=np.float64)
        r[order] = np.arange(1, x.size + 1, dtype=np.float64)
        return r
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt(float(ra @ ra) * float(rb @ rb))
    if den < 1e-18:
        return float("nan")
    return float((ra @ rb) / den)


def teacher_given_student_bins(s: np.ndarray, t: np.ndarray, n_bins: int = 8) -> list[float]:
    tilde_s = minmax(s)
    t = np.asarray(t, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (tilde_s >= lo) & (tilde_s < hi if b < n_bins - 1 else tilde_s <= hi + 1e-12)
        out.append(float(np.mean(t[mask])) if mask.any() else float("nan"))
    return out


def json_clean(o):
    if isinstance(o, dict):
        return {k: json_clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [json_clean(v) for v in o]
    if isinstance(o, tuple):
        return [json_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not math.isfinite(v) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return json_clean(o.tolist())
    return o


def cross_boundary_yield(pool_ranks: np.ndarray, teacher: np.ndarray, cut: int = 32) -> dict:
    """Y_cross and N_cross-inv on a selected K-slate. Ranks are 0-based in the M-pool."""
    r = np.asarray(pool_ranks, dtype=np.int64)
    t = np.asarray(teacher, dtype=np.float64)
    h = np.where(r < cut)[0]
    l = np.where(r >= cut)[0]
    if h.size == 0 or l.size == 0:
        return {
            "Y_cross": float("nan"),
            "N_cross_inv": 0,
            "n_pairs": 0,
            "n_head": int(h.size),
            "n_tail": int(l.size),
        }
    inv = t[l][:, None] > t[h][None, :]
    return {
        "Y_cross": float(inv.mean()),
        "N_cross_inv": int(inv.sum()),
        "n_pairs": int(inv.size),
        "n_head": int(h.size),
        "n_tail": int(l.size),
    }


def cross_boundary_agreement(pool_ranks: np.ndarray, student: np.ndarray,
                             teacher: np.ndarray, cut: int = 32) -> float:
    r = np.asarray(pool_ranks, dtype=np.int64)
    s = np.asarray(student, dtype=np.float64)
    t = np.asarray(teacher, dtype=np.float64)
    h = np.where(r < cut)[0]
    l = np.where(r >= cut)[0]
    if h.size == 0 or l.size == 0:
        return float("nan")
    ds = np.sign(s[h][None, :] - s[l][:, None])
    dt = np.sign(t[h][None, :] - t[l][:, None])
    valid = (ds != 0) & (dt != 0)
    if not valid.any():
        return float("nan")
    return float(np.mean(ds[valid] == dt[valid]))


def yield_by_tail_band(pool_ranks: np.ndarray, teacher: np.ndarray, cut: int = 32) -> dict:
    r = np.asarray(pool_ranks, dtype=np.int64)
    t = np.asarray(teacher, dtype=np.float64)
    h = np.where(r < cut)[0]
    out = {}
    for name, lo, hi in (("mid_33_96", cut, 96), ("far_97_256", 96, 10**9)):
        l = np.where((r >= lo) & (r < hi))[0]
        if h.size == 0 or l.size == 0:
            out[name] = float("nan")
            continue
        out[name] = float(np.mean(t[l][:, None] > t[h][None, :]))
    return out


def eta(sc: float, top: float, oracle: float) -> float:
    den = oracle - top
    if abs(den) < 1e-9:
        return float("nan")
    return float((sc - top) / den)
