"""Teacher relevance signatures, query relations, linear CKA."""

from __future__ import annotations

import numpy as np

from opera.r13.metrics import spearman


def row_zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return (x - mu) / (sd + eps)


def cosine_gram(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True) + eps
    u = x / n
    return u @ u.T


def offdiag(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    m = ~np.eye(n, dtype=bool)
    return a[m]


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Linear CKA (Kornblith et al.). X, Y are (n × d1), (n × d2)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 3:
        return float("nan")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    num = float(np.linalg.norm(xty, "fro") ** 2)
    den = float(np.linalg.norm(xtx, "fro") * np.linalg.norm(yty, "fro"))
    if den < eps:
        return float("nan")
    return num / den


def relation_mse(r_s: np.ndarray, r_t: np.ndarray) -> float:
    d = offdiag(r_s) - offdiag(r_t)
    return float(np.mean(d * d)) if d.size else float("nan")


def summarize_offdiag(r: np.ndarray) -> dict:
    v = offdiag(r)
    if v.size == 0:
        return {"n_pairs": 0, "mean": float("nan"), "std": float("nan"),
                "p10": float("nan"), "p50": float("nan"), "p90": float("nan"),
                "frac_gt_0.5": float("nan")}
    return {
        "n_pairs": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "p10": float(np.quantile(v, 0.10)),
        "p50": float(np.quantile(v, 0.50)),
        "p90": float(np.quantile(v, 0.90)),
        "frac_gt_0.5": float(np.mean(v > 0.5)),
    }


def hist_offdiag(r: np.ndarray, bins: np.ndarray | None = None) -> dict:
    edges = np.linspace(-1.0, 1.0, 11) if bins is None else np.asarray(bins)
    v = offdiag(r)
    counts, _ = np.histogram(v, bins=edges)
    return {
        "edges": [float(x) for x in edges],
        "counts": [int(x) for x in counts],
    }


def pick_anchors(rows: np.ndarray, m: int, seed: int) -> np.ndarray:
    """Student-only. Unique corpus rows from the retrieved union; no teacher."""
    flat = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
    rng = np.random.default_rng(int(seed))
    if flat.size <= m:
        return flat
    return rng.choice(flat, size=int(m), replace=False)


def topk_id_sets(scores: np.ndarray, doc_ids: list[list[str]], k: int) -> list[frozenset[str]]:
    s = np.asarray(scores)
    out: list[frozenset[str]] = []
    kk = min(int(k), s.shape[1])
    for i in range(s.shape[0]):
        idx = np.argpartition(-s[i], kth=kk - 1)[:kk]
        out.append(frozenset(doc_ids[i][int(j)] for j in idx))
    return out


def pairwise_jaccard(sets: list[frozenset[str]]) -> np.ndarray:
    n = len(sets)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        a = sets[i]
        out[i, i] = 1.0
        for j in range(i + 1, n):
            b = sets[j]
            u = len(a | b)
            v = (len(a & b) / u) if u else 0.0
            out[i, j] = out[j, i] = v
    return out


def triu_spearman(a: np.ndarray, b: np.ndarray) -> float:
    n = a.shape[0]
    ii, jj = np.triu_indices(n, k=1)
    return spearman(a[ii, jj], b[ii, jj])


def pick_disjoint_anchors(rows: np.ndarray, m_a: int, m_b: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two student-only probe sets. Chosen before teacher scoring. A ∩ B = ∅."""
    flat = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
    need = int(m_a) + int(m_b)
    if flat.size < need:
        raise ValueError(f"union {flat.size} < m_a+m_b {need}")
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(flat, size=need, replace=False)
    return chosen[: int(m_a)].copy(), chosen[int(m_a):].copy()


def neighbor_idx(r: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(r, dtype=np.float64).copy()
    np.fill_diagonal(x, -np.inf)
    kk = min(int(k), x.shape[1] - 1)
    return np.argpartition(-x, kth=kk - 1, axis=1)[:, :kk]


def nn_overlap_at_k(r_a: np.ndarray, r_b: np.ndarray, k: int) -> float:
    na = neighbor_idx(r_a, k)
    nb = neighbor_idx(r_b, k)
    hits = [len(set(na[i].tolist()) & set(nb[i].tolist())) for i in range(na.shape[0])]
    return float(np.mean(hits) / max(int(k), 1))


def shuffle_nn_overlap(r_a: np.ndarray, r_b: np.ndarray, k: int, n_shuffle: int, seed: int) -> dict:
    """Reassign view-B neighborhoods to random queries."""
    obs = nn_overlap_at_k(r_a, r_b, k)
    na = neighbor_idx(r_a, k)
    nb = neighbor_idx(r_b, k)
    rng = np.random.default_rng(int(seed))
    nulls = []
    n = r_a.shape[0]
    for _ in range(int(n_shuffle)):
        perm = rng.permutation(n)
        hits = [len(set(na[i].tolist()) & set(nb[perm[i]].tolist())) for i in range(n)]
        nulls.append(float(np.mean(hits) / max(int(k), 1)))
    arr = np.asarray(nulls, dtype=np.float64)
    return {
        "obs": obs,
        "null_mean": float(arr.mean()) if arr.size else float("nan"),
        "null_p95": float(np.quantile(arr, 0.95)) if arr.size else float("nan"),
        "beats_p95": bool(arr.size and obs > float(np.quantile(arr, 0.95))),
        "n_shuffle": int(n_shuffle),
    }


def _resample_pairs(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(idx.size)
    ii, jj = np.triu_indices(n, k=1)
    keep = idx[ii] != idx[jj]
    return idx[ii[keep]], idx[jj[keep]]


def bootstrap_triu_spearman(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    n = a.shape[0]
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        ia, ja = _resample_pairs(idx)
        if ia.size < 8:
            continue
        out.append(spearman(a[ia, ja], b[ia, ja]))
    arr = np.asarray([x for x in out if np.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "p025": float("nan"), "p975": float("nan")}
    return {
        "mean": float(arr.mean()),
        "p025": float(np.quantile(arr, 0.025)),
        "p975": float(np.quantile(arr, 0.975)),
        "n_boot": int(arr.size),
    }


def decile_contrast(r: np.ndarray, g: np.ndarray, q: float = 0.10) -> dict:
    rv = offdiag(r)
    gv = offdiag(g)
    if rv.size < 20 or np.std(rv) < 1e-12:
        return {"top": float("nan"), "bottom": float("nan"), "delta": float("nan")}
    hi = float(np.quantile(rv, 1.0 - q))
    lo = float(np.quantile(rv, q))
    top = gv[rv >= hi]
    bot = gv[rv <= lo]
    t = float(top.mean()) if top.size else float("nan")
    b = float(bot.mean()) if bot.size else float("nan")
    return {
        "top": t,
        "bottom": b,
        "delta": (t - b) if np.isfinite(t) and np.isfinite(b) else float("nan"),
        "n_top": int(top.size),
        "n_bottom": int(bot.size),
        "hi": hi,
        "lo": lo,
    }


def bootstrap_decile_delta(r: np.ndarray, g: np.ndarray, n_boot: int, seed: int, q: float = 0.10) -> dict:
    n = r.shape[0]
    rng = np.random.default_rng(int(seed))
    deltas = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        ia, ja = _resample_pairs(idx)
        if ia.size < 20:
            continue
        rv = r[ia, ja]
        gv = g[ia, ja]
        hi = float(np.quantile(rv, 1.0 - q))
        lo = float(np.quantile(rv, q))
        top = gv[rv >= hi]
        bot = gv[rv <= lo]
        if top.size == 0 or bot.size == 0:
            continue
        deltas.append(float(top.mean() - bot.mean()))
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "p025": float("nan"), "p975": float("nan"), "excludes_zero": False}
    p025 = float(np.quantile(arr, 0.025))
    p975 = float(np.quantile(arr, 0.975))
    return {
        "mean": float(arr.mean()),
        "p025": p025,
        "p975": p975,
        "excludes_zero": bool(p025 > 0.0),
        "n_boot": int(arr.size),
    }


def column_shuffle_null(t: np.ndarray, seed: int) -> np.ndarray:
    """Independently permute each query's signature coordinates."""
    t = np.asarray(t, dtype=np.float64).copy()
    rng = np.random.default_rng(int(seed))
    for i in range(t.shape[0]):
        rng.shuffle(t[i])
    return t
