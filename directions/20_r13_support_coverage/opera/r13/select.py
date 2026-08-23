"""Budgeted selectors. Teacher scores are not inputs except the oracle arm."""

from __future__ import annotations

import hashlib

import numpy as np

# Original four-band idea. Ablation only — not the SC-OPD method.
RANK_BANDS_256 = ((0, 8), (8, 32), (32, 96), (96, 256))


def qrng(seed: int, qid: str) -> np.random.Generator:
    h = hashlib.sha256(f"{seed}:{qid}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def minmax(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo = float(np.min(x))
    hi = float(np.max(x))
    return (x - lo) / (hi - lo + eps)


def _nearest_unique(tilde: np.ndarray, anchors: np.ndarray, forbidden: set[int]) -> list[int]:
    chosen: list[int] = []
    used = set(forbidden)
    for a in anchors:
        best = -1
        best_d = 1e18
        for i, v in enumerate(tilde):
            if i in used:
                continue
            d = abs(float(v) - float(a))
            if d < best_d:
                best_d = d
                best = i
        if best < 0:
            break
        used.add(best)
        chosen.append(best)
    return chosen


def topk_indices(m: int, k: int) -> np.ndarray:
    return np.arange(min(k, m), dtype=np.int64)


def random_indices(m: int, k: int, rng: np.random.Generator) -> np.ndarray:
    k = min(k, m)
    return np.sort(rng.choice(m, size=k, replace=False)).astype(np.int64)


def rank_band_indices(m: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """8 from each of [1–8], [9–32], [33–96], [97–256], scaled if m≠256."""
    scale = m / 256.0
    bands = [(int(a * scale), max(int(b * scale), int(a * scale) + 1)) for a, b in RANK_BANDS_256]
    bands[-1] = (bands[-1][0], m)
    n_band = k // len(bands)
    extra = k - n_band * len(bands)
    out: list[int] = []
    used: set[int] = set()
    for bi, (lo, hi) in enumerate(bands):
        hi = min(hi, m)
        lo = min(lo, hi)
        pool = [i for i in range(lo, hi) if i not in used]
        take = n_band + (1 if bi < extra else 0)
        take = min(take, len(pool))
        if take <= 0:
            continue
        if take == len(pool):
            pick = pool
        else:
            pick = list(rng.choice(pool, size=take, replace=False))
        out.extend(int(i) for i in pick)
        used.update(int(i) for i in pick)
    if len(out) < k:
        rest = [i for i in range(m) if i not in used]
        need = min(k - len(out), len(rest))
        if need:
            out.extend(int(i) for i in rng.choice(rest, size=need, replace=False))
    return np.array(sorted(out)[:k], dtype=np.int64)


def score_coverage_indices(scores: np.ndarray, k: int, h: int) -> np.ndarray:
    """Head H plus evenly spaced anchors on student-normalized scores. No teacher."""
    s = np.asarray(scores, dtype=np.float64)
    m = int(s.shape[0])
    h = min(h, k, m)
    head = list(range(h))
    n_tail = k - h
    if n_tail <= 0:
        return np.array(head, dtype=np.int64)
    tilde = minmax(s)
    anchors = np.array([(j + 1) / (n_tail + 1) for j in range(n_tail)], dtype=np.float64)
    tail = _nearest_unique(tilde, anchors, forbidden=set(head))
    out = head + tail
    if len(out) < k:
        used = set(out)
        for i in range(m):
            if i not in used:
                out.append(i)
            if len(out) >= k:
                break
    return np.array(out[:k], dtype=np.int64)


def head_random_indices(m: int, k: int, h: int, rng: np.random.Generator) -> np.ndarray:
    """Force student Top-h, sample the remaining K-h from ranks h…M-1. No teacher."""
    h = min(h, k, m)
    head = list(range(h))
    rest = np.arange(h, m)
    take = k - h
    if take <= 0:
        return np.array(head, dtype=np.int64)
    if take >= rest.size:
        tail = rest
    else:
        tail = rng.choice(rest, size=take, replace=False)
    return np.array(head + sorted(int(i) for i in tail), dtype=np.int64)


def select_indices(arm: str, scores: np.ndarray, m: int, k: int, h: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Student-only selector. Never reads teacher scores or qrels."""
    name = arm.strip().lower()
    if name == "top32":
        return topk_indices(m, k)
    if name == "random32":
        return random_indices(m, k, rng)
    if name == "scorecover32":
        return score_coverage_indices(scores, k, h=0)
    if name == "headrandom":
        return head_random_indices(m, k, h, rng)
    if name == "sc":
        return score_coverage_indices(scores, k, h)
    if name == "rankbands":
        return rank_band_indices(m, k, rng)
    raise ValueError(f"unknown B1 arm {arm}")


def teacher_stratified_indices(teacher_scores: np.ndarray, k: int) -> np.ndarray:
    """Oracle: even coverage of teacher scores on the pool. Costs M teacher calls."""
    t = np.asarray(teacher_scores, dtype=np.float64)
    m = int(t.shape[0])
    k = min(k, m)
    tilde = minmax(t)
    if k == 1:
        return np.array([int(np.argmax(t))], dtype=np.int64)
    anchors = np.linspace(0.0, 1.0, k)
    out = _nearest_unique(tilde, anchors, forbidden=set())
    if len(out) < k:
        used = set(out)
        for i in range(m):
            if i not in used:
                out.append(i)
            if len(out) >= k:
                break
    return np.array(out[:k], dtype=np.int64)
