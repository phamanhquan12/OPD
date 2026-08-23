"""Equal-budget diagnostic masks. Controls only — not candidate-sampling methods."""

from __future__ import annotations

import numpy as np

from opera.r2.mask import topk_mask


def random_row_mask(n: int, m: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Per-query K uniform documents (same n×K budget as student Top-K)."""
    k = int(min(max(k, 1), m))
    M = np.zeros((n, m), dtype=np.float32)
    cols = np.vstack([rng.choice(m, size=k, replace=False) for _ in range(n)])
    M[np.arange(n)[:, None], cols] = 1.0
    return M


def score_stratified_mask(
    T: np.ndarray,
    k: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Per-query K docs equally spaced along that row's teacher-score ranking.

    Diagnostic control: uses T only to choose *locations*, then reconstruction
    still sees T only on Ω. Not a proposed sampler.
    """
    n, m = T.shape
    k = int(min(max(k, 1), m))
    M = np.zeros((n, m), dtype=np.float32)
    order = np.argsort(-T, axis=1)
    edges = np.linspace(0, m, k + 1, dtype=int)
    for s in range(k):
        lo, hi = int(edges[s]), int(edges[s + 1])
        if hi <= lo:
            continue
        if rng is None:
            pick = order[:, (lo + hi - 1) // 2]
        else:
            offs = rng.integers(lo, hi, size=n)
            pick = order[np.arange(n), offs]
        M[np.arange(n), pick] = 1.0
    return M


def build_mask(
    name: str,
    *,
    S: np.ndarray,
    T: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if name == "student_topk":
        return topk_mask(S, k)
    if name == "random":
        return random_row_mask(S.shape[0], S.shape[1], k, rng)
    if name == "score_stratified":
        return score_stratified_mask(T, k, rng=None)
    raise ValueError(f"unknown mask {name}")
