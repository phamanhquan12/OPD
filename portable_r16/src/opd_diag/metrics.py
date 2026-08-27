from __future__ import annotations

import numpy as np


def binary_ndcg(ranks: np.ndarray, gold_sets: list[set[int]], k: int = 10) -> np.ndarray:
    """ranks: (n, cutoff) document ids. gold_sets: relevant ids per query."""
    n = ranks.shape[0]
    out = np.zeros(n, dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    for i in range(n):
        rel = gold_sets[i]
        if not rel:
            continue
        hits = np.array([1.0 if int(d) in rel else 0.0 for d in ranks[i, :k]], dtype=np.float64)
        dcg = float((hits * discounts[: hits.size]).sum())
        ideal_hits = np.ones(min(k, len(rel)), dtype=np.float64)
        idcg = float((ideal_hits * discounts[: ideal_hits.size]).sum())
        out[i] = dcg / idcg if idcg > 0 else 0.0
    return out
