from __future__ import annotations

import numpy as np


def freeze_pairs(n_query: int, n_doc: int, n_pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q = rng.integers(0, n_query, size=n_pairs)
    d = rng.integers(0, n_doc, size=n_pairs)
    return q.astype(np.int64), d.astype(np.int64)
