from __future__ import annotations

import numpy as np


def search_exact(query: np.ndarray, docs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalized rows. Returns (indices, scores) with scores = inner product."""
    q = np.asarray(query, dtype=np.float32)
    d = np.asarray(docs, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    scores = q @ d.T
    k = int(min(k, d.shape[0]))
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    sc = np.take_along_axis(part, order, axis=1)
    return idx.astype(np.int64), sc.astype(np.float32)
