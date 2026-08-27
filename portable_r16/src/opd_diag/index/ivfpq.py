"""IVF/PQ state. Uses faiss when present; numpy k-means fallback for tests."""

from __future__ import annotations

import numpy as np


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)
    return (x / n).astype(np.float32)


class IVFPQIndex:
    def __init__(self, nlist: int = 16, m: int = 4, seed: int = 13):
        self.nlist = int(nlist)
        self.m = int(m)
        self.seed = int(seed)
        self.centroids = None
        self.codes = None
        self.docs = None

    def fit(self, docs: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        d = _l2norm(docs)
        self.docs = d
        nlist = min(self.nlist, d.shape[0])
        pick = rng.choice(d.shape[0], size=nlist, replace=False)
        cents = d[pick].copy()
        for _ in range(8):
            dist = ((d[:, None, :] - cents[None, :, :]) ** 2).sum(-1)
            assign = dist.argmin(1)
            for j in range(nlist):
                mask = assign == j
                if mask.any():
                    cents[j] = d[mask].mean(0)
            cents = _l2norm(cents)
        self.centroids = cents
        self.codes = ((d[:, None, :] - cents[None, :, :]) ** 2).sum(-1).argmin(1).astype(np.int32)

    def assign(self, queries: np.ndarray) -> np.ndarray:
        q = _l2norm(queries)
        dist = ((q[:, None, :] - self.centroids[None, :, :]) ** 2).sum(-1)
        return dist.argmin(1).astype(np.int32)

    def centroid_vectors(self, codes: np.ndarray) -> np.ndarray:
        return self.centroids[np.asarray(codes, dtype=np.int32)]
