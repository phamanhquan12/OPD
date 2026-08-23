from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


class IVFIndex:
    """A small, auditable IVF approximate-nearest-neighbour index in numpy.

    The index is deliberately simple and deterministic so that ANN recall can be
    measured against exact search without depending on an external ANN library.
    It is a truncated-search policy, not a normalised whole-corpus policy.
    """

    def __init__(
        self,
        document_embeddings: np.ndarray,
        *,
        nlist: int,
        nprobe: int,
        seed: int = 20260812,
        iterations: int = 10,
    ) -> None:
        if document_embeddings.ndim != 2:
            raise ValueError("document_embeddings must be rank-2")
        count = document_embeddings.shape[0]
        nlist = max(1, min(int(nlist), count))
        nprobe = max(1, min(int(nprobe), nlist))
        self.document_embeddings = document_embeddings.astype(np.float32, copy=False)
        self.nlist = nlist
        self.nprobe = nprobe
        rng = np.random.default_rng(seed)
        starter = rng.choice(count, size=nlist, replace=False)
        centroids = document_embeddings[starter].astype(np.float32).copy()
        assignments = np.zeros(count, dtype=np.int64)
        for _ in range(max(1, iterations)):
            sims = document_embeddings @ centroids.T
            assignments = np.argmax(sims, axis=1)
            for cluster in range(nlist):
                members = document_embeddings[assignments == cluster]
                if members.shape[0] > 0:
                    centroids[cluster] = members.mean(axis=0)
        centroids = centroids / np.clip(
            np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9, None
        )
        self.centroids = centroids
        self.assignments = assignments
        self.inverted: list[np.ndarray] = [
            np.where(assignments == cluster)[0] for cluster in range(nlist)
        ]

    def search(
        self, query_embeddings: np.ndarray, *, k: int, fallback_width: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, exact_used) for top-k per query under IVF probing.

        ``exact_used`` is a boolean per query: True when the probed candidate
        pool was smaller than ``k`` and the row fell back to exact search.
        """

        if query_embeddings.ndim != 2:
            raise ValueError("query_embeddings must be rank-2")
        queries = query_embeddings.astype(np.float32, copy=False)
        centroid_scores = queries @ self.centroids.T
        probe_clusters = np.argpartition(-centroid_scores, self.nprobe - 1, axis=1)[
            :, : self.nprobe
        ]
        rows: list[np.ndarray] = []
        exact_used = np.zeros(queries.shape[0], dtype=bool)
        for index in range(queries.shape[0]):
            candidate_rows = np.concatenate(
                [self.inverted[int(cluster)] for cluster in probe_clusters[index]]
            )
            if k > candidate_rows.shape[0]:
                exact_used[index] = True
                scores = queries[index] @ self.document_embeddings.T
                order = np.argpartition(-scores, kth=min(k, scores.shape[0]) - 1)[:k]
                rows.append(
                    order[np.argsort(-scores[order], kind="stable")]
                )
                continue
            scores = queries[index] @ self.document_embeddings[candidate_rows].T
            local_order = np.argpartition(-scores, kth=k - 1)[:k]
            local_sorted = local_order[np.argsort(-scores[local_order], kind="stable")]
            rows.append(candidate_rows[local_sorted])
        return np.asarray(rows, dtype=np.int64), exact_used


def exact_topk_numpy(
    query_embeddings: np.ndarray, document_embeddings: np.ndarray, k: int
) -> np.ndarray:
    scores = query_embeddings.astype(np.float32) @ document_embeddings.astype(np.float32).T
    width = min(k, scores.shape[1])
    partition = np.argpartition(-scores, kth=width - 1, axis=1)[:, :width]
    row = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[row, partition], axis=1, kind="stable")
    return partition[row, order]


def recall_at_k(ann_indices: np.ndarray, exact_indices: np.ndarray, k: int) -> float:
    if ann_indices.shape != exact_indices.shape:
        raise ValueError("ann and exact index shapes must match")
    recalls: list[float] = []
    for ann_row, exact_row in zip(ann_indices, exact_indices):
        exact_set = set(int(value) for value in exact_row[:k])
        ann_set = set(int(value) for value in ann_row[:k])
        if not exact_set:
            recalls.append(0.0)
        else:
            recalls.append(len(exact_set & ann_set) / len(exact_set))
    return float(np.mean(recalls))