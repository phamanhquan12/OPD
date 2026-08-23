from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np


def _relevant(qrels: Mapping[str, float]) -> set[str]:
    return {doc_id for doc_id, score in qrels.items() if score > 0}


def reciprocal_rank(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    relevant = _relevant(qrels)
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def ndcg_at_k(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    def gain(score: float, rank: int) -> float:
        return (2.0**score - 1.0) / math.log2(rank + 1.0)

    dcg = sum(gain(float(qrels.get(doc_id, 0.0)), rank) for rank, doc_id in enumerate(ranking[:k], 1))
    ideal = sorted((float(score) for score in qrels.values() if score > 0), reverse=True)[:k]
    idcg = sum(gain(score, rank) for rank, score in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranking: Sequence[str], qrels: Mapping[str, float], k: int | None = None) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    limit = len(ranking) if k is None else min(k, len(ranking))
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranking[:limit], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def evaluate_run(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    *,
    cutoffs: Iterable[int] = (10, 100),
) -> Dict[str, float]:
    """Evaluate rankings, averaging only over qrels queries present in ``run``."""

    query_ids = sorted(set(run).intersection(qrels))
    if not query_ids:
        raise ValueError("No overlap between run and qrels")
    result: Dict[str, float] = {}
    for k in cutoffs:
        result[f"recall@{k}"] = float(
            np.mean([recall_at_k(run[qid], qrels[qid], k) for qid in query_ids])
        )
        result[f"ndcg@{k}"] = float(
            np.mean([ndcg_at_k(run[qid], qrels[qid], k) for qid in query_ids])
        )
    result["mrr@10"] = float(
        np.mean([reciprocal_rank(run[qid], qrels[qid], 10) for qid in query_ids])
    )
    result["map@100"] = float(
        np.mean([average_precision(run[qid], qrels[qid], 100) for qid in query_ids])
    )
    result["queries"] = float(len(query_ids))
    return result


def exact_topk(query_embeddings: np.ndarray, document_embeddings: np.ndarray, k: int) -> np.ndarray:
    """Return exact inner-product top-k indices in descending score order."""

    if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
        raise ValueError("Embeddings must be rank-2 arrays")
    if query_embeddings.shape[1] != document_embeddings.shape[1]:
        raise ValueError("Query and document dimensions differ")
    if not 0 < k <= document_embeddings.shape[0]:
        raise ValueError(f"Invalid k={k} for {document_embeddings.shape[0]} documents")
    scores = query_embeddings @ document_embeddings.T
    partition = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[row, partition], axis=1, kind="stable")
    return partition[row, order]

