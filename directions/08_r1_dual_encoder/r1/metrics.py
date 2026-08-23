"""Retrieval metrics on a shared score block for T / T_r* / S."""

from __future__ import annotations

import numpy as np

from opera.v12.evaluate import binary_ndcg


def _topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    # scores (n, m) → (n, k) indices
    k = min(k, scores.shape[1])
    return np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]


def topk_agreement(ref: np.ndarray, other: np.ndarray, k: int = 10) -> float:
    """Mean Jaccard of Top-k sets vs reference ranking from `ref` scores."""
    a = _topk_indices(ref, k)
    b = _topk_indices(other, k)
    sims = []
    for i in range(ref.shape[0]):
        sa, sb = set(a[i].tolist()), set(b[i].tolist())
        sims.append(len(sa & sb) / len(sa | sb) if sa or sb else 1.0)
    return float(np.mean(sims))


def pairwise_near_topk_agreement(ref: np.ndarray, other: np.ndarray, k: int = 10) -> float:
    """Agreement of pairwise orders among (Top-k ∪ next-k) under ref vs other."""
    n, m = ref.shape
    kk = min(2 * k, m)
    hits = tot = 0
    for i in range(n):
        idx = np.argpartition(-ref[i], kth=kk - 1)[:kk]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                ia, ib = int(idx[a]), int(idx[b])
                dr = ref[i, ia] - ref[i, ib]
                do = other[i, ia] - other[i, ib]
                if abs(dr) < 1e-8:
                    continue
                tot += 1
                if dr * do > 0:
                    hits += 1
    return float(hits / tot) if tot else float("nan")


def ndcg10_vs_qrels(scores: np.ndarray, doc_rows: np.ndarray, gold: list[set[int]]) -> float:
    """nDCG@10 on the block using qrels mapped into block doc rows."""
    vals = []
    for i, g in enumerate(gold):
        if not g:
            continue
        # map gold index-rows to columns in the block
        col_of = {int(r): j for j, r in enumerate(doc_rows.tolist())}
        gold_cols = {col_of[r] for r in g if r in col_of}
        if not gold_cols:
            continue
        order = np.argsort(-scores[i]).tolist()
        vals.append(binary_ndcg(order, gold_cols, 10))
    return float(np.mean(vals)) if vals else float("nan")


def recall_at(scores: np.ndarray, doc_rows: np.ndarray, gold: list[set[int]], k: int = 100) -> float:
    vals = []
    k = min(k, scores.shape[1])
    for i, g in enumerate(gold):
        if not g:
            continue
        col_of = {int(r): j for j, r in enumerate(doc_rows.tolist())}
        gold_cols = {col_of[r] for r in g if r in col_of}
        if not gold_cols:
            continue
        top = set(np.argpartition(-scores[i], kth=k - 1)[:k].tolist())
        vals.append(len(top & gold_cols) / len(gold_cols))
    return float(np.mean(vals)) if vals else float("nan")


def metric_bundle(scores: np.ndarray, ref_T: np.ndarray, doc_rows: np.ndarray, gold) -> dict:
    return {
        "topk10_jaccard_vs_T": topk_agreement(ref_T, scores, 10),
        "pairwise_near_topk_vs_T": pairwise_near_topk_agreement(ref_T, scores, 10),
        "ndcg10_qrel": ndcg10_vs_qrels(scores, doc_rows, gold),
        "recall100_qrel": recall_at(scores, doc_rows, gold, 100),
    }


def headroom_and_C(m_T: float, m_Tr: float, m_S: float) -> dict:
    """H_T = M(T)-M(S), H_r = M(Tr)-M(S), C_r = H_r / H_T."""
    h_t = m_T - m_S
    h_r = m_Tr - m_S
    if abs(h_t) < 1e-12:
        c = float("nan")
    else:
        c = h_r / h_t
    return {"H_T": float(h_t), "H_r": float(h_r), "C_r": float(c), "M_T": m_T, "M_Tr": m_Tr, "M_S": m_S}
