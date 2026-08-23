"""Build shared query–document blocks and score matrices for R1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from opera.v12.config import V12Config
from opera.v12.data import CorpusTexts, load_eval_qrels, load_partition
from opera.v12.engine import retrieve_rows
from opera.v12.index import FrozenIndex
from opera.v12.student import QueryEncoder
from opera.v12.teacher_cache import CachedReranker


@dataclass
class ScoreBlock:
    qids: list[str]
    qtexts: list[str]
    doc_ids: list[str]
    doc_rows: np.ndarray  # (m,) index rows
    T: np.ndarray  # (n, m) teacher logits
    S: np.ndarray  # (n, m) student scores (frozen docs)
    qrel_rows: list[set[int]]  # gold doc rows per query (may be empty)


def build_doc_panel(
    cfg_n: int,
    cfg_m: int,
    cand_per_query: int,
    student: QueryEncoder,
    index: FrozenIndex,
    qids: list[str],
    qtexts: list[str],
    rng: np.random.Generator,
) -> tuple[list[str], list[str], list[str], np.ndarray]:
    """Sample n queries; build m-doc panel from student candidates + strata."""
    # Prefer enough queries; sample without replacement
    if len(qids) < cfg_n:
        raise RuntimeError(f"need >= {cfg_n} queries, have {len(qids)}")
    pick = rng.choice(len(qids), size=cfg_n, replace=False)
    sq = [qids[i] for i in pick]
    st = [qtexts[i] for i in pick]

    # Collect candidate pools
    pools: list[list[int]] = []
    for s in range(0, cfg_n, 16):
        e = min(s + 16, cfg_n)
        _, scores, rows = retrieve_rows(student, index, st[s:e], cand_per_query)
        for i in range(e - s):
            pools.append(rows[i].tolist())

    # Frequency across queries → anchors
    from collections import Counter
    freq = Counter()
    for pool in pools:
        freq.update(pool)
    anchors = [r for r, _ in freq.most_common(cfg_m // 4)]

    # Per-query head / mid / tail strata into a shared set
    selected: set[int] = set(anchors)
    for pool in pools:
        if len(pool) < 6:
            selected.update(pool)
            continue
        head = pool[: max(1, cand_per_query // 4)]
        mid = pool[cand_per_query // 4: cand_per_query // 2]
        tail = pool[cand_per_query // 2:]
        for bucket in (head, mid, tail):
            if not bucket:
                continue
            take = min(2, len(bucket))
            chosen = rng.choice(bucket, size=take, replace=False)
            selected.update(int(x) for x in np.atleast_1d(chosen))
        if len(selected) >= cfg_m * 2:
            break

    # Fill to at least m
    all_cands = list(selected)
    rng.shuffle(all_cands)
    if len(all_cands) < cfg_m:
        # add more from union of pools
        extra = [r for pool in pools for r in pool if r not in selected]
        rng.shuffle(extra)
        for r in extra:
            selected.add(r)
            if len(selected) >= cfg_m:
                break
        all_cands = list(selected)
        rng.shuffle(all_cands)

    doc_rows = np.asarray(all_cands[:cfg_m], dtype=np.int64)
    doc_ids = [index.ids[int(r)] for r in doc_rows]
    return sq, st, doc_ids, doc_rows


def score_teacher_block(
    teacher: CachedReranker,
    corpus: CorpusTexts,
    qids: list[str],
    qtexts: list[str],
    doc_ids: list[str],
    doc_rows: np.ndarray,
    chunk_docs: int = 64,
) -> np.ndarray:
    """Full n×m teacher matrix via slate scoring in document chunks."""
    n, m = len(qids), len(doc_ids)
    T = np.empty((n, m), dtype=np.float32)
    # gather all doc texts once
    # corpus.gather expects rows array
    texts_all = corpus.gather(doc_rows.reshape(1, -1))[0]
    for i in range(n):
        row = np.empty(m, dtype=np.float32)
        for s in range(0, m, chunk_docs):
            e = min(s + chunk_docs, m)
            dids = [doc_ids[j] for j in range(s, e)]
            dtxt = [texts_all[j] for j in range(s, e)]
            sc = teacher.score_slates([qids[i]], [qtexts[i]], [dids], [dtxt])
            row[s:e] = sc[0]
        T[i] = row
        if (i + 1) % 32 == 0:
            print(f"[r1] teacher scored queries {i+1}/{n}", flush=True)
    return T


def score_student_block(
    student: QueryEncoder,
    index: FrozenIndex,
    qtexts: list[str],
    doc_rows: np.ndarray,
) -> np.ndarray:
    """S_ij = z(q_i)^T v(d_j) with frozen doc embeddings."""
    q = student.encode_queries_eval(qtexts)  # (n, d)
    # index.doc_emb expects (B, K) rows
    emb = index.doc_emb(doc_rows.reshape(1, -1))[0].to(q.device)  # (m, d)
    S = torch.einsum("nd,md->nm", q, emb).detach().float().cpu().numpy()
    return S.astype(np.float32)


def attach_qrels(
    qids: list[str],
    doc_rows: np.ndarray,
    index: FrozenIndex,
    qrels: dict,
) -> list[set[int]]:
    row_of = {index.ids[int(r)]: int(r) for r in doc_rows}
    out = []
    for q in qids:
        gold = set()
        for d in qrels.get(q, []):
            if d in row_of:
                gold.add(row_of[d])
        out.append(gold)
    return out


def make_block(
    v12: V12Config,
    student: QueryEncoder,
    index: FrozenIndex,
    corpus: CorpusTexts,
    teacher: CachedReranker,
    n_queries: int,
    m_docs: int,
    cand_per_query: int,
    seed: int,
    partition: str = "design",
) -> ScoreBlock:
    qids, qtexts = load_partition(v12, partition)
    qrels = load_eval_qrels(v12)
    # Prefer labeled queries for nDCG metrics
    labeled = [(q, t) for q, t in zip(qids, qtexts) if q in qrels and qrels[q]]
    pool_q, pool_t = zip(*labeled) if len(labeled) >= n_queries else (qids, qtexts)
    pool_q, pool_t = list(pool_q), list(pool_t)
    rng = np.random.default_rng(seed)
    sq, st, doc_ids, doc_rows = build_doc_panel(
        n_queries, m_docs, cand_per_query, student, index, pool_q, pool_t, rng,
    )
    print(f"[r1] block n={len(sq)} m={len(doc_ids)}; scoring teacher...", flush=True)
    T = score_teacher_block(teacher, corpus, sq, st, doc_ids, doc_rows)
    print("[r1] scoring student on block...", flush=True)
    S = score_student_block(student, index, st, doc_rows)
    gold = attach_qrels(sq, doc_rows, index, qrels)
    return ScoreBlock(
        qids=sq, qtexts=st, doc_ids=doc_ids, doc_rows=doc_rows,
        T=T, S=S, qrel_rows=gold,
    )
