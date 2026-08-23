"""B1 full-corpus eval. Primary ΔnDCG@10. Per-query scores for paired bootstrap."""

from __future__ import annotations

import numpy as np

from opera.r12.metrics_a1 import binary_ndcg, mrr_binary, recall_binary
from opera.v12.data import load_msmarco_dev
from opera.v12.evaluate import torch_from
from opera.v12.index import FrozenIndex
from opera.v12.student import QueryEncoder
from opera.v12.trecdl import ensure_trecdl

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year, ndcg10_manual  # noqa: E402


def encode_queries(student: QueryEncoder, texts: list[str], bs: int) -> np.ndarray:
    parts = []
    for s in range(0, len(texts), bs):
        parts.append(student.encode_queries_eval(texts[s:s + bs]).cpu().numpy())
    return np.concatenate(parts, 0).astype(np.float32)


def search_all(student: QueryEncoder, index: FrozenIndex, Q: np.ndarray, k: int) -> np.ndarray:
    ids = np.empty((len(Q), k), dtype=np.int64)
    bs = 64
    for s in range(0, len(Q), bs):
        e = min(s + bs, len(Q))
        q = torch_from(Q[s:e], student.device)
        _, ii = index.search(q, k)
        ids[s:e] = ii
    return ids


def eval_msmarco(cfg, student: QueryEncoder, index: FrozenIndex, k: int = 1000) -> dict:
    qids, qtexts, gold = load_msmarco_dev(cfg)
    doc2row = {d: i for i, d in enumerate(index.ids)}
    gold_rows = [{doc2row[d] for d in gold[q] if d in doc2row} for q in qids]
    Q = encode_queries(student, qtexts, cfg.encode_batch)
    ids = search_all(student, index, Q, k)
    nd, mrr, r10, r100, r1000 = [], [], [], [], []
    for i in range(len(qids)):
        ranked = ids[i].tolist()
        g = gold_rows[i]
        nd.append(binary_ndcg(ranked, g, 10))
        mrr.append(mrr_binary(ranked, g, 10))
        r10.append(recall_binary(ranked, g, 10))
        r100.append(recall_binary(ranked, g, 100))
        r1000.append(recall_binary(ranked, g, min(1000, k)))
    return {
        "n_queries": len(qids),
        "ndcg@10": float(np.mean(nd)),
        "mrr@10": float(np.mean(mrr)),
        "recall@10": float(np.mean(r10)),
        "recall@100": float(np.mean(r100)),
        "recall@1000": float(np.mean(r1000)),
        "frozen_doc_index": True,
        "qids": qids,
        "ndcg_perq": [float(x) for x in nd],
        "rows": ids[:, :100],
    }


def eval_trec(cfg, student: QueryEncoder, index: FrozenIndex, k: int = 256) -> dict:
    ensure_trecdl(str(cfg.trecdl_dir))
    qids, qtexts, qrels = [], [], {}
    qyear = []
    for y in YEARS:
        yq, yt, yr = load_year(str(cfg.trecdl_dir), y)
        qids += yq
        qtexts += yt
        qyear += [y] * len(yq)
        qrels.update(yr)
    Q = encode_queries(student, qtexts, cfg.encode_batch)
    ids = search_all(student, index, Q, k)
    nd = []
    for i, q in enumerate(qids):
        ranked = [qrels[q].get(index.ids[j], 0) for j in ids[i]]
        nd.append(ndcg10_manual(ranked, list(qrels[q].values())))
    nd = np.asarray(nd, dtype=np.float64)
    y19 = np.array([qyear[i] == "2019" for i in range(len(qids))])
    return {
        "n_queries": len(qids),
        "ndcg@10": float(nd.mean()),
        "ndcg@10_2019": float(nd[y19].mean()) if y19.any() else float("nan"),
        "ndcg@10_2020": float(nd[~y19].mean()) if (~y19).any() else float("nan"),
        "qids": qids,
        "qyear": qyear,
        "ndcg_perq": [float(x) for x in nd],
        "rows": ids,
        "qrels": qrels,
    }


def promotions_for_split(qids: list[str], pre_rows: np.ndarray, post_rows: np.ndarray,
                         index_ids: list[str], k_enter: int,
                         qrels: dict[str, dict] | None,
                         binary_gold: dict[str, set[int]] | None) -> dict:
    n = len(qids)
    k0 = pre_rows.shape[1]
    raw = b = harm = 0
    for i, q in enumerate(qids):
        r0 = {int(pre_rows[i, j]): j + 1 for j in range(k0)}
        for j, row in enumerate(post_rows[i, :k_enter]):
            row = int(row)
            rk0 = r0.get(row, k0 + 1)
            if not (rk0 > k_enter and (j + 1) <= k_enter):
                continue
            raw += 1
            if qrels is not None:
                g = int(qrels.get(q, {}).get(index_ids[row], 0) or 0)
                if g > 0:
                    b += 1
                elif index_ids[row] in qrels.get(q, {}):
                    harm += 1
            elif binary_gold is not None:
                if row in binary_gold.get(q, set()):
                    b += 1
    prec = b / (b + harm + 1e-12) if (b + harm) else float("nan")
    return {
        "k": k_enter,
        "n_promotions": raw,
        "B": b,
        "H": harm,
        "PromotionPrecision": float(prec),
        "NetPromotion": b - harm,
    }


def tcp_at_k(qids: list[str], pre_rows: np.ndarray, post_rows: np.ndarray,
             teacher_by_qrow: dict[tuple[str, int], float], k_enter: int) -> float:
    """Mean teacher-consistent promotion for docs entering Top-k_enter."""
    vals = []
    k0 = pre_rows.shape[1]
    for i, q in enumerate(qids):
        r0_map = {int(pre_rows[i, j]): j + 1 for j in range(k0)}
        inv0 = {j + 1: int(pre_rows[i, j]) for j in range(k0)}
        for j, row in enumerate(post_rows[i, :k_enter]):
            row = int(row)
            rk0 = r0_map.get(row, k0 + 1)
            rk1 = j + 1
            if rk0 <= k_enter:
                continue
            td = teacher_by_qrow.get((q, row))
            if td is None:
                continue
            xs = []
            for rnk in range(rk1, min(rk0, k0 + 1)):
                d2 = inv0.get(rnk)
                if d2 is None:
                    continue
                t2 = teacher_by_qrow.get((q, int(d2)))
                if t2 is None:
                    continue
                xs.append(1.0 if td > t2 else 0.0)
            if xs:
                vals.append(float(np.mean(xs)))
    return float(np.mean(vals)) if vals else float("nan")
