"""Full-corpus eval for A1. Primary: ΔnDCG@10. KL is not evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.r12.metrics_a1 import binary_ndcg, mrr_binary, recall_binary
from opera.v12.config import V12Config
from opera.v12.data import load_msmarco_dev
from opera.v12.evaluate import torch_from
from opera.v12.index import FrozenIndex
from opera.v12.student import QueryEncoder
from opera.v12.trecdl import ensure_trecdl

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year, ndcg10_manual  # noqa: E402


def _encode(student: QueryEncoder, texts: list[str], bs: int) -> np.ndarray:
    parts = []
    for s in range(0, len(texts), bs):
        parts.append(student.encode_queries_eval(texts[s:s + bs]).cpu().numpy())
    return np.concatenate(parts, 0).astype(np.float32)


def _search_all(student: QueryEncoder, index: FrozenIndex, Q: np.ndarray, k: int) -> np.ndarray:
    ids = np.empty((len(Q), k), dtype=np.int64)
    bs = 64
    for s in range(0, len(Q), bs):
        e = min(s + bs, len(Q))
        q = torch_from(Q[s:e], student.device)
        _, ii = index.search(q, k)
        ids[s:e] = ii
    return ids


def eval_msmarco(cfg: V12Config, student: QueryEncoder, index: FrozenIndex) -> dict:
    qids, qtexts, gold = load_msmarco_dev(cfg)
    doc2row = {d: i for i, d in enumerate(index.ids)}
    gold_rows = [{doc2row[d] for d in gold[q] if d in doc2row} for q in qids]
    Q = _encode(student, qtexts, cfg.encode_batch)
    ids = _search_all(student, index, Q, 100)
    nd, mrr, r10, r100 = [], [], [], []
    for i in range(len(qids)):
        ranked = ids[i].tolist()
        g = gold_rows[i]
        nd.append(binary_ndcg(ranked, g, 10))
        mrr.append(mrr_binary(ranked, g, 10))
        r10.append(recall_binary(ranked, g, 10))
        r100.append(recall_binary(ranked, g, 100))
    return {
        "n_queries": len(qids),
        "ndcg@10": float(np.mean(nd)),
        "mrr@10": float(np.mean(mrr)),
        "recall@10": float(np.mean(r10)),
        "recall@100": float(np.mean(r100)),
        "frozen_doc_index": True,
    }


def eval_trec(cfg: V12Config, student: QueryEncoder, index: FrozenIndex) -> dict:
    ensure_trecdl(str(cfg.trecdl_dir))
    qids, qtexts, qrels = [], [], {}
    qyear = []
    for y in YEARS:
        yq, yt, yr = load_year(str(cfg.trecdl_dir), y)
        qids += yq
        qtexts += yt
        qyear += [y] * len(yq)
        qrels.update(yr)
    Q = _encode(student, qtexts, cfg.encode_batch)
    ids = _search_all(student, index, Q, 100)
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
    }


def eval_student(cfg: V12Config, student: QueryEncoder, index: FrozenIndex, tag: str) -> dict:
    print(f"[r12-eval] {tag} MS MARCO ...", flush=True)
    ms = eval_msmarco(cfg, student, index)
    print(f"[r12-eval] {tag} nDCG@10={ms['ndcg@10']:.4f} MRR@10={ms['mrr@10']:.4f} "
          f"R@10={ms['recall@10']:.4f} R@100={ms['recall@100']:.4f}", flush=True)
    print(f"[r12-eval] {tag} TREC DL ...", flush=True)
    dl = eval_trec(cfg, student, index)
    print(f"[r12-eval] {tag} TREC nDCG@10={dl['ndcg@10']:.4f}", flush=True)
    return {"msmarco": ms, "trecdl": dl, "tag": tag}


def save_eval(path: Path, blob: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=2), encoding="utf-8")
