"""Frozen-document-index evaluation. Qrels used here only.

Primary V12 protocol: encode queries with the (possibly trained) query encoder
and retrieve against the document index built at initialization. Do not
re-encode the MS MARCO corpus with trained MiniLM weights.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from opera.v12.config import V12Config, slug
from opera.v12.data import load_msmarco_dev
from opera.v12.index import FrozenIndex, load_index
from opera.v12.student import QueryEncoder, make_student
from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year, ndcg10_manual  # noqa: E402
from opera.v12.trecdl import ensure_trecdl  # noqa: E402

BEIR_DATASETS = ("scifact", "nfcorpus", "fiqa")
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


def binary_ndcg(ranked_rows: list[int], gold_rows: set[int], k: int = 10) -> float:
    dcg = 0.0
    for i, r in enumerate(ranked_rows[:k]):
        if r in gold_rows:
            dcg += 1.0 / math.log2(i + 2)
    n_rel = min(k, len(gold_rows))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_rows: list[int], gold_rows: set[int], k: int = 10) -> float:
    for i, r in enumerate(ranked_rows[:k]):
        if r in gold_rows:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked_rows: list[int], gold_rows: set[int], k: int = 100) -> float:
    if not gold_rows:
        return 0.0
    hit = sum(1 for r in ranked_rows[:k] if r in gold_rows)
    return hit / len(gold_rows)


def _encode_queries(student: QueryEncoder, texts: list[str], bs: int = 256) -> np.ndarray:
    parts = []
    for s in range(0, len(texts), bs):
        parts.append(student.encode_queries_eval(texts[s:s + bs]).cpu().numpy())
    return np.concatenate(parts, 0).astype(np.float32)


def eval_msmarco_dev(cfg: V12Config, student: QueryEncoder, index: FrozenIndex,
                     name: str) -> dict:
    qids, qtexts, gold = load_msmarco_dev(cfg)
    doc2row = {d: i for i, d in enumerate(index.ids)}
    gold_rows = [{doc2row[d] for d in gold[q] if d in doc2row} for q in qids]
    Q = _encode_queries(student, qtexts, cfg.encode_batch)
    k = 100
    ids = np.empty((len(qids), k), dtype=np.int64)
    for s in range(0, len(qids), 128):
        e = min(s + 128, len(qids))
        q = torch_from(Q[s:e], student.device)
        _, ii = index.search(q, k)
        ids[s:e] = ii
    mrr, ndcg, r100, hit10 = [], [], [], []
    perq = {}
    for i, q in enumerate(qids):
        g = gold_rows[i]
        ranked = ids[i].tolist()
        mrr.append(mrr_at_k(ranked, g, 10))
        ndcg.append(binary_ndcg(ranked, g, 10))
        r100.append(recall_at_k(ranked, g, 100))
        hit10.append(1.0 if mrr[-1] > 0 else 0.0)
        perq[q] = {"mrr10": mrr[-1], "ndcg10": ndcg[-1], "recall100": r100[-1]}
    res = {
        "name": name, "n_queries": len(qids), "n_corpus": index.n,
        "mrr@10": float(np.mean(mrr)), "ndcg@10": float(np.mean(ndcg)),
        "recall@100": float(np.mean(r100)), "hit@10": float(np.mean(hit10)),
        "frozen_doc_index": True,
    }
    out = cfg.run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"msmarco_perq_{name}.json").write_text(json.dumps(perq), encoding="utf-8")
    _append_csv(out / "msmarco_eval.csv", res)
    print(f"[v12-eval] MS MARCO {name} MRR@10={res['mrr@10']:.4f} "
          f"nDCG@10={res['ndcg@10']:.4f} R@100={res['recall@100']:.4f}", flush=True)
    return res


def eval_trecdl(cfg: V12Config, student: QueryEncoder, index: FrozenIndex, name: str) -> dict:
    ensure_trecdl(str(cfg.trecdl_dir))
    doc2row = {d: i for i, d in enumerate(index.ids)}
    qids, qtexts, qyear, qrels = [], [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(str(cfg.trecdl_dir), y)
        qids += yq
        qtexts += yt
        qyear += [y] * len(yq)
        qrels.update(yr)
    Q = _encode_queries(student, qtexts, cfg.encode_batch)
    k = 100
    ids = np.empty((len(qids), k), dtype=np.int64)
    for s in range(0, len(qids), 64):
        e = min(s + 64, len(qids))
        q = torch_from(Q[s:e], student.device)
        _, ii = index.search(q, k)
        ids[s:e] = ii
    scores = {}
    try:
        import pytrec_eval
        run = {q: {index.ids[ids[i, j]]: float(k - j) for j in range(k)}
               for i, q in enumerate(qids)}
        ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
        scores = {q: v["ndcg_cut_10"] for q, v in ev.evaluate(run).items()}
        used = "pytrec_eval"
    except ImportError:
        used = "manual"
        for i, q in enumerate(qids):
            ranked = [qrels[q].get(index.ids[j], 0) for j in ids[i]]
            scores[q] = ndcg10_manual(ranked, list(qrels[q].values()))
    nd = np.array([scores[q] for q in qids])
    y19 = np.array([qyear[i] == "2019" for i in range(len(qids))])
    res = {
        "name": name, "scorer": used, "n_queries": len(qids),
        "ndcg@10": float(nd.mean()),
        "ndcg@10_2019": float(nd[y19].mean()) if y19.any() else float("nan"),
        "ndcg@10_2020": float(nd[~y19].mean()) if (~y19).any() else float("nan"),
        "macro_dl": float(np.nanmean([nd[y19].mean() if y19.any() else np.nan,
                                      nd[~y19].mean() if (~y19).any() else np.nan])),
        "frozen_doc_index": True,
    }
    out = cfg.run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    _append_csv(out / "trecdl_eval.csv", res)
    print(f"[v12-eval] TREC DL {name} nDCG@10={res['ndcg@10']:.4f} "
          f"DL19={res['ndcg@10_2019']:.4f} DL20={res['ndcg@10_2020']:.4f}", flush=True)
    return res


def eval_beir(cfg: V12Config, student: QueryEncoder, name: str,
              datasets=BEIR_DATASETS) -> list[dict]:
    try:
        from beir import util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError:
        print("[v12-eval] beir not installed; skip OOD. pip install beir", flush=True)
        return []
    rows = []
    # Document encoder is the INIT student (frozen tower), cached per dataset.
    doc_enc = QueryEncoder(cfg.student, cfg.max_seq_length, cfg.compute_device)
    for ds in datasets:
        t0 = time.time()
        path = cfg.beir_dir / ds
        if not (path / "corpus.jsonl").exists():
            path = Path(util.download_and_unzip(BEIR_URL.format(ds), str(cfg.beir_dir)))
        corpus, queries, qrels = GenericDataLoader(data_folder=str(path)).load(split="test")
        cids = list(corpus.keys())
        ctexts = [
            ((corpus[i].get("title") or "") + " " + (corpus[i].get("text") or "")).strip()
            for i in cids
        ]
        ipath = cfg.index_dir / "beir" / slug(cfg.student) / f"{ds}.fp16.npy"
        ipath.parent.mkdir(parents=True, exist_ok=True)
        if ipath.exists():
            C = np.load(ipath, mmap_mode="r")
        else:
            print(f"[v12-eval] encoding BEIR {ds} corpus with frozen init student", flush=True)
            parts = []
            for s in range(0, len(ctexts), cfg.encode_batch):
                parts.append(doc_enc.encode_documents(ctexts[s:s + cfg.encode_batch]).cpu().numpy())
            C = np.concatenate(parts, 0).astype(np.float16)
            np.save(ipath, C)
        qids = list(queries.keys())
        Q = _encode_queries(student, [queries[q] for q in qids], cfg.encode_batch)
        index = _ArrayIndex(C, cids, cfg.retrieve_chunk, cfg.index_device)
        k = 100
        ids = np.empty((len(qids), k), dtype=np.int64)
        for s in range(0, len(qids), 64):
            e = min(s + 64, len(qids))
            q = torch_from(Q[s:e], student.device)
            _, ii = index.search(q, k)
            ids[s:e] = ii
        ndcgs, r100s = [], []
        for i, q in enumerate(qids):
            gold = set(qrels.get(q, {}))
            ranked_ids = [cids[j] for j in ids[i]]
            gold_rows = {cids.index(d) for d in gold if d in index._idset} if False else None
            # use id-based metrics
            ndcgs.append(_ndcg_ids(ranked_ids, qrels.get(q, {}), 10))
            hit = sum(1 for d in ranked_ids[:100] if d in gold)
            r100s.append(hit / max(len(gold), 1))
        row = {
            "name": name, "dataset": ds, "n_queries": len(qids),
            "ndcg@10": float(np.mean(ndcgs)), "recall@100": float(np.mean(r100s)),
            "minutes": round((time.time() - t0) / 60, 2), "frozen_doc_index": True,
        }
        rows.append(row)
        print(f"[v12-eval] BEIR {ds} {name} nDCG@10={row['ndcg@10']:.4f}", flush=True)
    out = cfg.run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        _append_csv(out / "beir_eval.csv", r)
    return rows


def _ndcg_ids(ranked_ids: list[str], qrel: dict, k: int) -> float:
    dcg = 0.0
    for i, d in enumerate(ranked_ids[:k]):
        g = int(qrel.get(d, 0) or 0)
        if g > 0:
            dcg += (1.0 if g == 1 else g) / math.log2(i + 2)
    gains = sorted((int(v or 0) for v in qrel.values()), reverse=True)[:k]
    idcg = sum((1.0 if g == 1 else g) / math.log2(i + 2) for i, g in enumerate(gains) if g > 0)
    return dcg / idcg if idcg > 0 else 0.0


class _ArrayIndex(FrozenIndex):
    def __init__(self, arr, ids, chunk, device):
        self.emb_path = Path(".")
        self.ids = ids
        self._idset = set(ids)
        self.chunk = chunk
        self.device = __import__("torch").device(
            device if device == "cpu" or __import__("torch").cuda.is_available() else "cpu"
        )
        self._mmap = arr
        self.n, self.dim = int(arr.shape[0]), int(arr.shape[1])


def torch_from(arr: np.ndarray, device) -> "torch.Tensor":
    import torch
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device).float()


def _append_csv(path: Path, row: dict) -> None:
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def run_eval(cfg: V12Config, ckpt: str = "", name: str = "") -> dict:
    student = make_student(cfg)
    if ckpt:
        student.load(Path(ckpt) / "student" if (Path(ckpt) / "student").exists() else ckpt)
    name = name or cfg.method_tag
    index = load_index(cfg)
    ms = eval_msmarco_dev(cfg, student, index, name)
    dl = eval_trecdl(cfg, student, index, name)
    beir = eval_beir(cfg, student, name)
    return {"msmarco": ms, "trecdl": dl, "beir": beir}
