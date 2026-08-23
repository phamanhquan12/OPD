#!/usr/bin/env python
"""
OPERA Phase 3 — MS MARCO passage dev CHÍNH THỨC (plan §"BẢN CHỐT" mục Đánh giá 3).

Corpus ĐẦY ĐỦ 8.84M passage (stream parquet như prep_data.py), toàn bộ query dev
có qrels (~6.980), metric chính thức MRR@10 + Recall@100/@10. Embedding corpus của
mỗi checkpoint cache ra $WS/msfull/<name>.npy (fp16, ~6.8 GB với dim 384) để không
encode lại khi đo lại. Per-query reciprocal-rank lưu JSON cho paired bootstrap.

Text corpus 8.84M được dựng MỘT lần ra $WS/msfull/corpus_full.jsonl (thứ tự dòng =
thứ tự hàng embedding, id giữ nguyên) — các lần eval sau chỉ đọc lại.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from a0 import topk_gpu
from encode import PROMPTS
from prep_data import fetch_matching, iter_rows, open_maybe_gz


def load_dev_qrels():
    paths = fetch_matching("BeIR/msmarco-qrels", "dev", [".tsv"])
    qrels = {}
    with open_maybe_gz(paths[0]) as f:
        first = f.readline()
        if "query" not in first.lower():
            f.seek(0)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[-2], parts[-1]
            try:
                if int(float(sc)) <= 0:
                    continue
            except ValueError:
                continue
            qrels.setdefault(str(qid), set()).add(str(did))
    return qrels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", default="/home/tensara/opera/msfull")
    ap.add_argument("--out", default="/home/tensara/opera/out_p3")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=200_000)
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    t0 = time.time()

    # ---------------- corpus text 8.84M: dựng 1 lần ----------------
    cj = os.path.join(args.work, "corpus_full.jsonl")
    idp = os.path.join(args.work, "corpus_full_ids.json")
    if not os.path.exists(idp):
        cfiles = fetch_matching("BeIR/msmarco", "corpus", [".parquet", ".jsonl.gz", ".jsonl"])
        ids = []
        with open(cj, "w") as f:
            for r in iter_rows(cfiles, ["_id", "title", "text"]):
                txt = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
                ids.append(str(r["_id"]))
                f.write(json.dumps({"t": txt}) + "\n")
        with open(idp, "w") as f:
            json.dump(ids, f)
        print(f"[msfull] corpus built: {len(ids)} rows {(time.time()-t0)/60:.1f} min",
              flush=True)
    corpus_ids = json.load(open(idp))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}

    qrels = load_dev_qrels()
    qfiles = fetch_matching("BeIR/msmarco", "queries", [".parquet", ".jsonl.gz", ".jsonl"])
    qids, qtexts = [], []
    for r in iter_rows(qfiles, ["_id", "text"]):
        i = str(r["_id"])
        if i in qrels:
            qids.append(i)
            qtexts.append(r["text"])
    gold_rows = [{doc2row[d] for d in qrels[q] if d in doc2row} for q in qids]
    print(f"[msfull] dev queries={len(qids)} corpus={len(corpus_ids)}", flush=True)

    # ---------------- encode ----------------
    cfg = PROMPTS.get(args.model_path, {})
    model = SentenceTransformer(args.model_path, trust_remote_code=True).to(device)
    model.max_seq_length = min(args.max_seq_length,
                               model.max_seq_length or args.max_seq_length)
    kw = dict(batch_size=args.batch_size, show_progress_bar=False,
              normalize_embeddings=True, convert_to_numpy=True)

    qp = cfg.get("query_prefix")
    Q = model.encode([qp + t for t in qtexts] if qp else qtexts, **kw).astype(np.float16)

    epath = os.path.join(args.work, f"{args.name}.corpus.npy")
    if os.path.exists(epath):
        C = np.load(epath, mmap_mode="r")
        print(f"[msfull] reuse {epath}", flush=True)
    else:
        dim = Q.shape[1]
        C = np.lib.format.open_memmap(epath, mode="w+",
                                      dtype=np.float16, shape=(len(corpus_ids), dim))
        dp = cfg.get("doc_prefix")
        te = time.time()
        buf, row = [], 0
        with open(cj) as f:
            for line in f:
                buf.append(json.loads(line)["t"])
                if len(buf) == args.chunk:
                    e = model.encode([dp + t for t in buf] if dp else buf, **kw)
                    C[row:row + len(buf)] = e.astype(np.float16)
                    row += len(buf)
                    buf = []
                    print(f"[msfull] encoded {row}/{len(corpus_ids)} "
                          f"({(time.time()-te)/60:.1f} min)", flush=True)
        if buf:
            e = model.encode([dp + t for t in buf] if dp else buf, **kw)
            C[row:row + len(buf)] = e.astype(np.float16)
        C.flush()
        print(f"[msfull] encode done {(time.time()-te)/60:.1f} min", flush=True)

    # ---------------- top-k trên 8.84M (chunk theo cả query lẫn corpus) ----------------
    K = 100
    ids_all = np.empty((len(qids), K), dtype=np.int64)
    for s in range(0, len(qids), 2048):
        e = min(s + 2048, len(qids))
        _, ii = topk_gpu(C, Q[s:e], K, device, chunk=500_000)
        ids_all[s:e] = ii
        if s % 4096 == 0:
            print(f"[msfull] topk {e}/{len(qids)}", flush=True)

    rr = np.zeros(len(qids))
    hit10 = np.zeros(len(qids))
    hit100 = np.zeros(len(qids))
    for i, g in enumerate(gold_rows):
        if not g:
            continue
        for j in range(K):
            if ids_all[i, j] in g:
                if j < 10:
                    rr[i] = 1.0 / (j + 1)
                    hit10[i] = 1.0
                hit100[i] = 1.0
                break
    res = {"name": args.name, "model_path": args.model_path,
           "n_queries": len(qids), "n_corpus": len(corpus_ids),
           "mrr@10": float(rr.mean()), "recall@10_hit": float(hit10.mean()),
           "recall@100_hit": float(hit100.mean()),
           "minutes_total": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(args.out, f"msfull_perq_{args.name}.json"), "w") as f:
        json.dump({q: {"rr10": float(rr[i]), "hit10": float(hit10[i]),
                       "hit100": float(hit100[i])} for i, q in enumerate(qids)}, f)
    csv_path = os.path.join(args.out, "msfull_eval.csv")
    import pandas as pd
    df = pd.DataFrame([res])
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print("[msfull] DONE " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
