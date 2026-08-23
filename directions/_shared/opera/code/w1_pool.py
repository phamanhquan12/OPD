#!/usr/bin/env python
"""
OPERA Phase 7 — W1a bước 1: dựng POOL rerank của một checkpoint student.

Plan §7A-W1a: "Pool rerank = top-200 của student". Script này encode corpus +
5k dev query bằng checkpoint đó, lấy top-200, và cache mọi thứ phía student mà
phần phân tích cần (sim trên pool, sim với gold, rank của gold). CE scoring
chạy riêng ở `ce_score.py` (shard nhiều GPU), phân tích ở `w1a_analyze.py`.

Báo cáo ngay % gold KHÔNG nằm trong pool — plan yêu cầu nói thẳng phần này vì
đó là vùng ngoài tầm mọi phương pháp rerank-style, không được lờ đi.

Output vào <out>/:
  pool_<name>.ids.npy      (nq, kmax) int32  hàng corpus
  pool_<name>.sim_s.npy    (nq, kmax) float32 sim student trên pool
  pool_<name>.gold.npy     (nq, 2)    float32 [sim_s(gold), gold_row] (-1 nếu không có gold)
  pool_<name>.meta.json
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from a0 import sims_on_sets, topk_gpu
from encode import PROMPTS, read_jsonl
from measure_p2 import rank_of_gold, recall_at


def encode_ckpt(model, texts, batch_size, prefix, prompt_name, tag, chunk=100_000):
    kw = dict(batch_size=batch_size, show_progress_bar=False,
              normalize_embeddings=True, convert_to_numpy=True)
    if prompt_name:
        kw["prompt_name"] = prompt_name
    if prefix:
        texts = [prefix + t for t in texts]
    t0 = time.time()
    parts = [model.encode(texts[s:s + chunk], **kw).astype(np.float16)
             for s in range(0, len(texts), chunk)]
    out = np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    print(f"[pool] encode {tag}: {len(texts)} in {(time.time()-t0)/60:.2f} min", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                    help="chỉ để tra PROMPTS (prefix/prompt_name)")
    ap.add_argument("--data", default="/home/tensara/projects/opera/data")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--kmax", type=int, default=200)
    ap.add_argument("--encode-batch", type=int, default=1024)
    ap.add_argument("--max-seq-length", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    p_ids = os.path.join(args.out, f"pool_{args.name}.ids.npy")
    if os.path.exists(p_ids):
        print(f"[pool] đã có: {p_ids}", flush=True)
        return

    device = "cuda"
    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids, qtexts = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in qids]

    cfg = PROMPTS.get(args.base_model, {})
    model = SentenceTransformer(args.model_path, trust_remote_code=True)
    model.max_seq_length = min(args.max_seq_length, model.max_seq_length or args.max_seq_length)
    model = model.to(device).eval()

    t0 = time.time()
    Cs = encode_ckpt(model, ctexts, args.encode_batch, cfg.get("doc_prefix"), None, "corpus")
    Qs = encode_ckpt(model, qtexts, args.encode_batch, cfg.get("query_prefix"),
                     cfg.get("query_prompt_name"), "queries")

    _, pool = topk_gpu(Cs, Qs, args.kmax, device)
    sim_s = sims_on_sets(Cs, Qs, pool, device)
    rg = rank_of_gold(pool, gold_rows, args.kmax)

    gid = np.array([min(g) if g else -1 for g in gold_rows], dtype=np.int64)
    has = gid >= 0
    gsim = np.zeros(len(gid), dtype=np.float32)
    gsim[has] = sims_on_sets(Cs, Qs, gid[has].reshape(-1, 1), device).ravel()
    gold = np.stack([gsim, gid.astype(np.float32)], 1)

    np.save(p_ids, pool.astype(np.int32))
    np.save(os.path.join(args.out, f"pool_{args.name}.sim_s.npy"), sim_s)
    np.save(os.path.join(args.out, f"pool_{args.name}.gold.npy"), gold)

    meta = {
        "name": args.name, "model_path": args.model_path, "kmax": args.kmax,
        "n_queries": len(qids), "n_corpus": len(corpus_ids),
        "hit10_student": recall_at(pool, gold_rows, 10),
        "hit50_student": recall_at(pool, gold_rows, 50),
        "hit200_student": recall_at(pool, gold_rows, args.kmax),
        # phần ngoài tầm mọi phương pháp rerank-style — plan bắt báo cáo riêng
        "frac_gold_not_in_pool": float(1.0 - recall_at(pool, gold_rows, args.kmax)),
        "frac_gold_not_in_pool_on_S_miss": float(
            np.mean((rg[~np.array([bool(g & set(pool[i, :10]))
                                   for i, g in enumerate(gold_rows)])] >= args.kmax))),
        "minutes": round((time.time() - t0) / 60, 2),
    }
    with open(os.path.join(args.out, f"pool_{args.name}.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[pool] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
