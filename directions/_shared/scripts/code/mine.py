#!/usr/bin/env python
"""
OPERA Phase 2 — Step 1: mine candidate set OFF-POLICY của B1, một lần duy nhất.

B1 (baseline chính, plan §2.1) = `L_off` hard-negative:
    candidate = top-50 của TEACHER trên corpus 500k, đã loại gold, mine 1 lần
    loss      = KL(q_S ‖ q_T) trên đúng tập đó

"Mine 1 lần" là đặc trưng định nghĩa của off-policy: tập candidate ĐÓNG BĂNG
trước khi train, không phụ thuộc student. Đây là thứ Phase 3 sẽ đối lập với
on-policy (refresh theo student mỗi R bước).

Việc cần GPU ở đây chỉ là encode query train bằng teacher; embedding corpus của
teacher lấy nguyên từ cache Phase 1, teacher không forward thêm lần nào nữa
trong suốt Phase 2.

Output:
  mine/<teacher_slug>.train_q.npy       (nq_train, dim) fp16, đã normalize
  mine/<teacher_slug>.cand_ids.npy      (nq_train, k)   int32  hàng corpus
  mine/<teacher_slug>.cand_sim.npy      (nq_train, k)   fp32   sim của teacher
  mine/<teacher_slug>.mine_meta.json
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from a0 import read_jsonl_ids, slug, topk_gpu
from encode import PROMPTS, build_model, encode, read_jsonl


def topk_big(C, Q, k, device, q_chunk=8192, c_chunk=100_000):
    """topk_gpu nhưng chunk cả theo query — 150k query × 500k doc không vừa GPU."""
    ids = np.empty((Q.shape[0], k), dtype=np.int64)
    val = np.empty((Q.shape[0], k), dtype=np.float32)
    for s in range(0, Q.shape[0], q_chunk):
        e = min(s + q_chunk, Q.shape[0])
        v, i = topk_gpu(C, Q[s:e], k, device, chunk=c_chunk)
        ids[s:e], val[s:e] = i, v
        print(f"[mine]   topk {e}/{Q.shape[0]}", flush=True)
    return val, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--out", default="/home/tensara/opera/mine")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-seq-length", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    s = slug(args.teacher)
    p_ids = os.path.join(args.out, f"{s}.cand_ids.npy")
    p_sim = os.path.join(args.out, f"{s}.cand_sim.npy")
    p_q = os.path.join(args.out, f"{s}.train_q.npy")
    p_meta = os.path.join(args.out, f"{s}.mine_meta.json")
    if os.path.exists(p_meta):
        print(f"[mine] already done: {p_meta}", flush=True)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qids, qtexts = read_jsonl(os.path.join(args.data, "train_queries.jsonl"))
    corpus_ids = read_jsonl_ids(os.path.join(args.data, "corpus.jsonl"))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    tq = json.load(open(os.path.join(args.data, "train_qrels.json")))
    print(f"[mine] teacher={args.teacher} train_q={len(qids)} corpus={len(corpus_ids)}",
          flush=True)

    # ---- query embedding của teacher (phần duy nhất tốn GPU của teacher) ----
    t0 = time.time()
    if os.path.exists(p_q):
        Q = np.load(p_q)
        enc_dt = 0.0
        print(f"[mine] reuse {p_q}", flush=True)
    else:
        cfg = PROMPTS.get(args.teacher, {})
        model = build_model(args.teacher, args.max_seq_length)
        model.max_seq_length = min(args.max_seq_length,
                                   model.max_seq_length or args.max_seq_length)
        Q, enc_dt = encode(model, qtexts, args.batch_size,
                           prefix=cfg.get("query_prefix"),
                           prompt_name=cfg.get("query_prompt_name"),
                           tag="train-queries")
        np.save(p_q, Q)
        del model
        torch.cuda.empty_cache()

    C = np.ascontiguousarray(np.load(os.path.join(args.emb, f"{s}.corpus.npy"), mmap_mode="r"))
    print(f"[mine] corpus emb {C.shape} loaded ({time.time()-t0:.0f}s)", flush=True)

    # mine dư k_extra để sau khi loại gold vẫn đủ k.
    # NQ ~1 gold/query nên +8 là đủ; FiQA có query hàng chục gold (crash 08/08/2026:
    # keep=45 < k=50) -> buffer phải >= số gold lớn nhất thực tế trong qrels.
    max_gold = max((len([d for d in ds if d in doc2row]) for ds in tq.values()), default=0)
    k_extra = args.k + max(8, max_gold + 4)
    t1 = time.time()
    val, ids = topk_big(C, Q, k_extra, device)
    print(f"[mine] topk done in {(time.time()-t1)/60:.1f} min", flush=True)

    # ---- loại gold (đúng chữ "gold-free top-50" của plan §2.1) ----
    n_drop = 0
    out_ids = np.empty((len(qids), args.k), dtype=np.int32)
    out_sim = np.empty((len(qids), args.k), dtype=np.float32)
    for i, qq in enumerate(qids):
        g = {doc2row[d] for d in tq.get(qq, []) if d in doc2row}
        if g:
            keep = [j for j in range(k_extra) if ids[i, j] not in g]
            n_drop += k_extra - len(keep)
        else:
            keep = list(range(k_extra))
        keep = keep[: args.k]
        out_ids[i] = ids[i, keep]
        out_sim[i] = val[i, keep]
    np.save(p_ids, out_ids)
    np.save(p_sim, out_sim)

    meta = {
        "teacher": args.teacher, "k": args.k, "k_mined": k_extra,
        "n_train_queries": len(qids), "corpus_size": int(C.shape[0]),
        "n_gold_dropped_from_candidates": int(n_drop),
        "frac_queries_gold_in_corpus": float(
            np.mean([bool({doc2row[d] for d in tq.get(qq, []) if d in doc2row}) for qq in qids])),
        "sim_min": float(out_sim.min()), "sim_max": float(out_sim.max()),
        "sim_mean_rank0": float(out_sim[:, 0].mean()),
        "sim_mean_rank49": float(out_sim[:, -1].mean()),
        "query_encode_seconds": round(enc_dt, 1),
        "total_minutes": round((time.time() - t0) / 60, 1),
    }
    with open(p_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print("[mine] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
