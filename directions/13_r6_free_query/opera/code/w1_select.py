#!/usr/bin/env python
"""
OPERA Phase 7 — V-P7-1: chọn teacher cross-encoder TRƯỚC khi cam kết cả 5k query.

Plan §7A-W1a chốt trước hai thứ, script này đo cả hai:
  (i)  Tiêu chí chọn: rerank top-50 của student phải cho hit@10 ≥ hit@10 của
       CHÍNH checkpoint đang được rerank + 3.0 điểm. (Bản đọc khó hơn: so với
       plateau 0.9016 chứ không phải init 0.8842 — vì W1 hỏi "tín hiệu CE còn
       lại SAU KHI L_off hội tụ". Chốt trước khi chạy.)
  (ii) Phân bố score để τ_CE fit được. Nếu score bão hoà 0/1 thì phải dùng
       logit trước softmax — `ce_score.Reranker` đã luôn trả LOG-ODDS, script
       này in min/max/std để xác nhận điều đó bằng số.

Kèm throughput thật (pair/s) để tính lại ngân sách W1a/W1b — plan cấp 1.5+2.5
GPU-h cho 11.5M cặp, con số này nói ngân sách đó có đúng không.
"""

import argparse
import json
import os
import time

import numpy as np

from ce_score import Reranker, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["BAAI/bge-reranker-v2-m3", "Qwen/Qwen3-Reranker-4B"])
    ap.add_argument("--pool-name", default="b1_minilm_p22k")
    ap.add_argument("--data", default="/home/tensara/projects/opera/data")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=320)
    args = ap.parse_args()

    pool = np.load(os.path.join(args.out, f"pool_{args.pool_name}.ids.npy"))[: args.n_queries, : args.k]
    gold = np.load(os.path.join(args.out, f"pool_{args.pool_name}.gold.npy"))[: args.n_queries]
    gid = gold[:, 1].astype(np.int64)
    _, qtexts = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    _, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qtexts = qtexts[: args.n_queries]
    nq = len(qtexts)

    gpos = np.full(nq, -1, dtype=np.int64)
    for i in range(nq):
        w = np.nonzero(pool[i] == gid[i])[0]
        if len(w):
            gpos[i] = w[0]
    hit10_s = (gpos >= 0) & (gpos < 10)
    in_k = gpos >= 0
    print(f"[select] pool={args.pool_name} nq={nq} k={args.k}  "
          f"hit@10 student={hit10_s.mean():.4f}  gold∈top{args.k}={in_k.mean():.4f} "
          f"(trần rerank = {in_k.mean():.4f})", flush=True)

    report = {"pool": args.pool_name, "n_queries": nq, "k": args.k,
              "hit10_student": float(hit10_s.mean()),
              "rerank_ceiling": float(in_k.mean()), "models": []}

    for mname in args.models:
        try:
            rr = Reranker(mname, args.max_length)
        except Exception as e:  # noqa: BLE001
            print(f"[select] {mname}: KHÔNG nạp được ({type(e).__name__}: {e})", flush=True)
            report["models"].append({"model": mname, "error": str(e)[:200]})
            continue
        sc = np.empty((nq, args.k), dtype=np.float32)
        buf, pos = [], []
        t0 = time.time()
        for i in range(nq):
            for j in range(args.k):
                buf.append((qtexts[i], ctexts[int(pool[i, j])]))
                pos.append((i, j))
                if len(buf) >= args.batch_size:
                    for (r, c), v in zip(pos, rr.score(buf)):
                        sc[r, c] = v
                    buf, pos = [], []
        if buf:
            for (r, c), v in zip(pos, rr.score(buf)):
                sc[r, c] = v
        dt = time.time() - t0

        order = np.argsort(-sc, axis=1)
        rank_ce = np.full(nq, args.k, dtype=np.int64)
        for i in np.nonzero(in_k)[0]:
            rank_ce[i] = int(np.nonzero(order[i] == gpos[i])[0][0])
        hit10_ce = rank_ce < 10
        gain = 100 * (hit10_ce.mean() - hit10_s.mean())
        pps = nq * args.k / max(dt, 1e-9)
        m = {
            "model": mname, "hit10_ce_rerank": float(hit10_ce.mean()),
            "gain_points": round(float(gain), 3),
            "pass_plus3": bool(gain >= 3.0),
            "score_min": float(sc.min()), "score_max": float(sc.max()),
            "score_mean": float(sc.mean()), "score_std": float(sc.std()),
            "score_row_std_mean": float(sc.std(1).mean()),
            "saturated": bool(sc.std(1).mean() < 1e-3),
            "pairs_per_sec": round(pps, 1), "seconds": round(dt, 1),
            "est_gpu_h_W1a_3pools_5k_x200": round(3 * 5000 * 200 / pps / 3600, 2),
            "est_gpu_h_W1b_150k_x50": round(150000 * 50 / pps / 3600, 2),
        }
        report["models"].append(m)
        print("[select] " + json.dumps(m), flush=True)
        del rr
        import torch
        torch.cuda.empty_cache()

    with open(os.path.join(args.out, "w1_select.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("[select] DONE -> w1_select.json", flush=True)


if __name__ == "__main__":
    main()
