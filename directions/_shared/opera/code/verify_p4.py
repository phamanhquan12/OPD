#!/usr/bin/env python
"""
OPERA Phase 4 — V-P4-1 (bắt buộc, trước bước train đầu tiên).

Đo TRỰC TIẾP mức drift của student-neighborhood trong P3: overlap top-50
(Jaccard trên tập và |giao|/50) giữa index của ckpt INIT và ckpt CUỐI của
từng arm P3, trên 5k query dev, corpus 500k. Đây là tiền đề "candidate đóng
băng từ init không mất gì" của Phase 4 — biến claim từ suy diễn (stale ≈ opera
trên revKL) thành số đo hình học in được vào paper.

Đồng thời đo churn trạng thái gold-rank (rank-1 / top-10 / ngoài top-10) trên
CÙNG 5k dev + 500k corpus — đối chiếu với churn msfull đã đo ở validation
06/08 (mất 6.7–10.6% tập rank-1, thêm 87–170 query mới).

Quy tắc predeclared: kết quả chỉ được phép DỪNG phase hoặc sửa BUG,
không được chỉnh ngưỡng cổng.
"""

import argparse
import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from encode import PROMPTS, read_jsonl
from train_b1 import encode_all


def topk_ids(C, Q, k, device, qc=4096):
    Cg = torch.from_numpy(C).to(device)
    out = np.empty((Q.shape[0], k), dtype=np.int64)
    ranks = None
    for s in range(0, Q.shape[0], qc):
        e = min(s + qc, Q.shape[0])
        sc = torch.from_numpy(Q[s:e]).to(device).float() @ Cg.float().T
        _, ii = torch.topk(sc, k, dim=1)
        out[s:e] = ii.cpu().numpy()
    del Cg
    torch.cuda.empty_cache()
    return out


def gold_rank(C, Q, gold_rows, device, qc=4096):
    """rank tốt nhất trong các gold của mỗi query (1-based, strict >)."""
    Cg = torch.from_numpy(C).to(device)
    rk = np.full(Q.shape[0], 10 ** 9, dtype=np.int64)
    for s in range(0, Q.shape[0], qc):
        e = min(s + qc, Q.shape[0])
        sc = (torch.from_numpy(Q[s:e]).to(device).float() @ Cg.float().T)
        for r in range(e - s):
            g = list(gold_rows[s + r])
            if not g:
                continue
            sg = sc[r, torch.as_tensor(g, device=device)].max()
            rk[s + r] = int((sc[r] > sg).sum().item()) + 1
    del Cg
    torch.cuda.empty_cache()
    return rk


def encode_ckpt(path, ctexts, qtexts, student, batch):
    cfg = PROMPTS.get(student, {})
    m = SentenceTransformer(path, trust_remote_code=True)
    m.max_seq_length = min(256, m.max_seq_length or 256)
    m = m.to("cuda")
    C, _ = encode_all(m, ctexts, batch, cfg.get("doc_prefix"), None,
                      f"corpus@{os.path.basename(os.path.dirname(path + '/'))}")
    Q, _ = encode_all(m, qtexts, batch, cfg.get("query_prefix"),
                      cfg.get("query_prompt_name"), "queries")
    del m
    torch.cuda.empty_cache()
    return C, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True,
                    help="label:init_ckpt:final_ckpt (student chung --student)")
    ap.add_argument("--student", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--out", default="/home/tensara/opera/out_p4")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--encode-batch", type=int, default=1024)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"

    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids, qtexts = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in qids]

    results = {}
    cache = {}
    for spec in args.pairs:
        label, ipath, fpath = spec.split(":")
        for pth in (ipath, fpath):
            if pth not in cache:
                C, Q = encode_ckpt(pth, ctexts, qtexts, args.student,
                                   args.encode_batch)
                cache[pth] = (topk_ids(C, Q, args.k, device),
                              gold_rank(C, Q, gold_rows, device))
                del C, Q
        ids_i, rk_i = cache[ipath]
        ids_f, rk_f = cache[fpath]
        inter = np.array([len(set(a) & set(b)) for a, b in zip(ids_i, ids_f)])
        ov = inter / args.k
        st = lambda r: np.where(r == 1, 0, np.where(r <= 10, 1, 2))
        si, sf = st(rk_i), st(rk_f)
        res = {
            "overlap50_mean": float(ov.mean()),
            "overlap50_p10": float(np.percentile(ov, 10)),
            "overlap50_p50": float(np.percentile(ov, 50)),
            "overlap50_p90": float(np.percentile(ov, 90)),
            "frac_overlap_lt_half": float((ov < 0.5).mean()),
            "rank1_init": int((si == 0).sum()),
            "rank1_final": int((sf == 0).sum()),
            "rank1_lost": int(((si == 0) & (sf != 0)).sum()),
            "rank1_gained": int(((si != 0) & (sf == 0)).sum()),
            "state_changed_frac": float((si != sf).mean()),
            "init": ipath, "final": fpath,
        }
        results[label] = res
        print(f"[drift] {label}: overlap50 mean={res['overlap50_mean']:.4f} "
              f"p10={res['overlap50_p10']:.3f} | rank1 {res['rank1_init']} -> "
              f"{res['rank1_final']} (mất {res['rank1_lost']}, thêm "
              f"{res['rank1_gained']}) | state-changed={100*res['state_changed_frac']:.1f}%",
              flush=True)

    with open(os.path.join(args.out, "drift_p4.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[drift] saved drift_p4.json", flush=True)


if __name__ == "__main__":
    main()
