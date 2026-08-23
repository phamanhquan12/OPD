#!/usr/bin/env python
"""
OPERA Phase 3 — nợ tiền-train (plan §"BẢN CHỐT" mục Nợ):
(i)  reval checkpoint b1_minilm/step_022000 trên bố cục hgx046: đo lại bằng đúng
     pipeline measure_p2 và đối chiếu với dòng step=22000 của b1_minilm_metrics.csv
     (Phase 2, chạy trên hgx47). Sai khác > 0.5% trên các cột cổng -> FAIL, dừng
     Phase 3 lại mà điều tra.
(ii) sensitivity τ: đo lại tại c ∈ {0.3, 0.7} (cổng dùng c=0.5) — món nợ ghi từ
     plan §2.4. Chỉ báo cáo, không phải cổng.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

import measure_p2
from a0 import slug
from encode import PROMPTS, read_jsonl
from train_b1 import encode_all

CHECK_COLS = ["recall10_student", "overlap50_agg", "rev_kl_on_policy",
              "rev_kl_hard_off", "ratio_on_over_hard", "q_T_over_q_S_gold_S-T+",
              "tau_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--student", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--ref-csv", default="/home/tensara/opera/out_p2/b1_minilm_metrics.csv")
    ap.add_argument("--ref-step", type=int, default=22000)
    ap.add_argument("--out", default="/home/tensara/opera/out_p3")
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    k = args.k
    _, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids_ev, qtexts_ev = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    cids = [json.loads(l)["id"] for l in open(os.path.join(args.data, "corpus.jsonl"))]
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(cids)}
    gold_rows = [{doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in qids_ev]

    ts = slug(args.teacher)
    Ct = np.ascontiguousarray(np.load(os.path.join(args.emb, f"{ts}.corpus.npy"),
                                      mmap_mode="r"))
    Qt = np.load(os.path.join(args.emb, f"{ts}.queries.npy"))

    cfg = PROMPTS.get(args.student, {})
    model = SentenceTransformer(args.ckpt, trust_remote_code=True).to(device)
    model.max_seq_length = min(256, model.max_seq_length or 256)
    Cs, _ = encode_all(model, ctexts, 1024, cfg.get("doc_prefix"), None, "reval-corpus")
    Qs, _ = encode_all(model, qtexts_ev, 1024, cfg.get("query_prefix"),
                       cfg.get("query_prompt_name"), "reval-queries")

    out_rows = []
    for c in (0.5, 0.3, 0.7):
        T = measure_p2.prepare_teacher(Ct, Qt, gold_rows, k, 200, device, c, 500, 13)
        row, _ = measure_p2.measure(0, f"reval_c{c}", Cs, Qs, gold_rows, T, k=k,
                                    device=device, entropy_frac=c,
                                    extra={"entropy_frac": c, "ckpt": args.ckpt})
        out_rows.append(row)
        print(measure_p2.fmt(row), flush=True)
    pd.DataFrame(out_rows).to_csv(os.path.join(args.out, "reval_p3.csv"), index=False)

    # -------- đối chiếu c=0.5 với Phase 2 --------
    ref = pd.read_csv(args.ref_csv)
    ref = ref[ref.step == args.ref_step].iloc[0]
    new = out_rows[0]
    report, ok = [], True
    for col in CHECK_COLS:
        a, b = float(ref[col]), float(new[col])
        rel = abs(a - b) / max(abs(a), 1e-9)
        good = rel <= 0.005
        ok = ok and good
        report.append({"col": col, "phase2_hgx47": a, "reval_hgx046": b,
                       "rel_diff": round(rel, 5), "pass_0.5pct": good})
        print(f"[reval] {col:28s} P2={a:.5f}  now={b:.5f}  "
              f"rel={rel:.4%}  {'OK' if good else '*** FAIL ***'}", flush=True)
    verdict = {"pass": bool(ok), "ref_step": args.ref_step, "ckpt": args.ckpt,
               "checks": report,
               "sensitivity_note": "c=0.3/0.7 nằm trong reval_p3.csv — mô tả, không cổng"}
    with open(os.path.join(args.out, "reval_p3.json"), "w") as f:
        json.dump(verdict, f, indent=2)
    print(("[reval] PASS — pipeline + tài sản hgx046 hợp lệ, Phase 3 được phép chạy"
           if ok else
           "[reval] *** FAIL — DỪNG Phase 3, điều tra trước khi train ***"), flush=True)


if __name__ == "__main__":
    main()
