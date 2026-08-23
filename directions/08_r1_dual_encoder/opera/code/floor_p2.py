#!/usr/bin/env python
"""
OPERA Phase 2 — phép đo SÀN LIÊN-MODEL. Mô tả, KHÔNG phải cổng mới.

Kỷ luật predeclare (plan dòng 75 + §2.4): tiêu chí đặt sau khi thấy số không được
dùng để ra quyết định. G-P2b đã chạy và đã kết luận TRƯỢT trong gates_p2.py. File
này chỉ trả lời câu hỏi CHẨN ĐOÁN mà chính plan §2.3 yêu cầu trước khi quyết:
"G-P2b trượt vì KL trên tập train không sập (capacity limit), hay vì bất đồng
trải đều?"

Cách phân định: đo bất đồng giữa hai model KHÔNG có quan hệ thầy-trò trên đúng
những tập candidate đó. Nếu student sau train đã xuống ngang mức mà hai teacher
mạnh khác nhau vẫn giữ với nhau, thì phần dư không phải "chưa học xong" — đó là
sàn giữa hai model bất kỳ, và ngưỡng 3× của G-P2b đòi một giá trị nằm DƯỚI sàn.

Đo trên 2 tập candidate, mỗi tập 3 cặp:
    top-50 của teacher (= chính tập train)   và   top-50 của student_ckpt
    student_ckpt ‖ Qwen0.6B     <- phần dư sau khi train
    Qwen3-4B    ‖ Qwen0.6B      <- sàn CÙNG họ (4B mạnh hơn hẳn 0.6B)
    mpnet       ‖ Qwen0.6B      <- sàn KHÁC họ
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from a0 import calibrate_tau, kl_rows, sims_on_sets, slug, softmax_np, topk_gpu
from encode import PROMPTS, read_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="thư mục checkpoint plateau")
    ap.add_argument("--label", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--others", nargs=2,
                    default=["Qwen/Qwen3-Embedding-4B",
                             "sentence-transformers/all-mpnet-base-v2"],
                    help="model sàn: [cùng-họ, khác-họ] — P3-b dùng "
                         "Qwen3-0.6B (cùng họ với teacher 4B) + mpnet")
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--out", default="/home/tensara/opera/out_p2")
    ap.add_argument("--csv-name", default="p2_floor.csv")
    ap.add_argument("--json-name", default="p2_floor.json")
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()
    TEACHER, OTHERS = args.teacher, args.others

    device, k = "cuda", args.k
    target_H = 0.5 * np.log(k)
    _, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    _, qtexts = read_jsonl(os.path.join(args.data, "queries.jsonl"))

    # --- embedding của mọi model liên quan ---
    E = {}
    for m in [TEACHER] + OTHERS:
        E[m] = (np.ascontiguousarray(np.load(os.path.join(args.emb, f"{slug(m)}.corpus.npy"),
                                             mmap_mode="r")),
                np.load(os.path.join(args.emb, f"{slug(m)}.queries.npy")))
        print(f"[floor] loaded {m}", flush=True)

    sm = SentenceTransformer(args.ckpt).to(device)
    kw = dict(batch_size=1024, show_progress_bar=False, normalize_embeddings=True,
              convert_to_numpy=True)
    Cs = np.concatenate([sm.encode(ctexts[s:s + 100_000], **kw).astype(np.float16)
                         for s in range(0, len(ctexts), 100_000)], 0)
    Qs = sm.encode(qtexts, **kw).astype(np.float16)
    print(f"[floor] ckpt encoded {Cs.shape}", flush=True)
    E["__ckpt__"] = (Cs, Qs)

    # --- hai tập candidate ---
    _, tk_t = topk_gpu(E[TEACHER][0], E[TEACHER][1], k, device)
    _, tk_s = topk_gpu(Cs, Qs, k, device)
    CAND = {"top50::teacher (= tập train)": tk_t, "top50::student_ckpt (on-policy)": tk_s}

    # --- τ: mỗi model fit trên top-50 của CHÍNH nó, đúng quy trình Phase 1 ---
    taus = {}
    for m in E:
        C, Q = E[m]
        _, own = topk_gpu(C, Q, k, device)
        taus[m] = calibrate_tau(sims_on_sets(C, Q, own, device)[:500], target_H)
        print(f"[floor] tau {m} = {taus[m]:.6f}", flush=True)

    rows = []
    for cname, ids in CAND.items():
        st = sims_on_sets(E[TEACHER][0], E[TEACHER][1], ids, device)
        pt = softmax_np(st, taus[TEACHER])
        for m, kind in [("__ckpt__", "student sau train (phần dư)"),
                        (OTHERS[0], "sàn CÙNG họ (Qwen3-4B)"),
                        (OTHERS[1], "sàn KHÁC họ (mpnet-base)")]:
            sx = sims_on_sets(E[m][0], E[m][1], ids, device)
            px = softmax_np(sx, taus[m])
            rows.append({"cand_set": cname, "model": args.label if m == "__ckpt__" else m,
                         "kind": kind,
                         "rev_kl_to_teacher": float(kl_rows(px, pt).mean()),
                         "tv": float((0.5 * np.abs(px - pt).sum(1)).mean())})
            print(f"[floor] {cname:34s} {kind:28s} revKL={rows[-1]['rev_kl_to_teacher']:.4f}",
                  flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, args.csv_name), index=False)

    # --- đọc lại G-P2b sau khi trừ sàn (MÔ TẢ, không đảo kết luận cổng) ---
    def get(c, kd):
        return float(df[(df.cand_set == c) & (df.kind.str.startswith(kd))]
                     .rev_kl_to_teacher.iloc[0])

    ct, cs = list(CAND)
    res = {"rev_kl": {c: {r.kind: r.rev_kl_to_teacher for r in
                          df[df.cand_set == c].itertuples()} for c in CAND}}
    for floor_kind, nm in (("sàn CÙNG", "same_family"), ("sàn KHÁC", "cross_family")):
        eh = get(ct, "student") - get(ct, floor_kind)
        eo = get(cs, "student") - get(cs, floor_kind)
        res[f"excess_over_{nm}_floor"] = {
            "hard_off": round(eh, 4), "on_policy": round(eo, 4),
            "ratio_on_over_hard": round(eo / eh, 3) if eh > 0 else None}
    res["note"] = ("MÔ TẢ. G-P2b đã kết luận TRƯỢT theo ngưỡng 3× đã chốt. Số ở đây "
                   "chỉ để phân định nguyên nhân theo đúng yêu cầu plan §2.3, và để "
                   "đề xuất tiêu chí cho Phase 3.")
    with open(os.path.join(args.out, args.json_name), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
