#!/usr/bin/env python
"""
OPERA — A0 phần mô tả bổ sung (A0-1b / A0-2b). KHÔNG có cổng quyết định mới.

Kỷ luật predeclare (Opera pilot plan.md, dòng 75): mọi tiêu chí go/no-go phải chốt
TRƯỚC khi chạy. G-A1 và G-A2 đã chạy và đã kết luận trong a0.py. File này chỉ đo
độ LỚN của tín hiệu — số liệu mô tả, dùng để đề xuất tiêu chí cho Phase 2, không
dùng để sửa kết luận A0.

Ba câu hỏi:

B1. Trên lát cắt (S-,T+), gold có nằm trong top-50 của student không?
    Đây là ràng buộc cơ học của L_on: OPERA giám sát phân phối TRÊN top-k của
    student. Nếu gold nằm ngoài top-50 của student thì reweight tập đó KHÔNG thể
    kéo gold lên — nó chỉ đẩy mass ra khỏi false positive. R@10 chỉ cải thiện nếu
    gold vốn đã có mặt trong candidate set.

B2. Tổng khối lượng q_S mà student đặt lên doc bị teacher loại khỏi top-50.
    Đây là "lượng mass mà L_on phải dịch chuyển" — sizing trực tiếp cho Phase 2.

B3. Trên lát cắt (S-,T+) mà gold CÓ trong top-50 student: q_S(gold) so với
    q_T(gold). Chính là gradient mà L_on sẽ áp lên đúng chỗ cần.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from a0 import (calibrate_tau, kl_rows, read_jsonl_ids, sims_on_sets,  # noqa: F401
                slug, softmax_np, topk_gpu)


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--roles", nargs="+", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--out", default="/home/tensara/opera/out_a0")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--entropy-frac", type=float, default=0.5)
    ap.add_argument("--held-out", type=int, default=500)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    role = dict(zip(args.models, args.roles))
    k = args.k
    kmax = 200

    corpus_ids = read_jsonl_ids(os.path.join(args.data, "corpus.jsonl"))
    query_ids = read_jsonl_ids(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(qq, {}) if d in doc2row} for qq in query_ids]
    nq = len(query_ids)

    E = {}
    for m in args.models:
        E[m] = (np.load(os.path.join(args.emb, f"{slug(m)}.corpus.npy"), mmap_mode="r"),
                np.load(os.path.join(args.emb, f"{slug(m)}.queries.npy")))
    models = list(args.models)
    N = min(E[m][0].shape[0] for m in models)
    teachers = [m for m in models if role[m] == "teacher"]
    students = [m for m in models if role[m] == "student"]
    pairs = [(t, s) for t in teachers for s in students]

    topk, hit10, rank_of_gold = {}, {}, {}
    for m in models:
        C = np.ascontiguousarray(E[m][0][:N])
        _, ids = topk_gpu(C, E[m][1], kmax, device)
        topk[m] = ids
        hit10[m] = np.array([len(gold_rows[i] & set(ids[i, :10])) > 0 for i in range(nq)])
        # hạng của gold TỐT NHẤT trong top-200; kmax nếu không có mặt
        r = np.full(nq, kmax, dtype=np.int64)
        for i in range(nq):
            g = gold_rows[i]
            if not g:
                continue
            for j in range(kmax):
                if ids[i, j] in g:
                    r[i] = j
                    break
        rank_of_gold[m] = r
        del C
        print(f"[a0b] {m}: hit@10={hit10[m].mean():.4f} "
              f"gold in top-{k}={float((r < k).mean()):.4f}", flush=True)

    sims_own = {}
    for m in models:
        C = np.ascontiguousarray(E[m][0][:N])
        sims_own[m] = sims_on_sets(C, E[m][1], topk[m][:, :k], device)
        del C
    # sim của teacher trên top-k của student và ngược lại (cần cho q chèn)
    sims_cross = {}
    for t, s in pairs:
        for judge, other in ((t, s), (s, t)):
            if (judge, other) in sims_cross:
                continue
            C = np.ascontiguousarray(E[judge][0][:N])
            sims_cross[(judge, other)] = sims_on_sets(C, E[judge][1], topk[other][:, :k], device)
            del C
    print("[a0b] sims done", flush=True)

    target_H = args.entropy_frac * np.log(k)
    taus = {m: calibrate_tau(sims_own[m][:args.held_out], target_H) for m in models}

    # sim của mỗi model trên gold tốt nhất (để tính q chèn cho gold)
    gold_id = np.array([min(g) if g else -1 for g in gold_rows])
    sims_gold = {}
    for m in models:
        C = np.ascontiguousarray(E[m][0][:N])
        gid = np.where(gold_id >= 0, gold_id, 0).reshape(-1, 1)
        sims_gold[m] = sims_on_sets(C, E[m][1], gid, device).ravel()
        del C

    GROUPS = [("S-T+", False, True), ("S+T+", True, True),
              ("S-T-", False, False), ("S+T-", True, False)]
    rows = []
    for t, s in pairs:
        ps = softmax_np(sims_own[s], taus[s])                 # q_S trên top-k của student
        pt_own = softmax_np(sims_own[t], taus[t])
        tset = [set(topk[t][i, :k]) for i in range(nq)]
        sid = topk[s][:, :k]
        # mass của student nằm trên doc bị teacher loại
        out_mass = np.array([ps[i][[j for j in range(k) if sid[i, j] not in tset[i]]].sum()
                             for i in range(nq)])
        # q chèn của gold vào candidate set của mỗi model
        def inserted_gold(m):
            own = sims_own[m]
            mx = own.max(1, keepdims=True)
            Z = np.exp((own - mx) / taus[m]).sum(1)
            e = np.exp((sims_gold[m] - mx[:, 0]) / taus[m])
            return e / (Z + e)
        qg_s, qg_t = inserted_gold(s), inserted_gold(t)
        gold_in_s = rank_of_gold[s] < k

        for g, sh, th in GROUPS:
            mk = (hit10[s] == sh) & (hit10[t] == th)
            n = int(mk.sum())
            both = mk & gold_in_s
            rows.append({
                "teacher": t, "student": s, "group": g, "n": n,
                # B1
                "gold_in_student_top50": float(gold_in_s[mk].mean()) if n else float("nan"),
                "gold_in_student_top200": float((rank_of_gold[s][mk] < 200).mean()) if n else float("nan"),
                "gold_rank_student_p50": q(rank_of_gold[s][mk], 50),
                "gold_rank_teacher_p50": q(rank_of_gold[t][mk], 50),
                # B2
                "student_mass_outside_teacher_top50": float(out_mass[mk].mean()) if n else float("nan"),
                "student_mass_outside_p90": q(out_mass[mk], 90),
                # B3
                "n_gold_in_student_top50": int(both.sum()),
                "q_S_gold": float(qg_s[both].mean()) if both.any() else float("nan"),
                "q_T_gold": float(qg_t[both].mean()) if both.any() else float("nan"),
                "q_T_over_q_S_gold": float(qg_t[both].mean() / qg_s[both].mean())
                if both.any() and qg_s[both].mean() > 0 else float("nan"),
            })
        r = rows[-4]
        print(f"[a0b] {t.split('/')[-1][:16]}<-{s.split('/')[-1][:16]} S-T+ (n={r['n']}): "
              f"gold∈top50_S={r['gold_in_student_top50']:.3f} "
              f"mass_out={r['student_mass_outside_teacher_top50']:.4f} "
              f"q_T(gold)/q_S(gold)={r['q_T_over_q_S_gold']:.2f}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "a0b_actionable.csv"), index=False)
    print("[a0b] done")


if __name__ == "__main__":
    main()
