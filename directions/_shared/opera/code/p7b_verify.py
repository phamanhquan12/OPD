#!/usr/bin/env python
"""
OPERA Phase 7B — V-P7-4 (plan §Verify, bắt buộc TRƯỚC run đầu tiên).

"Smoke arm `stratified` — tái tạo đúng thuật toán quantile-anchor của SIGIR'26 trên
1 batch, kiểm phân bố score candidate được chọn PHỦ PHỔ (không co cụm đỉnh)."

Script này dựng `p7b_sel.npz` (cache selection dùng chung cho mọi arm — dựng một lần
để 11 run không đua nhau ghi) rồi kiểm bốn thứ, chỉ được DỪNG hoặc báo BUG:

  1. KS-stat giữa phân phối điểm CE của 50 cột được chọn và của toàn pool `P_i`
     — ngưỡng chốt trước < 0,15 (trung vị theo query). `teacher` (baseline) KHÔNG
     phải qua ngưỡng này: nó co cụm đỉnh theo thiết kế, và đó chính là cái mà
     composition được cho là sửa — số của nó in ra để làm ĐỐI CHỨNG.
  2. Không co cụm đỉnh: so phân vị điểm CE của tập chọn với của pool.
  3. Các arm thật sự KHÁC nhau (overlap từng cặp) — nếu strat ≡ teacher thì toàn
     thí nghiệm vô nghĩa và phải dừng.
  4. Mỗi arm đúng k id duy nhất, không chứa gold (gold là cột riêng).
"""

import argparse
import json
import os

import numpy as np

from train_p7b import CG, NS, NT, build_selections


def ks_stat(sel_scores, pool_scores):
    """KS hai mẫu, 1 chiều, cho hai mảng nhỏ đã sắp được."""
    a = np.sort(sel_scores)
    b = np.sort(pool_scores)
    allv = np.concatenate([a, b])
    ca = np.searchsorted(a, allv, side="right") / len(a)
    cb = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7b")
    ap.add_argument("--mine", default="/home/tensara/projects/opera/mine_p4")
    ap.add_argument("--teacher-slug", default="Qwen__Qwen3-Embedding-0.6B")
    ap.add_argument("--ce-slug", default="BAAI_bge-reranker-v2-m3")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--n-check", type=int, default=2000, help="số query lấy mẫu để kiểm")
    ap.add_argument("--ks-max", type=float, default=0.15)
    args = ap.parse_args()

    O, k = args.out, args.k
    t_ids = np.load(os.path.join(args.mine, f"{args.teacher_slug}.cand_ids.npy")).astype(np.int64)
    s_ids = np.load(os.path.join(O, "p7b_stu.ids.npy")).astype(np.int64)
    ce_t = np.load(os.path.join(O, f"p7b_tea__{args.ce_slug}.ce.npy")).astype(np.float32)
    ce_s = np.load(os.path.join(O, f"p7b_stu__{args.ce_slug}.ce.npy")).astype(np.float32)
    goldrow = np.load(os.path.join(O, "p7b_goldrow.npy"))
    nq = t_ids.shape[0]
    for nm, a, w in (("t_ids", t_ids, NT), ("s_ids", s_ids, NS + 1),
                     ("ce_t", ce_t, NT), ("ce_s", ce_s, NS + 1)):
        assert a.shape == (nq, w), f"{nm} shape {a.shape} != ({nq},{w})"
    assert (goldrow >= 0).all(), "data_p4 phải có gold cho MỌI query"

    pool_ids = np.concatenate([t_ids, s_ids[:, :NS], s_ids[:, NS:]], 1)
    pool_ce = np.concatenate([ce_t, ce_s[:, :NS], ce_s[:, NS:]], 1)
    assert (pool_ids[:, CG] == goldrow).all(), "cột gold của pool lệch p7b_goldrow"

    cache = os.path.join(O, "p7b_sel.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        sel = {n: z[n] for n in z.files if n != "n_better"}
        n_better = z["n_better"]
        print(f"[V-P7-4] nạp cache {cache}", flush=True)
    else:
        sel, n_better = build_selections(pool_ids, pool_ce, k)
        np.savez_compressed(cache, n_better=n_better, **sel)
        print(f"[V-P7-4] dựng cache -> {cache}", flush=True)

    rng = np.random.default_rng(13)
    idx = rng.choice(nq, size=min(args.n_check, nq), replace=False)
    rep = {"n_queries": int(nq), "n_checked": int(len(idx)), "k": k,
           "ks_max_predeclared": args.ks_max, "arms": {}}

    for name in ("teacher", "strat", "ot", "union", "disagree"):
        S = sel[name]
        ks, cover, nuniq, gold_in = [], [], [], 0
        for i in idx:
            cols = S[i].astype(np.int64)
            ids = pool_ids[i][cols]
            assert len(set(ids.tolist())) == k, f"{name}: id trùng ở query {i}"
            if goldrow[i] in set(ids.tolist()):
                gold_in += 1
            # pool DUY NHẤT của query này
            seen, uniq = set(), []
            for c in range(CG):
                if pool_ids[i, c] not in seen:
                    seen.add(pool_ids[i, c])
                    uniq.append(c)
            nuniq.append(len(uniq))
            pc = pool_ce[i][np.array(uniq)]
            sc = pool_ce[i][cols]
            ks.append(ks_stat(sc, pc))
            cover.append([float(np.percentile(sc, q) - np.percentile(pc, q))
                          for q in (0, 25, 50, 75, 100)])
        ks = np.array(ks)
        cover = np.array(cover)
        rep["arms"][name] = {
            "ks_median": round(float(np.median(ks)), 4),
            "ks_p90": round(float(np.percentile(ks, 90)), 4),
            "ks_pass_lt_0.15": bool(np.median(ks) < args.ks_max),
            "pool_unique_mean": round(float(np.mean(nuniq)), 2),
            "ce_percentile_shift_vs_pool_[0,25,50,75,100]":
                [round(float(x), 4) for x in cover.mean(0)],
            "gold_leaked_into_candidates": int(gold_in),
        }
        assert gold_in == 0, f"{name}: gold lọt vào 50 cột candidate — BUG, dừng"

    # các arm phải KHÁC nhau
    ov = {}
    names = ["teacher", "strat", "ot", "union", "disagree"]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            o = np.mean([len(set(pool_ids[i][sel[na][i].astype(np.int64)].tolist())
                             & set(pool_ids[i][sel[nb][i].astype(np.int64)].tolist()))
                         for i in idx[:500]])
            ov[f"{na}~{nb}"] = round(float(o), 2)
    rep["pairwise_overlap_of_50"] = ov
    rep["arms_distinct"] = bool(max(ov.values()) < k - 1)

    rep["branch_mix_static"] = {
        "ce_puts_gold_top10_pool_pct": round(100 * float((n_better < 10).mean()), 2)}

    verdict = (rep["arms"]["strat"]["ks_pass_lt_0.15"]
               and rep["arms"]["ot"]["ks_pass_lt_0.15"]
               and rep["arms_distinct"])
    rep["V-P7-4_pass"] = bool(verdict)
    with open(os.path.join(O, "p7b_verify.json"), "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not verdict:
        raise SystemExit("V-P7-4 TRƯỢT — dừng trước khi chạy arm (không chỉnh ngưỡng)")
    print("[V-P7-4] ĐẠT", flush=True)


if __name__ == "__main__":
    main()
