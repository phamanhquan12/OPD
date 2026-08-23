#!/usr/bin/env python
"""
OPERA Phase 7 — V-P7-2: unit-test pipeline lát T✓_CE trên 20 query, TÍNH LẠI
bằng đường code độc lập (vòng lặp python thuần, không numpy vector hoá) rồi
đối chiếu với đúng công thức mà `w1a_analyze.py` dùng.

Ba thứ được kiểm, đúng theo plan §Verify V-P7-2:
  1. rank của gold sau khi rerank pool bằng CE — quét tay so với argsort.
  2. bit lát: S = gold ∈ top-10 của student; T✓_CE = gold ∈ top-10 sau rerank.
  3. cột `_corr` của inserted-gold: khi gold ĐÃ thuộc candidate set thì mẫu số
     chỉ được đếm gold MỘT lần (bug double-count phát hiện ở P3 §5.2). Kiểm
     bằng bất đẳng thức phải luôn đúng: q_legacy = q_corr/(1+q_corr) < q_corr.
"""

import argparse
import json
import os

import numpy as np

from a0 import calibrate_tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ce", required=True)
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    pool = np.load(os.path.join(args.out, f"pool_{args.name}.ids.npy")).astype(np.int64)
    sim_s = np.load(os.path.join(args.out, f"pool_{args.name}.sim_s.npy"))
    gold = np.load(os.path.join(args.out, f"pool_{args.name}.gold.npy"))
    ce = np.load(args.ce)
    k = args.k
    gid = gold[:, 1].astype(np.int64)
    gsim_s = gold[:, 0]

    tau_ce = calibrate_tau(ce[:500, :k], 0.5 * np.log(k))
    tau_s = calibrate_tau(sim_s[:500, :k], 0.5 * np.log(k))
    print(f"[unit] tau_CE={tau_ce:.6f}  tau_S={tau_s:.6f}")

    bad = ties = 0
    print(f"{'q':>4} {'gpos':>5} {'ce_rank':>7} {'S':>2} {'T_CE':>4} "
          f"{'q_CE_corr':>10} {'q_CE_leg':>9} {'q_S_corr':>9}")
    for i in range(args.n):
        # --- quét TAY: vị trí gold trong pool ---
        gpos = -1
        for j in range(pool.shape[1]):
            if pool[i, j] == gid[i]:
                gpos = j
                break
        # --- quét TAY: hạng của gold sau rerank (đếm số candidate điểm cao hơn) ---
        if gpos >= 0:
            ce_rank = sum(1 for j in range(pool.shape[1]) if ce[i, j] > ce[i, gpos])
        else:
            ce_rank = pool.shape[1]
        ce_rank_np = (pool.shape[1] if gpos < 0
                      else int(np.nonzero(np.argsort(-ce[i]) == gpos)[0][0]))
        # bge-reranker chạy bf16 -> điểm rơi vào lưới lượng tử hoá và CÓ TRÙNG.
        # Quét tay đếm "strictly greater" = gold đứng ĐẦU nhóm trùng điểm;
        # argsort có thể xếp gold xuống cuối nhóm đó. Chênh lệch trong đúng cỡ
        # nhóm trùng thì KHÔNG phải bug — đó là hai quy ước phá-hoà khác nhau.
        # Biên độ thật của confound này đo riêng ở `w1_tie_check` (đo được: bit
        # T✓_CE không đổi ở 0/5000 query, cả 3 pool).
        n_tie = int((ce[i] == ce[i, gpos]).sum()) if gpos >= 0 else 1
        if abs(ce_rank - ce_rank_np) >= n_tie:
            print(f"  !! query {i}: quét tay {ce_rank} != argsort {ce_rank_np} "
                  f"(ngoài nhóm trùng điểm cỡ {n_tie}) -> BUG THẬT")
            bad += 1
        elif ce_rank != ce_rank_np:
            ties += 1
            print(f"  ~  query {i}: lệch {ce_rank} vs {ce_rank_np} do {n_tie} "
                  f"candidate trùng điểm bf16 — không phải bug")

        S = gpos >= 0 and gpos < 10
        T = ce_rank < 10
        in_set = gpos >= 0 and gpos < k

        def ins(own, sg, tau, inside):
            mx = own.max()
            Z = float(np.exp((own - mx) / tau).sum())
            e = float(np.exp((sg - mx) / tau))
            return (e / Z) if inside else (e / (Z + e))

        gce = ce[i, gpos] if gpos >= 0 else -np.inf
        q_ce_c = ins(ce[i, :k], gce, tau_ce, in_set)
        q_ce_l = ins(ce[i, :k], gce, tau_ce, False)
        q_s_c = ins(sim_s[i, :k], gsim_s[i], tau_s, in_set)
        if in_set and not (abs(q_ce_l - q_ce_c / (1 + q_ce_c)) < 1e-6):
            print(f"  !! query {i}: legacy != corr/(1+corr)")
            bad += 1
        print(f"{i:>4} {gpos:>5} {ce_rank:>7} {int(S):>2} {int(T):>4} "
              f"{q_ce_c:>10.5f} {q_ce_l:>9.5f} {q_s_c:>9.5f}")

    print(f"[unit] {'PASS' if bad == 0 else f'FAIL ({bad} bug thật)'}"
          f"  (bỏ qua {ties} lệch do trùng điểm bf16)")
    with open(os.path.join(args.out, f"w1_unittest_{args.name}.json"), "w") as f:
        json.dump({"name": args.name, "n": args.n, "mismatches": bad, "tie_diffs": ties,
                   "tau_ce": tau_ce, "tau_s": tau_s, "pass": bad == 0}, f, indent=2)


if __name__ == "__main__":
    main()
