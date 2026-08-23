#!/usr/bin/env python
"""
OPERA Phase 7 — biên độ của confound "điểm CE trùng nhau do bf16".

Bối cảnh: `bge-reranker-v2-m3` chạy bf16 nên score rơi vào lưới lượng tử hoá;
trong một pool 200 candidate có tới ~38 cặp trùng điểm. Nếu gold nằm trong một
nhóm trùng điểm vắt qua ranh giới top-10 thì bit `T✓_CE` (đại lượng chia lát của
G-P7-ce-sig) phụ thuộc quy ước phá-hoà — đúng loại confound mà Phase 6 đã bị cắn
một lần (C2: gate_precision understate ~25×). Nên đo biên độ, không lý luận suông.

Cách đo: tính bit T✓_CE dưới HAI quy ước cực đoan —
  lạc quan : gold đứng ĐẦU nhóm trùng điểm  (đếm số candidate điểm > gold)
  bi quan  : gold đứng CUỐI nhóm trùng điểm (đếm số candidate điểm >= gold, trừ 1)
Khoảng cách giữa hai bản là chặn trên của confound.
"""

import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--ce-suffix", default="__BAAI_bge-reranker-v2-m3.ce.npy")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    rep = {}
    for nm in args.pools:
        ce = np.load(os.path.join(args.out, f"{nm}{args.ce_suffix}"))
        pool = np.load(os.path.join(args.out, f"pool_{nm}.ids.npy")).astype(np.int64)
        gold = np.load(os.path.join(args.out, f"pool_{nm}.gold.npy"))
        nq = pool.shape[0]
        gid = gold[:, 1].astype(np.int64)
        gp = np.full(nq, -1, dtype=np.int64)
        for i in range(nq):
            w = np.nonzero(pool[i] == gid[i])[0]
            if len(w):
                gp[i] = w[0]
        ok = gp >= 0
        sg = np.where(ok, ce[np.arange(nq), np.maximum(gp, 0)], -np.inf)
        opt = ok & ((ce > sg[:, None]).sum(1) < args.top)
        pes = ok & (((ce >= sg[:, None]).sum(1) - 1) < args.top)
        ties_per_q = float(np.mean([(ce[i] == ce[i]).size and
                                    (np.unique(ce[i], return_counts=True)[1] > 1).sum()
                                    for i in range(min(nq, 500))]))
        rep[nm] = {
            "n_queries": int(nq),
            "T_CE_optimistic": float(opt.mean()),
            "T_CE_pessimistic": float(pes.mean()),
            "n_bit_flips": int((opt != pes).sum()),
            "frac_bit_flips": float((opt != pes).mean()),
            "mean_tied_groups_per_pool_first500": round(ties_per_q, 1),
        }
        print(f"{nm:<22} T✓_CE lạc quan={opt.mean():.4f} bi quan={pes.mean():.4f} "
              f"đổi bit={int((opt != pes).sum())} ({100*(opt != pes).mean():.2f}%)", flush=True)

    with open(os.path.join(args.out, "w1_tie_check.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print("[tie] -> w1_tie_check.json")


if __name__ == "__main__":
    main()
