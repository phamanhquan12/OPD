#!/usr/bin/env python
"""
OPERA Phase 7 — W1a: chẩn đoán tín hiệu teacher CROSS-ENCODER trên checkpoint đã có.

Đọc pool của `w1_pool.py` + điểm CE của `ce_score.py`, xuất mọi đại lượng bảng
§7A-W1a của plan. Một dòng CSV cho mỗi (checkpoint × c), một dòng cho mỗi lát.

Quy ước GIỮ NGUYÊN từ P1/P2 để số đặt cạnh nhau được:
  k = 50, H* = c·log k (c = 0.5 mặc định), τ fit trên top-k của CHÍNH model đó,
  500 query đầu làm held-out, reverse KL = KL(q_S ‖ q_teacher).

Bốn lát: bit S = student bắt gold@10; bit T✓_CE = CE đặt gold vào top-10 sau khi
rerank pool. Query có gold NGOÀI pool: T✗_CE theo định nghĩa (CE không thể xếp
cái nó không thấy) — đếm riêng và báo cáo, không lẫn vào lát khác.

KIỂM SOÁT THANG ĐO (số MÔ TẢ, không phải cổng — thêm vào theo bài học G-P2b:
ngưỡng 2.0 của G-P7-ce-sig được bê từ phép đo bi-encoder sang một thang khác mà
chưa có sàn của chính nó): script tính đồng thời
  q_CE(gold)/q_S(gold)      -> đại lượng của cổng
  q_CE(gold)/q_Tbi(gold)    -> thang tham chiếu CE-vs-bi-encoder
  revKL(q_Tbi ‖ q_CE)       -> "sàn liên-teacher", analog của 0.2997/0.5058 (P2 §4)
Nếu cổng trượt vì lý do cấu trúc thì ba số này cho biết ngay, thay vì mất một phase.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from a0 import calibrate_tau, kl_rows, slug, softmax_np, sims_on_sets
from encode import read_jsonl

GROUPS = [("S-T+", False, True), ("S+T+", True, True),
          ("S-T-", False, False), ("S+T-", True, False)]


def inserted_gold(own, sim_g, tau, in_set):
    """q mà một model gán cho gold khi gold được chèn vào candidate set của nó.
    Bản legacy (in_set=None) đếm gold hai lần ở mẫu số khi gold đã thuộc top-k —
    lệch bảo thủ; giữ để so xuyên phase. Bản _corr sửa (P3 §5.2)."""
    mx = own.max(1, keepdims=True)
    Z = np.exp((own - mx) / tau).sum(1)
    e = np.exp((sim_g - mx[:, 0]) / tau)
    q_add = e / (Z + e)
    if in_set is None:
        return q_add
    return np.where(in_set, e / np.maximum(Z, 1e-12), q_add)


def boot_ratio_paired(a, b, rng, n=2000):
    if len(a) < 5:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(a), (n, len(a)))
    rs = a[idx].mean(1) / np.maximum(b[idx].mean(1), 1e-12)
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="tên pool (khớp pool_<name>.*)")
    ap.add_argument("--ce", required=True, help="file .ce.npy trên CÙNG pool")
    ap.add_argument("--teacher", required=True, help="teacher bi-encoder để lấy thang tham chiếu")
    ap.add_argument("--data", default="/home/tensara/projects/opera/data")
    ap.add_argument("--emb", default="/home/tensara/projects/opera/emb")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--c", type=float, nargs="+", default=[0.5, 0.3, 0.7],
                    help="entropy target H*=c·log k; c[0] là bản mang cổng")
    ap.add_argument("--held-out", type=int, default=500)
    ap.add_argument("--ce-model", default="")
    args = ap.parse_args()

    device = "cuda"
    k = args.k
    pool = np.load(os.path.join(args.out, f"pool_{args.name}.ids.npy")).astype(np.int64)
    sim_s = np.load(os.path.join(args.out, f"pool_{args.name}.sim_s.npy"))
    goldf = np.load(os.path.join(args.out, f"pool_{args.name}.gold.npy"))
    ce = np.load(args.ce)
    assert ce.shape == pool.shape, f"CE {ce.shape} != pool {pool.shape}"
    nq, kmax = pool.shape
    gsim_s, gid = goldf[:, 0], goldf[:, 1].astype(np.int64)
    has_gold = gid >= 0

    # ---- teacher bi-encoder trên CÙNG candidate set (thang tham chiếu) ----
    ts = slug(args.teacher)
    Ct = np.ascontiguousarray(np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))
    Qt = np.load(os.path.join(args.emb, f"{ts}.queries.npy"))
    t_on_s = sims_on_sets(Ct, Qt, pool[:, :k], device)   # teacher chấm tập của student

    # ---- vị trí gold trong pool -> điểm CE của gold ----
    gsim_t = np.zeros(nq, dtype=np.float32)
    gsim_t[has_gold] = sims_on_sets(Ct, Qt, gid[has_gold].reshape(-1, 1), device).ravel()

    gpos = np.full(nq, -1, dtype=np.int64)
    for i in range(nq):
        if not has_gold[i]:
            continue
        w = np.nonzero(pool[i] == gid[i])[0]
        if len(w):
            gpos[i] = w[0]
    gold_in_pool = gpos >= 0
    gce = np.where(gold_in_pool, ce[np.arange(nq), np.maximum(gpos, 0)], -np.inf)

    # ---- rerank CE trên pool ----
    order = np.argsort(-ce, axis=1)
    ce_rank_of_gold = np.full(nq, kmax, dtype=np.int64)
    for i in np.nonzero(gold_in_pool)[0]:
        ce_rank_of_gold[i] = int(np.nonzero(order[i] == gpos[i])[0][0])
    hit10_ce = ce_rank_of_gold < 10
    hit10_s = np.array([gold_in_pool[i] and gpos[i] < 10 for i in range(nq)])
    gold_in_s50 = gold_in_pool & (gpos < k)

    ce50 = ce[:, :k]
    s50 = sim_s[:, :k]

    rows, grows = [], []
    rng = np.random.default_rng(14)
    for c in args.c:
        H = c * np.log(k)
        tau_ce = calibrate_tau(ce50[: args.held_out], H)
        tau_s = calibrate_tau(s50[: args.held_out], H)
        tau_t = calibrate_tau(t_on_s[: args.held_out], H)

        q_ce = inserted_gold(ce50, gce, tau_ce, gold_in_s50)
        q_s = inserted_gold(s50, gsim_s, tau_s, gold_in_s50)
        q_t = inserted_gold(t_on_s, gsim_t, tau_t, gold_in_s50)
        q_ce_l = inserted_gold(ce50, gce, tau_ce, None)
        q_s_l = inserted_gold(s50, gsim_s, tau_s, None)

        rev_ce = kl_rows(softmax_np(s50, tau_s), softmax_np(ce50, tau_ce))
        rev_bi = kl_rows(softmax_np(s50, tau_s), softmax_np(t_on_s, tau_t))
        floor_ce_bi = kl_rows(softmax_np(t_on_s, tau_t), softmax_np(ce50, tau_ce))

        masks = {g: (hit10_s == sh) & (hit10_ce == th) for g, sh, th in GROUPS}
        base = has_gold & gold_in_pool
        m_err = masks["S-T+"] & base & gold_in_s50

        r = (float(q_ce[m_err].mean() / q_s[m_err].mean()) if m_err.sum() > 4 else float("nan"))
        lo, hi = boot_ratio_paired(q_ce[m_err], q_s[m_err], rng)
        row = {
            "name": args.name, "ce_model": args.ce_model, "c": c, "k": k,
            "tau_ce": tau_ce, "tau_s": tau_s, "tau_t_bi": tau_t,
            # --- G-P7-ce-sig ---
            "q_CE_over_q_S_gold_S-T+": r, "ci_lo": lo, "ci_hi": hi, "n_S-T+": int(m_err.sum()),
            "q_CE_over_q_S_gold_S-T+_legacy": (
                float(q_ce_l[m_err].mean() / q_s_l[m_err].mean()) if m_err.sum() > 4 else float("nan")),
            # --- kiểm soát thang đo (mô tả) ---
            "q_CE_over_q_Tbi_gold_S-T+": (
                float(q_ce[m_err].mean() / q_t[m_err].mean()) if m_err.sum() > 4 else float("nan")),
            "floor_revKL_Tbi_vs_CE": float(floor_ce_bi.mean()),
            "rev_kl_on_CE": float(rev_ce.mean()), "rev_kl_on_bi": float(rev_bi.mean()),
            # --- G-P7-ce-head ---
            "hit10_student": float(hit10_s.mean()), "hit10_ce_rerank": float(hit10_ce.mean()),
            "headroom_ce_points": float((hit10_ce.mean() - hit10_s.mean()) * 100),
            "hit_pool_kmax": float(gold_in_pool.mean()),
            "frac_gold_not_in_pool": float(1 - gold_in_pool.mean()),
            "frac_gold_not_in_pool_on_S_miss": float(
                (~gold_in_pool)[~hit10_s].mean()) if (~hit10_s).any() else float("nan"),
            "n_queries": int(nq),
        }
        rows.append(row)

        for g, _, _ in GROUPS:
            mk = masks[g] & base & gold_in_s50
            grows.append({
                "name": args.name, "c": c, "group": g, "n": int(mk.sum()),
                "frac_queries": float((masks[g] & base).mean()),
                "q_CE_gold": float(q_ce[mk].mean()) if mk.any() else float("nan"),
                "q_S_gold": float(q_s[mk].mean()) if mk.any() else float("nan"),
                "q_Tbi_gold": float(q_t[mk].mean()) if mk.any() else float("nan"),
                "q_CE_over_q_S": (float(q_ce[mk].mean() / q_s[mk].mean())
                                  if mk.any() and q_s[mk].mean() > 0 else float("nan")),
                "q_CE_over_q_Tbi": (float(q_ce[mk].mean() / q_t[mk].mean())
                                    if mk.any() and q_t[mk].mean() > 0 else float("nan")),
                "rev_kl_on_CE": float(rev_ce[mk].mean()) if mk.any() else float("nan"),
                "rev_kl_on_bi": float(rev_bi[mk].mean()) if mk.any() else float("nan"),
            })

    fr = os.path.join(args.out, "w1a_rows.csv")
    fg = os.path.join(args.out, "w1a_groups.csv")
    for path, df in ((fr, pd.DataFrame(rows)), (fg, pd.DataFrame(grows))):
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print(json.dumps(rows[0], indent=2))
    print(f"[w1a] -> {fr} , {fg}", flush=True)


if __name__ == "__main__":
    main()
