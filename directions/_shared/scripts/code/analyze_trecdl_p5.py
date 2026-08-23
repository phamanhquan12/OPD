#!/usr/bin/env python
"""
OPERA Phase 5 — phán quyết V-P5-0 theo quy tắc PREDECLARED (plan §Phase 5 BẢN
CHỐT 06/08/2026, Bước 0). File này được viết và commit TRƯỚC khi có bất kỳ số
TREC DL nào; không chỉnh ngưỡng sau khi thấy số.

Đầu vào: trecdl_perq_<init>.json + trecdl_perq_<arm>.json (route/static/b1cmg)
từ eval_trecdl.py.

Nhóm:  G-strong := query có top1_grade của INIT ≥ 2 (analog rank-1 nhãn dày)
       G-rest   := còn lại

Quy tắc (Δ = nDCG@10(arm) − nDCG@10(init), tính bằng ĐIỂM = ×100, trên G-strong;
n≈97 nên đây là DIRECTIONAL CHECK — bootstrap CI báo cáo kèm, không đòi CI>0):

  FORGETTING THẬT : Δ ≤ −1.0 điểm ở ≥2/3 arm VÀ route ≤ b1cmg trên G-strong
                    (thứ tự như msfull)                → GO Bước 1 + Bước 2
  ARTIFACT NHÃN   : Δ ≥ 0 ở ≥2/3 arm                   → KILL hướng method,
                    Option B; Bước 1 vẫn chạy (attribution), Bước 2 KHÔNG
  GIỮA            : còn lại                             → chạy thêm E1 rồi quyết

Dùng:
  analyze_trecdl_p5.py --out <dir> --init p3b_init \
      --arms p4e2_route p4e2_static p4e2_b1cmg
"""

import argparse
import json
import os

import numpy as np

N_BOOT = 10000
SEED = 13
THRESH_FORGET = -1.0     # điểm nDCG@10 trên G-strong
GRADE_STRONG = 2


def load(out, name):
    with open(os.path.join(out, f"trecdl_perq_{name}.json")) as f:
        return json.load(f)


def ci(delta, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), (N_BOOT, len(delta)))
    m = delta[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p5")
    ap.add_argument("--init", required=True)
    ap.add_argument("--arms", nargs="+", required=True,
                    help="thứ tự: route static b1cmg (tên perq)")
    ap.add_argument("--label", default="e2")
    args = ap.parse_args()

    pi = load(args.out, args.init)
    qs = sorted(pi)
    strong = [q for q in qs if pi[q]["top1_grade"] >= GRADE_STRONG]
    rest = [q for q in qs if pi[q]["top1_grade"] < GRADE_STRONG]
    rep = {"predeclared": "Opera pilot plan.md §Phase 5 Bước 0 (06/08/2026)",
           "label": args.label, "init": args.init,
           "n": len(qs), "n_strong": len(strong), "n_rest": len(rest),
           "init_ndcg10": round(100 * float(np.mean(
               [pi[q]["ndcg10"] for q in qs])), 3),
           "arms": {}}

    d_strong = {}
    for arm in args.arms:
        pa = load(args.out, arm)
        assert sorted(pa) == qs, f"{arm}: tập query lệch init"
        ds = np.array([pa[q]["ndcg10"] - pi[q]["ndcg10"] for q in strong])
        dr = np.array([pa[q]["ndcg10"] - pi[q]["ndcg10"] for q in rest])
        da = np.array([pa[q]["ndcg10"] - pi[q]["ndcg10"] for q in qs])
        lo_s, hi_s = ci(ds)
        d_strong[arm] = 100 * float(ds.mean())
        rep["arms"][arm] = {
            "ndcg10": round(100 * float(np.mean([pa[q]["ndcg10"] for q in qs])), 3),
            "delta_all_points": round(100 * float(da.mean()), 3),
            "delta_strong_points": round(100 * float(ds.mean()), 3),
            "delta_strong_ci95": [round(100 * lo_s, 3), round(100 * hi_s, 3)],
            "delta_rest_points": round(100 * float(dr.mean()), 3),
            "n_strong_down": int((ds < 0).sum()),
            "n_strong_up": int((ds > 0).sum()),
        }

    vals = list(d_strong.values())
    n_forget = sum(1 for v in vals if v <= THRESH_FORGET)
    n_ok = sum(1 for v in vals if v >= 0)
    route = next((a for a in args.arms if "route" in a and "static" not in a), None)
    b1cmg = next((a for a in args.arms if "b1cmg" in a), None)
    order_holds = (route and b1cmg
                   and d_strong[route] <= d_strong[b1cmg])

    if n_forget >= 2 and order_holds:
        verdict = ("FORGETTING THẬT — nhãn dày xác nhận; GO Bước 1 + Bước 2 "
                   "(state-weighted distillation)")
    elif n_ok >= 2:
        verdict = ("ARTIFACT NHÃN — forgetting biến mất dưới nhãn graded; "
                   "KILL hướng method, Option B (diagnostic paper); "
                   "Bước 1 vẫn chạy cho attribution, Bước 2 KHÔNG chạy")
    else:
        verdict = ("GIỮA — chưa phân định; chạy thêm E1 (p3a_init cache còn) "
                   "rồi áp lại đúng quy tắc này")
    rep["n_arm_forget"] = n_forget
    rep["n_arm_nonneg"] = n_ok
    rep["route_le_b1cmg_on_strong"] = bool(order_holds)
    rep["verdict"] = verdict

    p = os.path.join(args.out, f"p5_step0_{args.label}.json")
    with open(p, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
