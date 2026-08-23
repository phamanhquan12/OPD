#!/usr/bin/env python
"""
OPERA Phase 7A — đối chiếu cổng PREDECLARED (plans/phase7_plan.md, BẢN CHỐT 08/08/2026).
Không chứa tiêu chí mới; mọi ngưỡng copy nguyên văn từ plan.

  G-P7-ce-sig : q_CE(gold)/q_S(gold) trên lát (S✗, T✓_CE) > 2.0 tại plateau,
                VÀ 4 lát tách như mẫu P2 §3.2 (lát dễ ≈ 1, lát T✗_CE < 1).
  G-P7-ce-head: Headroom-CE tại plateau W1b ≥ 3.0 điểm hit@10 (5k dev).
  G-P7-gen2   : tỉ số [Δ%revKL_on(S✗T✓)]/[Δ%(S✓T✓)] ≤ 0.6 VÀ hard-off ≥ 0.6,
                trên các cặp ĐẠT tiền đề (gap init ≥ 1.5 điểm; cải thiện ≥ +0.5).
                Dùng lại y hệt hàm của gates_p6 để số so được với P6.
  G-P7-dom    : directional trên FiQA (phổ bão hoà giữ thứ tự + localization).
  G-P7-var    : KHÔNG phải cổng đạt/trượt — định chuẩn. std-theo-seed của mỗi
                đại lượng; ngưỡng 0.3 điểm của 7B chỉ giữ nếu ≥ 2× std, nếu std
                > 0.15 thì ngưỡng 7B nâng lên tương ứng TRƯỚC khi chạy 7B.

Phần nào chưa có dữ liệu thì bỏ qua và ghi "missing" — không đoán.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from gates_p6 import impact_row, pair_stats, plateau_step


def gen2(out_dir, tags):
    pairs = []
    for t in tags:
        mc = os.path.join(out_dir, f"{t}_metrics.csv")
        gc = os.path.join(out_dir, f"{t}_groups.csv")
        if not (os.path.exists(mc) and os.path.exists(gc)):
            pairs.append({"tag": t, "missing": True})
            continue
        pairs.append(pair_stats(t, mc, gc))
    done = [p for p in pairs if not p.get("missing")]
    eligible = [p for p in done if p["prereq_pass"]]
    passed = [p for p in eligible if p["loc_pass"]]
    return {
        "pairs": pairs,
        "eligible": [p["tag"] for p in eligible],
        "passed": [p["tag"] for p in passed],
        "n_pass": f"{len(passed)}/{len(done)}",
        # diễn giải chốt trước (plan §7A-W2): w2a✓+w2b✓ -> điều kiện là
        # student-capacity/gap; chỉ w2b✓ -> teacher-LLM × student yếu;
        # cả hai ✗ nhưng w2c✓ -> giữ nguyên dạng P6; w2c✗ -> regime student-yếu chết
        "w2a_pass": any(p["tag"].startswith("p7w2a") and p["loc_pass"] for p in eligible),
        "w2b_pass": any(p["tag"].startswith("p7w2b") and p["loc_pass"] for p in eligible),
        "w2c_pass": any(p["tag"].startswith("p7w2c") and p["loc_pass"] for p in eligible),
    }


def var_across_seeds(specs):
    """specs = [(tag, out_dir), ...] cùng cấu hình, khác seed."""
    rows = []
    for tag, d in specs:
        mc = os.path.join(d, f"{tag}_metrics.csv")
        gc = os.path.join(d, f"{tag}_groups.csv")
        if not os.path.exists(mc):
            rows.append({"tag": tag, "missing": True})
            continue
        m = pd.read_csv(mc).sort_values("step").reset_index(drop=True)
        p, _ = plateau_step(mc)
        mp = m[m.step == p].iloc[0]
        st = pair_stats(tag, mc, gc)
        rows.append({
            "tag": tag, "seed": int(mp.get("seed", 13)), "plateau_step": p,
            "r10_plateau": float(mp.recall10_student),
            "rev_kl_on_plateau": float(mp.rev_kl_on_policy),
            "ratio_on": st["ratio_on"],
            "q_T_over_q_S_gold_S-T+": float(mp["q_T_over_q_S_gold_S-T+"]),
        })
    ok = [r for r in rows if not r.get("missing")]
    keys = ["r10_plateau", "rev_kl_on_plateau", "ratio_on", "q_T_over_q_S_gold_S-T+"]
    std = {}
    for k in keys:
        v = np.array([r[k] for r in ok if r[k] is not None], dtype=float)
        std[k] = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
                  "std": float(v.std(ddof=1)) if len(v) > 1 else None,
                  "range": [float(v.min()), float(v.max())] if len(v) else None}
    # định chuẩn ngưỡng 7B: R@10 tính bằng ĐIỂM (×100)
    s_pts = std["r10_plateau"]["std"]
    std_points = None if s_pts is None else 100 * s_pts
    return {
        "runs": rows, "stats": std,
        "std_r10_points": None if std_points is None else round(std_points, 4),
        "bar_0.3_still_valid": None if std_points is None else bool(0.3 >= 2 * std_points),
        "bar_7B_required_points": None if std_points is None else round(
            max(0.3, 2 * std_points), 3),
    }


def ce_gates(out_p7, plateau_names, c_gate=0.5):
    f = os.path.join(out_p7, "w1a_rows.csv")
    fg = os.path.join(out_p7, "w1a_groups.csv")
    if not os.path.exists(f):
        return {"missing": True}
    r = pd.read_csv(f)
    g = pd.read_csv(fg) if os.path.exists(fg) else pd.DataFrame()
    r = r[np.isclose(r.c, c_gate)]
    out = {"c_gate": c_gate, "rows": [], "sensitivity": []}
    for nm in plateau_names:
        sub = r[r.name == nm]
        if not len(sub):
            out["rows"].append({"name": nm, "missing": True})
            continue
        row = sub.iloc[-1]
        slices = {}
        if len(g):
            gs = g[(g.name == nm) & (np.isclose(g.c, c_gate))]
            slices = {x.group: {"n": int(x.n), "q_CE_over_q_S": float(x.q_CE_over_q_S),
                                "q_CE_over_q_Tbi": float(x.q_CE_over_q_Tbi)}
                      for x in gs.itertuples()}
        out["rows"].append({
            "name": nm,
            "ratio_S-T+": float(row["q_CE_over_q_S_gold_S-T+"]),
            "ci95": [float(row.ci_lo), float(row.ci_hi)], "n": int(row["n_S-T+"]),
            "pass_gt_2": bool(float(row["q_CE_over_q_S_gold_S-T+"]) > 2.0),
            "headroom_ce_points": float(row.headroom_ce_points),
            "hit10_student": float(row.hit10_student),
            "hit10_ce_rerank": float(row.hit10_ce_rerank),
            "frac_gold_not_in_pool": float(row.frac_gold_not_in_pool),
            "slices": slices,
            # số MÔ TẢ (thêm ở Phase 7, không phải cổng): thang tham chiếu CE-vs-bi
            "scale_control_q_CE_over_q_Tbi": float(row["q_CE_over_q_Tbi_gold_S-T+"]),
            "floor_revKL_Tbi_vs_CE": float(row.floor_revKL_Tbi_vs_CE),
        })
    sens = pd.read_csv(f)
    for nm in plateau_names:
        s = sens[sens.name == nm]
        if len(s):
            # itertuples đổi tên cột có ký tự lạ ("S-T+") thành _N -> phải dùng iterrows
            out["sensitivity"].append(
                {"name": nm, "by_c": {
                    float(r["c"]): round(float(r["q_CE_over_q_S_gold_S-T+"]), 4)
                    for _, r in s.iterrows()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-p7", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--p2-dir", default="/home/tensara/projects/opera/out_p2")
    ap.add_argument("--w2-tags", nargs="+",
                    default=["p7w2a_mpnet_l3", "p7w2b_albert", "p7w2c_4b_l3"])
    ap.add_argument("--ce-plateau-names", nargs="*", default=[])
    ap.add_argument("--fiqa-tag", default="p7w3b_fiqa")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    rep = {"predeclared": "plans/phase7_plan.md §Phase 7A (BẢN CHỐT 08/08/2026)"}

    rep["G-P7-gen2"] = gen2(args.out_p7, args.w2_tags)

    rep["G-P7-var"] = var_across_seeds(
        [("b1_minilm", args.p2_dir), ("p7w4_s17", args.out_p7), ("p7w4_s29", args.out_p7)])

    rep["G-P7-ce"] = ce_gates(args.out_p7, args.ce_plateau_names)

    fq_m = os.path.join(args.out_p7, f"{args.fiqa_tag}_metrics.csv")
    rep["G-P7-dom"] = (pair_stats(args.fiqa_tag, fq_m,
                                  os.path.join(args.out_p7, f"{args.fiqa_tag}_groups.csv"))
                       if os.path.exists(fq_m) else {"missing": True})

    # bảng impact (mô tả) cho mọi cặp mới, nối tiếp bảng P6
    imp = []
    for t in args.w2_tags + [args.fiqa_tag]:
        mc = os.path.join(args.out_p7, f"{t}_metrics.csv")
        if os.path.exists(mc):
            imp.append(impact_row(t, mc, os.path.join(args.out_p7, f"{t}_groups.csv")))
    rep["impact_table"] = imp

    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
