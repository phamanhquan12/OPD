#!/usr/bin/env python
"""
OPERA Phase 6 — đối chiếu cổng PREDECLARED (plan §Phase 6, BẢN CHỐT 07/08/2026).
Không chứa tiêu chí mới; mọi ngưỡng copy từ plan.

  G-P6-fix-kill : Δ nDCG@10 BEIR-3 (opera_fix − b1cm), CI95 paired bootstrap
                  (thủ tục Y HỆT gates_p3.paired_delta_beir, seed 13).
                  CI chứa 0 → KILL P3 GIỮ NGUYÊN sau fix.
  G-P6-fix-fresh: như trên cho (opera_fix − stale). CI chứa 0 → G-P3-fresh đứng.
  Mô tả         : (opera_fix − p3a_opera) — kênh nhiễu dropout-retrieval.
  G-P6-gen      : trên các cặp mới ĐẠT tiền đề (gap init ≥ 1,5 điểm R@10;
                  cải thiện ≥ +0,5 tại plateau): tỉ số
                  [Δ%revKL_on(S✗T✓)]/[Δ%revKL_on(S✓T✓)] tại plateau ≤ 0,6
                  VÀ cùng tỉ số trên hard-off ≥ 0,6. ≥2/3 cặp đạt → GO.
  Impact (mô tả): bảng ceiling mọi cặp: %S✗T✓ × reachability × gap T−S,
                  tại init và plateau.

Plateau theo định nghĩa P2 (tái tạo đúng b1_minilm → 22.000): checkpoint sớm
nhất mà mức TĂNG (có dấu) của R@10 < 0,2 điểm ở cả 3 chuyển tiếp liên tiếp
ngay trước đó; nếu không đạt bao giờ → checkpoint cuối (ghi rõ).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

DATASETS = ["scifact", "nfcorpus", "fiqa"]


def load_perq(root, name, ds):
    with open(os.path.join(root, f"beir_perq_{name}_{ds}.json")) as f:
        return {q: v["ndcg@10"] for q, v in json.load(f).items()}


def paired_delta_beir(root_a, a, root_b, b, n_boot=10000, seed=13):
    rng = np.random.default_rng(seed)
    per_ds = []
    for ds in DATASETS:
        pa, pb = load_perq(root_a, a, ds), load_perq(root_b, b, ds)
        qs = sorted(set(pa) & set(pb))
        per_ds.append(np.array([pa[q] - pb[q] for q in qs]))
    means = np.empty((n_boot, len(per_ds)))
    for j, d in enumerate(per_ds):
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        means[:, j] = d[idx].mean(1)
    comb = means.mean(1)
    return (float(np.mean([d.mean() for d in per_ds])),
            float(np.percentile(comb, 2.5)), float(np.percentile(comb, 97.5)),
            {DATASETS[j]: {"delta": float(per_ds[j].mean()), "n": int(len(per_ds[j]))}
             for j in range(len(per_ds))})


def plateau_step(metrics_csv):
    m = pd.read_csv(metrics_csv).sort_values("step").reset_index(drop=True)
    r = m.recall10_student.values
    s = m.step.values
    for i in range(3, len(r)):
        if all(r[i - k] - r[i - k - 1] < 0.002 for k in range(3)):
            return int(s[i]), True
    return int(s[-1]), False


def pair_stats(tag, metrics_csv, groups_csv):
    m = pd.read_csv(metrics_csv).sort_values("step").reset_index(drop=True)
    g = pd.read_csv(groups_csv)
    p, reached = plateau_step(metrics_csv)
    r0 = float(m.iloc[0].recall10_student)
    rt = float(m.iloc[0].recall10_teacher)
    rp = float(m[m.step == p].iloc[0].recall10_student)
    prereq_gap = (rt - r0) >= 0.015
    prereq_imp = (rp - r0) >= 0.005
    out = {"tag": tag, "plateau_step": p, "plateau_reached": reached,
           "r10_student_init": r0, "r10_student_plateau": rp, "r10_teacher": rt,
           "gap_init_points": round(100 * (rt - r0), 2),
           "improve_points": round(100 * (rp - r0), 2),
           "prereq_gap": bool(prereq_gap), "prereq_improve": bool(prereq_imp),
           "prereq_pass": bool(prereq_gap and prereq_imp)}
    grp = {}
    for name in ("S-T+", "S+T+"):
        g0 = g[(g.group == name) & (g.step == 0)].iloc[0]
        gp = g[(g.group == name) & (g.step == p)].iloc[0]
        grp[name] = {
            "n_plateau": int(gp.n),
            "revkl_on_0": float(g0.rev_kl_on_policy),
            "revkl_on_p": float(gp.rev_kl_on_policy),
            "d_on_pct": float(100 * (1 - gp.rev_kl_on_policy / g0.rev_kl_on_policy)),
            "revkl_hard_0": float(g0.rev_kl_hard_off),
            "revkl_hard_p": float(gp.rev_kl_hard_off),
            "d_hard_pct": float(100 * (1 - gp.rev_kl_hard_off / g0.rev_kl_hard_off))}
    out["groups"] = grp
    den_on = grp["S+T+"]["d_on_pct"]
    den_hard = grp["S+T+"]["d_hard_pct"]
    out["ratio_on"] = float(grp["S-T+"]["d_on_pct"] / den_on) if den_on > 0 else None
    out["ratio_hard"] = float(grp["S-T+"]["d_hard_pct"] / den_hard) if den_hard > 0 else None
    out["loc_pass"] = bool(out["ratio_on"] is not None and out["ratio_hard"] is not None
                           and out["ratio_on"] <= 0.6 and out["ratio_hard"] >= 0.6)
    return out


def impact_row(tag, metrics_csv, groups_csv):
    m = pd.read_csv(metrics_csv).sort_values("step").reset_index(drop=True)
    g = pd.read_csv(groups_csv)
    p, _ = plateau_step(metrics_csv)
    rt = float(m.iloc[0].recall10_teacher)
    rows = {}
    for label, step in (("init", 0), ("plateau", p)):
        gi = g[(g.group == "S-T+") & (g.step == step)].iloc[0]
        rs = float(m[m.step == step].iloc[0].recall10_student)
        frac = float(gi.frac_queries)
        reach = float(gi.gold_in_student_top50)
        gap = 100 * (rt - rs)
        rows[label] = {"pct_SxTv": round(100 * frac, 2), "reachability": round(reach, 3),
                       "gap_points": round(gap, 2),
                       "ceiling": round(frac * reach * gap, 3)}
    return {"tag": tag, "plateau_step": p, **rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-p6", required=True)
    ap.add_argument("--p3-perq", required=True, help="thư mục chứa beir_perq_p3a_*")
    ap.add_argument("--p2-dir", required=True, help="results_p2 (b1_minilm, b1_bge)")
    ap.add_argument("--b1-4b-dir", default=None, help="thư mục chứa b1_4b_minilm_*")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    report = {"predeclared": "Opera pilot plan.md §Phase 6 (BẢN CHỐT 07/08/2026)"}

    # ---- W1: G-P6-fix ----
    d, lo, hi, per = paired_delta_beir(args.out_p6, "p6_opera_fix", args.p3_perq, "p3a_b1cm")
    report["G-P6-fix-kill"] = {
        "delta_ndcg10_beir3_points": round(100 * d, 3),
        "ci95_points": [round(100 * lo, 3), round(100 * hi, 3)], "per_dataset": per,
        "kill_stands": bool(lo <= 0 <= hi or hi < 0)}
    d2, lo2, hi2, per2 = paired_delta_beir(args.out_p6, "p6_opera_fix", args.p3_perq, "p3a_stale")
    report["G-P6-fix-fresh"] = {
        "delta_ndcg10_beir3_points": round(100 * d2, 3),
        "ci95_points": [round(100 * lo2, 3), round(100 * hi2, 3)], "per_dataset": per2,
        "fresh_verdict_stands": bool(not (lo2 > 0))}
    d3, lo3, hi3, per3 = paired_delta_beir(args.out_p6, "p6_opera_fix", args.p3_perq, "p3a_opera")
    report["fix_vs_opera_descriptive"] = {
        "delta_ndcg10_beir3_points": round(100 * d3, 3),
        "ci95_points": [round(100 * lo3, 3), round(100 * hi3, 3)], "per_dataset": per3}

    # ---- W2: G-P6-gen ----
    new_pairs = ["p6d_mpnet", "p6e_4bbge", "p6c_l3lr1"]
    pair_out = []
    for t in new_pairs:
        pair_out.append(pair_stats(
            t, os.path.join(args.out_p6, f"{t}_metrics.csv"),
            os.path.join(args.out_p6, f"{t}_groups.csv")))
    report["pairs"] = pair_out
    eligible = [p for p in pair_out if p["prereq_pass"]]
    passed = [p for p in eligible if p["loc_pass"]]
    report["G-P6-gen"] = {
        "eligible": [p["tag"] for p in eligible],
        "passed": [p["tag"] for p in passed],
        "n_pass_of_new": f"{len(passed)}/{len(new_pairs)}",
        "go_general": bool(len(passed) >= 2)}

    # sanity: tái tạo tiên nghiệm trên cặp cũ
    sanity = pair_stats("b1_minilm",
                        os.path.join(args.p2_dir, "b1_minilm_metrics.csv"),
                        os.path.join(args.p2_dir, "b1_minilm_groups.csv"))
    report["sanity_b1_minilm"] = {
        "plateau_step_expect_22000": sanity["plateau_step"],
        "ratio_on_expect_~0.30": sanity["ratio_on"],
        "ratio_hard": sanity["ratio_hard"]}

    # ---- bảng impact (mô tả, không cổng) ----
    imp_specs = [("b1_minilm", args.p2_dir), ("b1_bge", args.p2_dir)]
    if args.b1_4b_dir:
        imp_specs.append(("b1_4b_minilm", args.b1_4b_dir))
    imp_specs += [(t, args.out_p6) for t in new_pairs]
    report["impact_table"] = [
        impact_row(t, os.path.join(d_, f"{t}_metrics.csv"),
                   os.path.join(d_, f"{t}_groups.csv")) for t, d_ in imp_specs]

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
