#!/usr/bin/env python
"""
OPERA Phase 2 — đối chiếu cổng đã PREDECLARE ở plan §2.3 với đường cong đo được.

Script này KHÔNG chứa tiêu chí nào mới. Mọi ngưỡng dưới đây copy nguyên văn từ
`Opera pilot plan.md` §2.3 (chốt 05/08/2026, trước bước train đầu tiên):

  plateau  := checkpoint đầu tiên mà R@10 dev đổi < 0.2 điểm qua 3 ckpt liên tiếp
  G-P2a    overlap aggregate tại plateau KHÔNG vượt 0.55            (sanity check)
  G-P2a′   revKL trên top-of::student_ckpt ≥ 0.275 (= 50% × 0.5509)  (cổng chính)
  G-P2b    revKL(on-policy) ≥ 3× revKL(top-of::teacher)              (cổng chính)
  G-P2c    revKL(slice S-T+)/revKL(aggregate) TĂNG theo bước train   (cổng phụ)
  G-P2d    q_T(gold)/q_S(gold) trên S-T+ tại plateau > 2.0           (cổng chính)
           fallback: nếu n(S-T+) < 100 -> không đọc slice MS MARCO nữa

Tổ hợp (plan §2.3): a′✓ b✓ d✓ -> GO Phase 3 nhánh chính. a✗ HOẶC a′✗ HOẶC d✗
-> KILL nhánh chính, PIVOT. b✗ đơn lẻ -> phát hiện riêng, không tự hạ ngưỡng.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TH = {"a_overlap_max": 0.55, "a_prime_revkl_min": 0.275, "a_priori_revkl": 0.5509,
      "b_ratio_min": 3.0, "d_ratio_min": 2.0, "d_a_priori": 6.39,
      "plateau_delta_r10": 0.002, "plateau_window": 3, "min_slice_n": 100}


def plateau_step(df):
    r = df["recall10_student"].to_numpy()
    s = df["step"].to_numpy()
    w = TH["plateau_window"]
    for i in range(w - 1, len(r)):
        win = r[i - w + 1:i + 1]
        if win.max() - win.min() < TH["plateau_delta_r10"]:
            return int(s[i]), i, True
    return int(s[-1]), len(r) - 1, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/opera/out_p2")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--gate-tag", required=True,
                    help="run mang cổng — đúng spec plan §2.1 (reverse KL, hard-neg)")
    args = ap.parse_args()

    report = {"thresholds": TH, "runs": {}}
    for tag in args.tags:
        p = os.path.join(args.out, f"{tag}_metrics.csv")
        if not os.path.exists(p):
            print(f"[gates] missing {p}")
            continue
        df = pd.read_csv(p).sort_values("step").reset_index(drop=True)
        st, i, reached = plateau_step(df)
        row = df.iloc[i]
        first = df.iloc[0]
        rho, pv = (spearmanr(df["step"], df["ratio_slice_over_agg"])
                   if len(df) >= 4 else (float("nan"), float("nan")))
        n_slice = int(row["n_S-T+"])
        d_val = float(row["q_T_over_q_S_gold_S-T+"])
        g = {
            "plateau_step": st, "plateau_reached": bool(reached),
            "n_checkpoints": int(len(df)),
            "recall10_start": float(first["recall10_student"]),
            "recall10_plateau": float(row["recall10_student"]),
            "recall10_delta_points": round(
                100 * (row["recall10_student"] - first["recall10_student"]), 3),
            "recall10_teacher": float(row["recall10_teacher"]),
            "G-P2a": {"value": float(row["overlap50_agg"]), "threshold_max": TH["a_overlap_max"],
                      "pass": bool(row["overlap50_agg"] <= TH["a_overlap_max"]),
                      "role": "sanity check"},
            # Ngưỡng 0.275 của plan = 50% × 0.5509, mà 0.5509 là TRUNG BÌNH 6 cặp
            # (summary.json Phase 1), không phải giá trị của cặp này. Giá trị tiên
            # nghiệm của chính cặp này đọc được ở step 0 của chính run này. Ngưỡng
            # dùng để KẾT LUẬN vẫn là 0.275 đúng như đã chốt; bản theo-cặp báo cáo
            # kèm để người đọc tự thấy khoảng nhạy cảm, KHÔNG dùng để đổi kết luận.
            "G-P2a'": {"value": float(row["rev_kl_on_policy"]),
                       "threshold_min": TH["a_prime_revkl_min"],
                       "a_priori_plan_6pair_mean": TH["a_priori_revkl"],
                       "a_priori_this_pair_step0": float(first["rev_kl_on_policy"]),
                       "threshold_if_pair_specific": round(
                           0.5 * float(first["rev_kl_on_policy"]), 4),
                       "frac_of_step0": round(
                           float(row["rev_kl_on_policy"]) / float(first["rev_kl_on_policy"]), 4),
                       "pass": bool(row["rev_kl_on_policy"] >= TH["a_prime_revkl_min"]),
                       "pass_if_pair_specific": bool(
                           row["rev_kl_on_policy"] >= 0.5 * float(first["rev_kl_on_policy"]))},
            "G-P2b": {"value": float(row["ratio_on_over_hard"]),
                      "value_step0": float(first["ratio_on_over_hard"]),
                      "rev_kl_on": float(row["rev_kl_on_policy"]),
                      "rev_kl_hard": float(row["rev_kl_hard_off"]),
                      "rev_kl_hard_step0": float(first["rev_kl_hard_off"]),
                      "hard_collapse_frac": round(
                          float(row["rev_kl_hard_off"]) / float(first["rev_kl_hard_off"]), 4),
                      "threshold_min": TH["b_ratio_min"],
                      "pass": bool(row["ratio_on_over_hard"] >= TH["b_ratio_min"])},
            "G-P2c": {"start": float(first["ratio_slice_over_agg"]),
                      "plateau": float(row["ratio_slice_over_agg"]),
                      "spearman_rho": float(rho), "p_value": float(pv),
                      "ci_at_plateau": [float(row["ratio_slice_ci_lo"]),
                                        float(row["ratio_slice_ci_hi"])],
                      "pass": bool(rho > 0 and pv < 0.05)},
            "G-P2d": {"value": d_val, "threshold_min": TH["d_ratio_min"],
                      "a_priori": TH["d_a_priori"], "n_slice": n_slice,
                      "n_gate_d": int(row["n_gate_d"]),
                      "ci": [float(row["gate_d_ci_lo"]), float(row["gate_d_ci_hi"])],
                      "fallback_triggered": bool(n_slice < TH["min_slice_n"]),
                      "pass": bool(d_val > TH["d_ratio_min"])},
            "descriptive": {
                "n_S-T+": n_slice, "n_S+T-": int(row["n_S+T-"]),
                "benefit_harm_ratio": float(row["benefit_harm_ratio"]),
                "gold_in_student_top50_on_S-T+": float(row["gold_in_student_top50_on_S-T+"]),
                "rev_kl_inbatch_agg": float(row["rev_kl_inbatch_agg"]),
                "rev_kl_inbatch_S-T+": float(row["rev_kl_inbatch_S-T+"]),
                "rev_kl_inbatch_S+T+": float(row["rev_kl_inbatch_S+T+"]),
                "tau_s_start": float(first["tau_s"]), "tau_s_plateau": float(row["tau_s"]),
            },
            "gpu_hours": {x: float(row[x]) for x in
                          ("train_gpu_hours", "encode_gpu_hours", "analyze_gpu_hours")
                          if x in row},
        }
        report["runs"][tag] = g

    gt = report["runs"].get(args.gate_tag)
    if gt:
        a, ap_, b, c, d = (gt["G-P2a"]["pass"], gt["G-P2a'"]["pass"], gt["G-P2b"]["pass"],
                           gt["G-P2c"]["pass"], gt["G-P2d"]["pass"])
        if not (a and ap_ and d):
            verdict = ("PIVOT — KILL nhánh chính. Chuyển saturation-aware candidate "
                       "scheduling; divergence-gated mixing thành toán tử trung tâm.")
        elif ap_ and b and d:
            verdict = ("GO Phase 3 nhánh chính — framing 'residual on-policy gap after "
                       "off-policy convergence'." + ("" if c else
                       " G-P2c ✗ -> thu hẹp story, bỏ nhánh 'sửa lỗi riêng'."))
        else:
            verdict = ("G-P2b ✗ đơn lẻ — phát hiện riêng, phải phân định 'KL trên tập "
                       "train không sập (capacity limit)' vs 'bất đồng trải đều' TRƯỚC "
                       "khi quyết; không tự hạ ngưỡng.")
        report["verdict"] = verdict
        report["gate_tag"] = args.gate_tag
        report["gate_summary"] = {"G-P2a": a, "G-P2a'": ap_, "G-P2b": b,
                                  "G-P2c": c, "G-P2d": d}

    with open(os.path.join(args.out, "p2_gates.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
