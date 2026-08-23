#!/usr/bin/env python
"""
OPERA Phase 3 — đối chiếu cổng PREDECLARED (plan §"BẢN CHỐT THỰC THI" 05/08/2026).
Không chứa tiêu chí mới; mọi ngưỡng copy từ plan.

  G-P3-main : Δ nDCG@10 trung bình BEIR-3 (opera − b1cm) > 0, CI95 paired
              bootstrap theo query không chứa 0 (resample trong từng dataset,
              trung bình 3 dataset mỗi lần lặp).
  G-P3-fresh: như trên cho (opera − stale).
  G-P3-loc  : phần dư trên sàn cùng-họ, tỉ số on/hard ≥ 2.5 (đọc từ floor json).
  G-P3-rep  : mẫu localization §5 tái hiện trên B1-4B: Δ%revKL_on(S-T+) nhỏ hơn
              Δ%revKL_on(S+T+) (trơ ì ở lỗi riêng) trong khi Δ%hard-off của
              S-T+ không kém S+T+ quá 10 điểm phần trăm (đọc groups.csv).
  G-P3-ood  : Δ BEIR-3 (điểm nDCG) > Δ in-domain (điểm MRR@10 msfull), opera−b1cm.
  Sanity    : hit-rate@10 dev của opera cuối ≥ init − 0.001.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

DATASETS = ["scifact", "nfcorpus", "fiqa"]


def load_perq(out, name, ds):
    p = os.path.join(out, f"beir_perq_{name}_{ds}.json")
    with open(p) as f:
        return {q: v["ndcg@10"] for q, v in json.load(f).items()}


def paired_delta_beir(out, a, b, n_boot=10000, seed=13):
    rng = np.random.default_rng(seed)
    per_ds = []
    for ds in DATASETS:
        pa, pb = load_perq(out, a, ds), load_perq(out, b, ds)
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


def msfull_mrr(out, name):
    p = os.path.join(out, f"msfull_perq_{name}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        d = json.load(f)
    return float(np.mean([v["rr10"] for v in d.values()]))


def rep_check(groups_csv, plateau_step):
    g = pd.read_csv(groups_csv)
    out = {}
    for grp in ("S-T+", "S+T+"):
        g0 = g[(g.group == grp) & (g.step == 0)].iloc[0]
        gp = g[(g.group == grp) & (g.step == plateau_step)].iloc[0]
        out[grp] = {
            "d_on_pct": float(100 * (gp.rev_kl_on_policy / g0.rev_kl_on_policy - 1)),
            "d_hard_pct": float(100 * (gp.rev_kl_hard_off / g0.rev_kl_hard_off - 1)),
            "n_plateau": int(gp.n)}
    inert = out["S-T+"]["d_on_pct"] > out["S+T+"]["d_on_pct"]     # giảm ÍT hơn
    hard_ok = (out["S-T+"]["d_hard_pct"] - out["S+T+"]["d_hard_pct"]) <= 10.0
    return {"groups": out, "on_policy_inertia_at_S-T+": bool(inert),
            "hard_off_comparable": bool(hard_ok), "pass": bool(inert and hard_ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/opera/out_p3")
    ap.add_argument("--opera", required=True, help="name/tag của arm opera (P3-a)")
    ap.add_argument("--b1cm", required=True)
    ap.add_argument("--stale", default=None)
    ap.add_argument("--floor-json", default=None, help="json của floor_p2 cho G-P3-loc")
    ap.add_argument("--rep-groups", default=None, help="groups.csv của B1-4B")
    ap.add_argument("--rep-plateau", type=int, default=None)
    args = ap.parse_args()

    report = {"predeclared": "Opera pilot plan.md §BẢN CHỐT THỰC THI 05/08/2026"}

    d, lo, hi, per = paired_delta_beir(args.out, args.opera, args.b1cm)
    report["G-P3-main"] = {"delta_ndcg10_beir3_points": round(100 * d, 3),
                          "ci95_points": [round(100 * lo, 3), round(100 * hi, 3)],
                          "per_dataset": per, "pass": bool(lo > 0)}
    if args.stale:
        d2, lo2, hi2, per2 = paired_delta_beir(args.out, args.opera, args.stale)
        report["G-P3-fresh"] = {"delta_ndcg10_beir3_points": round(100 * d2, 3),
                               "ci95_points": [round(100 * lo2, 3), round(100 * hi2, 3)],
                               "per_dataset": per2, "pass": bool(lo2 > 0)}
    if args.floor_json and os.path.exists(args.floor_json):
        fl = json.load(open(args.floor_json))
        ex = fl.get("excess_over_same_family_floor", {})
        r = ex.get("ratio_on_over_hard")
        report["G-P3-loc"] = {"ratio_excess_on_over_hard": r, "threshold": 2.5,
                             "raw": fl.get("rev_kl"),
                             "pass": bool(r is not None and r >= 2.5)}
    if args.rep_groups and args.rep_plateau:
        report["G-P3-rep"] = rep_check(args.rep_groups, args.rep_plateau)

    ma, mb = msfull_mrr(args.out, args.opera), msfull_mrr(args.out, args.b1cm)
    if ma is not None and mb is not None:
        gain_id = 100 * (ma - mb)
        report["G-P3-ood"] = {"gain_beir3_points": round(100 * d, 3),
                             "gain_msmarco_mrr10_points": round(gain_id, 3),
                             "pass": bool(100 * d > gain_id)}

    # sanity từ metrics csv của opera
    mp = os.path.join(args.out, f"{args.opera}_metrics.csv")
    if os.path.exists(mp):
        m = pd.read_csv(mp).sort_values("step")
        r0, r1 = float(m.iloc[0].recall10_student), float(m.iloc[-1].recall10_student)
        report["sanity_dev_hitrate"] = {"init": r0, "final": r1,
                                        "pass": bool(r1 >= r0 - 0.001)}

    main_p = report["G-P3-main"]["pass"]
    fresh_p = report.get("G-P3-fresh", {}).get("pass")
    if not main_p:
        verdict = "KILL nhánh chính — chuyển idea #2 (asymmetric query/document distillation)"
    elif fresh_p is False:
        verdict = ("PIVOT — 'student-neighborhood distillation': opera > b1cm nhưng "
                   "không hơn stale, refresh không cần thiết ở scale này")
    elif fresh_p:
        verdict = "GO — viết paper nhánh chính (loc/rep/ood định hình câu chuyện)"
    else:
        verdict = "G-P3-main ✓, chờ stale để phân định fresh"
    report["verdict"] = verdict

    with open(os.path.join(args.out, "p3_gates.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
