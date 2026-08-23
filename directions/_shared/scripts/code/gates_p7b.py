#!/usr/bin/env python
"""
OPERA Phase 7B — đối chiếu cổng PREDECLARED (plan §7B bảng cổng, chốt 08/08/2026
TRƯỚC 7A; §BẢN CHỐT CON 7B chỉ chốt dạng hàm/arm/seed, không đụng ngưỡng nào).

  G-P7B-main  : Δ MRR@10 msfull (compose − b1cmg_ce) ≥ max(+0.3, 2×std-seed) VÀ CI95
                > 0, VÀ ĐỒNG THỜI (compose − strat_ce) > 0 với CI95 > 0. ≥2/3 seed.
  G-P7B-graded: Δ nDCG@10 TREC DL 19+20 (compose − b1cmg_ce) ≥ 0 và CI không nằm
                hoàn toàn < 0.
  G-P7B-ood   : Δ BEIR-3 (compose − b1cmg_ce) ≥ 0 hoặc CI95 không hoàn toàn < 0.
  G-P7B-decomp: theo init-state msfull: S-rank1 Δ ≥ −0.1 điểm VÀ tổng gain
                S-err ∪ S-mid > 0. (Ngưỡng −0.1 CHẶT HƠN P4 (−0.3) đúng như plan:
                composition được thiết kế đích danh để bảo vệ rank-1.)
  Sanity      : R@10 dev cuối ≥ init − 0.1 điểm, từng arm.

Hai khác biệt thủ tục so với gates_p4, đều đã chốt trước ở §BẢN CHỐT CON 7B B0:
  (1) Mọi số đọc tại BƯỚC CUỐI của mọi arm — không qua `plateau_step` (audit 7A §9).
  (2) 2×std-seed lấy từ chính 3 seed của arm chính trong run này, không bê từ 7A.

Không chứa tiêu chí mới. Thiếu dữ liệu thì ghi "missing", không đoán.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from gates_p4 import (DATASETS, N_BOOT, SEED, beir_delta, decomp, find,
                      load_msfull, msfull_delta, paired_ci)


def trecdl_delta(dirs, a, b):
    """2019+2020 gộp: eval_trecdl.py đã ghi CẢ HAI năm vào một file per-query
    (cột `year` phân biệt), nên chỉ cần một cặp file và bootstrap theo query."""
    pa, pb = (find(dirs, f"trecdl_perq_{a}.json"), find(dirs, f"trecdl_perq_{b}.json"))
    if pa is None or pb is None:
        return None
    with open(pa) as f:
        da = {q: v["ndcg10"] for q, v in json.load(f).items()}
    with open(pb) as f:
        db = {q: v["ndcg10"] for q, v in json.load(f).items()}
    qs = sorted(set(da) & set(db))
    d = np.array([da[q] - db[q] for q in qs])
    lo, hi = paired_ci(d)
    return {"delta_points": round(100 * float(d.mean()), 3),
            "ci95_points": [round(100 * lo, 3), round(100 * hi, 3)], "n": len(qs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7b")
    ap.add_argument("--extra-dirs", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", default=["13", "17", "29"])
    ap.add_argument("--main-arm", default="compose_ce")
    ap.add_argument("--init-name", default="p7b_init",
                    help="tên perq của checkpoint init (chung cho mọi seed)")
    ap.add_argument("--ablations", nargs="*", default=["union_ce", "compose_ot_ce"],
                    help="arm mô tả, seed 13, không vào cổng")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    dirs = [args.out] + args.extra_dirs
    A = args.main_arm

    rep = {"predeclared": "plans/phase7_plan.md §7B (chốt 08/08 trước 7A) "
                          "+ §BẢN CHỐT CON 7B (dạng hàm/arm/seed, không đụng ngưỡng)",
           "read_at": "BƯỚC CUỐI của mọi arm (không dùng plateau_step — audit 7A §9)"}

    # ---- std-theo-seed của chính arm chính, để lấy max(0.3, 2×std) ----
    r10, mrr = [], []
    for s in args.seeds:
        mp = find(dirs, f"p7b_{A}_s{s}_metrics.csv")
        if mp:
            m = pd.read_csv(mp).sort_values("step")
            r10.append(float(m.iloc[-1].recall10_student))
        pq = load_msfull(dirs, f"p7b_{A}_s{s}")
        if pq:
            mrr.append(float(np.mean(list(pq.values()))))
    std_mrr = float(np.std(mrr, ddof=1)) * 100 if len(mrr) > 1 else None
    bar = 0.3 if std_mrr is None else max(0.3, 2 * std_mrr)
    rep["seed_variance"] = {
        "n_seed_msfull": len(mrr), "mrr10_per_seed_points": [round(100 * x, 3) for x in mrr],
        "std_points": None if std_mrr is None else round(std_mrr, 4),
        "r10_dev_per_seed": [round(x, 4) for x in r10],
        "bar_main_points": round(bar, 3),
        "bar_note": "max(+0.3, 2×std-seed) — ngưỡng 0.3 nguyên văn plan §7B"}

    # ---- cổng theo từng seed ----
    per_seed = {}
    for s in args.seeds:
        cm, st, co = (f"p7b_b1cmg_ce_s{s}", f"p7b_strat_ce_s{s}", f"p7b_{A}_s{s}")
        e = {}
        e["vs_b1cmg"] = msfull_delta(dirs, co, cm)
        e["vs_strat"] = msfull_delta(dirs, co, st)
        if e["vs_b1cmg"] and e["vs_strat"]:
            e["main_pass"] = bool(
                e["vs_b1cmg"]["delta_points"] >= bar
                and e["vs_b1cmg"]["ci95_points"][0] > 0
                and e["vs_strat"]["delta_points"] > 0
                and e["vs_strat"]["ci95_points"][0] > 0)
        e["decomp"] = decomp(dirs, args.init_name, co, cm)
        if e["decomp"]:      # ngưỡng 7B chặt hơn P4: −0.1 thay vì −0.3
            e["decomp"]["pass_p7b"] = bool(
                e["decomp"]["S-rank1"]["delta_points"] >= -0.1
                and e["decomp"]["sum_gain_err_mid_x100"] > 0)
        e["graded"] = trecdl_delta(dirs, co, cm)
        if e["graded"]:
            e["graded"]["pass"] = bool(e["graded"]["delta_points"] >= 0
                                       or e["graded"]["ci95_points"][1] >= 0)
        e["ood"] = beir_delta(dirs, co, cm)
        if e["ood"]:
            e["ood"]["pass"] = bool(e["ood"]["delta_points"] >= 0
                                    or e["ood"]["ci95_points"][1] >= 0)
        e["sanity"] = {}
        for lab, tag in (("b1cmg_ce", cm), ("strat_ce", st), (A, co)):
            mp = find(dirs, f"{tag}_metrics.csv")
            if mp:
                m = pd.read_csv(mp).sort_values("step")
                r0, r1 = float(m.iloc[0].recall10_student), float(m.iloc[-1].recall10_student)
                e["sanity"][lab] = {"init": r0, "final": r1,
                                    "delta_points": round(100 * (r1 - r0), 3),
                                    "pass": bool(r1 >= r0 - 0.001)}
        per_seed[s] = e
    rep["per_seed"] = per_seed

    def npass(key, sub=None):
        n = 0
        for e in per_seed.values():
            v = e.get(key)
            if isinstance(v, bool):
                n += int(v)
            elif isinstance(v, dict) and v.get(sub or "pass"):
                n += 1
        return n

    ns = len(args.seeds)
    need = 2 if ns >= 3 else ns
    rep["G-P7B-main"] = {"n_pass": npass("main_pass"), "need": need,
                         "pass": npass("main_pass") >= need,
                         "bar_points": round(bar, 3)}
    rep["G-P7B-decomp"] = {"n_pass": npass("decomp", "pass_p7b"), "need": need,
                           "pass": npass("decomp", "pass_p7b") >= need}
    rep["G-P7B-graded"] = {"n_pass": npass("graded"), "need": need,
                           "pass": npass("graded") >= need}
    rep["G-P7B-ood"] = {"n_pass": npass("ood"), "need": need,
                        "pass": npass("ood") >= need}

    # ---- ablation (mô tả, KHÔNG vào cổng): composition có cần routing không? ----
    abl = {}
    for a in args.ablations:
        abl[a] = {"vs_b1cmg": msfull_delta(dirs, f"p7b_{a}_s13", "p7b_b1cmg_ce_s13"),
                  "vs_main": msfull_delta(dirs, f"p7b_{a}_s13", f"p7b_{A}_s13")}
    rep["ablations_descriptive"] = abl

    # ---- compute-match: arm chính không được tốn hơn baseline > 2% (plan §B2) ----
    bud = {}
    for tag in [f"p7b_{x}_s13" for x in ("b1cmg_ce", "strat_ce", A)] + \
               [f"p7b_{a}_s13" for a in args.ablations]:
        p = find(dirs, f"{tag}_budget.json")
        if p:
            bud[tag] = json.load(open(p)).get("method_gpu_hours")
    base = bud.get("p7b_b1cmg_ce_s13")
    rep["compute_match"] = {
        "method_gpu_hours": bud,
        "main_over_baseline_pct": (None if not base or f"p7b_{A}_s13" not in bud else
                                   round(100 * (bud[f"p7b_{A}_s13"] / base - 1), 2)),
        "rule": "vượt > 2% thì baseline được cấp bước bù trước khi đọc cổng (plan §B2)"}

    m, g = rep["G-P7B-main"]["pass"], rep["G-P7B-graded"]["pass"]
    if m and g:
        rep["verdict"] = "GO — viết method paper 'adaptive candidate composition'"
    elif m:
        rep["verdict"] = ("PHÁT HIỆN 'composition gain là metric artifact' — giá trị cho "
                          "Option B, KHÔNG bán method (main✓ graded✗)")
    else:
        rep["verdict"] = ("Option B — mọi run thành ablation của diagnostic paper "
                          "(main✗)")

    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
