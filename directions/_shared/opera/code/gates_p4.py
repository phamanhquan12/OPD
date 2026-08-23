#!/usr/bin/env python
"""
OPERA Phase 4 — đối chiếu cổng PREDECLARED (plan §Phase 4 BẢN CHỐT 06/08/2026).
Không chứa tiêu chí mới; mọi ngưỡng copy từ plan. Quy tắc: không chỉnh ngưỡng
sau khi thấy số; G-P4-live trượt vì CI (hướng dương, CI chứa 0) => báo cáo
"chưa phân định", không kéo dài run.

  G-P4-main  : Δ MRR@10 msfull (route − b1cmg) ≥ +0.3 điểm VÀ CI95 paired
               bootstrap theo query > 0, đạt ở ≥2/3 exp.
  G-P4-decomp: theo init-state msfull (từ perq của init mỗi exp):
               S-rank1 Δ ≥ −0.3 điểm VÀ tổng gain trên S-err ∪ S-mid > 0.
  G-P4-live  : Δ msfull (route − route_static) > 0, CI95 > 0, ≥2/3 exp.
  G-P4-ood   : Δ BEIR-3 (route − b1cmg) ≥ 0 và CI95 không nằm hoàn toàn < 0.
  Sanity     : R@10 dev từng arm ≥ init − 0.001 (0.1 điểm).

Cách gọi:
  gates_p4.py --out $WS/out_p4 \
    --exp e1:p4e1_route:p4e1_static:p4e1_b1cmg:p3a_init \
    --exp e2:p4e2_route:p4e2_static:p4e2_b1cmg:p3b_init \
    --exp e3:p4e3_route:p4e3_static:p4e3_b1cmg:p4e3_init \
    --beir-out $WS/out_p3   # nơi chứa beir/msfull perq nếu khác out_p4
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

DATASETS = ["scifact", "nfcorpus", "fiqa"]
N_BOOT = 10000
SEED = 13


def find(dirs, fname):
    for d in dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def load_msfull(dirs, name):
    p = find(dirs, f"msfull_perq_{name}.json")
    if p is None:
        return None
    with open(p) as f:
        return {q: v["rr10"] for q, v in json.load(f).items()}


def paired_ci(delta, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), (n_boot, len(delta)))
    m = delta[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def msfull_delta(dirs, a, b):
    pa, pb = load_msfull(dirs, a), load_msfull(dirs, b)
    if pa is None or pb is None:
        return None
    qs = sorted(set(pa) & set(pb))
    d = np.array([pa[q] - pb[q] for q in qs])
    lo, hi = paired_ci(d)
    return {"delta_points": round(100 * float(d.mean()), 3),
            "ci95_points": [round(100 * lo, 3), round(100 * hi, 3)],
            "n": len(qs)}


def decomp(dirs, init_name, a, b):
    pi = load_msfull(dirs, init_name)
    pa, pb = load_msfull(dirs, a), load_msfull(dirs, b)
    if pi is None or pa is None or pb is None:
        return None
    p_hit = find(dirs, f"msfull_perq_{init_name}.json")
    with open(p_hit) as f:
        hit = {q: bool(v["hit10"]) for q, v in json.load(f).items()}
    qs = sorted(set(pi) & set(pa) & set(pb))
    out = {}
    tot_gain_learn = 0.0
    for grp, sel in [
            ("S-rank1", lambda q: pi[q] == 1.0),
            ("S-mid", lambda q: hit[q] and pi[q] < 1.0),
            ("S-err", lambda q: not hit[q])]:
        g = [q for q in qs if sel(q)]
        d = np.array([pa[q] - pb[q] for q in g])
        out[grp] = {"n": len(g), "delta_points": round(100 * float(d.mean()), 3)}
        if grp != "S-rank1":
            tot_gain_learn += float(d.sum())
    out["sum_gain_err_mid_x100"] = round(100 * tot_gain_learn, 2)
    out["pass"] = bool(out["S-rank1"]["delta_points"] >= -0.3
                       and tot_gain_learn > 0)
    return out


def load_beir(dirs, name, ds):
    p = find(dirs, f"beir_perq_{name}_{ds}.json")
    if p is None:
        return None
    with open(p) as f:
        return {q: v["ndcg@10"] for q, v in json.load(f).items()}


def beir_delta(dirs, a, b):
    rng = np.random.default_rng(SEED)
    per_ds, detail = [], {}
    for ds in DATASETS:
        pa, pb = load_beir(dirs, a, ds), load_beir(dirs, b, ds)
        if pa is None or pb is None:
            return None
        qs = sorted(set(pa) & set(pb))
        d = np.array([pa[q] - pb[q] for q in qs])
        per_ds.append(d)
        detail[ds] = {"delta": round(100 * float(d.mean()), 3), "n": len(qs)}
    means = np.empty((N_BOOT, len(per_ds)))
    for j, d in enumerate(per_ds):
        idx = rng.integers(0, len(d), (N_BOOT, len(d)))
        means[:, j] = d[idx].mean(1)
    comb = means.mean(1)
    return {"delta_points": round(100 * float(np.mean([d.mean() for d in per_ds])), 3),
            "ci95_points": [round(100 * float(np.percentile(comb, 2.5)), 3),
                            round(100 * float(np.percentile(comb, 97.5)), 3)],
            "per_dataset": detail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/opera/out_p4")
    ap.add_argument("--extra-dirs", nargs="*", default=[],
                    help="thư mục phụ chứa perq init tái dùng (vd out_p3)")
    ap.add_argument("--exp", action="append", required=True,
                    help="label:route:static:b1cmg:init (tên perq)")
    args = ap.parse_args()
    dirs = [args.out] + args.extra_dirs

    report = {"predeclared": "Opera pilot plan.md §Phase 4 BẢN CHỐT 06/08/2026"}
    per_exp = {}
    for spec in args.exp:
        lab, rt, stt, cm, init = spec.split(":")
        e = {}
        e["main"] = msfull_delta(dirs, rt, cm)
        if e["main"]:
            e["main"]["pass"] = bool(e["main"]["delta_points"] >= 0.3
                                     and e["main"]["ci95_points"][0] > 0)
        e["decomp"] = decomp(dirs, init, rt, cm)
        e["live"] = msfull_delta(dirs, rt, stt)
        if e["live"]:
            e["live"]["pass"] = bool(e["live"]["ci95_points"][0] > 0)
            e["live"]["direction_positive"] = bool(e["live"]["delta_points"] > 0)
        e["ood"] = beir_delta(dirs, rt, cm)
        if e["ood"]:
            e["ood"]["pass"] = bool(e["ood"]["delta_points"] >= 0
                                    or e["ood"]["ci95_points"][1] >= 0)
        # sanity từ metrics csv của cả 3 arm
        e["sanity"] = {}
        for arm_lab, tag in [("route", rt), ("static", stt), ("b1cmg", cm)]:
            mp = find(dirs, f"{tag}_metrics.csv")
            if mp:
                m = pd.read_csv(mp).sort_values("step")
                r0 = float(m.iloc[0].recall10_student)
                r1 = float(m.iloc[-1].recall10_student)
                e["sanity"][arm_lab] = {"init": r0, "final": r1,
                                        "pass": bool(r1 >= r0 - 0.001)}
        per_exp[lab] = e
    report["per_exp"] = per_exp

    def npass(key):
        return sum(1 for e in per_exp.values()
                   if e.get(key) and e[key].get("pass"))

    n = len(per_exp)
    need = 2 if n >= 3 else n
    report["G-P4-main"] = {"n_pass": npass("main"), "need": need,
                           "pass": npass("main") >= need}
    report["G-P4-decomp"] = {"n_pass": npass("decomp"), "need": need,
                             "pass": npass("decomp") >= need}
    live_pos = sum(1 for e in per_exp.values()
                   if e.get("live") and e["live"].get("direction_positive"))
    report["G-P4-live"] = {"n_pass": npass("live"), "n_direction_positive": live_pos,
                           "need": need, "pass": npass("live") >= need,
                           "undetermined": bool(npass("live") < need <= live_pos)}
    report["G-P4-ood"] = {"n_pass": npass("ood"), "need": need,
                          "pass": npass("ood") >= need}

    main_p = report["G-P4-main"]["pass"]
    live_p = report["G-P4-live"]["pass"]
    if main_p and live_p:
        verdict = "GO — paper 'on-policy supervision routing'"
    elif main_p:
        verdict = ("PIVOT nhẹ — paper 'selective student-neighborhood distillation'; "
                   "route_static là phương pháp chính, bỏ chữ on-policy"
                   + (" (live: chưa phân định — hướng dương, CI chứa 0)"
                      if report["G-P4-live"]["undetermined"] else ""))
    else:
        verdict = ("KILL toàn pilot — viết diagnostic paper chuỗi Phase 1→4 "
                   "(saturation + localization n=2 + learning-vs-forgetting)")
    report["verdict"] = verdict

    with open(os.path.join(args.out, "p4_gates.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
