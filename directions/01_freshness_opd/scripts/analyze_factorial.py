from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _print_factorial(analysis: dict) -> None:
    print(f"\n=== {analysis['analysis_kind']} | split={analysis['split']} | seeds={analysis['seeds']} q={analysis['queries']} ===")
    print("arm utility (mean over seeds):")
    for arm, util in analysis["arm_utility"].items():
        print(f"  {arm:>20} ndcg@10={util['ndcg@10']['mean']:.4f} rec@100={util['recall@100']['mean']:.4f} mrr@10={util['mrr@10']['mean']:.4f}")
    print("primary contrasts (crossed paired bootstrap):")
    for name, by_metric in analysis["primary_contrasts"].items():
        for metric, d in by_metric.items():
            print(
                f"  {name:>13} {metric:>10}: effect {d['effect']:+.5f} "
                f"CI[{d['ci_low']:+.5f},{d['ci_high']:+.5f}] "
                f"LCB1 {d['one_sided_lower']:+.5f} posSeeds {d['positive_seeds']}/{d['negative_seeds']} "
                f"p_boot {d['p_two_sided_bootstrap']:.4f}"
            )
    print("baseline noninferiority (current_kd vs baseline):")
    for metric, d in analysis["baseline_noninferiority"].items():
        print(f"  {metric:>10}: LCB {d['one_sided_lower']:+.5f} passed={d['passed']} (margin {d['margin']})")
    print("multiplicity (Holm across 3 primary contrasts x 2 metrics):")
    for item in analysis["multiplicity"]:
        print(
            f"  {item['contrast']:>13} {item['metric']:>10}: p_boot {item['p_two_sided_bootstrap']:.4f} "
            f"p_holm {item['p_holm']:.4f} sig={item['significant_holm_0.05']}"
        )
    print("support diagnostics:")
    for arm, d in analysis["support_diagnostics"].items():
        print(f"  {arm:>20}: npos={d['natural_positive_rate']:.3f} cov={d['mean_judged_candidate_coverage']:.3f}")
    g = analysis["gate"]
    print("GATE:")
    for cond, passed in g["conditions"].items():
        print(f"  [{'x' if passed else ' '}] {cond}")
    print(f"  => freshness_supported={g['freshness_supported']} "
          f"teacher_equiv_within_0.003={g['teacher_kd_equivalence_within_0.003']} "
          f"lag_equiv_within_0.003={g['lag_equivalence_within_0.003']}")
    if g["failed_conditions"]:
        print("  FAILED:", g["failed_conditions"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nfcorpus", type=Path, default=Path("artifacts/factorial_nfcorpus_20260812/results.json"))
    parser.add_argument("--scifact", type=Path, default=None)
    parser.add_argument("--support", type=Path, default=None)
    parser.add_argument("--ann", type=Path, default=None)
    parser.add_argument("--lag2", type=Path, default=None)
    parser.add_argument("--lag3", type=Path, default=None)
    parser.add_argument("--replicates", type=int, default=50000)
    parser.add_argument("--out", type=Path, default=Path("artifacts/factorial_analysis_20260812.json"))
    args = parser.parse_args()

    from candidate_opd.factorial_analysis import (
        analyze_factorial,
        analyze_factorial_macro,
        analyze_support,
        analyze_serving,
    )

    out: dict = {"analysis_kind": "decisive_factorial_study", "replicates": args.replicates}

    nf = json.loads(args.nfcorpus.read_text(encoding="utf-8"))
    for split in ("dev", "shadow2"):
        rep = 10000 if split == "dev" else args.replicates
        nf_split = analyze_factorial(nf, split=split, replicates=rep)
        _print_factorial(nf_split)
        out[f"nfcorpus_{split}"] = nf_split

    scifact_split = None
    if args.scifact and args.scifact.exists():
        sc = json.loads(args.scifact.read_text(encoding="utf-8"))
        for split in ("dev", "shadow2"):
            rep = 10000 if split == "dev" else args.replicates
            sc_split = analyze_factorial(sc, split=split, replicates=rep)
            _print_factorial(sc_split)
            out[f"scifact_{split}"] = sc_split
        scifact_split = sc

    if scifact_split is not None:
        macro = analyze_factorial_macro(
            {"nfcorpus": nf, "scifact": sc}, split="shadow2", replicates=args.replicates
        )
        print("\n=== MACRO (nfcorpus + scifact) shadow2 nDCG@10 ===")
        for name, d in macro["macro_contrasts"].items():
            print(
                f"  {name:>13}: macro_effect {d['macro_effect']:+.5f} "
                f"CI[{d['macro_ci_low']:+.5f},{d['macro_ci_high']:+.5f}] "
                f"LCB1 {d['macro_one_sided_lower']:+.5f} p_boot {d['macro_p_two_sided_bootstrap']:.4f}"
            )
            for corpus, m in d["per_corpus"].items():
                print(f"      per-corpus {corpus}: effect {m['effect']:+.5f} q={m['queries']} seeds={m['seeds']}")
        print("multiplicity:")
        for item in macro["multiplicity"]:
            print(f"  {item['contrast']:>13} p_holm {item['p_holm']:.4f}")
        out["macro_shadow2"] = macro

    if args.support and args.support.exists():
        sup = json.loads(args.support.read_text(encoding="utf-8"))
        # Merge the fresh-current-KD reference (and baseline) from the NFCorpus
        # factorial payload so Study S need not retrain the reference arm.
        reference_ids = {"baseline", "fresh_current_kd"}
        existing_arms = {row["arm"] for row in sup["results"]}
        for row in nf["results"]:
            if row["arm"] in reference_ids and row["arm"] not in existing_arms:
                sup["results"].append(row)
        for split in ("dev", "shadow2"):
            rep = 10000 if split == "dev" else args.replicates
            sup_split = analyze_support(sup, split=split, replicates=rep)
            print(f"\n=== SUPPORT/EXPLORATION | split={split} | q={sup_split['queries']} ===")
            for arm, by_metric in sup_split["contrasts_vs_reference"].items():
                for metric, d in by_metric.items():
                    print(f"  {arm:>20} {metric:>10}: effect {d['effect']:+.5f} CI[{d['ci_low']:+.5f},{d['ci_high']:+.5f}]")
            for arm, d in sup_split["support_diagnostics"].items():
                print(f"  {arm:>20}: npos={d['natural_positive_rate']:.3f} cov={d['mean_judged_candidate_coverage']:.3f} onpol={d['exploration_on_policy_fraction']}")
            out[f"support_{split}"] = sup_split

    if args.ann and args.ann.exists() and args.lag2 and args.lag2.exists() and args.lag3 and args.lag3.exists():
        ann = json.loads(args.ann.read_text(encoding="utf-8"))
        lag2 = json.loads(args.lag2.read_text(encoding="utf-8"))
        lag3 = json.loads(args.lag3.read_text(encoding="utf-8"))
        serving = analyze_serving(nf, ann, {1: json.loads(args.nfcorpus.read_text(encoding="utf-8")), 2: lag2, 3: lag3}, replicates=args.replicates)
        print("\n=== SERVING (ANN + checkpoint-age) ===")
        print(" ann_recall_probe:", serving["ann_recall_probe"])
        a = serving["ann_vs_exact_ndcg10"]
        print(f" ANN-exact ndcg@10: effect {a['effect_ann_minus_exact']:+.5f} exact_mean={a['exact_mean_ndcg10']:.4f} ann_mean={a['ann_mean_ndcg10']:.4f}")
        for lag, d in sorted(serving["checkpoint_age_dose_response"].items()):
            print(f" lag={lag}: exact-lag effect {d['effect_exact_minus_lag']:+.5f} CI[{d['ci_low']:+.5f},{d['ci_high']:+.5f}] lag_mean={d['lag_mean_ndcg10']:.4f}")
        out["serving"] = serving

    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())