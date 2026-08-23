from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


COMPARISONS = {
    "fresh_vs_static": ("fresh_current_kd", "static_diverse_kd"),
    "fresh_vs_dynamic_nokd": ("fresh_current_kd", "dynamic_nokd"),
    "mixed_vs_fresh": ("mixed_candidate_opd", "fresh_current_kd"),
    "mixed_vs_static": ("mixed_candidate_opd", "static_diverse_kd"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replicates", type=int, default=10_000)
    args = parser.parse_args()

    from candidate_opd.stats import paired_hierarchical_bootstrap

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    grouped: dict[str, dict[int, dict]] = defaultdict(dict)
    for result in payload["results"]:
        grouped[result["arm"]][int(result["seed"])] = result

    analyses: dict[str, dict] = {}
    for comparison, (left_arm, right_arm) in COMPARISONS.items():
        common_seeds = sorted(set(grouped[left_arm]).intersection(grouped[right_arm]))
        if not common_seeds:
            continue
        comparison_result: dict[str, object] = {"paired_seeds": common_seeds}
        for metric in ("mrr@10", "ndcg@10", "recall@100"):
            left_per_query = [
                {
                    qid: float(values[metric])
                    for qid, values in grouped[left_arm][seed]["per_query"].items()
                }
                for seed in common_seeds
            ]
            right_per_query = [
                {
                    qid: float(values[metric])
                    for qid, values in grouped[right_arm][seed]["per_query"].items()
                }
                for seed in common_seeds
            ]
            metric_result = paired_hierarchical_bootstrap(
                left_per_query,
                right_per_query,
                replicates=args.replicates,
                confidence=0.90,
            )
            seed_effects = [
                grouped[left_arm][seed]["metrics"][metric]
                - grouped[right_arm][seed]["metrics"][metric]
                for seed in common_seeds
            ]
            metric_result["seed_effects"] = seed_effects
            metric_result["positive_seeds"] = int(sum(effect > 0 for effect in seed_effects))
            comparison_result[metric] = metric_result

        left_ceiling = np.mean(
            [
                grouped[left_arm][seed]["candidate_mechanism"]["mean_candidate_recall_ceiling"]
                for seed in common_seeds
            ]
        )
        right_ceiling = np.mean(
            [
                grouped[right_arm][seed]["candidate_mechanism"]["mean_candidate_recall_ceiling"]
                for seed in common_seeds
            ]
        )
        comparison_result["candidate_recall_ceiling_effect"] = float(left_ceiling - right_ceiling)
        analyses[comparison] = comparison_result

    kd_arms = sorted(set(grouped).intersection({
        "static_diverse_kd",
        "fresh_current_kd",
        "mixed_candidate_opd",
    }))
    budget_checks: dict[str, object] = {}
    all_budget_equal = True
    for seed in sorted({seed for arm in kd_arms for seed in grouped[arm]}):
        budgets = {
            arm: grouped[arm][seed]["teacher_budget"]["logical_pairs"]
            for arm in kd_arms
            if seed in grouped[arm]
        }
        budget_checks[str(seed)] = budgets
        all_budget_equal &= len(set(budgets.values())) <= 1

    primary = analyses.get("mixed_vs_static")
    go_gate = None
    if primary is not None:
        mrr = primary["mrr@10"]
        recall = primary["recall@100"]
        seed_count = len(primary["paired_seeds"])
        required_positive = 4 if seed_count >= 5 else seed_count
        go_gate = {
            "decision": "go"
            if (
                mrr["effect"] >= 0.005
                and mrr["ci_low"] > 0
                and mrr["positive_seeds"] >= required_positive
                and recall["effect"] >= -0.005
                and primary["candidate_recall_ceiling_effect"] >= 0.02
                and all_budget_equal
            )
            else "no_go",
            "mrr_effect_at_least_0.005": mrr["effect"] >= 0.005,
            "mrr_90pct_ci_excludes_zero": mrr["ci_low"] > 0,
            "positive_seed_requirement": mrr["positive_seeds"] >= required_positive,
            "recall100_noninferiority": recall["effect"] >= -0.005,
            "candidate_ceiling_effect_at_least_0.02": primary[
                "candidate_recall_ceiling_effect"
            ]
            >= 0.02,
            "logical_teacher_budgets_equal": all_budget_equal,
            "total_cost_gate": "not_evaluated_cache_reuse_confounds_wall_clock",
        }

    output = {
        "source": str(args.results.resolve()),
        "comparisons": analyses,
        "logical_teacher_budget_checks": budget_checks,
        "logical_teacher_budgets_equal": all_budget_equal,
        "pilot_go_gate": go_gate,
    }
    output_path = args.output or args.results.with_name("analysis.json")
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

