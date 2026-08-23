from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .stats import paired_crossed_bootstrap


BASELINE_ARM = "baseline"
DYNAMIC_ARM = "dynamic_nokd"
STATIC_ARM = "static_diverse_kd"
FRESH_ARM = "fresh_current_kd"
MIXED_ARM = "mixed_candidate_opd"

REQUIRED_ARMS = (BASELINE_ARM, DYNAMIC_ARM, STATIC_ARM, FRESH_ARM)
KD_ARMS = (STATIC_ARM, FRESH_ARM, MIXED_ARM)
REPORT_METRICS = ("ndcg@10", "recall@100", "mrr@10")

DEVELOPMENT_CONFIDENCE = 0.90
NONINFERIORITY_MARGIN = -0.005
SUPERIORITY_EFFECT = 0.005
REQUIRED_SEEDS = 5
REQUIRED_POSITIVE_SEEDS = 4
BUDGET_RELATIVE_TOLERANCE = 0.005


def _forbidden_test_key(key: object) -> bool:
    normalized = str(key).strip().lower().replace("-", "_")
    if normalized == "test_data_accessed":
        return False
    return (
        normalized == "test"
        or normalized.startswith("test_")
        or normalized.endswith("_test")
        or "test_metrics" in normalized
        or "test_results" in normalized
        or "test_qrels" in normalized
        or "test_queries" in normalized
    )


def _reject_test_sections(value: object, path: tuple[str, ...] = ()) -> None:
    """Fail closed if a development artifact embeds locked-test material."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            if _forbidden_test_key(key):
                location = ".".join((*path, key_text))
                raise ValueError(
                    f"Development analysis refuses locked-test field: {location}"
                )
            if key_text.strip().lower().replace("-", "_") == "test_data_accessed":
                if nested is not False:
                    location = ".".join((*path, key_text))
                    raise ValueError(f"Locked-test access is not allowed: {location}")
                continue
            _reject_test_sections(nested, (*path, key_text))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _reject_test_sections(nested, (*path, str(index)))


def _group_results(payload: Mapping[str, Any]) -> dict[str, dict[int, Mapping[str, Any]]]:
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("Results payload must contain a non-empty 'results' list")

    grouped: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for index, result in enumerate(results):
        if not isinstance(result, Mapping):
            raise ValueError(f"Result {index} is not an object")
        arm = str(result.get("arm", ""))
        try:
            seed = int(result["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Result {index} has no valid integer seed") from exc
        if not arm:
            raise ValueError(f"Result {index} has no arm")
        if seed in grouped[arm]:
            raise ValueError(f"Duplicate result for arm={arm!r}, seed={seed}")
        grouped[arm][seed] = result

    missing = [arm for arm in REQUIRED_ARMS if arm not in grouped]
    if missing:
        raise ValueError(f"Missing amended-gate arms: {missing}")
    return dict(grouped)


def _validate_development_payload(
    payload: Mapping[str, Any],
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> tuple[list[int], int]:
    _reject_test_sections(payload)
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Results payload must contain a config object")
    eval_split = str(config.get("eval_split", "")).strip().lower()
    if eval_split != "dev":
        raise ValueError(
            "Amended development analysis accepts only config.eval_split='dev'; "
            f"received {eval_split!r}"
        )

    seed_sets = {arm: set(grouped[arm]) for arm in REQUIRED_ARMS}
    first_seed_set = seed_sets[REQUIRED_ARMS[0]]
    if any(seeds != first_seed_set for seeds in seed_sets.values()):
        raise ValueError(f"Required arms do not have identical paired seeds: {seed_sets}")
    paired_seeds = sorted(first_seed_set)

    reference_queries: set[str] | None = None
    for arm in REQUIRED_ARMS:
        for seed in paired_seeds:
            result = grouped[arm][seed]
            result_split = result.get("eval_split")
            if result_split is not None and str(result_split).strip().lower() != "dev":
                raise ValueError(
                    f"Result arm={arm!r}, seed={seed} is not marked as development"
                )
            metrics = result.get("metrics")
            per_query = result.get("per_query")
            if not isinstance(metrics, Mapping) or not isinstance(per_query, Mapping):
                raise ValueError(
                    f"Result arm={arm!r}, seed={seed} lacks metrics or per_query"
                )
            query_ids = {str(qid) for qid in per_query}
            if not query_ids:
                raise ValueError(f"Result arm={arm!r}, seed={seed} has no queries")
            if reference_queries is None:
                reference_queries = query_ids
            elif query_ids != reference_queries:
                raise ValueError(
                    "Paired bootstrap requires identical development query IDs across "
                    f"arms and seeds; mismatch at arm={arm!r}, seed={seed}"
                )
            for metric in ("ndcg@10", "recall@100"):
                if metric not in metrics:
                    raise ValueError(
                        f"Result arm={arm!r}, seed={seed} lacks aggregate {metric}"
                    )
                try:
                    values = [float(row[metric]) for row in per_query.values()]
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Result arm={arm!r}, seed={seed} lacks per-query {metric}"
                    ) from exc
                if not np.isclose(
                    float(metrics[metric]), float(np.mean(values)), rtol=1e-9, atol=1e-10
                ):
                    raise ValueError(
                        f"Aggregate/per-query mismatch for arm={arm!r}, seed={seed}, "
                        f"metric={metric}"
                    )
    assert reference_queries is not None
    return paired_seeds, len(reference_queries)


def _paired_metric(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
    left_arm: str,
    right_arm: str,
    metric: str,
    seeds: Sequence[int],
    *,
    replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    left_per_query = [
        {
            str(qid): float(values[metric])
            for qid, values in grouped[left_arm][seed]["per_query"].items()
        }
        for seed in seeds
    ]
    right_per_query = [
        {
            str(qid): float(values[metric])
            for qid, values in grouped[right_arm][seed]["per_query"].items()
        }
        for seed in seeds
    ]
    result: dict[str, Any] = paired_crossed_bootstrap(
        left_per_query,
        right_per_query,
        replicates=replicates,
        seed=bootstrap_seed,
        confidence=DEVELOPMENT_CONFIDENCE,
    )
    seed_effects = [
        {
            "seed": int(seed),
            "effect": float(
                grouped[left_arm][seed]["metrics"][metric]
                - grouped[right_arm][seed]["metrics"][metric]
            ),
        }
        for seed in seeds
    ]
    result.update(
        {
            "left_arm": left_arm,
            "right_arm": right_arm,
            "metric": metric,
            "paired_seeds": [int(seed) for seed in seeds],
            "seed_effects": seed_effects,
            "positive_seeds": int(
                sum(item["effect"] > 0.0 for item in seed_effects)
            ),
            "negative_seeds": int(
                sum(item["effect"] < 0.0 for item in seed_effects)
            ),
            "ties": int(sum(item["effect"] == 0.0 for item in seed_effects)),
            "left_mean": float(
                np.mean([grouped[left_arm][seed]["metrics"][metric] for seed in seeds])
            ),
            "right_mean": float(
                np.mean([grouped[right_arm][seed]["metrics"][metric] for seed in seeds])
            ),
            "bootstrap_design": "paired_crossed_seed_query_cartesian",
        }
    )
    return result


def _arm_utility(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, Any]:
    utility: dict[str, Any] = {}
    for arm, by_seed in sorted(grouped.items()):
        seeds = sorted(by_seed)
        metrics: dict[str, Any] = {}
        for metric in REPORT_METRICS:
            if all(metric in by_seed[seed].get("metrics", {}) for seed in seeds):
                values = [float(by_seed[seed]["metrics"][metric]) for seed in seeds]
                metrics[metric] = {
                    "mean": float(np.mean(values)),
                    "per_seed": [
                        {"seed": int(seed), "value": value}
                        for seed, value in zip(seeds, values)
                    ],
                }
        utility[arm] = {"seeds": [int(seed) for seed in seeds], "metrics": metrics}
    return utility


def _budget_equality(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
    paired_seeds: Sequence[int],
) -> dict[str, Any]:
    compared_arms = [arm for arm in KD_ARMS if arm in grouped]
    per_seed: dict[str, Any] = {}
    all_within_tolerance = True
    observed_relative_differences: list[float] = []
    for seed in paired_seeds:
        budgets: dict[str, int] = {}
        missing: list[str] = []
        for arm in compared_arms:
            entry = grouped[arm].get(seed)
            budget = entry.get("teacher_budget") if entry is not None else None
            if not isinstance(budget, Mapping) or "logical_pairs" not in budget:
                missing.append(arm)
                continue
            budgets[arm] = int(budget["logical_pairs"])
        if missing or not budgets or min(budgets.values()) <= 0:
            relative_difference = None
            passed = False
        else:
            maximum = max(budgets.values())
            minimum = min(budgets.values())
            relative_difference = (maximum - minimum) / minimum
            passed = relative_difference < BUDGET_RELATIVE_TOLERANCE
            observed_relative_differences.append(relative_difference)
        all_within_tolerance &= passed
        per_seed[str(seed)] = {
            "logical_pairs": budgets,
            "missing_arms": missing,
            "relative_difference": relative_difference,
            "less_than_0.5_percent": passed,
        }
    return {
        "compared_kd_arms": compared_arms,
        "relative_tolerance_exclusive": BUDGET_RELATIVE_TOLERANCE,
        "per_seed": per_seed,
        "max_relative_difference": max(observed_relative_differences)
        if observed_relative_differences
        else None,
        "all_within_less_than_0.5_percent": bool(all_within_tolerance),
    }


def _candidate_source_checks(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]]
) -> dict[str, Any]:
    expected_sources = {
        DYNAMIC_ARM: {"current"},
        FRESH_ARM: {"current"},
        STATIC_ARM: {"static"},
    }
    details: dict[str, Any] = {}
    passed = True
    for arm, allowed in expected_sources.items():
        for seed, result in grouped[arm].items():
            mechanism = result.get("candidate_mechanism")
            if not isinstance(mechanism, Mapping):
                arm_passed = False
                actual: set[str] = set()
                events = 0
            else:
                source_counts = mechanism.get("source_counts", {})
                actual = set(source_counts) if isinstance(source_counts, Mapping) else set()
                events = int(mechanism.get("events", 0))
                arm_passed = events > 0 and bool(actual) and actual <= allowed
            details[f"{arm}:{seed}"] = {
                "expected_sources": sorted(allowed),
                "actual_sources": sorted(actual),
                "events": events,
                "passed": arm_passed,
            }
            passed &= arm_passed
    return {"passed": bool(passed), "details": details}


def _development_invariants(
    payload: Mapping[str, Any],
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
    evidence: Mapping[str, Any] | None,
) -> dict[str, Any]:
    embedded = payload.get("development_invariants")
    if evidence is None and isinstance(embedded, Mapping):
        evidence = embedded
    if evidence is not None:
        _reject_test_sections(evidence, ("development_invariants",))

    source_checks = _candidate_source_checks(grouped)
    evidence = evidence or {}
    evidence_scope = str(evidence.get("scope", "")).strip().lower()
    evidence_split = str(evidence.get("eval_split", "")).strip().lower()
    test_access_attested_false = evidence.get("test_data_accessed") is False
    exact_search = evidence.get("exact_search_passed") is True
    provenance = evidence.get("provenance_passed") is True and source_checks["passed"]
    leakage = (
        evidence.get("leakage_passed") is True
        and evidence_split == "dev"
        and test_access_attested_false
    )
    scope_passed = evidence_scope in {"dev", "development", "development_only"}
    all_passed = bool(
        scope_passed and exact_search and provenance and leakage and test_access_attested_false
    )
    return {
        "evidence_provided": bool(evidence),
        "required_evidence_schema": {
            "scope": "development_only",
            "eval_split": "dev",
            "exact_search_passed": True,
            "provenance_passed": True,
            "leakage_passed": True,
            "test_data_accessed": False,
        },
        "scope_passed": scope_passed,
        "exact_search_passed": exact_search,
        "provenance_passed": provenance,
        "leakage_passed": leakage,
        "test_data_accessed_attested_false": test_access_attested_false,
        "derived_candidate_source_checks": source_checks,
        "all_passed": all_passed,
    }


def _noninferiority(
    comparison: Mapping[str, Any], margin: float = NONINFERIORITY_MARGIN
) -> dict[str, Any]:
    effect = float(comparison["effect"])
    one_sided_lower = float(comparison["one_sided_lower"])
    return {
        "margin": margin,
        "effect": effect,
        "one_sided_confidence": DEVELOPMENT_CONFIDENCE,
        "one_sided_lower_bound": one_sided_lower,
        "point_estimate_at_or_above_margin": effect >= margin,
        "passed": one_sided_lower > margin,
    }


def analyze_amended_development(
    payload: Mapping[str, Any],
    *,
    invariant_evidence: Mapping[str, Any] | None = None,
    replicates: int = 10_000,
    bootstrap_seed: int = 20260812,
) -> dict[str, Any]:
    """Analyze development results without loading any dataset or test artifact."""

    if replicates < 1:
        raise ValueError("replicates must be positive")
    grouped = _group_results(payload)
    paired_seeds, query_count = _validate_development_payload(payload, grouped)

    comparison_specs = {
        "fresh_vs_baseline": (FRESH_ARM, BASELINE_ARM),
        "fresh_vs_static": (FRESH_ARM, STATIC_ARM),
        "fresh_vs_dynamic_nokd": (FRESH_ARM, DYNAMIC_ARM),
    }
    if MIXED_ARM in grouped and set(paired_seeds) <= set(grouped[MIXED_ARM]):
        comparison_specs["mixed_vs_fresh"] = (MIXED_ARM, FRESH_ARM)

    comparisons: dict[str, Any] = {}
    for comparison_name, (left_arm, right_arm) in comparison_specs.items():
        metric_results: dict[str, Any] = {}
        for metric in REPORT_METRICS:
            if all(
                metric in grouped[arm][seed].get("metrics", {})
                and all(
                    metric in row
                    for row in grouped[arm][seed].get("per_query", {}).values()
                )
                for arm in (left_arm, right_arm)
                for seed in paired_seeds
            ):
                metric_results[metric] = _paired_metric(
                    grouped,
                    left_arm,
                    right_arm,
                    metric,
                    paired_seeds,
                    replicates=replicates,
                    bootstrap_seed=bootstrap_seed,
                )
        comparisons[comparison_name] = metric_results

    baseline_ndcg = comparisons["fresh_vs_baseline"]["ndcg@10"]
    baseline_recall = comparisons["fresh_vs_baseline"]["recall@100"]
    fresh_static = comparisons["fresh_vs_static"]["ndcg@10"]
    fresh_dynamic = comparisons["fresh_vs_dynamic_nokd"]["ndcg@10"]

    ndcg_noninferiority = _noninferiority(baseline_ndcg)
    recall_noninferiority = _noninferiority(baseline_recall)
    budget = _budget_equality(grouped, paired_seeds)
    invariants = _development_invariants(
        payload, grouped, invariant_evidence
    )

    exact_seed_count = len(paired_seeds) == REQUIRED_SEEDS
    fresh_static_seed_pass = fresh_static["positive_seeds"] >= REQUIRED_POSITIVE_SEEDS
    fresh_dynamic_seed_pass = fresh_dynamic["positive_seeds"] >= REQUIRED_POSITIVE_SEEDS
    gate_conditions = {
        "fresh_ndcg10_noninferior_to_baseline_margin_minus_0.005": (
            ndcg_noninferiority["passed"]
        ),
        "fresh_vs_static_ndcg10_effect_at_least_plus_0.005": (
            fresh_static["effect"] >= SUPERIORITY_EFFECT
        ),
        "fresh_vs_static_ndcg10_90pct_ci_above_zero": fresh_static["ci_low"] > 0.0,
        "fresh_vs_dynamic_ndcg10_effect_at_least_plus_0.005": (
            fresh_dynamic["effect"] >= SUPERIORITY_EFFECT
        ),
        "fresh_vs_dynamic_ndcg10_90pct_ci_above_zero": fresh_dynamic["ci_low"] > 0.0,
        "fresh_recall100_noninferior_to_baseline_margin_minus_0.005": (
            recall_noninferiority["passed"]
        ),
        "exactly_five_paired_seeds": exact_seed_count,
        "fresh_vs_static_positive_in_at_least_4_of_5_seeds": (
            exact_seed_count and fresh_static_seed_pass
        ),
        "fresh_vs_dynamic_positive_in_at_least_4_of_5_seeds": (
            exact_seed_count and fresh_dynamic_seed_pass
        ),
        "logical_teacher_budgets_differ_by_less_than_0.5_percent": budget[
            "all_within_less_than_0.5_percent"
        ],
        "exact_search_provenance_and_leakage_invariants_pass": invariants[
            "all_passed"
        ],
    }
    decision = "go" if all(gate_conditions.values()) else "no_go"

    return {
        "analysis_kind": "amended_development_gate",
        "analysis_scope": {
            "eval_split": "dev",
            "dataset_loader_invoked": False,
            "dataset_files_opened": [],
            "test_data_accessed": False,
            "locked_test_decision": "not_run_by_this_analysis",
        },
        "protocol_constants": {
            "bootstrap_confidence": DEVELOPMENT_CONFIDENCE,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_design": "paired_crossed_seed_query_cartesian",
            "noninferiority_margin": NONINFERIORITY_MARGIN,
            "superiority_effect": SUPERIORITY_EFFECT,
            "required_paired_seeds": REQUIRED_SEEDS,
            "required_positive_seeds": REQUIRED_POSITIVE_SEEDS,
            "teacher_budget_relative_tolerance_exclusive": BUDGET_RELATIVE_TOLERANCE,
        },
        "paired_seeds": [int(seed) for seed in paired_seeds],
        "development_queries": query_count,
        "arm_utility": _arm_utility(grouped),
        "comparisons": comparisons,
        "baseline_utility_and_noninferiority": {
            "fresh_vs_untouched_baseline_ndcg@10": ndcg_noninferiority,
            "fresh_vs_untouched_baseline_recall@100": recall_noninferiority,
        },
        "seed_consistency": {
            "fresh_vs_static_ndcg@10": {
                "positive": fresh_static["positive_seeds"],
                "required": REQUIRED_POSITIVE_SEEDS,
                "total_required": REQUIRED_SEEDS,
                "passed": exact_seed_count and fresh_static_seed_pass,
            },
            "fresh_vs_dynamic_nokd_ndcg@10": {
                "positive": fresh_dynamic["positive_seeds"],
                "required": REQUIRED_POSITIVE_SEEDS,
                "total_required": REQUIRED_SEEDS,
                "passed": exact_seed_count and fresh_dynamic_seed_pass,
            },
        },
        "logical_teacher_budget_equality": budget,
        "development_invariants": invariants,
        "amended_development_go_gate": {
            "decision": decision,
            "conditions": gate_conditions,
            "failed_conditions": [
                condition for condition, passed in gate_conditions.items() if not passed
            ],
            "noninferiority_interpretation": (
                "Fresh-current is noninferior only when the paired crossed-bootstrap "
                "one-sided 90% lower bound is strictly above -0.005."
            ),
        },
    }
