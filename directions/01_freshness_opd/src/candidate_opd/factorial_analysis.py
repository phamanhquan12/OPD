from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .stats import paired_crossed_bootstrap


# Factorial arm roles (Study F cells).
BASELINE = "baseline"
CURRENT_NOKD = "dynamic_nokd"
CURRENT_KD = "fresh_current_kd"
STATIC_NOKD = "static_diverse_nokd"
STATIC_KD = "static_diverse_kd"
LAGGED_NOKD = "lagged_nokd"
LAGGED_KD = "lagged_kd"

FACTORIAL_CELLS = (
    STATIC_NOKD,
    STATIC_KD,
    LAGGED_NOKD,
    LAGGED_KD,
    CURRENT_NOKD,
    CURRENT_KD,
)
KD_CELLS = (STATIC_KD, LAGGED_KD, CURRENT_KD)
NOKD_CELLS = (STATIC_NOKD, LAGGED_NOKD, CURRENT_NOKD)

PRIMARY_CONTRASTS = (
    ("delta_fresh", CURRENT_KD, STATIC_KD),
    ("delta_teacher", CURRENT_KD, CURRENT_NOKD),
    ("delta_lag", CURRENT_KD, LAGGED_KD),
)

DEVELOPMENT_CONFIDENCE = 0.95
CONFIRMATORY_CONFIDENCE = 0.95
NONINFERIORITY_MARGIN = -0.005
SUPERIORITY_EFFECT = 0.005
LAG_SUPERIORITY_EFFECT = 0.003


def _split_per_query(result: Mapping[str, Any], split: str) -> Mapping[str, Mapping[str, float]]:
    if split == "dev":
        return result.get("per_query", {})
    if split == "shadow2":
        shadow = result.get("shadow2")
        return shadow.get("per_query", {}) if shadow else {}
    raise ValueError(f"unknown split {split!r}")


def _split_metrics(result: Mapping[str, Any], split: str) -> Mapping[str, float]:
    if split == "dev":
        return result.get("metrics", {})
    if split == "shadow2":
        shadow = result.get("shadow2")
        return shadow.get("metrics", {}) if shadow else {}
    raise ValueError(f"unknown split {split!r}")


def _group(
    payload: Mapping[str, Any], split: str
) -> tuple[dict[str, dict[int, Mapping[str, Any]]], list[int]]:
    grouped: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in payload["results"]:
        grouped.setdefault(str(row["arm"]), {})[int(row["seed"])] = row
    seeds = sorted({int(row["seed"]) for row in payload["results"]})
    return grouped, seeds


def _validate_crossed(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
    arms: Sequence[str],
    seeds: Sequence[int],
    split: str,
) -> set[str]:
    reference: set[str] | None = None
    for arm in arms:
        if arm not in grouped:
            raise ValueError(f"missing arm {arm!r}")
        if set(grouped[arm]) != set(seeds):
            raise ValueError(f"arm {arm!r} seed set mismatch")
        for seed in seeds:
            pq = _split_per_query(grouped[arm][seed], split)
            qids = set(map(str, pq))
            if not qids:
                raise ValueError(f"empty per_query for arm={arm!r} seed={seed} split={split}")
            if reference is None:
                reference = qids
            elif qids != reference:
                raise ValueError(
                    f"query-id mismatch for arm={arm!r} seed={seed} split={split} "
                    "({0} vs {1})".format(len(qids), len(reference))
                )
    assert reference is not None
    return reference


def _paired_detail(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
    left_arm: str,
    right_arm: str,
    metric: str,
    seeds: Sequence[int],
    query_ids: Sequence[str],
    split: str,
    *,
    replicates: int,
    bootstrap_seed: int,
    confidence: float,
) -> dict[str, Any]:
    left_pq = [
        {qid: float(_split_per_query(grouped[left_arm][seed], split)[qid][metric]) for qid in query_ids}
        for seed in seeds
    ]
    right_pq = [
        {qid: float(_split_per_query(grouped[right_arm][seed], split)[qid][metric]) for qid in query_ids}
        for seed in seeds
    ]
    summary = paired_crossed_bootstrap(
        left_pq,
        right_pq,
        replicates=replicates,
        seed=bootstrap_seed,
        confidence=confidence,
    )
    effects = np.asarray(
        [
            [left_pq[i][qid] - right_pq[i][qid] for qid in query_ids]
            for i in range(len(seeds))
        ],
        dtype=np.float64,
    )
    seed_effects = effects.mean(axis=1)
    rng = np.random.default_rng(bootstrap_seed)
    n_seeds, n_queries = effects.shape
    draws = np.empty(replicates, dtype=np.float64)
    for r in range(replicates):
        si = rng.integers(0, n_seeds, size=n_seeds)
        qi = rng.integers(0, n_queries, size=n_queries)
        draws[r] = effects[np.ix_(si, qi)].mean()
    p_two_sided = float(min(np.mean(draws <= 0.0), np.mean(draws >= 0.0)) * 2.0)
    p_two_sided = min(1.0, max(0.0, p_two_sided))
    return {
        "left_arm": left_arm,
        "right_arm": right_arm,
        "metric": metric,
        "split": split,
        "effect": float(summary["effect"]),
        "ci_low": float(summary["ci_low"]),
        "ci_high": float(summary["ci_high"]),
        "one_sided_lower": float(summary["one_sided_lower"]),
        "positive_seeds": int(np.sum(seed_effects > 0.0)),
        "negative_seeds": int(np.sum(seed_effects < 0.0)),
        "seed_effects": [float(v) for v in seed_effects],
        "left_mean": float(np.mean([_split_metrics(grouped[left_arm][seed], split)[metric] for seed in seeds])),
        "right_mean": float(np.mean([_split_metrics(grouped[right_arm][seed], split)[metric] for seed in seeds])),
        "bootstrap_design": "paired_crossed_seed_query_cartesian",
        "replicates": int(replicates),
        "p_two_sided_bootstrap": p_two_sided,
    }


def _holm_adjust(items: Sequence[dict[str, Any]]) -> list[float]:
    m = len(items)
    order = sorted(range(m), key=lambda i: items[i]["p_two_sided_bootstrap"])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order, start=1):
        corrected = items[idx]["p_two_sided_bootstrap"] * (m - rank + 1)
        corrected = min(1.0, max(running_max, corrected))
        running_max = corrected
        adjusted[idx] = corrected
    return adjusted


def _noninferiority(detail: Mapping[str, Any], margin: float = NONINFERIORITY_MARGIN) -> dict[str, Any]:
    return {
        "margin": margin,
        "effect": float(detail["effect"]),
        "one_sided_lower": float(detail["one_sided_lower"]),
        "passed": float(detail["one_sided_lower"]) > margin,
    }


def analyze_factorial(
    payload: Mapping[str, Any],
    *,
    split: str = "shadow2",
    replicates: int = 50_000,
    bootstrap_seed: int = 20260812,
    confidence: float = CONFIRMATORY_CONFIDENCE,
) -> dict[str, Any]:
    grouped, seeds = _group(payload, split)
    required = (BASELINE,) + FACTORIAL_CELLS
    query_ids = sorted(_validate_crossed(grouped, required, seeds, split))

    contrasts: dict[str, dict[str, Any]] = {}
    for name, left, right in PRIMARY_CONTRASTS:
        contrasts[name] = {
            metric: _paired_detail(
                grouped, left, right, metric, seeds, query_ids, split,
                replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
            )
            for metric in ("ndcg@10", "recall@100")
        }

    # Factorial main effects: KD minus no-KD averaged over the three ages, and
    # age pairwise contrasts, all computed as the mean of the three cell-level
    # paired effects (each cell contrast is itself crossed-bootstrapped).
    factorial: dict[str, Any] = {}
    for metric in ("ndcg@10", "recall@100"):
        kd_vs_nokd_by_age = []
        for kd, nokd in zip(KD_CELLS, NOKD_CELLS):
            kd_vs_nokd_by_age.append(
                _paired_detail(
                    grouped, kd, nokd, metric, seeds, query_ids, split,
                    replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
                )
            )
        current_vs_static = _paired_detail(
            grouped, CURRENT_KD, STATIC_KD, metric, seeds, query_ids, split,
            replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
        )
        current_vs_lagged = _paired_detail(
            grouped, CURRENT_KD, LAGGED_KD, metric, seeds, query_ids, split,
            replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
        )
        factorial[metric] = {
            "kd_minus_nokd_by_age": kd_vs_nokd_by_age,
            "kd_main_effect_mean": float(np.mean([d["effect"] for d in kd_vs_nokd_by_age])),
            "age_current_vs_static": current_vs_static,
            "age_current_vs_lagged": current_vs_lagged,
        }

    baseline_ndcg = _paired_detail(
        grouped, CURRENT_KD, BASELINE, "ndcg@10", seeds, query_ids, split,
        replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
    )
    baseline_recall = _paired_detail(
        grouped, CURRENT_KD, BASELINE, "recall@100", seeds, query_ids, split,
        replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
    )
    noninferiority = {
        "ndcg@10": _noninferiority(baseline_ndcg),
        "recall@100": _noninferiority(baseline_recall),
    }

    # Family for Holm: the three primary contrasts on nDCG@10 and Recall@100.
    family = []
    for name, detail_by_metric in contrasts.items():
        for metric, detail in detail_by_metric.items():
            family.append({"contrast": name, "metric": metric, **detail})
    holm = _holm_adjust(family)
    for item, adjusted in zip(family, holm):
        item["p_holm"] = float(adjusted)
        item["significant_holm_0.05"] = bool(adjusted < 0.05)

    # Support diagnostics (descriptive, not a gate).
    support: dict[str, Any] = {}
    for arm in FACTORIAL_CELLS:
        mechanism_values = [grouped[arm][seed].get("candidate_mechanism", {}) for seed in seeds]
        support[arm] = {
            "natural_positive_rate": float(
                np.mean([m.get("natural_positive_rate") for m in mechanism_values])
            ),
            "mean_judged_candidate_coverage": float(
                np.mean([m.get("mean_judged_candidate_coverage") for m in mechanism_values])
            ),
        }

    gate_conditions = {
        "delta_fresh_ndcg10_effect_at_least_plus_0.005": contrasts["delta_fresh"]["ndcg@10"]["effect"] >= SUPERIORITY_EFFECT,
        "delta_fresh_ndcg10_95pct_ci_above_zero": contrasts["delta_fresh"]["ndcg@10"]["ci_low"] > 0.0,
        "delta_fresh_positive_in_at_least_4_of_5_seeds": contrasts["delta_fresh"]["ndcg@10"]["positive_seeds"] >= 4,
        "current_kd_ndcg10_noninferior_to_baseline": noninferiority["ndcg@10"]["passed"],
        "current_kd_recall100_noninferior_to_baseline": noninferiority["recall@100"]["passed"],
        "delta_lag_ndcg10_effect_at_least_plus_0.003": contrasts["delta_lag"]["ndcg@10"]["effect"] >= LAG_SUPERIORITY_EFFECT,
        "delta_lag_ndcg10_95pct_ci_above_zero": contrasts["delta_lag"]["ndcg@10"]["ci_low"] > 0.0,
    }
    freshness_supported = bool(
        gate_conditions["delta_fresh_ndcg10_effect_at_least_plus_0.005"]
        and gate_conditions["delta_fresh_ndcg10_95pct_ci_above_zero"]
        and gate_conditions["delta_fresh_positive_in_at_least_4_of_5_seeds"]
        and gate_conditions["current_kd_ndcg10_noninferior_to_baseline"]
        and gate_conditions["current_kd_recall100_noninferior_to_baseline"]
    )
    teacher_equivalence = bool(
        abs(contrasts["delta_teacher"]["ndcg@10"]["effect"]) <= 0.003
        and contrasts["delta_teacher"]["ndcg@10"]["ci_low"] <= 0.0
        and contrasts["delta_teacher"]["ndcg@10"]["ci_high"] >= 0.0
    )
    lag_equivalence = bool(
        abs(contrasts["delta_lag"]["ndcg@10"]["effect"]) <= 0.003
        and contrasts["delta_lag"]["ndcg@10"]["ci_low"] <= 0.0
        and contrasts["delta_lag"]["ndcg@10"]["ci_high"] >= 0.0
    )

    return {
        "analysis_kind": "factorial_age_x_kd",
        "split": split,
        "seeds": list(seeds),
        "queries": len(query_ids),
        "protocol_constants": {
            "bootstrap_replicates": replicates,
            "bootstrap_seed": bootstrap_seed,
            "confidence": confidence,
            "noninferiority_margin": NONINFERIORITY_MARGIN,
            "superiority_effect": SUPERIORITY_EFFECT,
            "lag_superiority_effect": LAG_SUPERIORITY_EFFECT,
            "multiplicity": "holm across three primary contrasts per metric",
        },
        "arm_utility": {
            arm: {
                metric: {
                    "mean": float(np.mean([_split_metrics(grouped[arm][seed], split)[metric] for seed in seeds])),
                    "per_seed": [
                        {"seed": int(seed), "value": float(_split_metrics(grouped[arm][seed], split)[metric])}
                        for seed in seeds
                    ],
                }
                for metric in ("ndcg@10", "recall@100", "mrr@10")
            }
            for arm in required
        },
        "primary_contrasts": contrasts,
        "factorial": factorial,
        "baseline_noninferiority": noninferiority,
        "multiplicity": family,
        "support_diagnostics": support,
        "gate": {
            "conditions": gate_conditions,
            "failed_conditions": [k for k, v in gate_conditions.items() if not v],
            "freshness_supported": freshness_supported,
            "teacher_kd_equivalence_within_0.003": teacher_equivalence,
            "lag_equivalence_within_0.003": lag_equivalence,
        },
    }


def analyze_factorial_macro(
    payloads_by_corpus: Mapping[str, Mapping[str, Any]],
    *,
    split: str = "shadow2",
    replicates: int = 50_000,
    bootstrap_seed: int = 20260812,
    confidence: float = CONFIRMATORY_CONFIDENCE,
) -> dict[str, Any]:
    """Fixed 2-corpus macro: average per-corpus effects on every bootstrap draw."""

    corpora = sorted(payloads_by_corpus)
    macro_contrasts: dict[str, dict[str, Any]] = {}
    for name, left, right in PRIMARY_CONTRASTS:
        per_corpus: dict[str, dict[str, Any]] = {}
        effect_matrices: list[np.ndarray] = []
        for corpus in corpora:
            grouped, seeds = _group(payloads_by_corpus[corpus], split)
            query_ids = sorted(_validate_crossed(grouped, (left, right), seeds, split))
            effects = np.asarray(
                [
                    [
                        float(_split_per_query(grouped[left][seed], split)[qid]["ndcg@10"])
                        - float(_split_per_query(grouped[right][seed], split)[qid]["ndcg@10"])
                        for qid in query_ids
                    ]
                    for seed in seeds
                ],
                dtype=np.float64,
            )
            effect_matrices.append(effects)
            per_corpus[corpus] = {
                "effect": float(effects.mean()),
                "queries": effects.shape[1],
                "seeds": effects.shape[0],
            }
        # Joint resample: per draw, resample each corpus independently, average effects.
        rng = np.random.default_rng(bootstrap_seed)
        draws = np.empty(replicates, dtype=np.float64)
        for r in range(replicates):
            per_corpus_draws = []
            for effects in effect_matrices:
                n_seeds, n_queries = effects.shape
                si = rng.integers(0, n_seeds, size=n_seeds)
                qi = rng.integers(0, n_queries, size=n_queries)
                per_corpus_draws.append(effects[np.ix_(si, qi)].mean())
            draws[r] = float(np.mean(per_corpus_draws))
        alpha = 1.0 - confidence
        macro_contrasts[name] = {
            "left_arm": left,
            "right_arm": right,
            "metric": "ndcg@10",
            "split": split,
            "macro_effect": float(np.mean([m["effect"] for m in per_corpus.values()])),
            "macro_ci_low": float(np.quantile(draws, alpha / 2.0)),
            "macro_ci_high": float(np.quantile(draws, 1.0 - alpha / 2.0)),
            "macro_one_sided_lower": float(np.quantile(draws, alpha)),
            "macro_p_two_sided_bootstrap": float(
                min(np.mean(draws <= 0.0), np.mean(draws >= 0.0)) * 2.0
            ),
            "per_corpus": per_corpus,
            "replicates": int(replicates),
        }
    family = []
    for name, detail in macro_contrasts.items():
        family.append({
            "contrast": name,
            "metric": "ndcg@10",
            "p_two_sided_bootstrap": float(detail["macro_p_two_sided_bootstrap"]),
            **detail,
        })
    holm = _holm_adjust(family)
    for item, adjusted in zip(family, holm):
        item["p_holm"] = float(adjusted)
    return {
        "analysis_kind": "factorial_age_x_kd_macro",
        "split": split,
        "corpora": corpora,
        "macro_contrasts": macro_contrasts,
        "multiplicity": family,
    }


def analyze_support(
    payload: Mapping[str, Any],
    reference_arm: str = CURRENT_KD,
    exploration_arms: Sequence[str] = (
        "current_lexical_kd",
        "current_past_kd",
        "current_random_kd",
        "mixed_full_kd",
    ),
    *,
    split: str = "shadow2",
    replicates: int = 50_000,
    bootstrap_seed: int = 20260812,
    confidence: float = CONFIRMATORY_CONFIDENCE,
) -> dict[str, Any]:
    """Descriptive Study S: exploration source contribution and support diagnostics."""

    grouped, seeds = _group(payload, split)
    required = (reference_arm, *exploration_arms)
    query_ids = sorted(_validate_crossed(grouped, required, seeds, split))
    contrasts: dict[str, Any] = {}
    for arm in exploration_arms:
        contrasts[arm] = {
            metric: _paired_detail(
                grouped, arm, reference_arm, metric, seeds, query_ids, split,
                replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
            )
            for metric in ("ndcg@10", "recall@100")
        }
    support: dict[str, Any] = {}
    for arm in (reference_arm, *exploration_arms):
        rows = [grouped[arm][seed] for seed in seeds]
        mech = [r.get("candidate_mechanism", {}) for r in rows]
        support[arm] = {
            "natural_positive_rate": float(np.mean([m.get("natural_positive_rate") for m in mech])),
            "mean_judged_candidate_coverage": float(np.mean([m.get("mean_judged_candidate_coverage") for m in mech])),
            "exploration_on_policy_fraction": float(np.mean([m.get("exploration_on_policy_fraction") for m in mech if m.get("exploration_on_policy_fraction") is not None])) if any(m.get("exploration_on_policy_fraction") is not None for m in mech) else None,
            "source_counts": {k: int(np.mean([m.get("source_counts", {}).get(k, 0) for m in mech])) for m in mech for k in m.get("source_counts", {})},
        }
    return {
        "analysis_kind": "support_exploration",
        "split": split,
        "reference_arm": reference_arm,
        "seeds": list(seeds),
        "queries": len(query_ids),
        "contrasts_vs_reference": contrasts,
        "support_diagnostics": support,
        "decision_rule": "descriptive: support gain without quality gain is a trade-off, not a win",
    }


def analyze_serving(
    exact_payload: Mapping[str, Any],
    ann_payload: Mapping[str, Any],
    lag_payloads: Mapping[int, Mapping[str, Any]],
    *,
    arm: str = CURRENT_KD,
    split: str = "shadow2",
    replicates: int = 50_000,
    bootstrap_seed: int = 20260812,
    confidence: float = CONFIRMATORY_CONFIDENCE,
) -> dict[str, Any]:
    """Study A: ANN-served quality loss and checkpoint-age dose-response."""

    grouped_exact, seeds = _group(exact_payload, split)
    grouped_ann, _ = _group(ann_payload, split)
    query_ids = sorted(_validate_crossed(grouped_exact, (arm,), seeds, split))
    query_ids = sorted(set(_split_per_query(grouped_ann[arm][seeds[0]], split)) & set(query_ids))
    ann_contrast = _paired_detail(
        grouped_ann, arm, arm, "ndcg@10", seeds, query_ids, split,
        replicates=replicates, bootstrap_seed=bootstrap_seed, confidence=confidence,
    ) if False else None
    # ANN vs exact needs cross-arm bootstrap between the two payloads.
    left_pq = [
        {qid: float(_split_per_query(grouped_ann[arm][seed], split)[qid]["ndcg@10"]) for qid in query_ids}
        for seed in seeds
    ]
    right_pq = [
        {qid: float(_split_per_query(grouped_exact[arm][seed], split)[qid]["ndcg@10"]) for qid in query_ids}
        for seed in seeds
    ]
    ann_summary = paired_crossed_bootstrap(left_pq, right_pq, replicates=replicates, seed=bootstrap_seed, confidence=confidence)
    ann_recall_probe = ann_payload.get("ann_recall_probe")

    dose = {}
    lag_arm = "lagged_kd"
    for lag, payload in lag_payloads.items():
        grouped_lag, _ = _group(payload, split)
        lag_query_ids = sorted(set(_split_per_query(grouped_lag[lag_arm][seeds[0]], split)) & set(query_ids))
        lag_left = [
            {qid: float(_split_per_query(grouped_exact[arm][seed], split)[qid]["ndcg@10"]) for qid in lag_query_ids}
            for seed in seeds
        ]
        lag_right = [
            {qid: float(_split_per_query(grouped_lag[lag_arm][seed], split)[qid]["ndcg@10"]) for qid in lag_query_ids}
            for seed in seeds
        ]
        lag_summary = paired_crossed_bootstrap(lag_left, lag_right, replicates=replicates, seed=bootstrap_seed, confidence=confidence)
        dose[int(lag)] = {
            "effect_exact_minus_lag": float(lag_summary["effect"]),
            "ci_low": float(lag_summary["ci_low"]),
            "ci_high": float(lag_summary["ci_high"]),
            "one_sided_lower": float(lag_summary["one_sided_lower"]),
            "lag_mean_ndcg10": float(np.mean([_split_metrics(grouped_lag[lag_arm][seed], split)["ndcg@10"] for seed in seeds])),
        }

    return {
        "analysis_kind": "serving_ann_index_lag",
        "split": split,
        "arm": arm,
        "seeds": list(seeds),
        "ann_recall_probe": ann_recall_probe,
        "ann_vs_exact_ndcg10": {
            "effect_ann_minus_exact": float(ann_summary["effect"]),
            "ci_low": float(ann_summary["ci_low"]),
            "ci_high": float(ann_summary["ci_high"]),
            "exact_mean_ndcg10": float(np.mean([_split_metrics(grouped_exact[arm][seed], split)["ndcg@10"] for seed in seeds])),
            "ann_mean_ndcg10": float(np.mean([_split_metrics(grouped_ann[arm][seed], split)["ndcg@10"] for seed in seeds])),
        },
        "checkpoint_age_dose_response": dose,
        "lag_gate": {
            "rule": "claim a lag effect only if delta_lag_0v1 >= 0.003 with 95% CI > 0 and delta_3 is the worst",
            "delta_0v1_effect": dose.get(1, {}).get("effect_exact_minus_lag"),
        },
    }