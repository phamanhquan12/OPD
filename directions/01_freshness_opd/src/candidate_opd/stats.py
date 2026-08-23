from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def paired_hierarchical_bootstrap(
    arm_a: Sequence[Mapping[str, float]],
    arm_b: Sequence[Mapping[str, float]],
    *,
    replicates: int = 10_000,
    seed: int = 20260812,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired seed-then-query bootstrap for one per-query metric."""

    if len(arm_a) != len(arm_b) or not arm_a:
        raise ValueError("Arms must contain the same positive number of paired seeds")
    common: list[list[str]] = []
    for left, right in zip(arm_a, arm_b):
        query_ids = sorted(set(left).intersection(right))
        if not query_ids:
            raise ValueError("A paired seed has no common queries")
        common.append(query_ids)

    observed_seed_effects = [
        np.mean([left[qid] - right[qid] for qid in qids])
        for left, right, qids in zip(arm_a, arm_b, common)
    ]
    observed = float(np.mean(observed_seed_effects))
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    seed_count = len(arm_a)
    for replicate in range(replicates):
        sampled_seeds = rng.integers(0, seed_count, size=seed_count)
        effects: list[float] = []
        for seed_index in sampled_seeds:
            qids = common[int(seed_index)]
            sampled_queries = rng.integers(0, len(qids), size=len(qids))
            left = arm_a[int(seed_index)]
            right = arm_b[int(seed_index)]
            effects.append(
                float(
                    np.mean(
                        [left[qids[int(index)]] - right[qids[int(index)]] for index in sampled_queries]
                    )
                )
            )
        draws[replicate] = np.mean(effects)
    alpha = 1.0 - confidence
    return {
        "effect": observed,
        "ci_low": float(np.quantile(draws, alpha / 2.0)),
        "ci_high": float(np.quantile(draws, 1.0 - alpha / 2.0)),
        "confidence": confidence,
        "replicates": float(replicates),
    }


def paired_crossed_bootstrap(
    arm_a: Sequence[Mapping[str, float]],
    arm_b: Sequence[Mapping[str, float]],
    *,
    replicates: int = 10_000,
    seed: int = 20260812,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap for a fully crossed matched-seed by shared-query design.

    Seeds and query IDs are sampled independently with replacement. Each draw
    averages the Cartesian product of the sampled seed and query indices, so a
    shared evaluation query is never incorrectly treated as nested within seed.
    """

    if len(arm_a) != len(arm_b) or not arm_a:
        raise ValueError("Arms must contain the same positive number of paired seeds")
    query_ids = sorted(arm_a[0])
    if not query_ids:
        raise ValueError("Paired arms must contain evaluation queries")
    expected = set(query_ids)
    for left, right in zip(arm_a, arm_b):
        if set(left) != expected or set(right) != expected:
            raise ValueError("Every paired seed must contain the same query IDs")

    effects = np.asarray(
        [
            [float(left[qid]) - float(right[qid]) for qid in query_ids]
            for left, right in zip(arm_a, arm_b)
        ],
        dtype=np.float64,
    )
    observed = float(effects.mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    seed_count, query_count = effects.shape
    for replicate in range(replicates):
        sampled_seeds = rng.integers(0, seed_count, size=seed_count)
        sampled_queries = rng.integers(0, query_count, size=query_count)
        draws[replicate] = effects[np.ix_(sampled_seeds, sampled_queries)].mean()

    alpha = 1.0 - confidence
    query_level_effects = effects.mean(axis=0)
    standard_deviation = float(np.std(query_level_effects, ddof=1)) if query_count > 1 else 0.0
    return {
        "effect": observed,
        "ci_low": float(np.quantile(draws, alpha / 2.0)),
        "ci_high": float(np.quantile(draws, 1.0 - alpha / 2.0)),
        "one_sided_lower": float(np.quantile(draws, alpha)),
        "confidence": confidence,
        "replicates": float(replicates),
        "matched_seeds": float(seed_count),
        "shared_queries": float(query_count),
        "standardized_effect": observed / standard_deviation
        if standard_deviation > 0
        else (0.0 if observed == 0 else float(np.sign(observed) * np.inf)),
    }
