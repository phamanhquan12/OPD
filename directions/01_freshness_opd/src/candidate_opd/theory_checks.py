from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    details: dict[str, Any]


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / exp.sum()


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * (np.log(p) - np.log(q))))


def support_censoring_check() -> CheckResult:
    teacher = np.array([1.0, 0.0, 10.0])
    student = np.array([1.0, 0.0, -20.0])
    candidate = np.array([0, 1])
    local_kl = _kl(_softmax(teacher[candidate]), _softmax(student[candidate]))
    passed = local_kl < 1e-12 and int(np.argmax(teacher)) != int(np.argmax(student))
    return CheckResult(
        "support_censoring",
        bool(passed),
        {
            "candidate_kl": local_kl,
            "teacher_top1": int(np.argmax(teacher)),
            "student_top1": int(np.argmax(student)),
        },
    )


def topk_stability_check(seed: int = 7, trials: int = 500) -> CheckResult:
    rng = np.random.default_rng(seed)
    violations = 0
    checked = 0
    for _ in range(trials):
        scores = rng.normal(size=64)
        k = 8
        ordered = np.sort(scores)[::-1]
        gap = float(ordered[k - 1] - ordered[k])
        if gap <= 1e-8:
            continue
        epsilon = 0.49 * gap
        perturbation = rng.uniform(-epsilon, epsilon, size=scores.shape)
        stale = scores + perturbation
        current_set = set(np.argpartition(-scores, k - 1)[:k].tolist())
        stale_set = set(np.argpartition(-stale, k - 1)[:k].tolist())
        checked += 1
        violations += int(current_set != stale_set)
    return CheckResult(
        "topk_margin_stability",
        bool(violations == 0 and checked > 0),
        {"trials_checked": checked, "violations": violations},
    )


def small_kl_wrong_top1_check() -> CheckResult:
    epsilon = 1e-4
    teacher = np.array([0.5 + epsilon, 0.5 - epsilon])
    student = teacher[::-1].copy()
    fkl = _kl(teacher, student)
    rkl = _kl(student, teacher)
    passed = fkl < 1e-6 and rkl < 1e-6 and np.argmax(teacher) != np.argmax(student)
    return CheckResult(
        "small_kl_wrong_top1",
        bool(passed),
        {"forward_kl": fkl, "reverse_kl": rkl},
    )


def conditional_fkl_retention_check(
    seed: int = 19, trials: int = 1_000
) -> CheckResult:
    """Numerically check the candidate-local FKL retention inequalities.

    This is a regression check for Proposition 12, not empirical evidence about
    corpus retrieval or candidate freshness.
    """

    rng = np.random.default_rng(seed)
    ranking_violations = 0
    mass_violations = 0
    below_threshold = 0
    mismatches = 0

    for _ in range(trials):
        teacher = rng.dirichlet(np.ones(8))
        proposal = rng.dirichlet(np.ones(8))
        alpha = rng.uniform(0.0, 1.0)
        student = (1.0 - alpha) * teacher + alpha * proposal
        n = 3

        order = np.argsort(-teacher)
        teacher_top = set(order[:n].tolist())
        student_top = set(np.argsort(-student)[:n].tolist())
        a = float(teacher[order[n - 1]])
        b = float(teacher[order[n]])
        threshold = a * math.log(2.0 * a / (a + b)) + b * math.log(
            2.0 * b / (a + b)
        )
        fkl = _kl(teacher, student)

        teacher_mass = float(teacher[list(teacher_top)].sum())
        student_mass = float(student[list(teacher_top)].sum())
        mass_lower_bound = teacher_mass - math.sqrt(fkl / 2.0)
        mass_violations += int(student_mass + 1e-12 < mass_lower_bound)

        mismatch = teacher_top != student_top
        mismatches += int(mismatch)
        below_threshold += int(fkl < threshold)
        ranking_violations += int(fkl + 1e-12 < threshold and mismatch)

    teacher = np.array([0.4, 0.3, 0.2, 0.1])
    boundary_student = np.array([0.4, 0.25, 0.25, 0.1])
    boundary_threshold = 0.3 * math.log(1.2) + 0.2 * math.log(0.8)
    boundary_kl = _kl(teacher, boundary_student)

    close_student = np.array([0.39, 0.31, 0.19, 0.11])
    close_kl = _kl(teacher, close_student)
    pinsker_threshold = (0.3 - 0.2) ** 2 / 2.0
    close_top_retained = set(np.argsort(-close_student)[:2].tolist()) == {0, 1}

    passed = (
        ranking_violations == 0
        and mass_violations == 0
        and below_threshold > 0
        and mismatches > 0
        and math.isclose(boundary_kl, boundary_threshold, rel_tol=1e-12)
        and close_kl < pinsker_threshold
        and close_top_retained
    )
    return CheckResult(
        "conditional_fkl_topn_retention",
        bool(passed),
        {
            "trials": trials,
            "cases_below_exact_threshold": below_threshold,
            "mismatched_topn_cases": mismatches,
            "ranking_violations": ranking_violations,
            "mass_bound_violations": mass_violations,
            "sharp_boundary_kl": boundary_kl,
            "sharp_boundary_threshold": boundary_threshold,
            "pinsker_example_kl": close_kl,
            "pinsker_sufficient_threshold": pinsker_threshold,
        },
    )


def disconnected_identifiability_check() -> CheckResult:
    teacher = np.array([2.0, 1.0, -1.0, -2.0])
    shifted_student = teacher + np.array([5.0, 5.0, -7.0, -7.0])
    candidate_sets = (np.array([0, 1]), np.array([2, 3]))
    losses = [
        _kl(_softmax(teacher[candidate]), _softmax(shifted_student[candidate]))
        for candidate in candidate_sets
    ]
    global_equal = np.allclose(_softmax(teacher), _softmax(shifted_student))
    passed = max(losses) < 1e-12 and not global_equal
    return CheckResult(
        "disconnected_candidate_graph",
        bool(passed),
        {"local_kls": losses, "global_distributions_equal": bool(global_equal)},
    )


def exploration_waiting_time_check() -> CheckResult:
    corpus_size = 1_000_000
    samples_per_round = 100
    inclusion = samples_per_round / corpus_size
    expected_rounds = 1.0 / inclusion
    unseen_after_100 = (1.0 - inclusion) ** 100
    passed = math.isclose(expected_rounds, 10_000.0) and unseen_after_100 > 0.98
    return CheckResult(
        "uniform_exploration_inefficiency",
        bool(passed),
        {
            "expected_rounds_to_first_include": expected_rounds,
            "probability_unseen_after_100_rounds": unseen_after_100,
        },
    )


def run_all_checks() -> dict[str, Any]:
    checks = [
        support_censoring_check(),
        topk_stability_check(),
        small_kl_wrong_top1_check(),
        conditional_fkl_retention_check(),
        disconnected_identifiability_check(),
        exploration_waiting_time_check(),
    ]
    return {
        "passed": all(check.passed for check in checks),
        "checks": [asdict(check) for check in checks],
    }
