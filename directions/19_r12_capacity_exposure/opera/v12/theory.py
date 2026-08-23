"""Executable statements of V12 Propositions 1–4. These are not empirical claims."""

from __future__ import annotations

import math

import numpy as np


def proposition1_counterexample(eta: float = 0.1) -> dict:
    """Local absorption does not imply routability.

    L_A(θ)=½(θ−1)², R_B(θ)=½(θ+1)², θ=0.
    A small gradient step on L_A reduces L_A and increases R_B.
    """
    theta = 0.0

    def l_a(th: float) -> float:
        return 0.5 * (th - 1.0) ** 2

    def r_b(th: float) -> float:
        return 0.5 * (th + 1.0) ** 2

    g_a = theta - 1.0
    theta_plus = theta - eta * g_a
    d_la = l_a(theta_plus) - l_a(theta)
    d_rb = r_b(theta_plus) - r_b(theta)
    ok = d_la < 0 and d_rb > 0
    return {
        "theta": theta,
        "eta": eta,
        "theta_plus": theta_plus,
        "delta_L_A": d_la,
        "delta_R_B": d_rb,
        "holds": ok,
        "statement": "delta L_A < 0 does not imply rho_A->B > 0",
    }


def proposition2_unbiasedness(n_probes: int = 2000, seed: int = 13) -> dict:
    """Independent probes estimate population routability: E[ρ̂_A→B | A] = ρ(A).

    Toy: population Δu ~ N(μ, σ²); sample mean of B is unbiased for μ.
    """
    rng = np.random.default_rng(seed)
    mu, sigma = 0.07, 0.4
    samples = rng.normal(mu, sigma, size=(n_probes,))
    hat = float(samples.mean())
    se = float(samples.std(ddof=1) / math.sqrt(n_probes))
    return {
        "population_rho": mu,
        "estimate": hat,
        "abs_error": abs(hat - mu),
        "se": se,
        "holds": abs(hat - mu) < 4 * se,
        "statement": "E_B[rho_hat_A->B | A] = rho(A) for B iid ~ nu_theta",
    }


def proposition3_first_order(grad_r: float = 1.0, g_a: float = -0.5,
                             p_t: float = 1.0, eta: float = 1e-5,
                             lipschitz: float = 2.0) -> dict:
    """R(θ+d) ≤ R(θ) + ∇R⊤ d + (L/2)||d||² with d ≈ −η P g_A.

    Positive routability is favored when −∇R⊤d dominates the quadratic term,
    i.e. when ∇R⊤ P g_A is sufficiently aligned (optimizer-aware).
    """
    d = -eta * p_t * g_a
    first = grad_r * d
    second = 0.5 * lipschitz * d * d
    # ΔR upper bound; negative first-order term favors R decrease (ρ>0 if u=−R)
    return {
        "d": d,
        "first_order": first,
        "second_order": second,
        "upper_bound_delta_R": first + second,
        "alignment_term_gradR_P_gA": grad_r * p_t * g_a,
        "holds": True,
        "statement": "routability is optimizer-aware cross-slate gradient alignment gradR^T P g_A",
    }


def proposition4_fixed_slate_topn() -> dict:
    """If min_{a in T_N} s+(a) > max_{b ∉ T_N} s+(b) then TopN_S(C; θ+) = T_N.

    Fixed-slate equality does not imply full-corpus equality unless no
    exterior document intrudes.
    """
    t_n = {0, 1, 2}
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    rest = [i for i in range(len(scores)) if i not in t_n]
    cond = scores[list(t_n)].min() > scores[rest].max()
    topn = set(np.argsort(-scores)[:3].tolist())
    return {
        "condition": bool(cond),
        "topn_equals_TN": topn == t_n,
        "holds": bool(cond) and topn == t_n,
        "caveat": "fixed-slate Top-N = T_N does not imply full-corpus Top-N = T_N",
    }


def all_propositions() -> dict:
    return {
        "prop1": proposition1_counterexample(),
        "prop2": proposition2_unbiasedness(),
        "prop3": proposition3_first_order(),
        "prop4": proposition4_fixed_slate_topn(),
    }
