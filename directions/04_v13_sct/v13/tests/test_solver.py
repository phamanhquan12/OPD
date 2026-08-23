"""Solver unit tests T1–T4. Run via: python -m opera.v13 test-solver"""

from __future__ import annotations

import torch

from opera.v13.cone import RankingRegion
from opera.v13.solver import objective, solve_independent, solve_sct


def _synthetic(B=8, d=16, M=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, d, generator=g)
    z = torch.nn.functional.normalize(z, dim=-1)
    regions = []
    for i in range(B):
        normals = torch.randn(M, d, generator=g)
        normals = torch.nn.functional.normalize(normals, dim=-1)
        regions.append(RankingRegion(normals=normals, n_pairs=M))
    return z, regions


def test_t1_lambda_star_zero_matches_independent():
    z, regions = _synthetic()
    gamma, lh = 0.05, 1.0
    d_ind = solve_independent(z, regions, gamma, lh, max_iters=300, tol=1e-8, lr=0.5)
    d_sct = solve_sct(z, regions, gamma, lh, lambda_star=0.0, max_iters=300, tol=1e-8, lr=0.5)
    err = (d_ind - d_sct).abs().max().item()
    assert err < 1e-3, f"T1 fail max_abs={err}"
    print(f"[v13-test] T1 lambda_star=0 vs independent max_abs={err:.3e} PASS", flush=True)


def test_t2_objective_monotone():
    z, regions = _synthetic()
    gamma, lh, ls = 0.05, 1.0, 0.1
    delta = torch.zeros_like(z)
    prev = objective(z, delta, regions, gamma, lh, ls)
    # one prox step manually
    from opera.v13.solver import _smooth_grad, _svt
    lr = 0.5
    for _ in range(20):
        g = _smooth_grad(z, delta, regions, gamma, lh)
        y = delta - lr * g
        delta = _svt(y, thresh=lr * ls)
        j = objective(z, delta, regions, gamma, lh, ls)
        # allow tiny numerical upticks
        assert j <= prev + 1e-4, f"T2 fail J rose {prev} -> {j}"
        prev = j
    print("[v13-test] T2 objective monotone PASS", flush=True)


def test_t3_deterministic():
    z, regions = _synthetic(seed=7)
    kwargs = dict(gamma=0.05, lambda_h=1.0, lambda_star=0.2, max_iters=100, tol=1e-8, lr=0.5)
    a = solve_sct(z, regions, **kwargs)
    b = solve_sct(z, regions, **kwargs)
    err = (a - b).abs().max().item()
    assert err == 0.0, f"T3 fail max_abs={err}"
    print(f"[v13-test] T3 deterministic max_abs={err:.3e} PASS", flush=True)


def test_t4_lambda_h_reduces_residual():
    z, regions = _synthetic()
    gamma = 0.1
    d_lo = solve_independent(z, regions, gamma, lambda_h=0.01, max_iters=200, lr=0.5)
    d_hi = solve_independent(z, regions, gamma, lambda_h=10.0, max_iters=200, lr=0.5)
    from opera.v13.cone import ranking_residual
    r_lo = float(ranking_residual(z + d_lo, regions, gamma).item())
    r_hi = float(ranking_residual(z + d_hi, regions, gamma).item())
    assert r_hi <= r_lo + 1e-5, f"T4 fail residual lo={r_lo} hi={r_hi}"
    print(f"[v13-test] T4 lambda_h residual {r_lo:.4f}->{r_hi:.4f} PASS", flush=True)


def run_all():
    test_t1_lambda_star_zero_matches_independent()
    test_t2_objective_monotone()
    test_t3_deterministic()
    test_t4_lambda_h_reduces_residual()
    print("[v13] test-solver ALL PASS", flush=True)


if __name__ == "__main__":
    run_all()
