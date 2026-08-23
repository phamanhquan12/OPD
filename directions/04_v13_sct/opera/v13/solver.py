"""Proximal-gradient solvers for independent and joint SCT corrections.

Objective (joint):
  J(ΔZ) = 1/2 ||ΔZ||_F^2 + λ_* ||ΔZ||_* + λ_h Σ_i Σ_{(a,b)} [γ - h^T (z_i+δ_i)]_+^2

Independent: λ_*=0, row-separable. Unique solution under strong convexity of F.
No CVXPY — PyTorch only.
"""

from __future__ import annotations

import torch

from opera.v13.cone import RankingRegion


def _hinge_grad_delta(
    z: torch.Tensor,
    delta: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
) -> torch.Tensor:
    """∇_δ of λ_h * mean_over_active_queries mean_pairs hinge^2."""
    b, d = delta.shape
    g = torch.zeros_like(delta)
    n_active = 0
    for i, reg in enumerate(regions):
        if reg.n_pairs == 0:
            continue
        n_active += 1
        m = reg.normals @ (z[i] + delta[i])  # (M,)
        hinge = torch.clamp(gamma - m, min=0.0)
        # d/dδ hinge^2 = 2 hinge * (-normal) for active
        # mean over pairs
        coeff = (2.0 * hinge / reg.n_pairs).unsqueeze(-1)  # (M,1)
        g[i] = g[i] - (coeff * reg.normals).sum(0)
    if n_active == 0:
        return g
    return lambda_h * g / n_active


def _smooth_grad(
    z: torch.Tensor,
    delta: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
) -> torch.Tensor:
    # ∇ (1/2 ||ΔZ||_F^2 + λ_h L_rank) = ΔZ + hinge_grad
    return delta + _hinge_grad_delta(z, delta, regions, gamma, lambda_h)


def _svt(y: torch.Tensor, thresh: float) -> torch.Tensor:
    """Singular-value soft-thresholding."""
    if thresh <= 0:
        return y
    u, s, vh = torch.linalg.svd(y.float(), full_matrices=False)
    s2 = torch.clamp(s - thresh, min=0.0)
    out = (u * s2) @ vh
    return out.to(dtype=y.dtype)


def objective(
    z: torch.Tensor,
    delta: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
    lambda_star: float,
) -> float:
    fro = 0.5 * float((delta.float() ** 2).sum().item())
    nuc = float(torch.linalg.svdvals(delta.float()).sum().item()) * lambda_star
    # hinge
    hinge_sum = 0.0
    n_active = 0
    for i, reg in enumerate(regions):
        if reg.n_pairs == 0:
            continue
        n_active += 1
        m = reg.normals @ (z[i] + delta[i])
        hinge = torch.clamp(gamma - m, min=0.0)
        hinge_sum += float((hinge * hinge).mean().item())
    hing = lambda_h * (hinge_sum / max(n_active, 1))
    return fro + nuc + hing


def solve_independent(
    z: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
    max_iters: int = 200,
    tol: float = 1e-6,
    lr: float = 1.0,
) -> torch.Tensor:
    """Row-wise proximal gradient with λ_*=0 (identity prox)."""
    delta = torch.zeros_like(z)
    prev = float("inf")
    for _ in range(max_iters):
        g = _smooth_grad(z, delta, regions, gamma, lambda_h)
        delta = delta - lr * g
        # λ_*=0 → no SVT; F includes 1/2||δ||^2 so gradient step is fine
        j = objective(z, delta, regions, gamma, lambda_h, lambda_star=0.0)
        if abs(prev - j) < tol * max(1.0, abs(prev)):
            break
        prev = j
    return delta.detach()


def solve_sct(
    z: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
    lambda_star: float,
    max_iters: int = 200,
    tol: float = 1e-6,
    lr: float = 1.0,
) -> torch.Tensor:
    """Proximal gradient: Y = Δ - η∇F; Δ ← SVT_{η λ_*}(Y)."""
    delta = torch.zeros_like(z)
    prev = float("inf")
    for _ in range(max_iters):
        g = _smooth_grad(z, delta, regions, gamma, lambda_h)
        y = delta - lr * g
        delta = _svt(y, thresh=lr * lambda_star)
        j = objective(z, delta, regions, gamma, lambda_h, lambda_star)
        if abs(prev - j) < tol * max(1.0, abs(prev)):
            break
        if j > prev + 1e-5:
            # backtrack lightly
            lr *= 0.5
        prev = j
    return delta.detach()
