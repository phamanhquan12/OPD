"""Independent and joint teacher-correction matrices in query embedding space."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from opera.v13.cone import RankingRegion, ranking_residual
from opera.v13.solver import solve_independent, solve_sct


@dataclass
class CorrectionField:
    """ΔZ in R^{B×d}: one row δ_i per query."""

    delta: torch.Tensor  # (B, D)
    z: torch.Tensor  # (B, D) original query embeddings
    kind: str  # "independent" | "sct" | "svd"
    ranking_residual_before: float
    ranking_residual_after: float
    fro_norm: float
    nuclear_norm: float


def field_stats(delta: torch.Tensor) -> tuple[float, float]:
    # nuclear via SVD of B×d
    s = torch.linalg.svdvals(delta.float())
    return float(delta.float().norm().item()), float(s.sum().item())


def make_independent_field(
    z: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
    max_iters: int = 200,
    tol: float = 1e-6,
    lr: float = 1.0,
) -> CorrectionField:
    before = float(ranking_residual(z, regions, gamma).item())
    delta = solve_independent(z, regions, gamma, lambda_h, max_iters, tol, lr)
    after = float(ranking_residual(z + delta, regions, gamma).item())
    fro, nuc = field_stats(delta)
    return CorrectionField(
        delta=delta, z=z, kind="independent",
        ranking_residual_before=before, ranking_residual_after=after,
        fro_norm=fro, nuclear_norm=nuc,
    )


def make_sct_field(
    z: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
    lambda_h: float,
    lambda_star: float,
    max_iters: int = 200,
    tol: float = 1e-6,
    lr: float = 1.0,
) -> CorrectionField:
    before = float(ranking_residual(z, regions, gamma).item())
    delta = solve_sct(z, regions, gamma, lambda_h, lambda_star, max_iters, tol, lr)
    after = float(ranking_residual(z + delta, regions, gamma).item())
    fro, nuc = field_stats(delta)
    return CorrectionField(
        delta=delta, z=z, kind="sct",
        ranking_residual_before=before, ranking_residual_after=after,
        fro_norm=fro, nuclear_norm=nuc,
    )


def make_posthoc_svd_field(
    independent: CorrectionField,
    rank: int,
) -> CorrectionField:
    """Truncate SVD of independent ΔZ — post-hoc low-rank baseline."""
    delta = independent.delta
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    r = min(rank, s.numel())
    truncated = (u[:, :r] * s[:r]) @ vh[:r, :]
    truncated = truncated.to(dtype=delta.dtype)
    # residual vs original z, same regions not stored here — caller recomputes if needed
    fro, nuc = field_stats(truncated)
    return CorrectionField(
        delta=truncated, z=independent.z, kind=f"svd_r{r}",
        ranking_residual_before=independent.ranking_residual_before,
        ranking_residual_after=float("nan"),  # filled by caller with regions
        fro_norm=fro, nuclear_norm=nuc,
    )


def detached_normalized_targets(z: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """z̃_i = sg[ normalize(z_i + δ_i*) ]."""
    with torch.no_grad():
        t = z + delta
        t = torch.nn.functional.normalize(t, p=2, dim=-1)
    return t.detach()
