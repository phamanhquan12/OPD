"""Spectral statistics of correction fields ΔZ ∈ R^{B×d}.

Low output-space rank measures shared geometric structure; it does NOT
prove neural parameter-space realizability.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch

from opera.v13.config import SPECTRUM_RANKS


def singular_spectrum(delta: torch.Tensor) -> torch.Tensor:
    """σ_j of ΔZ, descending."""
    return torch.linalg.svdvals(delta.float())


def energy_fractions(sigma: torch.Tensor, ranks: Iterable[int] = SPECTRUM_RANKS) -> dict[str, float]:
    s2 = sigma * sigma
    tot = float(s2.sum().item())
    if tot <= 0:
        return {f"E{r}": float("nan") for r in ranks}
    out = {}
    for r in ranks:
        out[f"E{r}"] = float(s2[: min(r, s2.numel())].sum().item() / tot)
    return out


def effective_rank(sigma: torch.Tensor) -> float:
    """r_eff = exp(-Σ p_j log p_j), p_j = σ_j^2 / Σ σ_k^2."""
    s2 = (sigma * sigma).clamp_min(0.0)
    tot = float(s2.sum().item())
    if tot <= 0:
        return float("nan")
    p = (s2 / tot).cpu().numpy()
    ent = 0.0
    for pj in p:
        if pj > 0:
            ent -= float(pj) * math.log(float(pj))
    return float(math.exp(ent))


def spectrum_report(delta: torch.Tensor, ranks: Iterable[int] = SPECTRUM_RANKS) -> dict:
    sigma = singular_spectrum(delta)
    e = energy_fractions(sigma, ranks)
    fro = float(delta.float().norm().item())
    nuc = float(sigma.sum().item())
    mean_disp = float(delta.float().norm(dim=-1).mean().item())
    return {
        "fro_norm": fro,
        "nuclear_norm": nuc,
        "effective_rank": effective_rank(sigma),
        "mean_independent_displacement": mean_disp,
        "n_singular": int(sigma.numel()),
        **e,
        "claim_boundary": (
            "Low output-space rank does not prove neural parameter-space realizability; "
            "it is a tractable measure of shared geometric structure."
        ),
    }
