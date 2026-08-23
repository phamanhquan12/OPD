"""Teacher ranking regions (half-space stacks) on current-student support.

No qrels. Pairs are teacher Top-N vs remainder of the K-slate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RankingRegion:
    """Per-query half-space stack D z >= gamma * 1, with D rows = (v_a - v_b)."""

    # (M_i, D) stacked preference normals; M_i may be 0
    normals: torch.Tensor
    # (M_i,) pair metadata optional; unused by solver
    n_pairs: int


def teacher_topn_vs_rest_pairs(
    teacher_logits: torch.Tensor,
    n: int,
) -> list[list[tuple[int, int]]]:
    """P_i = {(a,b): a in teacher Top-n, b in slate \\ Top-n}. Indices into K."""
    t = teacher_logits.detach()
    bsz, k = t.shape
    n = min(n, k)
    _, t_idx = torch.topk(t, n, dim=-1)
    out: list[list[tuple[int, int]]] = []
    for i in range(bsz):
        top = set(t_idx[i].tolist())
        rest = [j for j in range(k) if j not in top]
        pairs = [(a, b) for a in top for b in rest]
        out.append(pairs)
    return out


def build_regions(
    doc_emb: torch.Tensor,
    teacher_logits: torch.Tensor,
    n: int,
) -> list[RankingRegion]:
    """doc_emb: (B, K, D), teacher_logits: (B, K)."""
    pairs_all = teacher_topn_vs_rest_pairs(teacher_logits, n)
    regions: list[RankingRegion] = []
    for i, pairs in enumerate(pairs_all):
        if not pairs:
            d = doc_emb.shape[-1]
            regions.append(RankingRegion(
                normals=doc_emb.new_zeros((0, d)), n_pairs=0,
            ))
            continue
        rows = []
        for a, b in pairs:
            rows.append(doc_emb[i, a] - doc_emb[i, b])
        normals = torch.stack(rows, 0)
        regions.append(RankingRegion(normals=normals, n_pairs=len(pairs)))
    return regions


def ranking_residual(
    z: torch.Tensor,
    regions: list[RankingRegion],
    gamma: float,
) -> torch.Tensor:
    """Mean squared hinge residual over queries with ≥1 pair. z: (B, D)."""
    losses = []
    for i, reg in enumerate(regions):
        if reg.n_pairs == 0:
            continue
        # (M,) margins of (z)
        m = reg.normals @ z[i]
        hinge = torch.clamp(gamma - m, min=0.0)
        losses.append((hinge * hinge).mean())
    if not losses:
        return z.new_zeros(())
    return torch.stack(losses).mean()
