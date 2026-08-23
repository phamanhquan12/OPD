"""On-policy reverse-KL, teacher/student Top-N inversions, bounded utility, CSR weights.

No qrels enter any function in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


def reverse_kl(student_scores: torch.Tensor, teacher_logits: torch.Tensor,
               tau_s: float, tau_t: float) -> torch.Tensor:
    """KL(p_S || p_T) per query, then mean. scores/logits: (B, K)."""
    log_ps = F.log_softmax(student_scores / tau_s, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau_t, dim=-1)
    return (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)


def softmax_entropy(logits: torch.Tensor, tau: float) -> torch.Tensor:
    log_p = F.log_softmax(logits / tau, dim=-1)
    return -(log_p.exp() * log_p).sum(dim=-1)


def score_margin(scores: torch.Tensor, n: int) -> torch.Tensor:
    """Teacher/student Top-N vs rest: min(top-N) - max(rest). (B,)"""
    k = scores.shape[-1]
    n = int(min(max(n, 0), k))
    if n <= 0 or n >= k:
        return torch.zeros(scores.shape[0], device=scores.device, dtype=scores.dtype)
    top, _ = torch.topk(scores, n, dim=-1)
    bot, _ = torch.topk(scores, k - n, dim=-1, largest=False)
    return top.min(dim=-1).values - bot.max(dim=-1).values


@dataclass
class FrozenSlate:
    qids: list[str]
    qtexts: list[str]
    doc_rows: np.ndarray
    doc_ids: list[list[str]]
    teacher_logits: torch.Tensor
    student_scores0: torch.Tensor
    inversions: list[list[tuple[int, int]]] = field(default_factory=list)
    empty_inv_frac: float = 0.0


def ranking_inversions(teacher_logits: torch.Tensor, student_scores: torch.Tensor,
                       n: int) -> list[list[tuple[int, int]]]:
    """I_N(q) = {(a,b): a in T_N\\S_N, b in S_N\\T_N, t_a > t_b}. Indices into the K slate."""
    t = teacher_logits.detach()
    s = student_scores.detach()
    _, t_idx = torch.topk(t, n, dim=-1)
    _, s_idx = torch.topk(s, n, dim=-1)
    out: list[list[tuple[int, int]]] = []
    b, k = t.shape
    for i in range(b):
        t_set = set(t_idx[i].tolist())
        s_set = set(s_idx[i].tolist())
        a_list = [a for a in t_set - s_set]
        b_list = [bb for bb in s_set - t_set]
        pairs = []
        for a in a_list:
            for bb in b_list:
                if float(t[i, a]) > float(t[i, bb]):
                    pairs.append((int(a), int(bb)))
        out.append(pairs)
    return out


def freeze_slate(
    qids: list[str],
    qtexts: list[str],
    doc_rows: np.ndarray,
    doc_ids: list[list[str]],
    teacher_logits: torch.Tensor,
    student_scores: torch.Tensor,
    n: int,
) -> FrozenSlate:
    inv = ranking_inversions(teacher_logits, student_scores, n)
    empty = sum(1 for p in inv if not p) / max(len(inv), 1)
    return FrozenSlate(
        qids=list(qids),
        qtexts=list(qtexts),
        doc_rows=np.array(doc_rows, copy=True),
        doc_ids=[list(x) for x in doc_ids],
        teacher_logits=teacher_logits.detach(),
        student_scores0=student_scores.detach(),
        inversions=inv,
        empty_inv_frac=float(empty),
    )


def boundary_utility(student_scores: torch.Tensor,
                     inversions: list[list[tuple[int, int]]],
                     tau_r: float) -> torch.Tensor:
    """u in (0,1) per query. Queries with empty I_N get NaN (excluded from ρ)."""
    b = student_scores.shape[0]
    u = student_scores.new_full((b,), float("nan"))
    for i, pairs in enumerate(inversions):
        if not pairs:
            continue
        diffs = []
        for a, bb in pairs:
            diffs.append((student_scores[i, a] - student_scores[i, bb]) / tau_r)
        u[i] = torch.stack(diffs).sigmoid().mean()
    return u


def mean_finite(x: torch.Tensor) -> torch.Tensor | None:
    m = torch.isfinite(x)
    if not bool(m.any()):
        return None
    return x[m].mean()


def rho_cross(u_after: torch.Tensor, u_before: torch.Tensor) -> float:
    """Mean Δu over queries with a non-empty inversion set."""
    d = u_after - u_before
    m = torch.isfinite(d)
    if not bool(m.any()):
        return float("nan")
    return float(d[m].mean().item())


def csr_weights(rho_ab: float, rho_ba: float, tau_rho: float) -> tuple[float, float]:
    """Softmax over {ρ_A→B, ρ_B→A}. Equal ρ => 0.5/0.5. NaN => 0.5/0.5."""
    if not (np.isfinite(rho_ab) and np.isfinite(rho_ba)):
        return 0.5, 0.5
    a = math_exp(rho_ab / tau_rho)
    b = math_exp(rho_ba / tau_rho)
    z = a + b
    w_a = a / z
    return float(w_a), float(1.0 - w_a)


def math_exp(x: float) -> float:
    return float(np.exp(np.clip(x, -50.0, 50.0)))


def pair_corrections(
    scores_before: torch.Tensor,
    scores_after: torch.Tensor,
    inversions: list[list[tuple[int, int]]],
) -> np.ndarray:
    """Count of I_N pairs that flip from s(a)<=s(b) to s(a)>s(b)."""
    out = np.zeros(len(inversions), dtype=np.int64)
    for i, pairs in enumerate(inversions):
        n = 0
        for a, bb in pairs:
            before = float(scores_before[i, a] - scores_before[i, bb])
            after = float(scores_after[i, a] - scores_after[i, bb])
            if before <= 0 and after > 0:
                n += 1
        out[i] = n
    return out


def reverse_crossings(
    scores_before: torch.Tensor,
    scores_after: torch.Tensor,
    inversions: list[list[tuple[int, int]]],
) -> np.ndarray:
    """Pairs that were teacher-consistent and become inconsistent."""
    out = np.zeros(len(inversions), dtype=np.int64)
    for i, pairs in enumerate(inversions):
        n = 0
        for a, bb in pairs:
            before = float(scores_before[i, a] - scores_before[i, bb])
            after = float(scores_after[i, a] - scores_after[i, bb])
            if before > 0 and after <= 0:
                n += 1
        out[i] = n
    return out


def prop4_resolved(student_scores: torch.Tensor, teacher_logits: torch.Tensor, n: int) -> np.ndarray:
    """1 iff min_{a in T_N} s(a) > max_{b not in T_N} s(b) on the fixed slate."""
    _, t_idx = torch.topk(teacher_logits.detach(), n, dim=-1)
    b, k = student_scores.shape
    out = np.zeros(b, dtype=np.int64)
    for i in range(b):
        tset = set(t_idx[i].tolist())
        rest = [j for j in range(k) if j not in tset]
        if not rest:
            out[i] = 1
            continue
        mn = min(float(student_scores[i, a]) for a in tset)
        mx = max(float(student_scores[i, j]) for j in rest)
        out[i] = int(mn > mx)
    return out


def local_absorption_alpha(u_after: torch.Tensor, u_before: torch.Tensor) -> float:
    """Source-slate utility improvement; NaN-safe mean."""
    return rho_cross(u_after, u_before)
