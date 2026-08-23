"""Slate losses for the free-query audit. Reverse KL is the OPD objective.

Forward KL and centered score regression are diagnostic controls, not methods.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from opera.v12.routability import reverse_kl


def forward_kl(
    student_scores: torch.Tensor,
    teacher_logits: torch.Tensor,
    tau_s: float,
    tau_t: float,
) -> torch.Tensor:
    """KL(p_T || p_S) per query. Control only."""
    log_ps = F.log_softmax(student_scores / tau_s, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau_t, dim=-1)
    return (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)


def centered_score_mse(student_scores: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Per-query |s̃ − α t̃|^2 with α the closed-form LS scale (detached). Control only."""
    sc = student_scores - student_scores.mean(dim=-1, keepdim=True)
    tc = teacher_logits - teacher_logits.mean(dim=-1, keepdim=True)
    den = (tc * tc).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    alpha = (sc * tc).sum(dim=-1, keepdim=True) / den
    return ((sc - alpha.detach() * tc) ** 2).mean(dim=-1)


def loss_mean(
    name: str,
    student_scores: torch.Tensor,
    teacher_logits: torch.Tensor,
    tau_s: float,
    tau_t: float,
) -> torch.Tensor:
    if name == "reverse_kl":
        return reverse_kl(student_scores, teacher_logits, tau_s, tau_t).mean()
    if name == "forward_kl":
        return forward_kl(student_scores, teacher_logits, tau_s, tau_t).mean()
    if name == "centered_mse":
        return centered_score_mse(student_scores, teacher_logits).mean()
    raise ValueError(name)
