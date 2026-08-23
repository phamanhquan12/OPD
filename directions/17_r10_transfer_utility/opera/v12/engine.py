"""Shared retrieve / teacher-score / virtual-ρ machinery. No qrels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from opera.v12.config import V12Config
from opera.v12.data import CorpusTexts
from opera.v12.index import FrozenIndex
from opera.v12.routability import (
    FrozenSlate,
    boundary_utility,
    csr_weights,
    freeze_slate,
    local_absorption_alpha,
    reverse_kl,
    rho_cross,
    score_margin,
    softmax_entropy,
)
from opera.v12.student import QueryEncoder
from opera.v12.teacher_cache import CachedReranker
from opera.v12.virtual_optim import (
    apply_params_,
    functional_step_from_live,
    restore_params_,
)


@dataclass
class SlatePack:
    slate: FrozenSlate
    doc_emb: torch.Tensor  # (B, K, D) float32, detached, device of student


def retrieve_rows(student: QueryEncoder, index: FrozenIndex, qtexts: list[str], k: int):
    q = student.encode_queries_eval(qtexts)
    scores, rows = index.search(q, k)
    return q, scores, rows


def pack_slates(
    cfg: V12Config,
    student: QueryEncoder,
    index: FrozenIndex,
    corpus: CorpusTexts,
    teacher: CachedReranker,
    qids: list[str],
    qtexts: list[str],
) -> SlatePack:
    q_eval, scores_np, rows = retrieve_rows(student, index, qtexts, cfg.k)
    doc_ids = [[index.ids[int(j)] for j in r] for r in rows]
    doc_texts = corpus.gather(rows)
    t_np = teacher.score_slates(qids, qtexts, doc_ids, doc_texts)
    device = q_eval.device
    teacher_logits = torch.from_numpy(t_np).to(device)
    doc_emb = index.doc_emb(rows).to(device)
    student_scores = torch.einsum("bd,bkd->bk", q_eval.to(device), doc_emb)
    slate = freeze_slate(
        qids, qtexts, rows, doc_ids, teacher_logits, student_scores, cfg.n,
    )
    return SlatePack(slate=slate, doc_emb=doc_emb.detach())


def eval_scores(student: QueryEncoder, pack: SlatePack) -> torch.Tensor:
    q = student.encode_queries_eval(pack.slate.qtexts)
    return torch.einsum("bd,bkd->bk", q, pack.doc_emb.to(q.device))


def train_scores(student: QueryEncoder, pack: SlatePack) -> torch.Tensor:
    q = student.encode_queries_train(pack.slate.qtexts)
    return torch.einsum("bd,bkd->bk", q, pack.doc_emb.detach().to(q.device))


def opd_loss(scores: torch.Tensor, pack: SlatePack, tau_s: float, tau_t: float) -> torch.Tensor:
    return reverse_kl(scores, pack.slate.teacher_logits.to(scores.device), tau_s, tau_t).mean()


def opd_loss_per_query(scores: torch.Tensor, pack: SlatePack, tau_s: float, tau_t: float) -> torch.Tensor:
    return reverse_kl(scores, pack.slate.teacher_logits.to(scores.device), tau_s, tau_t)


def slate_diagnostics(pack: SlatePack, tau_s: float, tau_t: float) -> dict:
    s = pack.slate.student_scores0
    t = pack.slate.teacher_logits
    kl = reverse_kl(s, t, tau_s, tau_t)
    return {
        "kl_mean": float(kl.mean().item()),
        "h_teacher": float(softmax_entropy(t, tau_t).mean().item()),
        "h_student": float(softmax_entropy(s, tau_s).mean().item()),
        "margin_teacher": float(score_margin(t, 10).mean().item()),
        "margin_student": float(score_margin(s, 10).mean().item()),
        "n_inversions_mean": float(np.mean([len(p) for p in pack.slate.inversions])),
        "empty_inv_frac": pack.slate.empty_inv_frac,
    }


def virtual_branch(
    cfg: V12Config,
    student: QueryEncoder,
    opt: torch.optim.Optimizer,
    source: SlatePack,
    probe: SlatePack,
    tau_s: float,
    tau_t: float,
) -> dict:
    """Virtual AdamW on L_OPD(source); measure Δu on probe. Restores live params."""
    params = student.trainable_parameters()
    u0 = boundary_utility(probe.slate.student_scores0.to(params[0].device),
                          probe.slate.inversions, cfg.tau_r)
    u0_src = boundary_utility(source.slate.student_scores0.to(params[0].device),
                              source.slate.inversions, cfg.tau_r)
    l0 = float(opd_loss(eval_scores(student, source), source, tau_s, tau_t).item())

    opt.zero_grad(set_to_none=True)
    loss = opd_loss(train_scores(student, source), source, tau_s, tau_t)
    loss.backward()
    # Unused modules (e.g. ST extras not in the query encode graph) may have
    # requires_grad=True but grad=None; treat as zero so virtual AdamW matches
    # a real step over the full trainable parameter list.
    raw = [
        p.grad.detach() if p.grad is not None else torch.zeros_like(p.data)
        for p in params
    ]
    grad_norm = float(torch.norm(torch.stack([g.float().norm() for g in raw])).item())
    # Stash zeros onto .grad so functional_step_from_live sees a complete list.
    for p, g in zip(params, raw):
        if p.grad is None:
            p.grad = g
    virtual_params = functional_step_from_live(params, opt, clip_norm=cfg.grad_clip)
    update_sq = 0.0
    for p, v in zip(params, virtual_params):
        update_sq += float((v - p.data).float().pow(2).sum().item())
    update_norm = update_sq ** 0.5

    backup = apply_params_(params, virtual_params)
    try:
        s_src = eval_scores(student, source)
        s_prb = eval_scores(student, probe)
        l1 = float(opd_loss(s_src, source, tau_s, tau_t).item())
        u1 = boundary_utility(s_prb, probe.slate.inversions, cfg.tau_r)
        u1_src = boundary_utility(s_src, source.slate.inversions, cfg.tau_r)
        rho = rho_cross(u1, u0)
        alpha = local_absorption_alpha(u1_src, u0_src)
        delta_l = l0 - l1
    finally:
        restore_params_(params, backup)
        opt.zero_grad(set_to_none=True)

    return {
        "loss0": l0,
        "loss1": l1,
        "delta_l_local": delta_l,
        "rho_probe": rho,
        "alpha_source": alpha,
        "grad_norm": grad_norm,
        "update_norm": update_norm,
        "empty_inv_frac_probe": probe.slate.empty_inv_frac,
        "empty_inv_frac_source": source.slate.empty_inv_frac,
        "scores_after_probe": None,
    }


def choose_weights(arm: str, rho_ab: float, rho_ba: float, alpha_a: float, alpha_b: float,
                   tau_rho: float, rng: np.random.Generator) -> tuple[float, float, dict]:
    if arm in ("csr", "csr_veto"):
        w_a, w_b = csr_weights(rho_ab, rho_ba, tau_rho)
        extra = {"g_veto": int(max(rho_ab, rho_ba) > 0)} if arm == "csr_veto" else {}
        return w_a, w_b, extra
    if arm == "local_abs":
        w_a, w_b = csr_weights(alpha_a, alpha_b, tau_rho)
        return w_a, w_b, {}
    if arm == "permuted":
        pair = rng.permutation([rho_ab, rho_ba])
        w_a, w_b = csr_weights(float(pair[0]), float(pair[1]), tau_rho)
        return w_a, w_b, {"rho_ab_perm": float(pair[0]), "rho_ba_perm": float(pair[1])}
    if arm in ("vanilla", "static", "init"):
        return 0.5, 0.5, {}
    raise ValueError(arm)
