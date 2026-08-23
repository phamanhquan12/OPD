"""Functional map, OPD update, and source-null decomposition for V15-A.

f_A(θ) = C_K s_θ(A, C_A)  (centered Top-K scores)
Δ_A = G_A p_OPD
p_eff = G_A^T (G_A G_A^T + λI)^{-1} Δ_A
p_null = p_OPD - p_eff
η_null = ||p_null||^2 / ||p_OPD||^2
h_null = first-order change in probe boundary utility along p_null
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from opera.v12.engine import SlatePack, opd_loss, train_scores
from opera.v12.student import QueryEncoder
from opera.v12.virtual_optim import functional_step_from_live


def _params(student: QueryEncoder) -> list[torch.nn.Parameter]:
    return [p for p in student.model.parameters() if p.requires_grad]


def flat_from_params(params: list[torch.nn.Parameter]) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


def add_flat_(params: list[torch.nn.Parameter], v: torch.Tensor, alpha: float = 1.0) -> None:
    i = 0
    for p in params:
        n = p.numel()
        p.data.add_(v[i:i + n].view_as(p), alpha=alpha)
        i += n


def scores_eval_grad(student: QueryEncoder, pack: SlatePack) -> torch.Tensor:
    """Dropout-off scores with autograd enabled (doc emb detached)."""
    q = encode_eval_grad(student, pack.slate.qtexts)
    return torch.einsum("bd,bkd->bk", q, pack.doc_emb.detach().to(q.device))


def centered_scores(student: QueryEncoder, pack: SlatePack) -> torch.Tensor:
    s = scores_eval_grad(student, pack)
    return s - s.mean(dim=-1, keepdim=True)


def encode_eval_grad(student: QueryEncoder, texts: list[str]) -> torch.Tensor:
    student.model.eval()
    feats = student.tokenize(student.prefixed(texts, "query"))
    out = student.model(feats)["sentence_embedding"]
    return F.normalize(out.float(), p=2, dim=-1)


def opd_update_flat(
    student: QueryEncoder,
    opt: torch.optim.Optimizer,
    source: SlatePack,
    tau_s: float,
    tau_t: float,
    grad_clip: float,
) -> torch.Tensor:
    """Flat p_OPD = θ^+_AdamW - θ from one OPD step on source (params restored)."""
    params = _params(student)
    opt.zero_grad(set_to_none=True)
    loss = opd_loss(train_scores(student, source), source, tau_s, tau_t)
    loss.backward()
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
    virtual = functional_step_from_live(params, opt, clip_norm=grad_clip)
    chunks = [(v - p.data).detach().reshape(-1) for p, v in zip(params, virtual)]
    opt.zero_grad(set_to_none=True)
    return torch.cat(chunks)


def _jvp_centered_scores(
    student: QueryEncoder,
    pack: SlatePack,
    v_flat: torch.Tensor,
    fd_eps: float = 1e-3,
) -> torch.Tensor:
    params = _params(student)
    with torch.no_grad():
        add_flat_(params, v_flat, fd_eps)
        yp = centered_scores(student, pack)
        add_flat_(params, v_flat, -2.0 * fd_eps)
        ym = centered_scores(student, pack)
        add_flat_(params, v_flat, fd_eps)
    return ((yp - ym) / (2.0 * fd_eps)).reshape(-1)


def _vjp_centered_scores(
    student: QueryEncoder,
    pack: SlatePack,
    u_flat: torch.Tensor,
) -> torch.Tensor:
    params = _params(student)
    student.model.zero_grad(set_to_none=True)
    y = centered_scores(student, pack)
    torch.autograd.backward(y, u_flat.view_as(y))
    grads = []
    for p in params:
        if p.grad is None:
            grads.append(torch.zeros(p.numel(), device=u_flat.device, dtype=torch.float32))
        else:
            grads.append(p.grad.detach().reshape(-1).float())
    student.model.zero_grad(set_to_none=True)
    return torch.cat(grads)


def min_norm_effective(
    student: QueryEncoder,
    pack: SlatePack,
    delta_flat: torch.Tensor,
    p_opd: torch.Tensor,
    lambda_dual: float = 1e-4,
    cg_iters: int = 40,
    tol: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """p_eff = G^T (GG^T+λI)^{-1} Δ with Δ = G p_OPD (passed as delta_flat)."""
    device = p_opd.device
    dtype = torch.float32
    delta = delta_flat.detach().to(device=device, dtype=dtype)
    n_out = delta.numel()

    def matvec_dual(w: torch.Tensor) -> torch.Tensor:
        # (GG^T + λI) w = G(G^T w) + λ w
        gt = _vjp_centered_scores(student, pack, w)
        ggt = _jvp_centered_scores(student, pack, gt)
        return ggt + lambda_dual * w

    # CG for w
    w = torch.zeros(n_out, device=device, dtype=dtype)
    r = delta - matvec_dual(w)
    p = r.clone()
    rs_old = float(torch.dot(r, r).item())
    iters = 0
    for it in range(cg_iters):
        if rs_old < tol:
            break
        ap = matvec_dual(p)
        denom = float(torch.dot(p, ap).item())
        if abs(denom) < 1e-30:
            break
        alpha = rs_old / denom
        w = w + alpha * p
        r = r - alpha * ap
        rs_new = float(torch.dot(r, r).item())
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
        iters = it + 1

    p_eff = _vjp_centered_scores(student, pack, w)
    # residual of functional constraint
    recon = _jvp_centered_scores(student, pack, p_eff)
    recon_err = float((recon - delta).norm().item() / (delta.norm().item() + 1e-12))
    meta = {"dual_cg_iters": iters, "recon_rel_err": recon_err, "n_out": n_out}
    return p_eff, w, meta


def boundary_utility_directional(
    scores: torch.Tensor,
    dscores: torch.Tensor,
    inversions: list[list[tuple[int, int]]],
    tau_r: float,
) -> float:
    """First-order change in mean boundary utility from score perturbation ds."""
    dus = []
    for i, pairs in enumerate(inversions):
        if not pairs:
            continue
        terms = []
        for a, bb in pairs:
            m = (scores[i, a] - scores[i, bb]) / tau_r
            sig = torch.sigmoid(m)
            dsig = sig * (1.0 - sig) / tau_r * (dscores[i, a] - dscores[i, bb])
            terms.append(dsig)
        dus.append(torch.stack(terms).mean())
    if not dus:
        return float("nan")
    return float(torch.stack(dus).mean().item())


def jvp_raw_scores(
    student: QueryEncoder,
    pack: SlatePack,
    v_flat: torch.Tensor,
    fd_eps: float = 1e-3,
) -> torch.Tensor:
    params = _params(student)
    with torch.no_grad():
        add_flat_(params, v_flat, fd_eps)
        yp = scores_eval_grad(student, pack).detach()
        add_flat_(params, v_flat, -2.0 * fd_eps)
        ym = scores_eval_grad(student, pack).detach()
        add_flat_(params, v_flat, fd_eps)
    return (yp - ym) / (2.0 * fd_eps)


@dataclass
class NullDecomposition:
    eta_null: float
    h_null: float
    chi_null: float
    opd_norm: float
    eff_norm: float
    null_norm: float
    recon_rel_err: float
    dual_cg_iters: int
    delta_norm: float
    source_du_opd: float
    source_du_eff: float
    source_du_null: float


def decompose_null(
    student: QueryEncoder,
    opt: torch.optim.Optimizer,
    source: SlatePack,
    probe: SlatePack,
    tau_s: float,
    tau_t: float,
    tau_r: float,
    grad_clip: float,
    lambda_dual: float = 1e-4,
    cg_iters: int = 40,
) -> NullDecomposition:
    p_opd = opd_update_flat(student, opt, source, tau_s, tau_t, grad_clip)
    delta = _jvp_centered_scores(student, source, p_opd)
    p_eff, _, meta = min_norm_effective(
        student, source, delta, p_opd, lambda_dual=lambda_dual, cg_iters=cg_iters,
    )
    p_null = p_opd - p_eff
    opd_sq = float((p_opd * p_opd).sum().item())
    null_sq = float((p_null * p_null).sum().item())
    eff_sq = float((p_eff * p_eff).sum().item())
    eta = null_sq / opd_sq if opd_sq > 0 else float("nan")

    # Probe first-order effects
    s0 = scores_eval_grad(student, probe).detach()
    ds_null = jvp_raw_scores(student, probe, p_null)
    h_null = boundary_utility_directional(s0, ds_null, probe.slate.inversions, tau_r)
    chi = float(ds_null.norm().item())

    # Source sanity: null should barely move source utility; OPD/eff should agree
    s0_src = scores_eval_grad(student, source).detach()
    ds_opd = jvp_raw_scores(student, source, p_opd)
    ds_eff = jvp_raw_scores(student, source, p_eff)
    ds_n = jvp_raw_scores(student, source, p_null)
    inv = source.slate.inversions
    return NullDecomposition(
        eta_null=eta,
        h_null=h_null,
        chi_null=chi,
        opd_norm=opd_sq ** 0.5,
        eff_norm=eff_sq ** 0.5,
        null_norm=null_sq ** 0.5,
        recon_rel_err=meta["recon_rel_err"],
        dual_cg_iters=meta["dual_cg_iters"],
        delta_norm=float(delta.norm().item()),
        source_du_opd=boundary_utility_directional(s0_src, ds_opd, inv, tau_r),
        source_du_eff=boundary_utility_directional(s0_src, ds_eff, inv, tau_r),
        source_du_null=boundary_utility_directional(s0_src, ds_n, inv, tau_r),
    )
