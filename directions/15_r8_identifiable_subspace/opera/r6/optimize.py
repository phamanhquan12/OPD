"""Optimize independent query vectors under a frozen Top-K slate. Not a method."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from opera.r6.losses import loss_mean
from opera.v12.virtual_optim import clip_grads_, make_adamw


def gather_obs(
    V0: torch.Tensor,
    T: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """idx (n, K) → V_obs (n, K, d), t_obs (n, K)."""
    V_obs = V0[idx]  # (n, K, d)
    t_obs = T.gather(1, idx)
    return V_obs, t_obs


def scores_obs(z_hat: torch.Tensor, V_obs: torch.Tensor) -> torch.Tensor:
    return torch.einsum("nd,nkd->nk", z_hat, V_obs)


def scores_full(z_hat: torch.Tensor, V0: torch.Tensor) -> torch.Tensor:
    return z_hat @ V0.T


def fit_free_query(
    z0: torch.Tensor,
    V0: torch.Tensor,
    T: torch.Tensor,
    idx: torch.Tensor,
    *,
    loss_name: str,
    tau_s: float,
    tau_t: float,
    lr: float,
    steps: int,
    grad_clip: float,
    normalize: bool,
    log_every: int = 250,
    seed: int = 13,
) -> dict:
    """Adam on Z ∈ R^{n×d}, candidates and teacher logits frozen."""
    torch.manual_seed(int(seed))
    z = torch.nn.Parameter(z0.detach().clone())
    opt = make_adamw([z], lr=float(lr), weight_decay=0.0)
    V_obs, t_obs = gather_obs(V0, T, idx)

    def z_hat() -> torch.Tensor:
        return F.normalize(z, p=2, dim=-1) if normalize else z

    def current_loss() -> torch.Tensor:
        return loss_mean(loss_name, scores_obs(z_hat(), V_obs), t_obs, tau_s, tau_t)

    loss0 = float(current_loss().detach().item())
    traj = [{"step": 0, "loss": loss0}]
    snaps: list[tuple[int, np.ndarray]] = []
    best = loss0
    stall = 0
    used = 0
    with torch.no_grad():
        snaps.append((0, z_hat().detach().cpu().float().numpy()))
    for step in range(1, int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        loss = current_loss()
        loss.backward()
        clip_grads_([z], max_norm=float(grad_clip))
        opt.step()
        used = step
        lv = float(loss.detach().item())
        if lv + 1e-8 < best:
            best = lv
            stall = 0
        else:
            stall += 1
        if log_every and (step % int(log_every) == 0 or step == steps):
            traj.append({"step": step, "loss": lv})
            with torch.no_grad():
                snaps.append((step, z_hat().detach().cpu().float().numpy()))
        if stall >= 1500 and step >= 2000:
            traj.append({"step": step, "loss": lv, "early_stop": True})
            with torch.no_grad():
                snaps.append((step, z_hat().detach().cpu().float().numpy()))
            break

    with torch.no_grad():
        zh = z_hat()
        loss1 = float(current_loss().item())
        cos = F.cosine_similarity(zh, F.normalize(z0, p=2, dim=-1), dim=-1)
        S = scores_full(zh, V0).detach().cpu().float().numpy()
        Z = zh.detach().cpu().float().numpy()
    return {
        "loss_name": loss_name,
        "normalize": bool(normalize),
        "loss0": loss0,
        "loss1": loss1,
        "steps_used": int(used),
        "lr": float(lr),
        "mean_cos_to_init": float(cos.mean().item()),
        "min_cos_to_init": float(cos.min().item()),
        "trajectory": traj,
        "snaps": snaps,
        "S": S,
        "Z": Z,
    }
