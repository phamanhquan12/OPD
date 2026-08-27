"""Direct unit-sphere reverse-KL. Adam lr=0.1 is invalid and must not be used."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

BT_ITERS = 12
ALPHA_MIN = 1e-8
OPT_NAME = "sphere_sgd_bt"


def reverse_kl(student_scores: torch.Tensor, teacher_logits: torch.Tensor,
               tau_s: float, tau_t: float) -> torch.Tensor:
    log_ps = F.log_softmax(student_scores / tau_s, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau_t, dim=-1)
    return (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)


def sphere_logmap(z0: np.ndarray, z_star: np.ndarray) -> np.ndarray:
    """Y = Log_{z0}(z*) on the unit sphere (projection off z0)."""
    z0 = np.asarray(z0, dtype=np.float64)
    zs = np.asarray(z_star, dtype=np.float64)
    dot = (zs * z0).sum(-1, keepdims=True)
    return (zs - dot * z0).astype(np.float64)


def _kl(z: torch.Tensor, v: torch.Tensor, tch: torch.Tensor,
        tau_s: float, tau_t: float) -> torch.Tensor:
    s = torch.einsum("bd,bkd->bk", z, v)
    return reverse_kl(s, tch, tau_s, tau_t)


def refine_z(
    z0: np.ndarray,
    doc_emb: torch.Tensor,
    teacher: np.ndarray,
    tau_s: float,
    tau_t: float,
    *,
    steps: int,
    lr: float,
    device: torch.device,
) -> tuple[np.ndarray, list[dict]]:
    z0_t = F.normalize(torch.from_numpy(np.asarray(z0, dtype=np.float32)).to(device), dim=-1)
    z = z0_t.detach().clone()
    v = doc_emb.to(device).float()
    tch = torch.from_numpy(np.asarray(teacher, dtype=np.float32)).to(device)
    b = int(z.shape[0])
    alpha = torch.full((b,), float(lr), device=device)
    hist: list[dict] = []

    with torch.no_grad():
        hist.append({"step": 0, "kl_mean": float(_kl(z, v, tch, tau_s, tau_t).mean().item())})

    for step in range(1, int(steps) + 1):
        z = z.detach().requires_grad_(True)
        kl = _kl(z, v, tch, tau_s, tau_t)
        kl.sum().backward()
        g = z.grad
        assert g is not None
        z_base = z.detach()
        kl_base = kl.detach()
        g = g - (g * z_base).sum(dim=-1, keepdim=True) * z_base
        gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        g_dir = g / gn
        a = alpha.clamp(min=ALPHA_MIN, max=float(lr))
        accepted = torch.zeros(b, dtype=torch.bool, device=device)
        z_new = z_base.clone()
        a_used = torch.zeros(b, device=device)
        with torch.no_grad():
            for _ in range(BT_ITERS):
                todo = ~accepted
                if not bool(todo.any()):
                    break
                z_try = F.normalize(z_base - a.unsqueeze(-1) * g_dir, dim=-1)
                kl_try = _kl(z_try, v, tch, tau_s, tau_t)
                good = todo & (kl_try < kl_base)
                z_new = torch.where(good.unsqueeze(-1), z_try, z_new)
                a_used = torch.where(good, a, a_used)
                accepted = accepted | good
                a = torch.where(todo & ~good, a * 0.5, a)
            alpha = torch.where(
                accepted,
                (a_used * 1.2).clamp(max=float(lr)),
                (alpha * 0.25).clamp(min=ALPHA_MIN),
            )
            z = z_new
            kl_now = _kl(z, v, tch, tau_s, tau_t)
        hist.append({
            "step": int(step),
            "kl_mean": float(kl_now.mean().item()),
            "accept_frac": float(accepted.float().mean().item()),
        })
    z_star = F.normalize(z.detach(), dim=-1).cpu().numpy().astype(np.float32)
    return z_star, hist
