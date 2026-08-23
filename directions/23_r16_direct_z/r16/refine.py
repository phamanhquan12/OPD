"""Direct unit-sphere reverse-KL on frozen Top-K document embeddings.

Adam lr=0.1 exploded (KL rose, nDCG collapsed). That run is not a ceiling.
This solver is Riemannian SGD with a per-query backtracking line search so
the oracle actually decreases KL(p_S || p_T) on C_0.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from opera.v12.routability import reverse_kl

BT_ITERS = 12
ALPHA_MIN = 1e-8
OPT_NAME = "sphere_sgd_bt"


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
    log_every: int = 10,
) -> tuple[np.ndarray, list[dict], dict[int, np.ndarray]]:
    """Each row of z is independent. |z|=1 after every step. C_0 frozen."""
    z0_t = F.normalize(torch.from_numpy(np.asarray(z0, dtype=np.float32)).to(device), dim=-1)
    z = z0_t.detach().clone()
    v = doc_emb.to(device).float()
    tch = torch.from_numpy(np.asarray(teacher, dtype=np.float32)).to(device)
    b = int(z.shape[0])
    alpha = torch.full((b,), float(lr), device=device)
    hist: list[dict] = []
    snaps: dict[int, np.ndarray] = {}
    want = set(range(0, steps + 1, log_every)) | {0, steps}

    def rec(step: int, kl: torch.Tensor, zt: torch.Tensor, extra: dict | None = None) -> dict:
        with torch.no_grad():
            cos = (zt * z0_t).sum(dim=-1)
            snaps[int(step)] = zt.detach().cpu().numpy().astype(np.float32)
        row = {
            "step": int(step),
            "kl_mean": float(kl.mean().item()),
            "kl_median": float(kl.median().item()),
            "cos_mean": float(cos.mean().item()),
            "cos_p10": float(torch.quantile(cos, 0.10).item()),
            "cos_p90": float(torch.quantile(cos, 0.90).item()),
            "opt": OPT_NAME,
        }
        if extra:
            row.update(extra)
        return row

    with torch.no_grad():
        hist.append(rec(0, _kl(z, v, tch, tau_s, tau_t), z))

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
        if step in want:
            hist.append(rec(step, kl_now, z, {
                "accept_frac": float(accepted.float().mean().item()),
                "alpha_mean": float(alpha.mean().item()),
            }))
    z_star = F.normalize(z.detach(), dim=-1).cpu().numpy().astype(np.float32)
    snaps[int(steps)] = z_star
    return z_star, hist, snaps


def promotions(pre_rows: np.ndarray, post_rows: np.ndarray, cuts: tuple[int, ...] = (10, 100)) -> dict:
    """Count docs that enter top-cut after z moves. Ranks are 1-based in the retrieved list."""
    n, k0 = pre_rows.shape
    k1 = post_rows.shape[1]
    k = min(k0, k1)
    out = {}
    for cut in cuts:
        if cut > k:
            continue
        enter = 0
        from_out = 0
        for i in range(n):
            r0 = {int(pre_rows[i, j]): j + 1 for j in range(k)}
            for j in range(cut):
                doc = int(post_rows[i, j])
                rk0 = r0.get(doc, k + 1)
                if rk0 > cut:
                    enter += 1
                if doc not in r0:
                    from_out += 1
        out[f"enter_top{cut}"] = int(enter)
        out[f"enter_top{cut}_per_query"] = float(enter / max(n, 1))
        out[f"enter_top{cut}_from_outside_k"] = int(from_out)
        out[f"enter_top{cut}_from_outside_k_per_query"] = float(from_out / max(n, 1))
    return out
