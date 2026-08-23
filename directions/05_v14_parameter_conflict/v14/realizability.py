"""Shared parameter realizability of embedding-space teacher corrections.

Solve p* = argmin_p Σ_i ||J_i p - δ_i||^2 + λ ||p||^2 via CG:
  matvec(v) = J^T (J v) + λ v
  J v  via central finite-difference JVP (eval encode, no dropout)
  J^T u via reverse-mode VJP (eval encode with grad)

R_param = Σ_i ||J_i p* - δ_i||^2  /  Σ_i ||δ_i||^2

Not a training method — diagnostic only.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from opera.v12.student import QueryEncoder


def _trainable(student: QueryEncoder, scope: str = "last2") -> list[torch.nn.Parameter]:
    """Select parameters for the shared-p solve.

    full  — all requires_grad params (slow; millions).
    last2 — last two Transformer encoder layers + pooler/dense heads if present.
    """
    named = [(n, p) for n, p in student.model.named_parameters() if p.requires_grad]
    if scope == "full":
        return [p for _, p in named]
    # Heuristic for MiniLM / ST: encoder.layer.{i}
    layer_ids = []
    for n, _ in named:
        if "encoder.layer." in n:
            try:
                layer_ids.append(int(n.split("encoder.layer.")[1].split(".")[0]))
            except ValueError:
                pass
    if not layer_ids:
        # fallback: last 25% of parameters by flattened order
        params = [p for _, p in named]
        cut = max(1, int(0.75 * len(params)))
        return params[cut:]
    top = sorted(set(layer_ids))[-2:]
    keep = []
    for n, p in named:
        if "encoder.layer." in n:
            try:
                li = int(n.split("encoder.layer.")[1].split(".")[0])
            except ValueError:
                continue
            if li in top:
                keep.append(p)
        elif any(k in n for k in ("pooler", "dense", "projection")):
            keep.append(p)
    return keep if keep else [p for _, p in named]


def _n_params(params: list[torch.nn.Parameter]) -> int:
    return sum(p.numel() for p in params)


def _add_flat_(params: list[torch.nn.Parameter], v: torch.Tensor, alpha: float) -> None:
    i = 0
    for p in params:
        n = p.numel()
        p.data.add_(v[i:i + n].view_as(p), alpha=alpha)
        i += n


def encode_eval_grad(student: QueryEncoder, texts: list[str]) -> torch.Tensor:
    """Dropout-off forward that still allows autograd w.r.t. parameters."""
    student.model.eval()
    feats = student.tokenize(student.prefixed(texts, "query"))
    out = student.model(feats)["sentence_embedding"]
    return F.normalize(out.float(), p=2, dim=-1)


@dataclass
class RealizabilityResult:
    r_param: float
    residual_sq: float
    delta_sq: float
    cg_iters: int
    n_params: int
    pred_fro: float
    fd_eps: float
    param_scope: str


def shared_realizability(
    student: QueryEncoder,
    qtexts: list[str],
    delta: torch.Tensor,
    lambda_p: float = 1e-2,
    cg_iters: int = 25,
    tol: float = 1e-6,
    fd_eps: float = 1e-3,
    param_scope: str = "last2",
) -> RealizabilityResult:
    params = _trainable(student, scope=param_scope)
    if not params:
        raise RuntimeError(f"no parameters selected for scope={param_scope!r}")
    n_params = _n_params(params)
    device = params[0].device
    dtype = torch.float32
    delta = delta.detach().to(device=device, dtype=dtype)
    delta_flat = delta.reshape(-1)

    @torch.no_grad()
    def jvp_fd(v: torch.Tensor) -> torch.Tensor:
        v = v.detach()
        _add_flat_(params, v, fd_eps)
        yp = encode_eval_grad(student, qtexts).detach()
        _add_flat_(params, v, -2.0 * fd_eps)
        ym = encode_eval_grad(student, qtexts).detach()
        _add_flat_(params, v, fd_eps)  # restore
        return ((yp - ym) / (2.0 * fd_eps)).reshape(-1)

    def vjp_rev(u_flat: torch.Tensor) -> torch.Tensor:
        student.model.zero_grad(set_to_none=True)
        y = encode_eval_grad(student, qtexts)
        u = u_flat.view_as(y)
        torch.autograd.backward(y, u)
        grads = []
        for p in params:
            if p.grad is None:
                grads.append(torch.zeros(p.numel(), device=device, dtype=dtype))
            else:
                grads.append(p.grad.detach().reshape(-1).to(dtype))
        student.model.zero_grad(set_to_none=True)
        return torch.cat(grads)

    def matvec(v: torch.Tensor) -> torch.Tensor:
        jv = jvp_fd(v)
        return vjp_rev(jv) + lambda_p * v

    rhs = vjp_rev(delta_flat)
    x = torch.zeros(n_params, device=device, dtype=dtype)
    r = rhs - matvec(x)
    p = r.clone()
    rs_old = float(torch.dot(r, r).item())
    iters_done = 0
    for it in range(cg_iters):
        if rs_old < tol:
            break
        ap = matvec(p)
        denom = float(torch.dot(p, ap).item())
        if abs(denom) < 1e-20:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = float(torch.dot(r, r).item())
        beta = rs_new / rs_old if rs_old > 0 else 0.0
        p = r + beta * p
        rs_old = rs_new
        iters_done = it + 1

    jp = jvp_fd(x).view_as(delta)
    resid = jp - delta
    residual_sq = float((resid * resid).sum().item())
    delta_sq = float((delta * delta).sum().item())
    r_param = residual_sq / delta_sq if delta_sq > 0 else float("nan")
    return RealizabilityResult(
        r_param=r_param,
        residual_sq=residual_sq,
        delta_sq=delta_sq,
        cg_iters=iters_done,
        n_params=n_params,
        pred_fro=float(jp.norm().item()),
        fd_eps=fd_eps,
        param_scope=param_scope,
    )
