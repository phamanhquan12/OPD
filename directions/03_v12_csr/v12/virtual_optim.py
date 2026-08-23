"""Virtual AdamW: clone-reference and functional/stateless implementations.

The deployed CSR step must not deepcopy the student every iteration. The
clone path exists only as the numeric oracle for the unit test.
Optimizer knobs are frozen: lr=1e-5, betas=(0.9,0.999), eps=1e-8, wd=0.01,
foreach=False, fused=False so the functional update matches PyTorch AdamW.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch.optim import AdamW

from opera.v12.config import BETAS, EPS, GRAD_CLIP, LR, WEIGHT_DECAY, VIRTUAL_ADAMW_ATOL


def make_adamw(params, lr: float = LR, weight_decay: float = WEIGHT_DECAY) -> AdamW:
    kw = dict(lr=lr, betas=BETAS, eps=EPS, weight_decay=weight_decay)
    try:
        return AdamW(params, foreach=False, fused=False, **kw)
    except TypeError:
        try:
            return AdamW(params, foreach=False, **kw)
        except TypeError:
            return AdamW(params, **kw)


def clip_grads_(params, max_norm: float = GRAD_CLIP) -> float:
    return float(torch.nn.utils.clip_grad_norm_(params, max_norm))


def _stack_norm(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.norm(torch.stack([g.detach().float().norm(2) for g in grads]), 2)


def clip_grad_list(grads: list[torch.Tensor], max_norm: float = GRAD_CLIP) -> tuple[list[torch.Tensor], float]:
    if not grads:
        return grads, 0.0
    total = _stack_norm(grads)
    coef = max_norm / (total + 1e-6)
    if float(total) > max_norm:
        grads = [g * coef for g in grads]
    return grads, float(total)


@dataclass
class AdamWState:
    exp_avg: list[torch.Tensor]
    exp_avg_sq: list[torch.Tensor]
    step: list[int]

    @classmethod
    def zeros_like(cls, params: list[torch.Tensor]) -> "AdamWState":
        return cls(
            exp_avg=[torch.zeros_like(p) for p in params],
            exp_avg_sq=[torch.zeros_like(p) for p in params],
            step=[0 for _ in params],
        )

    @classmethod
    def from_optimizer(cls, opt: AdamW, params: list[torch.nn.Parameter]) -> "AdamWState":
        exp_avg, exp_avg_sq, step = [], [], []
        for p in params:
            st = opt.state.get(p)
            if not st:
                exp_avg.append(torch.zeros_like(p.data))
                exp_avg_sq.append(torch.zeros_like(p.data))
                step.append(0)
            else:
                exp_avg.append(st["exp_avg"].detach().clone())
                exp_avg_sq.append(st["exp_avg_sq"].detach().clone())
                step.append(int(st["step"].item() if torch.is_tensor(st["step"]) else st["step"]))
        return cls(exp_avg, exp_avg_sq, step)

    def clone(self) -> "AdamWState":
        return AdamWState(
            [t.detach().clone() for t in self.exp_avg],
            [t.detach().clone() for t in self.exp_avg_sq],
            list(self.step),
        )


@torch.no_grad()
def functional_adamw(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    state: AdamWState,
    lr: float = LR,
    betas: tuple[float, float] = BETAS,
    eps: float = EPS,
    weight_decay: float = WEIGHT_DECAY,
    clip_norm: float = GRAD_CLIP,
) -> tuple[list[torch.Tensor], AdamWState]:
    """Return virtual parameters without mutating `params` or `state`."""
    grads, _ = clip_grad_list([g.detach() for g in grads], clip_norm)
    beta1, beta2 = betas
    new_params, new_m, new_v, new_step = [], [], [], []
    for p, g, m, v, s in zip(params, grads, state.exp_avg, state.exp_avg_sq, state.step):
        p = p.detach()
        g = g.to(p.dtype)
        if weight_decay != 0:
            p_wd = p * (1.0 - lr * weight_decay)
        else:
            p_wd = p
        m_n = m.detach() * beta1 + g * (1.0 - beta1)
        v_n = v.detach() * beta2 + g * g * (1.0 - beta2)
        s_n = int(s) + 1
        bc1 = 1.0 - beta1 ** s_n
        bc2 = 1.0 - beta2 ** s_n
        step_size = lr / bc1
        denom = v_n.sqrt() / math.sqrt(bc2) + eps
        p_n = p_wd - step_size * m_n / denom
        new_params.append(p_n)
        new_m.append(m_n)
        new_v.append(v_n)
        new_step.append(s_n)
    return new_params, AdamWState(new_m, new_v, new_step)


@torch.no_grad()
def apply_params_(params: list[torch.nn.Parameter], new_vals: list[torch.Tensor]) -> list[torch.Tensor]:
    backup = [p.data.detach().clone() for p in params]
    for p, v in zip(params, new_vals):
        p.data.copy_(v)
    return backup


@torch.no_grad()
def restore_params_(params: list[torch.nn.Parameter], backup: list[torch.Tensor]) -> None:
    for p, b in zip(params, backup):
        p.data.copy_(b)


def clone_adamw_step(
    module: torch.nn.Module,
    opt: AdamW,
    loss: torch.Tensor,
    clip_norm: float = GRAD_CLIP,
) -> list[torch.Tensor]:
    """Slow reference: independent module+optimizer clone, one step, return params."""
    clone = copy.deepcopy(module)
    params_c = [p for p in clone.parameters() if p.requires_grad]
    opt_c = make_adamw(params_c, lr=opt.defaults["lr"], weight_decay=opt.defaults["weight_decay"])
    opt_c.load_state_dict(copy.deepcopy(opt.state_dict()))
    opt_c.zero_grad(set_to_none=True)
    # Recompute is caller's job; here we copy grads from the original graph tensors.
    orig = [p for p in module.parameters() if p.requires_grad]
    for pc, p in zip(params_c, orig):
        if p.grad is None:
            raise RuntimeError("clone_adamw_step requires grads on the live module")
        pc.grad = p.grad.detach().clone()
    clip_grads_(params_c, clip_norm)
    opt_c.step()
    return [p.detach().clone() for p in params_c]


def functional_step_from_live(
    params: list[torch.nn.Parameter],
    opt: AdamW,
    clip_norm: float = GRAD_CLIP,
) -> list[torch.Tensor]:
    grads = [
        p.grad.detach() if p.grad is not None else torch.zeros_like(p.data)
        for p in params
    ]
    state = AdamWState.from_optimizer(opt, params)
    new_p, _ = functional_adamw(
        [p.data for p in params], grads, state,
        lr=opt.defaults["lr"],
        betas=opt.defaults["betas"],
        eps=opt.defaults["eps"],
        weight_decay=opt.defaults["weight_decay"],
        clip_norm=clip_norm,
    )
    return new_p


def max_abs_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return float(max((x - y).abs().max().item() for x, y in zip(a, b)))


def assert_close(a: list[torch.Tensor], b: list[torch.Tensor], atol: float = VIRTUAL_ADAMW_ATOL) -> float:
    err = max_abs_diff(a, b)
    if err > atol:
        raise AssertionError(
            f"functional AdamW disagrees with clone reference: max_abs={err} > atol={atol}"
        )
    return err
