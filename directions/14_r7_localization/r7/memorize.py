"""Control 3: train the shared MiniLM encoder on the 512 R1 queries (memorization)."""

from __future__ import annotations

import numpy as np
import torch

from opera.r1.block import score_student_block
from opera.r6.losses import loss_mean
from opera.r7.common import c_pack, topk_idx
from opera.v12.index import FrozenIndex
from opera.v12.student import QueryEncoder, make_student
from opera.v12.train import load_taus
from opera.v12.virtual_optim import clip_grads_, make_adamw


def _encode_train(student: QueryEncoder, texts: list[str], batch: int) -> torch.Tensor:
    parts = []
    for s in range(0, len(texts), batch):
        parts.append(student.encode_queries_train(texts[s:s + batch]))
    return torch.cat(parts, 0)


@torch.no_grad()
def _encode_eval(student: QueryEncoder, texts: list[str], batch: int) -> torch.Tensor:
    parts = []
    for s in range(0, len(texts), batch):
        parts.append(student.encode_queries_eval(texts[s:s + batch]))
    return torch.cat(parts, 0)


def memorize_block(
    *,
    v12,
    block,
    index: FrozenIndex,
    V0_np: np.ndarray,
    T: np.ndarray,
    S0: np.ndarray,
    doc_rows,
    gold,
    m_T,
    m_S0,
    k: int,
    loss_name: str,
    steps: int,
    batch: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    eval_every: int = 500,
) -> dict:
    """Shared encoder, frozen θ0 Top-K observations, same T as R6. Not a method."""
    tau_t, tau_s = load_taus(v12)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    student = make_student(v12)
    params = student.trainable_parameters()
    opt = make_adamw(params, lr=float(lr), weight_decay=float(weight_decay))

    idx = topk_idx(S0, k)
    device = student.device
    V0 = torch.from_numpy(V0_np).to(device)
    V_obs = V0[torch.from_numpy(idx).to(device)]  # (n, K, d)
    t_obs = torch.from_numpy(T).to(device).gather(1, torch.from_numpy(idx).to(device))
    n = len(block.qtexts)
    rng = np.random.default_rng(seed)

    pack0 = c_pack(S0, T, S0, doc_rows, gold, m_T, m_S0)
    traj = [{"step": 0, "C": pack0["C_topk10"]["C_r"], "loss": None}]
    print(
        f"[r7] memorize {loss_name} n={n} K={k} steps={steps} lr={lr} C0={traj[0]['C']:.3f}",
        flush=True,
    )

    used = 0
    last_loss = float("nan")
    for step in range(1, int(steps) + 1):
        take = min(int(batch), n)
        sel = rng.choice(n, size=take, replace=False)
        qtxt = [block.qtexts[i] for i in sel]
        q = _encode_train(student, qtxt, batch=take)
        s = torch.einsum("nd,nkd->nk", q, V_obs[sel])
        loss = loss_mean(loss_name, s, t_obs[sel], tau_s, tau_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grads_(params, float(grad_clip))
        opt.step()
        used = step
        last_loss = float(loss.detach().item())
        if step % int(eval_every) == 0 or step == steps:
            qe = _encode_eval(student, list(block.qtexts), batch=64)
            S = (qe @ V0.T).detach().cpu().float().numpy()
            pack = c_pack(S, T, S0, doc_rows, gold, m_T, m_S0)
            row = {"step": step, "C": pack["C_topk10"]["C_r"], "loss": last_loss}
            traj.append(row)
            print(
                f"[r7] memorize {loss_name} step={step}/{steps} "
                f"loss={last_loss:.4f} C={row['C']:.3f}",
                flush=True,
            )

    S_final = score_student_block(student, index, list(block.qtexts), doc_rows)
    pack_f = c_pack(S_final, T, S0, doc_rows, gold, m_T, m_S0)
    return {
        "loss": loss_name,
        "K": int(k),
        "steps_used": int(used),
        "lr": float(lr),
        "C": pack_f["C_topk10"]["C_r"],
        "M": pack_f["metrics"]["topk10_jaccard_vs_T"],
        "trajectory": traj,
        "role": "memorization_diagnostic",
        "not_for_paper": True,
    }
