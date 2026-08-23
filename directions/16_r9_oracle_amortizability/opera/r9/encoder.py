"""Train MiniLM query encoder toward unit(z*). Oracle-target diagnostic, not a method."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from opera.r9.targets import unit_rows
from opera.v12.student import QueryEncoder, make_student
from opera.v12.virtual_optim import clip_grads_, make_adamw


def _encode_train(student: QueryEncoder, texts: list[str], batch: int) -> torch.Tensor:
    parts = []
    for s in range(0, len(texts), batch):
        parts.append(student.encode_queries_train(texts[s:s + batch]))
    return torch.cat(parts, 0)


@torch.no_grad()
def encode_eval(student: QueryEncoder, texts: list[str], batch: int) -> np.ndarray:
    parts = []
    for s in range(0, len(texts), batch):
        parts.append(student.encode_queries_eval(texts[s:s + batch]).detach().cpu())
    return torch.cat(parts, 0).float().numpy().astype(np.float64)


def train_encoder_toward_zstar(
    v12,
    texts: list[str],
    Z_star: np.ndarray,
    train_idx: np.ndarray,
    *,
    steps: int,
    lr: float,
    weight_decay: float,
    batch: int,
    grad_clip: float,
    seed: int,
    log_every: int = 500,
    tag: str = "",
) -> tuple[np.ndarray, dict]:
    """Fit pretrained MiniLM on train_idx only; return eval embeddings for all texts."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    student = make_student(v12)
    params = student.trainable_parameters()
    opt = make_adamw(params, lr=float(lr), weight_decay=float(weight_decay))
    device = student.device
    target = torch.from_numpy(unit_rows(Z_star).astype(np.float32)).to(device)
    tr = np.asarray(train_idx, dtype=np.int64)
    n_tr = int(tr.size)
    take = min(int(batch), n_tr)
    rng = np.random.default_rng(int(seed))
    last_loss = float("nan")
    prefix = f"[r9] encoder {tag}".rstrip()
    print(
        f"{prefix} n_train={n_tr} steps={steps} lr={lr} batch={take}",
        flush=True,
    )
    for step in range(1, int(steps) + 1):
        sel = rng.choice(tr, size=take, replace=False)
        batch_texts = [texts[int(i)] for i in sel]
        z = _encode_train(student, batch_texts, take)
        tgt = target[torch.from_numpy(sel).to(device)]
        loss = torch.mean((z - tgt) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grads_(params, max_norm=float(grad_clip))
        opt.step()
        last_loss = float(loss.detach().item())
        if log_every and (step % int(log_every) == 0 or step == steps):
            print(f"{prefix} step={step} mse={last_loss:.6f}", flush=True)
    Z = encode_eval(student, texts, max(int(batch), 64))
    del student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return Z, {"loss1": last_loss, "steps": int(steps), "n_train": n_tr}
