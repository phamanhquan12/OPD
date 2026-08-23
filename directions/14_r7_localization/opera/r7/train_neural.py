"""On-policy shared-encoder controls (FKL / centered score). Not methods."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch

from opera.r4.train_k import n_for_k
from opera.r6.losses import loss_mean
from opera.r7.config import R7Config
from opera.v12.config import (
    BATCH_QUERIES,
    SPLIT_A,
    SPLIT_B,
    V12Config,
)
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import pack_slates, slate_diagnostics, train_scores
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.train import (
    append_csv,
    load_checkpoint,
    load_taus,
    next_batch,
    save_checkpoint,
    write_budget,
)
from opera.v12.virtual_optim import clip_grads_, make_adamw


def neural_tag(loss_name: str, k: int, seed: int) -> str:
    slug = {"forward_kl": "fkl", "centered_mse": "score", "reverse_kl": "rkl"}[loss_name]
    return f"r7_{slug}_k{int(k):03d}_s{int(seed)}"


def make_neural_cfg(cfg: R7Config, loss_name: str) -> V12Config:
    k = int(cfg.k)
    return V12Config(
        root=str(cfg.v12_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        k=k,
        n=n_for_k(k),
        batch_queries=BATCH_QUERIES,
        split_a=SPLIT_A,
        split_b=SPLIT_B,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        checkpoint_every=cfg.checkpoint_every,
        seed=cfg.seed,
        arm="vanilla",
        steps=cfg.train_steps,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        index_device=cfg.index_device,
        compute_device=cfg.device,
        method_tag=neural_tag(loss_name, k, cfg.seed),
        fake_teacher=cfg.fake_teacher,
    )


def ckpt_path(v12: V12Config, step: int) -> Path | None:
    if step <= 0:
        return None
    p = v12.run_dir / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def run_neural_control(cfg: R7Config, loss_name: str) -> dict:
    """Vanilla on-policy loop on final_train, loss swapped. Does not touch vanilla_s13 / r4_k256."""
    v12 = make_neural_cfg(cfg, loss_name)
    v12.validate()
    v12.ensure_dirs()
    v12.save()
    final = ckpt_path(v12, v12.steps)
    if final is not None:
        print(f"[r7] skip neural {loss_name}: {final} exists", flush=True)
        return {
            "loss": loss_name,
            "trained": False,
            "reused": True,
            "final_step": v12.steps,
            "run_dir": str(v12.run_dir),
            "method_tag": v12.method_tag,
        }

    tau_t, tau_s = load_taus(v12)
    v12.tau_t, v12.tau_s = tau_t, tau_s
    random.seed(v12.seed)
    np.random.seed(v12.seed)
    torch.manual_seed(v12.seed)
    rng = np.random.default_rng(v12.seed)

    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=v12.fake_teacher)
    params = student.trainable_parameters()
    opt = make_adamw(params, lr=v12.lr, weight_decay=v12.weight_decay)

    qids, qtexts = load_partition(v12, "final_train")
    print(
        f"[r7-neural] CONTROL {loss_name} n_queries={len(qids)} k={v12.k} "
        f"steps={v12.steps} tag={v12.method_tag} (not a method)",
        flush=True,
    )

    step = 0
    cursor = 0
    order = rng.permutation(len(qids))
    ckpt_dir = v12.run_dir / "ckpt"
    existing = sorted(ckpt_dir.glob("step_*")) if ckpt_dir.is_dir() else []
    if existing:
        latest = existing[-1]
        payload = load_checkpoint(latest, student, opt)
        step = int(payload["step"])
        order = payload["order"]
        cursor = int(payload["cursor"])
        print(f"[r7-neural] resumed {loss_name} step={step} from {latest}", flush=True)
    t_start = time.time()
    budget = {
        "train_s": 0.0, "teacher_pairs": 0, "gpu_hours": 0.0,
        "loss_name": loss_name, "control": True,
    }
    save_checkpoint(v12, student, opt, step, order, cursor, {"tau_t": tau_t, "tau_s": tau_s})
    metrics_path = v12.run_dir / "metrics.csv"

    while step < v12.steps:
        t_step = time.time()
        order, cursor, idx = next_batch(order, cursor, v12.batch_queries, rng)
        bqids = [qids[i] for i in idx]
        btxt = [qtexts[i] for i in idx]
        mid = v12.split_a
        pack_a = pack_slates(v12, student, index, corpus, teacher, bqids[:mid], btxt[:mid])
        pack_b = pack_slates(v12, student, index, corpus, teacher, bqids[mid:], btxt[mid:])
        opt.zero_grad(set_to_none=True)
        l_a = loss_mean(loss_name, train_scores(student, pack_a), pack_a.slate.teacher_logits.to(student.device), tau_s, tau_t)
        l_b = loss_mean(loss_name, train_scores(student, pack_b), pack_b.slate.teacher_logits.to(student.device), tau_s, tau_t)
        loss = 0.5 * (l_a + l_b)
        loss.backward()
        clip_grads_(params, v12.grad_clip)
        opt.step()
        step += 1
        row = {
            "step": step, "arm": "vanilla_control", "loss_name": loss_name,
            "loss": float(loss.item()), "seed": v12.seed,
        }
        row.update({f"a_{k}": v for k, v in slate_diagnostics(pack_a, tau_s, tau_t).items()})
        append_csv(metrics_path, row)
        budget["train_s"] += time.time() - t_step
        budget["gpu_hours"] = (time.time() - t_start) / 3600.0
        budget["teacher_pairs"] = teacher.n_scored + teacher.cache.stats()["hits"]
        if step % 10 == 0 or step == v12.steps:
            print(
                f"[r7-neural] {loss_name} step={step}/{v12.steps} loss={row['loss']:.4f} "
                f"hours={budget['gpu_hours']:.3f}",
                flush=True,
            )
        if step % v12.checkpoint_every == 0 or step == v12.steps:
            save_checkpoint(v12, student, opt, step, order, cursor, {"tau_t": tau_t, "tau_s": tau_s})
            write_budget(v12.run_dir / "budget.json", budget)

    teacher.close()
    write_budget(v12.run_dir / "budget.json", budget)
    print(f"[r7-neural] DONE {loss_name} steps={step} hours={budget['gpu_hours']:.3f}", flush=True)
    return {
        "loss": loss_name,
        "trained": True,
        "reused": False,
        "final_step": step,
        "run_dir": str(v12.run_dir),
        "method_tag": v12.method_tag,
        "budget": budget,
    }
