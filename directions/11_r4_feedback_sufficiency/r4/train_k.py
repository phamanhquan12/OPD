"""Vanilla OPD at a controlled teacher-call K. Does not touch vanilla_s13."""

from __future__ import annotations

from pathlib import Path

from opera.v12.config import (
    BATCH_QUERIES,
    SPLIT_A,
    SPLIT_B,
    V12Config,
)
from opera.r4.config import R4Config


def n_for_k(k: int) -> int:
    return int(min(10, k))


def train_method_tag(k: int, seed: int) -> str:
    return f"r4_k{int(k):03d}_s{int(seed)}"


def make_train_cfg(cfg: R4Config, k: int) -> V12Config:
    k = int(k)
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
        method_tag=train_method_tag(k, cfg.seed),
        fake_teacher=cfg.fake_teacher,
    )


def ckpt_path(v12: V12Config, step: int) -> Path | None:
    if step <= 0:
        return None
    p = v12.run_dir / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def vanilla_s13_ckpt(v12_root: Path, step: int) -> Path | None:
    if step <= 0:
        return None
    p = v12_root / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def ensure_trained(cfg: R4Config, k: int) -> dict:
    """Train vanilla OPD at this K unless a final checkpoint already exists.

    K=32 reuses confirmatory vanilla_s13 (never retrained here).
    """
    k = int(k)
    if k == 32:
        v12_root = cfg.v12_root_path
        late = vanilla_s13_ckpt(v12_root, 5000)
        return {
            "k": k,
            "reused": "vanilla_s13",
            "trained": False,
            "final_step": 5000 if late is not None else 0,
            "run_dir": str(v12_root / "runs" / "vanilla_s13"),
        }

    tcfg = make_train_cfg(cfg, k)
    final = ckpt_path(tcfg, tcfg.steps)
    if final is not None:
        print(f"[r4] skip train k={k}: {final} exists", flush=True)
        return {
            "k": k,
            "reused": tcfg.method_tag,
            "trained": False,
            "final_step": tcfg.steps,
            "run_dir": str(tcfg.run_dir),
        }
    if cfg.skip_train:
        print(f"[r4] skip-train k={k}: no ckpt", flush=True)
        return {
            "k": k,
            "reused": None,
            "trained": False,
            "final_step": 0,
            "run_dir": str(tcfg.run_dir),
        }

    from opera.v12.train import run_train

    print(
        f"[r4] train vanilla k={k} n={tcfg.n} steps={tcfg.steps} "
        f"tag={tcfg.method_tag}",
        flush=True,
    )
    tcfg.validate()
    run_train(tcfg)
    return {
        "k": k,
        "reused": None,
        "trained": True,
        "final_step": tcfg.steps,
        "run_dir": str(tcfg.run_dir),
    }
