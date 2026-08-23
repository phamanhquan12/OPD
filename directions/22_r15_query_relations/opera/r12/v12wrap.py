"""V12Config factory for A1. Frozen vanilla reverse-KL hyperparameters."""

from __future__ import annotations

from opera.r12.a1_config import A1Config
from opera.v12.config import V12Config, slug


def v12_cfg(
    a1: A1Config,
    student: str,
    teacher: str,
    *,
    seed: int | None = None,
    method_tag: str = "r12_a1",
) -> V12Config:
    return V12Config(
        root=a1.v12_root,
        student=student,
        teacher=teacher,
        pair_name=f"{slug(teacher)}__{slug(student)}",
        k=a1.k,
        n=10,
        batch_queries=a1.batch_queries,
        split_a=a1.batch_queries // 2,
        split_b=a1.batch_queries - a1.batch_queries // 2,
        lr=a1.lr,
        weight_decay=a1.weight_decay,
        grad_clip=a1.grad_clip,
        max_seq_length=a1.max_seq_length,
        teacher_max_length=a1.teacher_max_length,
        seed=a1.seed if seed is None else seed,
        arm="vanilla",
        steps=a1.steps,
        encode_batch=a1.encode_batch,
        teacher_batch=a1.teacher_batch,
        index_device=a1.index_device,
        compute_device=a1.device,
        method_tag=method_tag,
        fake_teacher=False,
    )
