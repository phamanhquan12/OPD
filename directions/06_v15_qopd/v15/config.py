"""V15 config. Reuses frozen V12 tree; writes under V15_ROOT."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    BATCH_QUERIES,
    DESIGN_PAIR_STUDENT,
    DESIGN_PAIR_TEACHER,
    GRAD_CLIP,
    K_DEFAULT,
    LR,
    MAX_SEQ_LENGTH,
    N_DEFAULT,
    SPLIT_A,
    TEACHER_MAX_LENGTH,
    WEIGHT_DECAY,
    TAU_R,
    git_commit,
)


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("V15_ROOT"):
        return os.environ["V15_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "v15")
    return str(Path.cwd() / "v15_work")


LAMBDA_DUAL_DEFAULT = 1e-4
CG_ITERS_DEFAULT = 40


@dataclass
class V15Config:
    root: str = field(default_factory=default_root)
    v12_root: str = field(default_factory=lambda: env_path("V12_ROOT", "") or "")
    teacher: str = DESIGN_PAIR_TEACHER
    student: str = DESIGN_PAIR_STUDENT
    pair_name: str = "bge_m3__minilm"
    k: int = K_DEFAULT
    n: int = N_DEFAULT
    batch_queries: int = BATCH_QUERIES
    split_a: int = SPLIT_A
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    grad_clip: float = GRAD_CLIP
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    tau_r: float = TAU_R
    seed: int = 13
    lambda_dual: float = LAMBDA_DUAL_DEFAULT
    cg_iters: int = CG_ITERS_DEFAULT
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 32
    fake_teacher: bool = False
    method_tag: str = "v15a_null"
    git_commit: str = field(default_factory=git_commit)

    @property
    def root_path(self) -> Path:
        return Path(self.root)

    @property
    def v12_root_path(self) -> Path:
        if self.v12_root:
            return Path(self.v12_root)
        return self.root_path.parent / "v12"

    @property
    def runs_dir(self) -> Path:
        return self.root_path / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.root_path / "reports"

    def ensure_dirs(self) -> None:
        for p in (self.runs_dir, self.reports_dir, self.root_path / "logs"):
            p.mkdir(parents=True, exist_ok=True)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=None)
    ap.add_argument("--v12-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index-device", default="cpu")
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--lambda-dual", type=float, default=LAMBDA_DUAL_DEFAULT)
    ap.add_argument("--cg-iters", type=int, default=CG_ITERS_DEFAULT)
    ap.add_argument("--method-tag", default="v15a_null")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> V15Config:
    return V15Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        lambda_dual=ns.lambda_dual,
        cg_iters=ns.cg_iters,
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
