"""V14 paths. Reuses frozen V12 tree; writes under V14_ROOT."""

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
    git_commit,
)


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("V14_ROOT"):
        return os.environ["V14_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "v14")
    return str(Path.cwd() / "v14_work")


LAMBDA_P_DEFAULT = 1e-2
CG_ITERS_DEFAULT = 25
GAMMA_DEFAULT = 0.05
LAMBDA_H_DEFAULT = 1.0
PARAM_SCOPE_DEFAULT = "last2"


@dataclass
class V14Config:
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
    seed: int = 13
    gamma: float = GAMMA_DEFAULT
    lambda_h: float = LAMBDA_H_DEFAULT
    lambda_p: float = LAMBDA_P_DEFAULT
    cg_iters: int = CG_ITERS_DEFAULT
    param_scope: str = PARAM_SCOPE_DEFAULT
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 32
    fake_teacher: bool = False
    method_tag: str = "v14a_realizability"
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
    ap.add_argument("--gamma", type=float, default=GAMMA_DEFAULT)
    ap.add_argument("--lambda-h", type=float, default=LAMBDA_H_DEFAULT)
    ap.add_argument("--lambda-p", type=float, default=LAMBDA_P_DEFAULT)
    ap.add_argument("--cg-iters", type=int, default=CG_ITERS_DEFAULT)
    ap.add_argument("--param-scope", default=PARAM_SCOPE_DEFAULT,
                    choices=("last2", "full"))
    ap.add_argument("--method-tag", default="v14a_realizability")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> V14Config:
    return V14Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        gamma=ns.gamma,
        lambda_h=ns.lambda_h,
        lambda_p=ns.lambda_p,
        cg_iters=ns.cg_iters,
        param_scope=getattr(ns, "param_scope", PARAM_SCOPE_DEFAULT),
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
