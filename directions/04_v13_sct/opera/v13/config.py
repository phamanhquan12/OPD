"""V13 path layout and exploratory hyperparameters.

Does not mutate V12 confirmatory artifacts. Root defaults to $V13_ROOT or
sibling of V12 under the same Drive tree.
"""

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
    # Prefer explicit V13 root; else nest under V12_ROOT/../v13 or cwd.
    if os.environ.get("V13_ROOT"):
        return os.environ["V13_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "v13")
    return str(Path.cwd() / "v13_work")


# Soft ranking margin / hinge scale — calibrated on design later; Stage A uses defaults.
GAMMA_DEFAULT = 0.05
LAMBDA_H_DEFAULT = 1.0
LAMBDA_STAR_DEFAULT = 0.1
SOLVER_MAX_ITERS = 200
SOLVER_TOL = 1e-6
SOLVER_LR = 1.0  # prox step for F-smooth part (strongly convex with L=1+...)

SPECTRUM_RANKS = (1, 2, 4, 8)


@dataclass
class V13Config:
    root: str = field(default_factory=default_root)
    # Reuse V12 data/index/checkpoints by pointing v12_root at the frozen tree.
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
    lambda_star: float = LAMBDA_STAR_DEFAULT
    solver_max_iters: int = SOLVER_MAX_ITERS
    solver_tol: float = SOLVER_TOL
    solver_lr: float = SOLVER_LR
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 32
    fake_teacher: bool = False
    method_tag: str = "sct_explore"
    git_commit: str = field(default_factory=git_commit)

    @property
    def root_path(self) -> Path:
        return Path(self.root)

    @property
    def v12_root_path(self) -> Path:
        if self.v12_root:
            return Path(self.v12_root)
        # Convention: Drive OPD/v12 sits beside OPD/v13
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
    ap.add_argument("--root", default=None, help="V13_ROOT (runs/reports)")
    ap.add_argument("--v12-root", default=None, help="Frozen V12 tree (data/index/ckpts/h1)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index-device", default="cpu")
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--gamma", type=float, default=GAMMA_DEFAULT)
    ap.add_argument("--lambda-h", type=float, default=LAMBDA_H_DEFAULT)
    ap.add_argument("--lambda-star", type=float, default=LAMBDA_STAR_DEFAULT)
    ap.add_argument("--method-tag", default="sct_explore")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> V13Config:
    root = ns.root or default_root()
    v12 = getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or ""
    return V13Config(
        root=root,
        v12_root=v12,
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        gamma=ns.gamma,
        lambda_h=ns.lambda_h,
        lambda_star=ns.lambda_star,
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
