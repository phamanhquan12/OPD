"""R4 config."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    DESIGN_PAIR_STUDENT,
    DESIGN_PAIR_TEACHER,
    GRAD_CLIP,
    LR,
    MAX_SEQ_LENGTH,
    TEACHER_MAX_LENGTH,
    WEIGHT_DECAY,
    git_commit,
)

K_SWEEP_DEFAULT = (8, 16, 32, 64, 128, 256)
RANK_R_DEFAULT = 384
TRAIN_STEPS_DEFAULT = 1000


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("R4_ROOT"):
        return os.environ["R4_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "r4")
    return str(Path.cwd() / "r4_work")


@dataclass
class R4Config:
    root: str = field(default_factory=default_root)
    v12_root: str = field(default_factory=lambda: env_path("V12_ROOT", "") or "")
    r1_root: str = field(default_factory=lambda: env_path("R1_ROOT", "") or "")
    teacher: str = DESIGN_PAIR_TEACHER
    student: str = DESIGN_PAIR_STUDENT
    pair_name: str = "bge_m3__minilm"
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    seed: int = 13
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 64
    fake_teacher: bool = False
    als_iters: int = 25
    rank_r: int = RANK_R_DEFAULT
    train_steps: int = TRAIN_STEPS_DEFAULT
    checkpoint_every: int = 500
    skip_train: bool = False
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    grad_clip: float = GRAD_CLIP
    method_tag: str = "r4_sufficiency"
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
    def r1_root_path(self) -> Path:
        if self.r1_root:
            return Path(self.r1_root)
        return self.root_path.parent / "r1"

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
    ap.add_argument("--r1-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index-device", default="cpu")
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--als-iters", type=int, default=25)
    ap.add_argument("--rank-r", type=int, default=RANK_R_DEFAULT)
    ap.add_argument("--train-steps", type=int, default=TRAIN_STEPS_DEFAULT)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--method-tag", default="r4_sufficiency")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> R4Config:
    return R4Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        r1_root=getattr(ns, "r1_root", None) or env_path("R1_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        als_iters=ns.als_iters,
        rank_r=ns.rank_r,
        train_steps=ns.train_steps,
        checkpoint_every=ns.checkpoint_every,
        skip_train=bool(getattr(ns, "skip_train", False)),
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
