"""R6 config."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    DESIGN_PAIR_STUDENT,
    DESIGN_PAIR_TEACHER,
    GRAD_CLIP,
    MAX_SEQ_LENGTH,
    TEACHER_MAX_LENGTH,
    git_commit,
)

K_SWEEP_DEFAULT = (32, 64, 128, 256)
LR_DEFAULT = 5e-2
STEPS_DEFAULT = 2000


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("R6_ROOT"):
        return os.environ["R6_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "r6")
    return str(Path.cwd() / "r6_work")


@dataclass
class R6Config:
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
    lr: float = LR_DEFAULT
    steps: int = STEPS_DEFAULT
    grad_clip: float = GRAD_CLIP
    method_tag: str = "r6_free_query"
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
    ap.add_argument("--lr", type=float, default=LR_DEFAULT)
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--method-tag", default="r6_free_query")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> R6Config:
    return R6Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        r1_root=getattr(ns, "r1_root", None) or env_path("R1_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        lr=ns.lr,
        steps=ns.steps,
        grad_clip=getattr(ns, "grad_clip", GRAD_CLIP),
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
