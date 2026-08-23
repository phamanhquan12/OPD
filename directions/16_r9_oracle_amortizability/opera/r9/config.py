"""R9 config."""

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

K_ORACLE_DEFAULT = 256
N_FOLDS_DEFAULT = 4
REL_TOL_DEFAULT = 1e-4
RIDGE_DEFAULT = 1.0
MLP_STEPS_DEFAULT = 2000
MLP_LR_DEFAULT = 1e-3
ENCODER_STEPS_DEFAULT = 2000


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("R9_ROOT"):
        return os.environ["R9_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "r9")
    return str(Path.cwd() / "r9_work")


@dataclass
class R9Config:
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
    k: int = K_ORACLE_DEFAULT
    n_folds: int = N_FOLDS_DEFAULT
    rel_tol: float = REL_TOL_DEFAULT
    ridge: float = RIDGE_DEFAULT
    mlp_steps: int = MLP_STEPS_DEFAULT
    mlp_lr: float = MLP_LR_DEFAULT
    mlp_hidden: int = 256
    encoder_steps: int = ENCODER_STEPS_DEFAULT
    encoder_lr: float = LR
    encoder_wd: float = WEIGHT_DECAY
    encoder_batch: int = 128
    grad_clip: float = GRAD_CLIP
    skip_encoder: bool = False
    method_tag: str = "r9_amortizability"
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
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--k", type=int, default=K_ORACLE_DEFAULT)
    ap.add_argument("--n-folds", type=int, default=N_FOLDS_DEFAULT)
    ap.add_argument("--ridge", type=float, default=RIDGE_DEFAULT)
    ap.add_argument("--mlp-steps", type=int, default=MLP_STEPS_DEFAULT)
    ap.add_argument("--mlp-lr", type=float, default=MLP_LR_DEFAULT)
    ap.add_argument("--encoder-steps", type=int, default=ENCODER_STEPS_DEFAULT)
    ap.add_argument("--encoder-lr", type=float, default=LR)
    ap.add_argument("--skip-encoder", action="store_true")
    ap.add_argument("--method-tag", default="r9_amortizability")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> R9Config:
    return R9Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        r1_root=getattr(ns, "r1_root", None) or env_path("R1_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        seed=ns.seed,
        k=ns.k,
        n_folds=ns.n_folds,
        ridge=ns.ridge,
        mlp_steps=ns.mlp_steps,
        mlp_lr=ns.mlp_lr,
        encoder_steps=ns.encoder_steps,
        encoder_lr=ns.encoder_lr,
        skip_encoder=bool(getattr(ns, "skip_encoder", False)),
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
