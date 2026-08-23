"""R10 config — transfer-utility critic POC."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    DESIGN_PAIR_STUDENT,
    DESIGN_PAIR_TEACHER,
    GRAD_CLIP,
    H1_EARLY_STEP,
    H1_LATE_STEP,
    H1_MID_STEP,
    K_DEFAULT,
    LR,
    MAX_SEQ_LENGTH,
    N_DEFAULT,
    TAU_R,
    TEACHER_MAX_LENGTH,
    WEIGHT_DECAY,
    git_commit,
)

CKPTS_DEFAULT = (0, H1_EARLY_STEP, H1_MID_STEP, H1_LATE_STEP)
N_SRC_TRAIN_DEFAULT = 96
N_SRC_TEST_DEFAULT = 32
N_PROBE_TRAIN_DEFAULT = 16
N_PROBE_TEST_DEFAULT = 16
SMOKE_N_SRC_TRAIN = 16
SMOKE_N_SRC_TEST = 8
SMOKE_N_PROBE_TRAIN = 4
SMOKE_N_PROBE_TEST = 4
PACK_CHUNK = 32

SPEARMAN_GO = 0.20
SPEARMAN_MARGINAL = 0.15
DELTA_VS_BASELINE = 0.08
DELTA_VS_SOURCE = 0.05
AUROC_GO = 0.60


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("R10_ROOT"):
        return os.environ["R10_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "r10")
    return str(Path.cwd() / "r10_work")


@dataclass
class R10Config:
    root: str = field(default_factory=default_root)
    v12_root: str = field(default_factory=lambda: env_path("V12_ROOT", "") or "")
    teacher: str = DESIGN_PAIR_TEACHER
    student: str = DESIGN_PAIR_STUDENT
    pair_name: str = "bge_m3__minilm"
    k: int = K_DEFAULT
    n: int = N_DEFAULT
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    grad_clip: float = GRAD_CLIP
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    tau_r: float = TAU_R
    seed: int = 13
    n_src_train: int = N_SRC_TRAIN_DEFAULT
    n_src_test: int = N_SRC_TEST_DEFAULT
    n_probe_train: int = N_PROBE_TRAIN_DEFAULT
    n_probe_test: int = N_PROBE_TEST_DEFAULT
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 64
    fake_teacher: bool = False
    smoke: bool = False
    mlp_hidden: int = 128
    mlp_steps: int = 3000
    mlp_lr: float = 1e-3
    method_tag: str = "r10_transfer_utility"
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

    @property
    def n_src(self) -> int:
        return int(self.n_src_train) + int(self.n_src_test)

    @property
    def n_probe(self) -> int:
        return int(self.n_probe_train) + int(self.n_probe_test)

    def ckpts(self) -> tuple[int, ...]:
        if self.smoke:
            return (H1_MID_STEP,)
        return CKPTS_DEFAULT

    def ensure_dirs(self) -> None:
        for p in (self.runs_dir, self.reports_dir, self.root_path / "logs"):
            p.mkdir(parents=True, exist_ok=True)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=None)
    ap.add_argument("--v12-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index-device", default="cpu")
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--n-src-train", type=int, default=N_SRC_TRAIN_DEFAULT)
    ap.add_argument("--n-src-test", type=int, default=N_SRC_TEST_DEFAULT)
    ap.add_argument("--n-probe-train", type=int, default=N_PROBE_TRAIN_DEFAULT)
    ap.add_argument("--n-probe-test", type=int, default=N_PROBE_TEST_DEFAULT)
    ap.add_argument("--mlp-steps", type=int, default=3000)
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--method-tag", default="r10_transfer_utility")
    ap.add_argument("--fake-teacher", action="store_true")
    ap.add_argument("--smoke", action="store_true")


def config_from_args(ns: argparse.Namespace) -> R10Config:
    cfg = R10Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=getattr(ns, "teacher_batch", 64),
        seed=ns.seed,
        k=ns.k,
        n_src_train=ns.n_src_train,
        n_src_test=ns.n_src_test,
        n_probe_train=ns.n_probe_train,
        n_probe_test=ns.n_probe_test,
        mlp_steps=ns.mlp_steps,
        mlp_hidden=ns.mlp_hidden,
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
        smoke=bool(getattr(ns, "smoke", False)),
    )
    if cfg.smoke:
        cfg.n_src_train = min(cfg.n_src_train, SMOKE_N_SRC_TRAIN)
        cfg.n_src_test = min(cfg.n_src_test, SMOKE_N_SRC_TEST)
        cfg.n_probe_train = min(cfg.n_probe_train, SMOKE_N_PROBE_TRAIN)
        cfg.n_probe_test = min(cfg.n_probe_test, SMOKE_N_PROBE_TEST)
        cfg.mlp_steps = min(cfg.mlp_steps, 400)
    return cfg
