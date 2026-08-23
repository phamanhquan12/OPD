"""R11 config — CP-OPD Stage A diagnostic."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    DESIGN_PAIR_STUDENT,
    DESIGN_PAIR_TEACHER,
    H1_LATE_STEP,
    K_DEFAULT,
    MAX_SEQ_LENGTH,
    TEACHER_MAX_LENGTH,
    git_commit,
)

M_DEFAULT = 8
N_QUERIES_DEFAULT = 2048
N_SMOKE = 32
ALPHA = 0.05
H0_MIN_MEDIAN_STD = 1e-3
UNRESOLVED_MIN = 0.10
AUROC_DELTA_MIN = 0.03


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("R11_ROOT"):
        return os.environ["R11_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "r11")
    return str(Path.cwd() / "r11_work")


@dataclass
class R11Config:
    root: str = field(default_factory=default_root)
    v12_root: str = field(default_factory=lambda: env_path("V12_ROOT", "") or "")
    teacher: str = DESIGN_PAIR_TEACHER
    student: str = DESIGN_PAIR_STUDENT
    pair_name: str = "bge_m3__minilm"
    k: int = K_DEFAULT
    m: int = M_DEFAULT
    n_queries: int = N_QUERIES_DEFAULT
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    seed: int = 13
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 64
    fake_teacher: bool = False
    smoke: bool = False
    skip_ckpt5000: bool = False
    method_tag: str = "r11_cp_diagnostic"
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

    def ckpts(self) -> tuple[int, ...]:
        if self.smoke:
            return (0,)
        if self.skip_ckpt5000:
            return (0,)
        return (0, H1_LATE_STEP)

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
    ap.add_argument("--m", type=int, default=M_DEFAULT)
    ap.add_argument("--n-queries", type=int, default=N_QUERIES_DEFAULT)
    ap.add_argument("--method-tag", default="r11_cp_diagnostic")
    ap.add_argument("--fake-teacher", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-ckpt5000", action="store_true")


def config_from_args(ns: argparse.Namespace) -> R11Config:
    cfg = R11Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=getattr(ns, "teacher_batch", 64),
        seed=ns.seed,
        k=ns.k,
        m=ns.m,
        n_queries=ns.n_queries,
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
        smoke=bool(getattr(ns, "smoke", False)),
        skip_ckpt5000=bool(getattr(ns, "skip_ckpt5000", False)),
    )
    if cfg.smoke:
        cfg.n_queries = min(cfg.n_queries, N_SMOKE)
        cfg.m = min(cfg.m, 4)
    return cfg
