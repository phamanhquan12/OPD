"""R12-A1 protocol. Real BGE × MiniLM diagnostic; not a method.

Do not treat MiniLM depth as a capacity match to BGE size.
T*(S) is measured, not preregistered.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    GRAD_CLIP,
    K_DEFAULT,
    LR,
    MAX_SEQ_LENGTH,
    TEACHER_MAX_LENGTH,
    WEIGHT_DECAY,
    env_path,
)

# Capacity axis: one family, three published sizes. Not matched to L2/L4/L6.
STUDENTS = {
    "small": "BAAI/bge-small-en-v1.5",
    "base": "BAAI/bge-base-en-v1.5",
    "large": "BAAI/bge-large-en-v1.5",
}

# Quality ladder in one CE family. Strength is empirical Q_T, not layer count.
TEACHERS = {
    "L2": "cross-encoder/ms-marco-MiniLM-L-2-v2",
    "L4": "cross-encoder/ms-marco-MiniLM-L-4-v2",
    "L6": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}

PROBE_STUDENT = "sentence-transformers/all-MiniLM-L6-v2"

SEEDS = (13, 17, 29)
D_LOW = 2000
D_HIGH = 8000
N_STAGES = 4
BATCH_QUERIES = 32
STEPS = 256  # 256 * 32 = 8192 consumed KD slates; equal compute
CONSUMED = STEPS * BATCH_QUERIES
STAGE_UNIQUE = {D_LOW: D_LOW // N_STAGES, D_HIGH: D_HIGH // N_STAGES}  # 500, 2000
FIT_N = 256
LADDER_CAND_K = 100
CALIB_N = 500
K = K_DEFAULT
N_TOP = 10
H_STAR_FRAC = 0.5  # same V12 convention; τ_T fit so median H matches this
DISAGREE_MIN = 0.05  # adjacent teachers must differ on ≥5% of slate pairs

# A1.1: query-only OPD. Invalid 54-cell grid used a shared trainable tower
# against a stale index and swapped τ. New cells are tagged qonly so those
# done.json files cannot be reused.
PROTOCOL = "qonly"
PROTOCOL_CLAIM = (
    "query-side OPD with frozen document encoder/index; not a fully refreshed "
    "shared-tower student until that protocol is run separately"
)

LR_A1 = LR
WD_A1 = WEIGHT_DECAY
CLIP_A1 = GRAD_CLIP


@dataclass(frozen=True)
class Taus:
    """Named temperatures. Never unpack a bare (tau_t, tau_s) tuple."""

    tau_s: float
    tau_t: float

    def as_dict(self) -> dict:
        return {"tau_s": self.tau_s, "tau_t": self.tau_t}

    def __iter__(self):
        raise TypeError("Taus is named; use .tau_s and .tau_t, never unpack")


def default_v12_root() -> str:
    return env_path("V12_ROOT", str(Path.cwd() / "v12_work")) or str(Path.cwd() / "v12_work")


def default_r12_root() -> str:
    if os.environ.get("R12_ROOT"):
        return os.environ["R12_ROOT"]
    return str(Path.cwd() / "r12_work")


@dataclass
class A1Config:
    v12_root: str = field(default_factory=default_v12_root)
    r12_root: str = field(default_factory=default_r12_root)
    device: str = "cuda"
    index_device: str = "cuda"
    encode_batch: int = 256
    teacher_batch: int = 128
    seed: int = 13
    k: int = K
    steps: int = STEPS
    batch_queries: int = BATCH_QUERIES
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    lr: float = LR_A1
    weight_decay: float = WD_A1
    grad_clip: float = CLIP_A1
    smoke: bool = False

    @property
    def r12_path(self) -> Path:
        return Path(self.r12_root)

    @property
    def reports(self) -> Path:
        return self.r12_path / "reports"

    @property
    def cells_dir(self) -> Path:
        return self.r12_path / "cells"

    @property
    def inits_dir(self) -> Path:
        return self.r12_path / "inits"

    def ensure_dirs(self) -> None:
        for p in (self.reports, self.cells_dir, self.inits_dir):
            p.mkdir(parents=True, exist_ok=True)


def add_a1_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--v12-root", default=None)
    ap.add_argument("--r12-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index-device", default="cuda")
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--smoke", action="store_true")


def a1_from_args(ns: argparse.Namespace) -> A1Config:
    return A1Config(
        v12_root=ns.v12_root or default_v12_root(),
        r12_root=ns.r12_root or default_r12_root(),
        device=ns.device,
        index_device=ns.index_device,
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        smoke=bool(getattr(ns, "smoke", False)),
    )


def cell_id(student_key: str, teacher_key: str, d_on: int, seed: int,
            protocol: str = PROTOCOL) -> str:
    return f"s{student_key}_t{teacher_key}_d{d_on}_z{seed}_{protocol}"
