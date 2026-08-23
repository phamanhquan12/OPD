"""R13 SC-OPD. CLOSED 2026-08-20: PARK_R13_B1. Stop spatial support selection.

Top32 ≈ ScoreCover ≈ SC ≈ RankBands; Random32 < 0. Cross-boundary teacher
constraints (0 → ~20–26 / slate) did not beat standard OPD. Do not add Qwen.
Next hypothesis is R14 TSR-OPD (temporal support replay), A0 first.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.r12.a1_config import add_a1_args, default_r12_root, default_v12_root

METHOD_NAME = "SC-OPD"
METHOD_LONG = "Budgeted Support-Coverage On-Policy Distillation"
STUDENT_KEY = "base"
TEACHER_KEY = "L6"
M_POOL = 256
K_SLATE = 32
H_HEAD = 8
N_QUERIES = 2000
N_BINS = 8
SEED = 13

# GO_R13_A0 (frozen before the run)
OUT_MASS_MEDIAN_MIN = 0.10
I32_MEAN_MIN = 0.05
COV_GAP_MIN = 0.15
ETA_MIN = 0.30
RANDOM_DOMINANCE = 0.05  # Random coverage minus SC; above this, do not defend SC

# R13-B1. Hypothesis after A0: ranking structure, not teacher mass.
# Method: Head-Anchored Student Support Coverage. Selection is f(s_θ, r_θ) only.
B1_HYPOTHESIS = (
    "Standard Top-K OPD hides useful cross-boundary ranking constraints. "
    "A budgeted selector must preserve the current head and cover broader student support."
)
B1_ARMS = (
    "top32",
    "random32",
    "scorecover32",
    "headrandom",
    "sc",
    "rankbands",
)
B1_SEEDS = (13, 17, 29)
B1_D_ON = 8000
DELTA_SC_TOP32_MIN = 0.003  # mean nDCG@10 over 3 paired seeds
FLAT_ABS = 0.002
HEADRANDOM_EPS = 0.0015
RANK_WIN = 0.003
R13_B1_DECISION = "PARK_R13_B1"
R13_B1_CLOSED = (
    "Spatial support selection is done. mean(SC-Top32)=-0.00034; "
    "Top32≈ScoreCover≈SC≈RankBands; Random<0. Do not implement another selector."
)


def default_r13_root() -> str:
    if os.environ.get("R13_ROOT"):
        return os.environ["R13_ROOT"]
    return str(Path.cwd() / "r13_work")


@dataclass
class R13Config:
    v12_root: str = field(default_factory=default_v12_root)
    r12_root: str = field(default_factory=default_r12_root)
    r13_root: str = field(default_factory=default_r13_root)
    device: str = "cuda"
    index_device: str = "cuda"
    encode_batch: int = 256
    teacher_batch: int = 128
    seed: int = SEED
    m: int = M_POOL
    k: int = K_SLATE
    h: int = H_HEAD
    n_queries: int = N_QUERIES
    smoke: bool = False
    arm: str = "sc"

    @property
    def path(self) -> Path:
        return Path(self.r13_root)

    @property
    def reports(self) -> Path:
        return self.path / "reports"

    @property
    def cells_dir(self) -> Path:
        return self.path / "cells"

    def ensure_dirs(self) -> None:
        for p in (self.reports, self.cells_dir):
            p.mkdir(parents=True, exist_ok=True)


def add_r13_args(ap: argparse.ArgumentParser) -> None:
    add_a1_args(ap)
    ap.add_argument("--r13-root", default=None)
    ap.add_argument("--arm", default=None, choices=list(B1_ARMS))
    ap.add_argument("--cell-seed", type=int, default=None)


def r13_from_args(ns: argparse.Namespace) -> R13Config:
    nq = 32 if getattr(ns, "smoke", False) else N_QUERIES
    m = 64 if getattr(ns, "smoke", False) else M_POOL
    k = 16 if getattr(ns, "smoke", False) else K_SLATE
    h = 4 if getattr(ns, "smoke", False) else H_HEAD
    return R13Config(
        v12_root=ns.v12_root or default_v12_root(),
        r12_root=ns.r12_root or default_r12_root(),
        r13_root=getattr(ns, "r13_root", None) or default_r13_root(),
        device=ns.device,
        index_device=ns.index_device,
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        m=m,
        k=k,
        h=h,
        n_queries=nq,
        smoke=bool(getattr(ns, "smoke", False)),
        arm=getattr(ns, "arm", None) or "sc",
    )
