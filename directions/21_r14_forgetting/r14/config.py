"""R14 TSR-OPD. CLOSED 2026-08-20: KILL_R14. Do not implement replay.

A0 forgetting matrix: current banks fit (ρ_local=1, mean G≈0.19) but median
F-hat is negative — later Top-32 OPD keeps lowering KL on earlier banks.
No 0.91→0.55 correction collapse. R13 spatial selection remains PARK.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.r12.a1_config import PROTOCOL, add_a1_args, default_r12_root, default_v12_root
from opera.r13.config import K_SLATE, M_POOL, SEED, STUDENT_KEY, TEACHER_KEY

METHOD_NAME = "TSR-OPD"
METHOD_LONG = "Temporal Support Replay for Retrieval Distillation"
A0_HYPOTHESIS = (
    "The problem is not that each OPD slate is too narrow spatially; "
    "it may be that OPD discards useful supervision temporally."
)
A0_SEEDS = (13, 17, 29)
A0_D_ON = 8000
ARM = "top32"


def cell_id(seed: int) -> str:
    return f"r14a0_top32_base_L6_d{A0_D_ON}_z{seed}_{PROTOCOL}"


# GO_R14_A0 / KILL_R14. Scale is confirmed after the matrix exists.
FHAT_MEDIAN_GO = 0.20
FHAT_MEDIAN_KILL = 0.05
RCORR_KILL_MIN = 0.90
FIT_RHO_MIN = 0.80
R14_A0_DECISION = "KILL_R14"

# B1 locked until GO_R14_A0. Equal 256 steps; replay shares the batch, not extra steps.
B1_ARMS = ("strict", "replay25", "replay50", "recent25")
B1_LAMBDA = {"strict": 0.0, "replay25": 0.25, "replay50": 0.50, "recent25": 0.25}


def default_r14_root() -> str:
    if os.environ.get("R14_ROOT"):
        return os.environ["R14_ROOT"]
    return str(Path.cwd() / "r14_work")


@dataclass
class R14Config:
    v12_root: str = field(default_factory=default_v12_root)
    r12_root: str = field(default_factory=default_r12_root)
    r14_root: str = field(default_factory=default_r14_root)
    device: str = "cuda"
    index_device: str = "cuda"
    encode_batch: int = 256
    teacher_batch: int = 128
    seed: int = SEED
    m: int = M_POOL
    k: int = K_SLATE
    smoke: bool = False

    @property
    def path(self) -> Path:
        return Path(self.r14_root)

    @property
    def reports(self) -> Path:
        return self.path / "reports"

    @property
    def cells_dir(self) -> Path:
        return self.path / "cells"

    def ensure_dirs(self) -> None:
        for p in (self.reports, self.cells_dir):
            p.mkdir(parents=True, exist_ok=True)


def add_r14_args(ap: argparse.ArgumentParser) -> None:
    add_a1_args(ap)
    ap.add_argument("--r14-root", default=None)
    ap.add_argument("--cell-seed", type=int, default=None)


def r14_from_args(ns: argparse.Namespace) -> R14Config:
    return R14Config(
        v12_root=ns.v12_root or default_v12_root(),
        r12_root=ns.r12_root or default_r12_root(),
        r14_root=getattr(ns, "r14_root", None) or default_r14_root(),
        device=ns.device,
        index_device=ns.index_device,
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        m=64 if getattr(ns, "smoke", False) else M_POOL,
        k=16 if getattr(ns, "smoke", False) else K_SLATE,
        smoke=bool(getattr(ns, "smoke", False)),
    )
