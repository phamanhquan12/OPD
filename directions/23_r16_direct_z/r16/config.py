"""R16 Direct-z oracle. CLOSED doors: R11–R15. Do not revisit OPERA.

A0 measures the retrieval ceiling latent in MiniLM Top-32 scores when each
query embedding may move independently on the unit sphere. No encoder
training. AQR-OPD is locked until GO_R16_AMORTIZATION.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.r12.a1_config import add_a1_args, default_r12_root, default_v12_root
from opera.r13.config import SEED, STUDENT_KEY, TEACHER_KEY, default_r13_root

METHOD_NAME = "Direct-z"
METHOD_LONG = "Direct Query-Space Oracle"
STUDENT_KEY = STUDENT_KEY
TEACHER_KEY = TEACHER_KEY
SEED = SEED

A0_HYPOTHESIS = (
    "We do not know whether MiniLM Top-32 scores contain only ~+0.003 nDCG "
    "or contain much more that encoder training fails to amortize. Direct "
    "unit-sphere refinement of each query embedding on a frozen C_0 is the "
    "embedding-space ceiling of that same teacher signal."
)

# Held-out official MS MARCO passage dev (has qrels). Not the R13 train 8k.
N_MARCO = 2000
K_SLATE = 32
EVAL_K = 256
REFINE_STEPS = 50
REFINE_LR = 0.05
REFINE_OPT = "sphere_sgd_bt"
LOG_EVERY = 10
A0_SEED = 13
OPD_SEEDS = (13, 17, 29)

# Trajectory checkpoints (includes 0 and REFINE_STEPS)
def log_steps(steps: int = REFINE_STEPS, every: int = LOG_EVERY) -> tuple[int, ...]:
    xs = list(range(0, steps + 1, every))
    if xs[-1] != steps:
        xs.append(steps)
    return tuple(xs)

# GO_R16_AMORTIZATION / KILL_LOCAL_TOP32_PROGRAM (frozen before the run)
DELTA_FROZEN_MIN = 0.010
DELTA_OPD_MIN = 0.005
KL_FIT_DROP = 0.30
KL_DEAD_DROP = 0.15

R16_A0_DECISION = "PENDING"

# AQR locked. Not implemented in A0. Novelty vs TOUR/ReFIT/TTT-Embed is unclaimed.
AQR_LOCKED = True

DO_NOT = (
    "revisit OPERA / relation alignment / R15",
    "another selector, replay, capacity, or uncertainty experiment",
    "implement AQR-OPD before GO_R16_AMORTIZATION",
    "refresh C_0 during refinement (one Top-32 teacher set)",
    "claim query-embedding refinement is novel (TOUR, ReFIT, TTT-Embed)",
    "Qwen",
    "train encoder parameters in A0",
    "unlock a method from ΔnDCG ≈ +0.001",
)


def default_r16_root() -> str:
    if os.environ.get("R16_ROOT"):
        return os.environ["R16_ROOT"]
    return str(Path.cwd() / "r16_work")


@dataclass
class R16Config:
    v12_root: str = field(default_factory=default_v12_root)
    r12_root: str = field(default_factory=default_r12_root)
    r13_root: str = field(default_factory=default_r13_root)
    r16_root: str = field(default_factory=default_r16_root)
    device: str = "cuda"
    index_device: str = "cuda"
    encode_batch: int = 256
    teacher_batch: int = 128
    seed: int = A0_SEED
    n_marco: int = N_MARCO
    k: int = K_SLATE
    eval_k: int = EVAL_K
    steps: int = REFINE_STEPS
    lr: float = REFINE_LR
    smoke: bool = False

    @property
    def path(self) -> Path:
        return Path(self.r16_root)

    @property
    def reports(self) -> Path:
        return self.path / "reports"

    def ensure_dirs(self) -> None:
        self.reports.mkdir(parents=True, exist_ok=True)


def add_r16_args(ap: argparse.ArgumentParser) -> None:
    add_a1_args(ap)
    ap.add_argument("--r13-root", default=None)
    ap.add_argument("--r16-root", default=None)


def r16_from_args(ns: argparse.Namespace) -> R16Config:
    smoke = bool(getattr(ns, "smoke", False))
    return R16Config(
        v12_root=ns.v12_root or default_v12_root(),
        r12_root=ns.r12_root or default_r12_root(),
        r13_root=getattr(ns, "r13_root", None) or default_r13_root(),
        r16_root=getattr(ns, "r16_root", None) or default_r16_root(),
        device=ns.device,
        index_device=ns.index_device,
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        n_marco=32 if smoke else N_MARCO,
        k=16 if smoke else K_SLATE,
        eval_k=64 if smoke else EVAL_K,
        steps=10 if smoke else REFINE_STEPS,
        lr=REFINE_LR,
        smoke=smoke,
    )
