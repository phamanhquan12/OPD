"""R12-A0 config. Synthetic only."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

R_S = (2, 4, 8)
R_T = (2, 4, 8, 16)
D_ON = (64, 256, 1024)
R_TRUE = 16
N_DOCS = 2048
K = 32
N_EVAL = 256
N_SEEDS = 3
GOLD_K = 10


def default_root() -> str:
    if os.environ.get("R12_ROOT"):
        return os.environ["R12_ROOT"]
    return str(Path.cwd() / "r12_work")


@dataclass
class R12Config:
    root: str = field(default_factory=default_root)
    r_true: int = R_TRUE
    n_docs: int = N_DOCS
    k: int = K
    n_eval: int = N_EVAL
    n_seeds: int = N_SEEDS
    gold_k: int = GOLD_K
    lr: float = 5e-2
    tau: float = 1.0
    seed: int = 13
    device: str = "cpu"

    @property
    def root_path(self) -> Path:
        return Path(self.root)

    @property
    def reports_dir(self) -> Path:
        return self.root_path / "reports"

    def ensure_dirs(self) -> None:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        (self.root_path / "runs").mkdir(parents=True, exist_ok=True)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=None)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=13)


def config_from_args(ns: argparse.Namespace) -> R12Config:
    return R12Config(
        root=ns.root or default_root(),
        n_seeds=ns.n_seeds,
        device=ns.device,
        seed=ns.seed,
    )
