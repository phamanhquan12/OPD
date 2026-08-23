"""R15 OPERA. A0 geometry preflight; B1 locked.

After KILL_R14: stop choosing which teacher signals to show. Test whether
row-wise OPD leaves the teacher's cross-query geometry unaligned in the
student embedding space.

Do not claim "first relational KD for embedding models". EmbedDistill, LEAF,
and EMO already distill geometry from teacher representations. The narrower
claim, if A0 and B1 pass: geometry induced from black-box cross-encoder
scores T(q,d) via shared document probes, on student-generated retrieval
states, with no teacher hidden states.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.r12.a1_config import add_a1_args, default_r12_root, default_v12_root
from opera.r13.config import SEED, STUDENT_KEY, TEACHER_KEY, default_r13_root

METHOD_NAME = "OPERA"
METHOD_LONG = "On-Policy Embedding Relation Alignment"
STUDENT_KEY = STUDENT_KEY
TEACHER_KEY = TEACHER_KEY
SEED = SEED

A0_HYPOTHESIS = (
    "Row-wise OPD learns each query independently, while a bi-encoder must "
    "learn one globally coherent embedding geometry. Queries the teacher "
    "treats as behaviorally similar should occupy similar regions of the "
    "student embedding space; reverse-KL does not say this."
)

# A0 diagnostic. Thousands of teacher scores, not a two-day train.
N_QUERIES = 512
M_ANCHORS = 32
K_RETRIEVE = 32
TEACHER_PREF_K = 8
A0_SEED = 13
POST_SEEDS = (13, 17, 29)

# Q1 structure of R^T (off-diagonal cosine of row-zscored teacher signatures)
RT_STD_MIN = 0.08
RT_STD_KILL = 0.04
RT_MEAN_MAX = 0.90
RT_MEAN_KILL = 0.95

# Q2 R^T vs overlap of teacher-preferred documents
SPEARMAN_MIN = 0.20
SPEARMAN_KILL = 0.10

# Q3 CKA(Z_Q, T̃) after ordinary Top-32 OPD. Ceiling is 1.
CKA_POST_MAX = 0.70
CKA_POST_KILL = 0.75
CKA_PRE_KILL = 0.70
G_REL_MAX = 0.15
G_REL_KILL = 0.20
KL_DROP_MIN = 0.05

R15_A0_DECISION = "KILL_R15_A0"
R15_A0_CLOSED = (
    "Registered A0 Q2 fired (local teacher-preferred Jaccard Spearman≈0). "
    "That metric is degenerate on MS MARCO (disjoint supports; gold Jaccard≡0). "
    "Do not relabel A0 as GO_R15_A0. Q1 structure and Q3 CKA-gap remain facts. "
    "A0b is a new prospective Q2, not a moved goalpost on the same statistic."
)

# A0b: cross-probe functional consistency. New diagnostic; B1 still locked.
A0B_HYPOTHESIS = (
    "Teacher query geometry estimated from one student-only probe set should "
    "predict teacher relations on a disjoint probe set, and should relate to "
    "independent local reverse-KL update directions on each query's own Top-32."
)
A0B_ANCHOR_SEED = 29  # independent of A0's seed-13 anchors; student-only
M_A = 32
M_B = 128
NN_KS = (5, 10, 20)
NN_PRIMARY_K = 10
N_BOOT = 200
N_SHUFFLE = 100
RHO_CROSSPROBE_MIN = 0.20  # not the A0 probe-Jaccard 0.478
DECILE = 0.10
R15_A0B_DECISION = "KILL_R15_FINAL"
R15_A0B_CLOSED = (
    "ρ(R^A,R^B)=0.173 < 0.20 (boot 95% CI [0.093, 0.241]). "
    "NNOverlap@10=0.163 beats shuffle p95=0.024, but local reverse-KL "
    "gradient cosine is unrelated to R^A (decile Δ=0.0006, CI includes 0; "
    "ρ(R^A,G)=0.001). Functional teacher geometry is not operational for "
    "the student. Do not implement OPERA B1."
)

# B1 closed. KILL_R15_FINAL. Do not implement the 12-run factorial.
B1_LOCKED = True
B1_ARMS = ("top32", "top24", "top24_anchor8", "opera")
B1_SEEDS = (13, 17, 29)
B1_D_ON = 8000
K_LOCAL_B1 = 24
M_SHARED_B1 = 8
DELTA_OPERA_TOP32_MIN = 0.003
B1_LAMBDA_REL = 1.0  # CKA form; unused until B1 unlocks. Not an A0 knob.

DO_NOT = (
    "first relational KD for embedding models",
    "another within-row ranking loss (RankNet / LambdaLoss / PairMSE)",
    "teacher scores to select anchors",
    "Qwen until B1 on BGE×MiniLM passes",
    "another selector / replay / capacity / uncertainty experiment",
    "teacher hidden states or teacher query embeddings",
    "relabel A0 as GO_R15_A0 after seeing probe Jaccard",
    "use A0 probe-Jaccard 0.478 as a frozen criterion",
    "implement CKA alignment before GO_R15_A0b",
    "claim teacher query geometry is semantic",
)

DO_NOT_COMPARE_AS_SAME = ("EmbedDistill", "LEAF", "EMO")


def default_r15_root() -> str:
    if os.environ.get("R15_ROOT"):
        return os.environ["R15_ROOT"]
    return str(Path.cwd() / "r15_work")


def r13_top32_student_path(r13_root: str | Path, seed: int) -> Path:
    return (
        Path(r13_root)
        / "cells"
        / f"r13b1_top32_base_L6_d{B1_D_ON}_z{seed}_qonly"
        / "student"
    )


@dataclass
class R15Config:
    v12_root: str = field(default_factory=default_v12_root)
    r12_root: str = field(default_factory=default_r12_root)
    r13_root: str = field(default_factory=default_r13_root)
    r15_root: str = field(default_factory=default_r15_root)
    device: str = "cuda"
    index_device: str = "cuda"
    encode_batch: int = 256
    teacher_batch: int = 128
    seed: int = A0_SEED
    n_queries: int = N_QUERIES
    m_anchors: int = M_ANCHORS
    m_b: int = M_B
    k: int = K_RETRIEVE
    smoke: bool = False

    @property
    def path(self) -> Path:
        return Path(self.r15_root)

    @property
    def reports(self) -> Path:
        return self.path / "reports"

    def ensure_dirs(self) -> None:
        self.reports.mkdir(parents=True, exist_ok=True)


def add_r15_args(ap: argparse.ArgumentParser) -> None:
    add_a1_args(ap)
    ap.add_argument("--r13-root", default=None)
    ap.add_argument("--r15-root", default=None)


def r15_from_args(ns: argparse.Namespace) -> R15Config:
    smoke = bool(getattr(ns, "smoke", False))
    return R15Config(
        v12_root=ns.v12_root or default_v12_root(),
        r12_root=ns.r12_root or default_r12_root(),
        r13_root=getattr(ns, "r13_root", None) or default_r13_root(),
        r15_root=getattr(ns, "r15_root", None) or default_r15_root(),
        device=ns.device,
        index_device=ns.index_device,
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        n_queries=32 if smoke else N_QUERIES,
        m_anchors=8 if smoke else M_ANCHORS,
        m_b=16 if smoke else M_B,
        k=16 if smoke else K_RETRIEVE,
        smoke=smoke,
    )
