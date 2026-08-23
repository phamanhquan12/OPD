"""R1 config — compressibility audit only."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from opera.v12.config import (
    DESIGN_PAIR_STUDENT,
    DESIGN_PAIR_TEACHER,
    GRAD_CLIP,
    K_DEFAULT,
    LR,
    MAX_SEQ_LENGTH,
    TEACHER_MAX_LENGTH,
    WEIGHT_DECAY,
    git_commit,
)


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


def default_root() -> str:
    if os.environ.get("R1_ROOT"):
        return os.environ["R1_ROOT"]
    v12 = os.environ.get("V12_ROOT")
    if v12:
        return str(Path(v12).parent / "r1")
    return str(Path.cwd() / "r1_work")


N_QUERIES_DEFAULT = 512
M_DOCS_DEFAULT = 512
RANK_R_DEFAULT = 384
CAND_PER_QUERY = 64


@dataclass
class R1Config:
    root: str = field(default_factory=default_root)
    v12_root: str = field(default_factory=lambda: env_path("V12_ROOT", "") or "")
    teacher: str = DESIGN_PAIR_TEACHER
    student: str = DESIGN_PAIR_STUDENT
    pair_name: str = "bge_m3__minilm"
    n_queries: int = N_QUERIES_DEFAULT
    m_docs: int = M_DOCS_DEFAULT
    rank_r: int = RANK_R_DEFAULT
    cand_per_query: int = CAND_PER_QUERY
    k: int = K_DEFAULT
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    grad_clip: float = GRAD_CLIP
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    seed: int = 13
    device: str = "cuda"
    index_device: str = "cpu"
    encode_batch: int = 256
    teacher_batch: int = 64
    fake_teacher: bool = False
    method_tag: str = "r1_compressibility"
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

    def ensure_dirs(self) -> None:
        for p in (self.runs_dir, self.reports_dir, self.root_path / "logs"):
            p.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        if self.n_queries <= self.rank_r or self.m_docs <= self.rank_r:
            raise ValueError(
                f"Need n,m > r for a nontrivial rank-{self.rank_r} constraint; "
                f"got n={self.n_queries} m={self.m_docs}"
            )


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=None)
    ap.add_argument("--v12-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index-device", default="cpu")
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n-queries", type=int, default=N_QUERIES_DEFAULT)
    ap.add_argument("--m-docs", type=int, default=M_DOCS_DEFAULT)
    ap.add_argument("--rank-r", type=int, default=RANK_R_DEFAULT)
    ap.add_argument("--cand-per-query", type=int, default=CAND_PER_QUERY)
    ap.add_argument("--method-tag", default="r1_compressibility")
    ap.add_argument("--fake-teacher", action="store_true")


def config_from_args(ns: argparse.Namespace) -> R1Config:
    cfg = R1Config(
        root=ns.root or default_root(),
        v12_root=getattr(ns, "v12_root", None) or env_path("V12_ROOT", "") or "",
        device=ns.device,
        index_device=getattr(ns, "index_device", "cpu"),
        encode_batch=ns.encode_batch,
        teacher_batch=ns.teacher_batch,
        seed=ns.seed,
        n_queries=ns.n_queries,
        m_docs=ns.m_docs,
        rank_r=ns.rank_r,
        cand_per_query=ns.cand_per_query,
        method_tag=ns.method_tag,
        fake_teacher=bool(getattr(ns, "fake_teacher", False)),
    )
    cfg.validate()
    return cfg
