"""Frozen V12 hyperparameters and path layout. All locations are CLI/env, never /home/tensara."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DESIGN_PAIR_TEACHER = "BAAI/bge-reranker-v2-m3"
DESIGN_PAIR_STUDENT = "sentence-transformers/all-MiniLM-L6-v2"
PRIMARY_PAIR_TEACHER = "Qwen/Qwen3-Reranker-4B"
PRIMARY_PAIR_STUDENT = "Qwen/Qwen3-Embedding-0.6B"
FALLBACK_PAIR_TEACHER = "Qwen/Qwen3-Reranker-4B"
FALLBACK_PAIR_STUDENT = "sentence-transformers/all-MiniLM-L6-v2"
REPLICATION_PAIR_TEACHER = "BAAI/bge-reranker-v2-m3"
REPLICATION_PAIR_STUDENT = "BAAI/bge-small-en-v1.5"

ENTROPY_FRAC = 0.5
K_DEFAULT = 32
N_DEFAULT = 10
BATCH_QUERIES = 64
SPLIT_A = 32
SPLIT_B = 32
QWEN_BATCH_QUERIES = 32
QWEN_SPLIT_A = 16
QWEN_SPLIT_B = 16

LR = 1e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
MAX_SEQ_LENGTH = 256
TEACHER_MAX_LENGTH = 512
CHECKPOINT_EVERY = 500

H1_EARLY_STEP = 500
H1_MID_STEP = 2000
H1_LATE_STEP = 5000
H1_EPISODES_PER_CKPT = 256
H1_SMOKE_EPISODES = 16

TAU_R = 0.05
TAU_RHO = 0.05
VIRTUAL_ADAMW_ATOL = 1e-5
VIRTUAL_ADAMW_MINILM_ATOL = 1e-4

HEADROOM_K = 200
HEADROOM_LCB_MIN = 0.02

SEEDS_CONFIRM = (13, 17, 29)
PARTITION_SEED = 13
N_DESIGN = 5000
N_HYPOTHESIS_CONFIRM = 20000

H1_HARM_LCB_MIN = 0.05
H1_HARM_FAIL_UCB = 0.03
H1_SPEARMAN_FAIL_LCB = 0.85
H1_SPEARMAN_PASS_UCB = 0.85
H2_R2_PASS_LCB = 0.02
H1_LOCAL_SUCCESS_EPS = 1e-8
H2_LOCAL_SUCCESS_EPS = H1_LOCAL_SUCCESS_EPS


def env_path(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v:
        return v
    return default


def default_root() -> str:
    return env_path("V12_ROOT", str(Path.cwd() / "v12_work"))


def git_commit() -> str:
    repo = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def slug(name: str) -> str:
    return name.replace("/", "__")


@dataclass
class V12Config:
    root: str = field(default_factory=default_root)
    teacher: str = DESIGN_PAIR_TEACHER
    student: str = DESIGN_PAIR_STUDENT
    pair_name: str = "bge_m3__minilm"
    k: int = K_DEFAULT
    n: int = N_DEFAULT
    batch_queries: int = BATCH_QUERIES
    split_a: int = SPLIT_A
    split_b: int = SPLIT_B
    lr: float = LR
    betas: tuple[float, float] = BETAS
    eps: float = EPS
    weight_decay: float = WEIGHT_DECAY
    grad_clip: float = GRAD_CLIP
    max_seq_length: int = MAX_SEQ_LENGTH
    teacher_max_length: int = TEACHER_MAX_LENGTH
    checkpoint_every: int = CHECKPOINT_EVERY
    tau_r: float = TAU_R
    tau_rho: float = TAU_RHO
    tau_t: float | None = None
    tau_s: float | None = None
    seed: int = 13
    arm: str = "csr"
    steps: int = 50
    encode_batch: int = 256
    teacher_batch: int = 64
    retrieve_chunk: int = 250_000
    index_device: str = "cpu"
    compute_device: str = "cuda"
    max_docs: int = 0
    max_queries: int = 0
    resume: str = ""
    method_tag: str = "csr_opd"
    veto: bool = False
    fake_teacher: bool = False
    hf_home: str = field(default_factory=lambda: env_path("HF_HOME", "") or "")

    def validate(self) -> None:
        if self.split_a + self.split_b != self.batch_queries:
            raise ValueError(
                f"split_a ({self.split_a}) + split_b ({self.split_b}) "
                f"must equal batch_queries ({self.batch_queries})"
            )
        if self.n > self.k:
            raise ValueError(f"N={self.n} must be <= K={self.k}")
        if self.arm not in {
            "init", "static", "vanilla", "local_abs", "permuted", "csr", "csr_veto"
        }:
            raise ValueError(f"unknown arm {self.arm}")

    @property
    def root_path(self) -> Path:
        return Path(self.root)

    @property
    def data_dir(self) -> Path:
        return self.root_path / "data"

    @property
    def index_dir(self) -> Path:
        return self.root_path / "index"

    @property
    def cache_dir(self) -> Path:
        ov = os.environ.get("V12_CACHE_DIR")
        if ov:
            p = Path(ov)
            p.mkdir(parents=True, exist_ok=True)
            return p
        return self.root_path / "teacher_cache"

    @property
    def run_dir(self) -> Path:
        return self.root_path / "runs" / self.method_tag

    @property
    def beir_dir(self) -> Path:
        return self.root_path / "beir"

    @property
    def trecdl_dir(self) -> Path:
        return self.root_path / "trecdl"

    def ensure_dirs(self) -> None:
        for p in (
            self.data_dir, self.index_dir, self.cache_dir, self.run_dir,
            self.beir_dir, self.trecdl_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["git_commit"] = git_commit()
        d["entropy_frac"] = ENTROPY_FRAC
        d["h_star"] = ENTROPY_FRAC * __import__("math").log(self.k)
        return d

    def save(self, path: Path | None = None) -> Path:
        path = path or (self.run_dir / "run_config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, path: Path) -> "V12Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw.pop("git_commit", None)
        raw.pop("entropy_frac", None)
        raw.pop("h_star", None)
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--root", default=default_root(),
                    help="V12 work root (or env V12_ROOT). No Tensara paths.")
    ap.add_argument("--teacher", default=DESIGN_PAIR_TEACHER)
    ap.add_argument("--student", default=DESIGN_PAIR_STUDENT)
    ap.add_argument("--pair-name", default="bge_m3__minilm")
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--batch-queries", type=int, default=BATCH_QUERIES)
    ap.add_argument("--split-a", type=int, default=SPLIT_A)
    ap.add_argument("--split-b", type=int, default=SPLIT_B)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    ap.add_argument("--teacher-max-length", type=int, default=TEACHER_MAX_LENGTH)
    ap.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    ap.add_argument("--tau-r", type=float, default=TAU_R)
    ap.add_argument("--tau-rho", type=float, default=TAU_RHO)
    ap.add_argument("--tau-t", type=float, default=0.0, help="0 = load calibrated file")
    ap.add_argument("--tau-s", type=float, default=0.0, help="0 = load calibrated file")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--arm", default="csr",
                    choices=["init", "static", "vanilla", "local_abs", "permuted", "csr", "csr_veto"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--encode-batch", type=int, default=256)
    ap.add_argument("--teacher-batch", type=int, default=64)
    ap.add_argument("--retrieve-chunk", type=int, default=250_000)
    ap.add_argument("--index-device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = full 8.8M corpus")
    ap.add_argument("--max-queries", type=int, default=0, help="0 = full partition")
    ap.add_argument("--resume", default="")
    ap.add_argument("--method-tag", default="")
    ap.add_argument("--fake-teacher", action="store_true",
                    help="CPU smoke only. Illegal for H1/H2/H3.")
    ap.add_argument("--hf-home", default=env_path("HF_HOME", "") or "")
    return ap


def config_from_args(args: argparse.Namespace) -> V12Config:
    tag = args.method_tag or f"{args.arm}_s{args.seed}"
    cfg = V12Config(
        root=args.root,
        teacher=args.teacher,
        student=args.student,
        pair_name=args.pair_name,
        k=args.k,
        n=args.n,
        batch_queries=args.batch_queries,
        split_a=args.split_a,
        split_b=args.split_b,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_seq_length=args.max_seq_length,
        teacher_max_length=args.teacher_max_length,
        checkpoint_every=args.checkpoint_every,
        tau_r=args.tau_r,
        tau_rho=args.tau_rho,
        tau_t=(args.tau_t or None),
        tau_s=(args.tau_s or None),
        seed=args.seed,
        arm=args.arm,
        steps=args.steps,
        encode_batch=args.encode_batch,
        teacher_batch=args.teacher_batch,
        retrieve_chunk=args.retrieve_chunk,
        index_device=args.index_device,
        compute_device=args.device,
        max_docs=args.max_docs,
        max_queries=args.max_queries,
        resume=args.resume,
        method_tag=tag,
        veto=args.arm == "csr_veto",
        fake_teacher=bool(getattr(args, "fake_teacher", False)),
        hf_home=args.hf_home,
    )
    if cfg.hf_home:
        os.environ["HF_HOME"] = cfg.hf_home
    cfg.validate()
    return cfg
