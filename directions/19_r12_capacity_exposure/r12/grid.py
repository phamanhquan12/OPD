"""A1 indexes. The 54-cell grid is retired; A1.2 is a12."""

from __future__ import annotations

from opera.r12.a1_config import STUDENTS, TEACHERS, A1Config
from opera.r12.v12wrap import v12_cfg
from opera.v12.index import build_index
from opera.v12.student import make_student


def run_indexes(a1: A1Config, which: str = "all") -> None:
    keys = list(STUDENTS) if which == "all" else [which]
    for skey in keys:
        if skey not in STUDENTS:
            raise SystemExit(f"unknown student {skey}")
        v12 = v12_cfg(a1, STUDENTS[skey], TEACHERS["L6"], method_tag=f"r12_index_{skey}")
        print(f"[r12-a1] build-index {skey} {STUDENTS[skey]}", flush=True)
        student = make_student(v12)
        build_index(v12, student)


def run_grid(a1: A1Config) -> None:
    raise SystemExit(
        "54-cell A1 grid is retired. Status=R12_ALIVE_BUT_UNSUPPORTED. "
        "Run a12: small/large × L4/L6 × 2k/8k × seeds 13/17/29."
    )
