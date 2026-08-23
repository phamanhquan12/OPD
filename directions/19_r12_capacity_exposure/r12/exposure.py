"""Nested 2k ⊂ 8k query plan and unique-slate hashing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opera.r12.a1_config import D_HIGH, D_LOW, N_STAGES, STEPS


@dataclass
class StagePlan:
    stage: int
    step0: int
    n_steps: int
    qids_low: list[str]
    qtexts_low: list[str]
    qids_high: list[str]
    qtexts_high: list[str]


def stage_step_bounds(n_steps: int = STEPS, n_stages: int = N_STAGES) -> list[tuple[int, int]]:
    base = n_steps // n_stages
    rem = n_steps % n_stages
    bounds = []
    cur = 0
    for i in range(n_stages):
        n = base + (1 if i < rem else 0)
        bounds.append((cur, n))
        cur += n
    return bounds


def nested_stages(
    qids: list[str],
    qtexts: list[str],
    seed: int,
    d_high: int = D_HIGH,
    n_stages: int = N_STAGES,
    n_steps: int = STEPS,
) -> list[StagePlan]:
    """Same query order across teachers. Low exposure is a prefix of high."""
    rng = np.random.default_rng(int(seed))
    n = min(len(qids), d_high)
    if n < d_high:
        raise ValueError(f"need {d_high} train queries, have {len(qids)}")
    order = rng.permutation(len(qids))[:d_high]
    per = d_high // n_stages
    low_n = min(D_LOW // n_stages, per)
    bounds = stage_step_bounds(n_steps, n_stages)
    plans = []
    for i, (step0, nst) in enumerate(bounds):
        block = order[i * per:(i + 1) * per]
        high_ids = [qids[int(j)] for j in block]
        high_txt = [qtexts[int(j)] for j in block]
        low_ids = high_ids[:low_n]
        low_txt = high_txt[:low_n]
        plans.append(StagePlan(
            stage=i, step0=step0, n_steps=nst,
            qids_low=low_ids, qtexts_low=low_txt,
            qids_high=high_ids, qtexts_high=high_txt,
        ))
    return plans


def slate_hash(qid: str, doc_ids: list[str]) -> str:
    return qid + "|" + ",".join(doc_ids)
