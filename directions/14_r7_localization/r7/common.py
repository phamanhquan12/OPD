"""Shared helpers for R7 controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12 as _r2_as_v12
from opera.r2.decompose import _try_load_r1_block
from opera.r7.config import R7Config
from opera.v12.config import V12Config
from opera.v12.data import load_partition


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def r2cfg(cfg: R7Config) -> R2Config:
    return R2Config(
        root=str(cfg.r1_root_path.parent / "r2"),
        v12_root=str(cfg.v12_root_path),
        r1_root=str(cfg.r1_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        device=cfg.device,
        index_device=cfg.index_device,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        fake_teacher=cfg.fake_teacher,
        method_tag="r7_reuse",
    )


def v12_eval(cfg: R7Config) -> V12Config:
    return _r2_as_v12(r2cfg(cfg))


def load_block(cfg: R7Config):
    v12 = v12_eval(cfg)
    block = _try_load_r1_block(r2cfg(cfg), v12)
    if block is None:
        raise RuntimeError("R1 block required for R7")
    return v12, block


def c_pack(scores, T, S0, doc_rows, gold, m_T, m_S0):
    m = metric_bundle(scores, T, doc_rows, gold)
    return {
        "metrics": m,
        "C_topk10": headroom_and_C(
            m_T["topk10_jaccard_vs_T"],
            m["topk10_jaccard_vs_T"],
            m_S0["topk10_jaccard_vs_T"],
        ),
    }


def topk_idx(S: np.ndarray, k: int) -> np.ndarray:
    k = int(min(max(k, 1), S.shape[1]))
    return np.argpartition(-S, kth=k - 1, axis=1)[:, :k].astype(np.int64)


def overlap_report(v12: V12Config, block_qids: list[str]) -> dict:
    block_set = set(str(q) for q in block_qids)
    out = {"n_block": len(block_set), "parts": {}}
    for name in ("design", "hypothesis_confirm", "final_train"):
        try:
            qids, _ = load_partition(v12, name)
        except Exception as exc:
            out["parts"][name] = {"error": str(exc)}
            continue
        s = set(str(q) for q in qids)
        inter = block_set & s
        out["parts"][name] = {
            "n_partition": len(s),
            "n_in_block": len(inter),
            "frac_block": float(len(inter) / max(len(block_set), 1)),
        }
    out["held_out_from_final_train"] = out["parts"].get("final_train", {}).get("n_in_block", -1) == 0
    out["all_from_design"] = out["parts"].get("design", {}).get("n_in_block", 0) == len(block_set)
    return out
