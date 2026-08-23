"""Collect MiniLM Top-K slates and M stochastic teacher scores. Qrels only attached later."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from opera.r11.config import R11Config
from opera.r11.teacher_mc import StochasticTeacher, h0_probe
from opera.v12.config import V12Config
from opera.v12.data import CorpusTexts, load_corpus_texts, load_partition
from opera.v12.engine import retrieve_rows
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.v12.trecdl import ensure_trecdl
from opera.v12.train import load_taus

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year  # noqa: E402


def as_v12(cfg: R11Config) -> V12Config:
    return V12Config(
        root=str(cfg.v12_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        k=cfg.k,
        n=10,
        batch_queries=64,
        split_a=32,
        split_b=32,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        arm="vanilla",
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        index_device=cfg.index_device,
        compute_device=cfg.device,
        method_tag="r11_reuse",
        fake_teacher=cfg.fake_teacher,
    )


def ckpt_path(v12: V12Config, step: int) -> Path | None:
    if step <= 0:
        return None
    p = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def load_trec_queries(v12: V12Config) -> tuple[list[str], list[str], dict]:
    ensure_trecdl(str(v12.trecdl_dir))
    qids, qtexts, qrels = [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(str(v12.trecdl_dir), y)
        qids += yq
        qtexts += yt
        qrels.update(yr)
    return qids, qtexts, qrels


def _pairs_for(qtexts: list[str], dtexts: list[list[str]]) -> list[tuple[str, str]]:
    out = []
    for i, q in enumerate(qtexts):
        for d in dtexts[i]:
            out.append((q, d))
    return out


def collect_pool(
    cfg: R11Config,
    v12: V12Config,
    student,
    index,
    corpus: CorpusTexts,
    teacher: StochasticTeacher,
    qids: list[str],
    qtexts: list[str],
    *,
    tag: str,
    step: int,
) -> dict:
    k = cfg.k
    n = len(qids)
    t_det = np.zeros((n, k), dtype=np.float32)
    t_mc = np.zeros((n, cfg.m, k), dtype=np.float32)
    s_np = np.zeros((n, k), dtype=np.float32)
    doc_ids: list[list[str]] = []
    rows_all = np.zeros((n, k), dtype=np.int64)
    bs = 8
    for start in range(0, n, bs):
        end = min(start + bs, n)
        qs = qtexts[start:end]
        qids_b = qids[start:end]
        q_eval, scores_np, rows = retrieve_rows(student, index, qs, k)
        dtexts = corpus.gather(rows)
        dids = [[index.ids[int(j)] for j in r] for r in rows]
        pairs = _pairs_for(qs, dtexts)
        det = teacher.score_eval(pairs).reshape(end - start, k)
        t_det[start:end] = det
        s_np[start:end] = scores_np[:, :k]
        rows_all[start:end] = rows[:, :k]
        doc_ids.extend(dids)
        for m in range(cfg.m):
            seed = cfg.seed + 17000 + step * 100 + m
            mc = teacher.score_mc(pairs, seed).reshape(end - start, k)
            t_mc[start:end, m] = mc
        print(f"[r11] {tag} ckpt={step} queries {end}/{n}", flush=True)
    return {
        "tag": tag,
        "ckpt_step": step,
        "qids": np.asarray(qids),
        "doc_ids": np.asarray(doc_ids, dtype=object),
        "doc_rows": rows_all,
        "student_scores": s_np,
        "teacher_det": t_det,
        "teacher_mc": t_mc,
    }


def save_pool(path: Path, blob: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        qids=blob["qids"],
        doc_ids=blob["doc_ids"],
        doc_rows=blob["doc_rows"],
        student_scores=blob["student_scores"],
        teacher_det=blob["teacher_det"],
        teacher_mc=blob["teacher_mc"],
        ckpt_step=np.asarray(blob["ckpt_step"]),
        tag=np.asarray(blob["tag"]),
    )
