"""R1 audit runner: build block, factorize, evaluate T / T_r* / S across ckpts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.v12.config import V12Config, H1_EARLY_STEP, H1_LATE_STEP, H1_MID_STEP
from opera.v12.data import load_corpus_texts
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.v12.teacher_cache import make_teacher
from opera.r1.block import make_block, score_student_block
from opera.r1.config import R1Config
from opera.r1.factorize import factorized_oracle, row_center
from opera.r1.metrics import headroom_and_C, metric_bundle


def _as_v12(cfg: R1Config) -> V12Config:
    return V12Config(
        root=str(cfg.v12_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        k=cfg.k,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        arm="vanilla",
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        index_device=cfg.index_device,
        compute_device=cfg.device,
        method_tag="r1_reuse",
        fake_teacher=cfg.fake_teacher,
    )


def _ckpt(v12: V12Config, step: int):
    if step <= 0:
        return None
    p = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def run_audit(cfg: R1Config) -> dict:
    cfg.validate()
    cfg.ensure_dirs()
    v12 = _as_v12(cfg)

    # Build block at θ0 student (candidate policy for panel)
    student0, _, _ = _load_student_at_ckpt(v12, None)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=v12.fake_teacher)

    block = make_block(
        v12, student0, index, corpus, teacher,
        n_queries=cfg.n_queries, m_docs=cfg.m_docs,
        cand_per_query=cfg.cand_per_query, seed=cfg.seed,
    )
    Tr, svd_meta = factorized_oracle(block.T, cfg.rank_r)
    Tc = row_center(block.T)

    # Residuals (row-centered teacher space)
    # Project S into comparable row-centered scores for residual norms
    Sc = row_center(block.S)

    m_T = metric_bundle(block.T, block.T, block.doc_rows, block.qrel_rows)
    m_Tr = metric_bundle(Tr, block.T, block.doc_rows, block.qrel_rows)
    m_S0 = metric_bundle(block.S, block.T, block.doc_rows, block.qrel_rows)

    # Primary C_r on teacher Top-10 agreement and on qrel nDCG when available
    c_agree = headroom_and_C(
        m_T["topk10_jaccard_vs_T"],  # = 1.0
        m_Tr["topk10_jaccard_vs_T"],
        m_S0["topk10_jaccard_vs_T"],
    )
    c_ndcg = headroom_and_C(
        m_T["ndcg10_qrel"], m_Tr["ndcg10_qrel"], m_S0["ndcg10_qrel"],
    )

    # RQ2/RQ3 across vanilla OPD checkpoints
    steps = [0, H1_EARLY_STEP, H1_MID_STEP, H1_LATE_STEP]
    ckpt_rows = []
    inaccessible = float(np.linalg.norm(Tc - Tr))  # fixed
    for step in steps:
        if step == 0:
            S = block.S
            tag = "theta0"
        else:
            ck = _ckpt(v12, step)
            if ck is None:
                print(f"[r1] skip step {step}: ckpt missing", flush=True)
                continue
            st, _, loaded = _load_student_at_ckpt(v12, ck)
            assert int(loaded) == step
            S = score_student_block(st, index, block.qtexts, block.doc_rows)
            tag = f"step_{step:06d}"
        Sc = row_center(S)
        m_S = metric_bundle(S, block.T, block.doc_rows, block.qrel_rows)
        accessible_unlearned = float(np.linalg.norm(Tr - Sc))
        ckpt_rows.append({
            "tag": tag,
            "ckpt_step": step,
            "metrics": m_S,
            "C_r_topk_agree": headroom_and_C(
                m_T["topk10_jaccard_vs_T"], m_Tr["topk10_jaccard_vs_T"], m_S["topk10_jaccard_vs_T"],
            ),
            "C_r_ndcg_qrel": headroom_and_C(
                m_T["ndcg10_qrel"], m_Tr["ndcg10_qrel"], m_S["ndcg10_qrel"],
            ),
            "residual_inaccessible_T_minus_Tr": inaccessible,
            "residual_accessible_unlearned_Tr_minus_S": accessible_unlearned,
            "residual_ratio_unlearned_over_total": (
                accessible_unlearned / (inaccessible + accessible_unlearned + 1e-12)
            ),
        })
        print(
            f"[r1] {tag} C_agree={ckpt_rows[-1]['C_r_topk_agree']['C_r']:.3f} "
            f"C_ndcg={ckpt_rows[-1]['C_r_ndcg_qrel']['C_r']:.3f} "
            f"unlearned={accessible_unlearned:.4g}",
            flush=True,
        )

    teacher.close()

    n_labeled = sum(1 for g in block.qrel_rows if g)
    out = {
        "track": "exploratory",
        "stage": "R1",
        "label": "teacher_relevance_compressibility_audit",
        "no_method": True,
        "block": {
            "n_queries": len(block.qids),
            "m_docs": len(block.doc_ids),
            "n_labeled_queries": n_labeled,
            "rank_r": cfg.rank_r,
        },
        "svd": svd_meta,
        "metrics_T": m_T,
        "metrics_Tr": m_Tr,
        "metrics_S_theta0": m_S0,
        "C_r_topk_agree_theta0": c_agree,
        "C_r_ndcg_qrel_theta0": c_ndcg,
        "checkpoints": ckpt_rows,
        "rq": {
            "RQ1": "How much CE ranking quality survives rank-r factorization? → C_r",
            "RQ2": "How much factorized knowledge does vanilla OPD acquire? → track C_r / unlearned residual over ckpts",
            "RQ3": "Unlearned residual in accessible (Tr-S) vs inaccessible (T-Tr)?",
        },
        "kill_criterion": (
            "If C_384 is qualitatively small, stop chasing OPD optimization; "
            "structural DE restriction consumes teacher headroom."
        ),
        "opportunity_criterion": (
            "If C_384 is large while amortized student leaves large ||Tr-S||, "
            "there is representable-but-unlearned teacher knowledge."
        ),
        "novelty_boundary": (
            "Factorization is diagnostic only. Not claiming CE SVD / CUR distillation "
            "(Yadav et al.). Method design deferred until opportunity confirmed, "
            "then re-checked against literature."
        ),
        "prior_chain": {
            "V12_H1": "PASS",
            "V16_A": "OUTCOME_2 interaction-dominated",
            "V13": "NOT_SUPPORTED",
            "V14": "NULL",
            "V15": "NOT_SUPPORTED",
        },
    }

    # Persist matrices lightly (meta only by default; optional npz)
    run_dir = cfg.runs_dir / "compressibility"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "block_scores.npz",
        T=block.T, Tr=Tr, S_theta0=block.S,
        doc_rows=block.doc_rows,
    )
    (run_dir / "qids.json").write_text(json.dumps(block.qids), encoding="utf-8")
    (run_dir / "doc_ids.json").write_text(json.dumps(block.doc_ids), encoding="utf-8")
    sum_path = cfg.reports_dir / "r1_compressibility_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[r1] wrote {sum_path}", flush=True)
    print(f"[r1] {json.dumps({k: out[k] for k in ('C_r_topk_agree_theta0','C_r_ndcg_qrel_theta0','svd')})}", flush=True)
    return out
