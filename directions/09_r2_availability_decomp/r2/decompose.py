"""R2: Identifiability–Amortization Decomposition.

T − S = (T − T_r*) + (T_r* − T̂_r,Ω*) + (T̂_r,Ω* − S)
      = representation + identification + amortization
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.v12.config import V12Config, H1_EARLY_STEP, H1_LATE_STEP, H1_MID_STEP
from opera.v12.data import load_corpus_texts, load_eval_qrels, load_partition
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.r1.block import ScoreBlock, make_block, score_student_block
from opera.r1.factorize import factorized_oracle, row_center
from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.complete import masked_rank_als
from opera.r2.config import R2Config, K_SWEEP_DEFAULT, R_SWEEP_DEFAULT
from opera.r2.mask import mask_stats, topk_mask


def _as_v12(cfg: R2Config) -> V12Config:
    return V12Config(
        root=str(cfg.v12_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        k=64,
        lr=2e-5,
        weight_decay=0.01,
        grad_clip=1.0,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        arm="vanilla",
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        index_device=cfg.index_device,
        compute_device=cfg.device,
        method_tag="r2_reuse",
        fake_teacher=cfg.fake_teacher,
    )


def _ckpt(v12: V12Config, step: int):
    if step <= 0:
        return None
    p = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def _try_load_r1_block(cfg: R2Config, v12: V12Config) -> ScoreBlock | None:
    from opera.r1.block import attach_qrels

    run = cfg.r1_root_path / "runs" / "compressibility"
    npz_path = run / "block_scores.npz"
    qids_path = run / "qids.json"
    docs_path = run / "doc_ids.json"
    if not (npz_path.exists() and qids_path.exists() and docs_path.exists()):
        print(f"[r2] R1 block missing under {run}; will rebuild", flush=True)
        return None

    z = np.load(npz_path)
    T = z["T"].astype(np.float32)
    S0 = z["S_theta0"].astype(np.float32)
    doc_rows = z["doc_rows"].astype(np.int64)
    qids = json.loads(qids_path.read_text(encoding="utf-8"))
    doc_ids = json.loads(docs_path.read_text(encoding="utf-8"))

    # R1 make_block used partition="design"
    qmap: dict[str, str] = {}
    for split in ("design", "train", "dev", "test"):
        try:
            pq, pt = load_partition(v12, split)
        except Exception:
            continue
        for qid, qt in zip(pq, pt):
            qmap[str(qid)] = qt
    missing = [q for q in qids if q not in qmap]
    if missing:
        print(f"[r2] {len(missing)} qids not in partitions; cannot reuse R1 block", flush=True)
        return None
    qtexts = [qmap[q] for q in qids]

    index = load_index(v12)
    qrels = load_eval_qrels(v12)
    qrel_rows = attach_qrels(list(qids), doc_rows, index, qrels)

    print(f"[r2] reused R1 block {T.shape} from {npz_path}", flush=True)
    return ScoreBlock(
        qids=list(qids),
        qtexts=qtexts,
        doc_ids=list(doc_ids),
        doc_rows=doc_rows,
        T=T,
        S=S0,
        qrel_rows=qrel_rows,
    )


def _classify_gaps(
    rep: float, ident: float, amort: float, *, ident_vs_rep: float = 0.35, amort_vs_ident: float = 1.5
) -> str:
    """Heuristic outcome label for the (r,K,ckpt) cell."""
    total = rep + ident + amort + 1e-12
    f_rep, f_id, f_am = rep / total, ident / total, amort / total
    # Primary: identification small relative to free residual + amortization dominates
    if f_id < ident_vs_rep and f_am > f_id * amort_vs_ident and f_am > 0.25:
        return "AMORTIZATION_DOMINATED"
    if f_id > 0.4 and ident > rep:
        return "IDENTIFICATION_DOMINATED"
    if f_rep > 0.5:
        return "REPRESENTATION_DOMINATED"
    return "MIXED"


def run_decompose(
    cfg: R2Config,
    *,
    ranks: tuple[int, ...] = R_SWEEP_DEFAULT,
    ks: tuple[int, ...] = K_SWEEP_DEFAULT,
) -> dict:
    cfg.ensure_dirs()
    v12 = _as_v12(cfg)

    block = _try_load_r1_block(cfg, v12)
    if block is None:
        from opera.v12.teacher_cache import make_teacher

        student0, _, _ = _load_student_at_ckpt(v12, None)
        index = load_index(v12)
        corpus = load_corpus_texts(v12)
        teacher = make_teacher(v12, fake=v12.fake_teacher)
        block = make_block(
            v12, student0, index, corpus, teacher,
            n_queries=512, m_docs=512, cand_per_query=64, seed=cfg.seed,
        )
        teacher.close()
        # Persist for continuity
        run_dir = cfg.runs_dir / "identifiability"
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            run_dir / "block_scores.npz",
            T=block.T, S_theta0=block.S, doc_rows=block.doc_rows,
        )
        (run_dir / "qids.json").write_text(json.dumps(block.qids), encoding="utf-8")
        (run_dir / "doc_ids.json").write_text(json.dumps(block.doc_ids), encoding="utf-8")

    Tc = row_center(block.T)
    # Free-factorization rank curve (R1 correction: do not lean on r=384 alone)
    print("[r2] free SVD rank curve...", flush=True)
    free_Tr: dict[int, np.ndarray] = {}
    free_agree_curve = []
    m_T = metric_bundle(block.T, block.T, block.doc_rows, block.qrel_rows)
    m_S0 = metric_bundle(block.S, block.T, block.doc_rows, block.qrel_rows)
    for r in ranks:
        Tr, meta = factorized_oracle(block.T, r)
        free_Tr[r] = Tr
        m_Tr = metric_bundle(Tr, block.T, block.doc_rows, block.qrel_rows)
        free_agree_curve.append({
            "r": int(r),
            "svd": meta,
            "metrics_Tr": m_Tr,
            "C_r_topk_agree_vs_S_theta0": headroom_and_C(
                m_T["topk10_jaccard_vs_T"],
                m_Tr["topk10_jaccard_vs_T"],
                m_S0["topk10_jaccard_vs_T"],
            ),
            "residual_rep_T_minus_Tr": float(np.linalg.norm(Tc - Tr)),
        })
        print(
            f"[r2] free r={r} energy={meta['spectral_energy_top_r']:.4f} "
            f"C_agree={free_agree_curve[-1]['C_r_topk_agree_vs_S_theta0']['C_r']:.3f}",
            flush=True,
        )

    index = load_index(v12)
    steps = [0, H1_EARLY_STEP, H1_MID_STEP, H1_LATE_STEP]
    cells = []

    for step in steps:
        if step == 0:
            S = block.S
            tag = "theta0"
        else:
            ck = _ckpt(v12, step)
            if ck is None:
                print(f"[r2] skip step {step}: ckpt missing", flush=True)
                continue
            st, _, loaded = _load_student_at_ckpt(v12, ck)
            assert int(loaded) == step
            S = score_student_block(st, index, block.qtexts, block.doc_rows)
            tag = f"step_{step:06d}"
        Sc = row_center(S)
        m_S = metric_bundle(S, block.T, block.doc_rows, block.qrel_rows)

        for K in ks:
            M = topk_mask(S, K)
            for r in ranks:
                Tr = free_Tr[r]
                That, mc_meta = masked_rank_als(
                    block.T, M, r, n_iters=cfg.als_iters, seed=cfg.seed + r + K + step,
                )
                That_c = That  # already row-centered
                rep = float(np.linalg.norm(Tc - Tr))
                ident = float(np.linalg.norm(Tr - That_c))
                amort = float(np.linalg.norm(That_c - Sc))
                total = rep + ident + amort
                m_That = metric_bundle(That_c, block.T, block.doc_rows, block.qrel_rows)
                # Agreement preservation of masked oracle vs free oracle (same S baseline)
                c_free = headroom_and_C(
                    m_T["topk10_jaccard_vs_T"],
                    metric_bundle(Tr, block.T, block.doc_rows, block.qrel_rows)["topk10_jaccard_vs_T"],
                    m_S["topk10_jaccard_vs_T"],
                )
                c_masked = headroom_and_C(
                    m_T["topk10_jaccard_vs_T"],
                    m_That["topk10_jaccard_vs_T"],
                    m_S["topk10_jaccard_vs_T"],
                )
                stats = mask_stats(M, r)
                label = _classify_gaps(rep, ident, amort)
                cell = {
                    "tag": tag,
                    "ckpt_step": int(step),
                    "K": int(K),
                    "r": int(r),
                    "mask": stats,
                    "completion": mc_meta,
                    "gaps_frobenius_row_centered": {
                        "representation_T_minus_Tr": rep,
                        "identification_Tr_minus_That": ident,
                        "amortization_That_minus_S": amort,
                        "total": total,
                        "frac_representation": rep / (total + 1e-12),
                        "frac_identification": ident / (total + 1e-12),
                        "frac_amortization": amort / (total + 1e-12),
                    },
                    "metrics_S": m_S,
                    "metrics_That": m_That,
                    "C_r_free_topk_agree": c_free,
                    "C_r_masked_topk_agree": c_masked,
                    "outcome_label": label,
                }
                cells.append(cell)
                print(
                    f"[r2] {tag} K={K} r={r} "
                    f"rep={rep:.3g} id={ident:.3g} am={amort:.3g} "
                    f"frac_id={ident/(total+1e-12):.2f} frac_am={amort/(total+1e-12):.2f} "
                    f"C_mask={c_masked['C_r']:.3f} → {label}",
                    flush=True,
                )

    # Aggregate reading at primary cell (r=384, K=64, late / theta0)
    def _pick(step: int, K: int, r: int):
        for c in cells:
            if c["ckpt_step"] == step and c["K"] == K and c["r"] == r:
                return c
        return None

    primary = _pick(0, 64, 384) or (cells[0] if cells else None)
    late = _pick(H1_LATE_STEP, 64, 384)

    # Summarize dominance counts at K=64 across ranks/ckpts
    dom = {"AMORTIZATION_DOMINATED": 0, "IDENTIFICATION_DOMINATED": 0,
           "REPRESENTATION_DOMINATED": 0, "MIXED": 0}
    for c in cells:
        if c["K"] == 64:
            dom[c["outcome_label"]] = dom.get(c["outcome_label"], 0) + 1

    out = {
        "track": "exploratory",
        "stage": "R2",
        "label": "identifiability_amortization_decomposition",
        "no_method": True,
        "r1_revision": (
            "R1 proves a strong block-local free-DE factorization exists; "
            "it does not yet prove amortization is the bottleneck. "
            "OPD observes only Top-K teacher entries (~13% of rank-384 DoF at K=64)."
        ),
        "decomposition": {
            "representation": "T - T_r*",
            "identification": "T_r* - T̂_r,Ω*",
            "amortization": "T̂_r,Ω* - S_θ",
        },
        "block": {
            "n_queries": len(block.qids),
            "m_docs": len(block.doc_ids),
            "reused_r1": True,
        },
        "free_rank_curve": free_agree_curve,
        "cells": cells,
        "primary_theta0_K64_r384": primary,
        "late_step_K64_r384": late,
        "dominance_counts_K64": dom,
        "interpretation_guide": {
            "That_approx_Tr_but_far_from_S": "genuine neural amortization/optimization failure",
            "That_much_worse_than_Tr": "supervision identifiability/coverage bottleneck",
            "close_at_low_r_diverge_at_high_r": "spectral learnability / tail modes",
        },
        "novelty_boundary": (
            "Three-gap decomposition is diagnostic. Matrix completion / low-rank "
            "primitives are not claimed as novel. Method deferred until the "
            "dominant gap is known."
        ),
        "publication_risk_estimate": {
            "R1_free_factor_alone": "6/10",
            "factorize_then_distill": "8/10",
            "generic_student_compatible_projection": "8-9/10",
            "rep_id_amort_decomposition": "3-4/10",
            "method_from_dominant_gap": "TBD",
        },
    }

    run_dir = cfg.runs_dir / "identifiability"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Light persistence: gap table only (full That matrices omitted — many cells)
    sum_path = cfg.reports_dir / "r2_identifiability_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    # Write compact cells without huge nested mse hist if needed — already small
    sum_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Also a flat CSV-like JSON for easy reading
    flat = []
    for c in cells:
        g = c["gaps_frobenius_row_centered"]
        flat.append({
            "tag": c["tag"], "K": c["K"], "r": c["r"],
            "rep": g["representation_T_minus_Tr"],
            "ident": g["identification_Tr_minus_That"],
            "amort": g["amortization_That_minus_S"],
            "frac_ident": g["frac_identification"],
            "frac_amort": g["frac_amortization"],
            "C_free": c["C_r_free_topk_agree"]["C_r"],
            "C_masked": c["C_r_masked_topk_agree"]["C_r"],
            "obs_over_dof": c["mask"]["obs_over_dof"],
            "outcome": c["outcome_label"],
        })
    (run_dir / "gap_table.json").write_text(json.dumps(flat, indent=2), encoding="utf-8")
    print(f"[r2] wrote {sum_path}", flush=True)
    if primary:
        g = primary["gaps_frobenius_row_centered"]
        print(
            f"[r2] PRIMARY theta0 K=64 r=384: "
            f"frac_rep={g['frac_representation']:.3f} "
            f"frac_id={g['frac_identification']:.3f} "
            f"frac_am={g['frac_amortization']:.3f} "
            f"→ {primary['outcome_label']}",
            flush=True,
        )
    return out
