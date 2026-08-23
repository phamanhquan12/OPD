"""R5 audit: C_free vs C_fixed-doc vs C_available_fixed-doc(K) vs C_student(K)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.r1.factorize import factorized_oracle
from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12 as _r2_as_v12
from opera.r2.decompose import _try_load_r1_block
from opera.r2.mask import topk_mask
from opera.v12.index import load_index
from opera.r5.config import K_SWEEP_DEFAULT, R5Config
from opera.r5.oracle import dense_query_ridge, dense_query_truncated, masked_query_ridge, masked_query_truncated

# R4 C_student at 1000 steps (Top-10 headroom vs θ0). K=32@5000 in the same dict.
R4_C_STUDENT_1000 = {8: -0.010, 16: -0.009, 32: -0.009, 64: -0.006, 128: -0.005, 256: -0.004}
R4_C_STUDENT_K32_5000 = -0.009
R4_C_FREE = 0.957
R4_C_AVAILABLE_FREEFAC_THETA0 = {8: -0.029, 16: 0.113, 32: 0.283, 64: 0.452, 128: 0.644, 256: 0.822}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def _r2cfg(cfg: R5Config) -> R2Config:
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
        method_tag="r5_reuse",
    )


def _c_pack(scores, T, S0, doc_rows, gold, m_T, m_S0):
    m = metric_bundle(scores, T, doc_rows, gold)
    return {
        "metrics": m,
        "C_topk10": headroom_and_C(
            m_T["topk10_jaccard_vs_T"],
            m["topk10_jaccard_vs_T"],
            m_S0["topk10_jaccard_vs_T"],
        ),
    }


def _read_outcome(c_free: float, c_fd: float, c_av256: float, c_stu256: float) -> str:
    """Numbers first. These labels are provisional."""
    geo = c_free - c_fd
    amort = c_fd - c_stu256
    if c_fd >= 0.50 and c_av256 >= 0.40 and abs(c_stu256) < 0.05:
        return "QUERY_AMORTIZATION_GAP"
    if c_fd < 0.20:
        return "ORACLE_TOO_OPTIMISTIC_DOC_GEOMETRY"
    if geo > 0.25 and amort > 0.25:
        return "BOTH_GAPS_LARGE"
    return "MIXED"


def run_audit(cfg: R5Config, *, ks: tuple[int, ...] = K_SWEEP_DEFAULT) -> dict:
    cfg.ensure_dirs()
    r2 = _r2cfg(cfg)
    v12 = _r2_as_v12(r2)
    block = _try_load_r1_block(r2, v12)
    if block is None:
        raise RuntimeError("R1 block required for R5")

    T, S0 = block.T, block.S
    gold, doc_rows = block.qrel_rows, block.doc_rows
    m_T = metric_bundle(T, T, doc_rows, gold)
    m_S0 = metric_bundle(S0, T, doc_rows, gold)

    Tr, svd_meta = factorized_oracle(T, 384)
    c_free = _c_pack(Tr, T, S0, doc_rows, gold, m_T, m_S0)
    print(f"[r5] C_free={c_free['C_topk10']['C_r']:.3f}", flush=True)

    index = load_index(v12)
    V0 = index.doc_emb(doc_rows.reshape(1, -1))[0].cpu().numpy().astype(np.float64)
    print(f"[r5] V0 {V0.shape} row_l2_mean={np.linalg.norm(V0, axis=1).mean():.4f}", flush=True)

    # Dense ridge (user formula) — may be ill-conditioned; keep as comparison
    dense_rows = []
    for lam in (1e-4, cfg.ridge, 1e-2):
        That, U, meta = dense_query_ridge(T, V0, lam)
        pack = _c_pack(That, T, S0, doc_rows, gold, m_T, m_S0)
        dense_rows.append({
            "ridge": lam,
            "C_fixed_doc": pack["C_topk10"]["C_r"],
            "M_That": pack["metrics"]["topk10_jaccard_vs_T"],
            "fro_rel": meta["fro_rel_raw_T"],
            "cond_gram": meta["cond_gram"],
            "solver": "ridge",
        })
        print(
            f"[r5] C_fixed-doc ridge λ={lam:g} Top-10={pack['C_topk10']['C_r']:.3f} "
            f"fro={meta['fro_rel_raw_T']:.4f} cond={meta['cond_gram']:.3g}",
            flush=True,
        )

    # Numerically stable primary: project T onto col(V0)
    trunc_dense = []
    That_primary = None
    meta_primary = None
    for tol in (1e-2, 1e-3, 1e-4, 1e-6):
        That_t, meta_t = dense_query_truncated(T, V0, rel_tol=tol)
        pack_t = _c_pack(That_t, T, S0, doc_rows, gold, m_T, m_S0)
        trunc_dense.append({
            "rel_tol": tol,
            "r_eff": meta_t["r_eff"],
            "energy_kept": meta_t["energy_kept"],
            "C_fixed_doc": pack_t["C_topk10"]["C_r"],
            "M_That": pack_t["metrics"]["topk10_jaccard_vs_T"],
            "fro_rel": meta_t["fro_rel_raw_T"],
            "solver": "truncated_colspace",
        })
        print(
            f"[r5] C_fixed-doc trunc tol={tol:g} r_eff={meta_t['r_eff']} "
            f"Top-10={pack_t['C_topk10']['C_r']:.3f} fro={meta_t['fro_rel_raw_T']:.4f}",
            flush=True,
        )
        if abs(tol - 1e-4) < 1e-15:
            That_primary, meta_primary = That_t, meta_t

    c_fd_raw = next(r["C_fixed_doc"] for r in trunc_dense if abs(r["rel_tol"] - 1e-4) < 1e-15)

    # Ranking-oriented scale sensitivities: LS on centered / z-scored teacher rows.
    # Ranking C is invariant to per-query shift and positive scale; raw CE LS is not.
    scale_rows = []
    mu = T.mean(axis=1, keepdims=True)
    sd = np.clip(T.std(axis=1, keepdims=True), 1e-8, None)
    for name, Tscale in (
        ("row_centered", T - mu),
        ("row_zscored", (T - mu) / sd),
    ):
        That_s, meta_s = dense_query_truncated(Tscale, V0, rel_tol=1e-4)
        pack_s = _c_pack(That_s, T, S0, doc_rows, gold, m_T, m_S0)
        scale_rows.append({
            "transform": name,
            "C_fixed_doc": pack_s["C_topk10"]["C_r"],
            "M_That": pack_s["metrics"]["topk10_jaccard_vs_T"],
            "fro_rel_on_transformed_T": meta_s["fro_rel_raw_T"],
            "r_eff": meta_s["r_eff"],
        })
        print(
            f"[r5] C_fixed-doc {name} Top-10={pack_s['C_topk10']['C_r']:.3f} "
            f"M={pack_s['metrics']['topk10_jaccard_vs_T']:.3f}",
            flush=True,
        )

    c_fd = next(r["C_fixed_doc"] for r in scale_rows if r["transform"] == "row_centered")

    available = []
    for K in ks:
        M = topk_mask(S0, K)
        That_k, mc = masked_query_truncated(
            T, V0, M, rel_tol=1e-4, ridge=cfg.ridge, center_observed=True,
        )
        pack = _c_pack(That_k, T, S0, doc_rows, gold, m_T, m_S0)
        c_av = pack["C_topk10"]["C_r"]
        That_raw, _ = masked_query_truncated(T, V0, M, rel_tol=1e-4, ridge=cfg.ridge)
        pack_raw = _c_pack(That_raw, T, S0, doc_rows, gold, m_T, m_S0)
        That_z, _ = masked_query_truncated(
            T, V0, M, rel_tol=1e-4, ridge=cfg.ridge,
            center_observed=True, zscore_observed=True,
        )
        pack_z = _c_pack(That_z, T, S0, doc_rows, gold, m_T, m_S0)
        That_ridge, mc_r = masked_query_ridge(T, V0, M, cfg.ridge)
        pack_r = _c_pack(That_ridge, T, S0, doc_rows, gold, m_T, m_S0)
        c_stu = R4_C_STUDENT_1000[int(K)]
        a_fixed = float(c_stu / c_av) if abs(c_av) > 1e-8 else float("nan")
        row = {
            "K": int(K),
            "C_available_fixed_doc": c_av,
            "C_available_fixed_doc_raw_ls": pack_raw["C_topk10"]["C_r"],
            "C_available_fixed_doc_obs_zscore": pack_z["C_topk10"]["C_r"],
            "C_available_fixed_doc_naive_ridge": pack_r["C_topk10"]["C_r"],
            "C_available_freefac_theta0": R4_C_AVAILABLE_FREEFAC_THETA0[int(K)],
            "C_student_r4_step1000": c_stu,
            "A_fixed_doc": a_fixed,
            "M_That": pack["metrics"]["topk10_jaccard_vs_T"],
            "obs_mse": mc["obs_mse"],
            "r_eff": mc["r_eff"],
            "n_obs": mc["n_obs"],
        }
        available.append(row)
        print(
            f"[r5] K={K} C_avail_fixed(obs-centered)={c_av:.3f} "
            f"raw_ls={row['C_available_fixed_doc_raw_ls']:.3f} "
            f"free={row['C_available_freefac_theta0']:.3f} "
            f"C_stu={c_stu:.3f}",
            flush=True,
        )

    c_av256 = next(r["C_available_fixed_doc"] for r in available if r["K"] == 256)
    c_stu256 = R4_C_STUDENT_1000[256]
    c_free_v = float(c_free["C_topk10"]["C_r"])
    outcome = _read_outcome(c_free_v, c_fd, c_av256, c_stu256)

    out = {
        "track": "exploratory",
        "stage": "R5",
        "label": "fixed_document_query_oracle",
        "no_method": True,
        "r4_revised_label": "AVAILABILITY RISES / VANILLA GLOBAL ACQUISITION FLAT",
        "hierarchy": {
            "C_free": c_free_v,
            "C_fixed_doc": c_fd,
            "C_fixed_doc_raw_frobenius_ls": c_fd_raw,
            "C_available_fixed_doc_K256": c_av256,
            "C_student_K256": c_stu256,
            "frozen_document_geometry_gap": c_free_v - c_fd,
            "query_amortization_gap": c_fd - c_stu256,
            "available_in_frozen_space_minus_acquired_K256": c_av256 - c_stu256,
        },
        "dense_ridge_sensitivity": dense_rows,
        "dense_truncated_sensitivity": trunc_dense,
        "dense_scale_sensitivity": scale_rows,
        "M_S0_topk10_jaccard_vs_T": float(m_S0["topk10_jaccard_vs_T"]),
        "M_T_topk10_jaccard_vs_T": float(m_T["topk10_jaccard_vs_T"]),
        "ridge_previous_run_note": (
            "Raw CE Frobenius LS in frozen V0 gives C≈0.05 (ridge and truncated "
            "agree; not a conditioning artifact). Ranking-invariant row-centered "
            "LS is the primary C_fixed-doc. Masked availability uses observed-only centering."
        ),
        "dense_meta": meta_primary,
        "primary_solver": (
            "truncated col(V0) LS on row-centered T (ranking-invariant). "
            "Raw CE Frobenius LS is C_fixed_doc_raw_frobenius_ls."
        ),
        "available_fixed_doc": available,
        "C_student_r4": {
            "step_1000": R4_C_STUDENT_1000,
            "k32_step_5000": R4_C_STUDENT_K32_5000,
        },
        "outcome_label": outcome,
        "interpretation_guide": {
            "QUERY_AMORTIZATION_GAP": (
                "Teacher feedback contains a large globally useful correction "
                "that is representable in the student's frozen document space, "
                "yet the neural query encoder does not amortize it."
            ),
            "ORACLE_TOO_OPTIMISTIC_DOC_GEOMETRY": (
                "R1's C_free was mostly from changing document geometry the "
                "experiment does not permit. OPD is not failing to learn an "
                "available target in V0."
            ),
            "BOTH_GAPS_LARGE": "Both frozen-doc geometry and query amortization are large.",
            "MIXED": "No sharp split.",
        },
        "ignore": "K=8 A from R4 (ratio of two negative C values).",
        "novelty_boundary": (
            "Fixed-document query LS is not a method. If QUERY_AMORTIZATION_GAP, "
            "the research question is why individually optimal query vectors exist "
            "in the current retrieval geometry while the shared neural query encoder "
            "does not learn them from teacher feedback."
        ),
    }

    run_dir = cfg.runs_dir / "fixed_doc"
    run_dir.mkdir(parents=True, exist_ok=True)
    sum_path = cfg.reports_dir / "r5_fixed_doc_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    print(f"[r5] wrote {sum_path}", flush=True)
    print(
        f"[r5] PRIMARY(rank-inv) C_free={c_free_v:.3f} C_fixed-doc={c_fd:.3f} "
        f"(raw LS C={c_fd_raw:.3f}) C_avail_fixed(256)={c_av256:.3f} "
        f"C_stu(256)={c_stu256:.3f} → {outcome}",
        flush=True,
    )
    return out
