"""R4: C_free, C_available(K), C_student(K), A(K)=C_student/C_available."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.r1.block import score_student_block
from opera.r1.factorize import factorized_oracle
from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12 as _r2_as_v12
from opera.r2.decompose import _try_load_r1_block
from opera.r2.mask import mask_stats, topk_mask
from opera.r3.complete import masked_rank_softimpute
from opera.v12.config import V12Config
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.r4.config import K_SWEEP_DEFAULT, R4Config
from opera.r4.train_k import (
    ckpt_path,
    ensure_trained,
    make_train_cfg,
    vanilla_s13_ckpt,
)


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


def _r2cfg(cfg: R4Config) -> R2Config:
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
        als_iters=cfg.als_iters,
        method_tag="r4_reuse",
    )


def _eval_v12(cfg: R4Config) -> V12Config:
    """Config used only to load MiniLM + frozen index (k unused at eval)."""
    return _r2_as_v12(_r2cfg(cfg))


def _c_from_scores(scores, T, S0, doc_rows, gold, m_T, m_S0):
    m = metric_bundle(scores, T, doc_rows, gold)
    return {
        "metrics": m,
        "C_topk10": headroom_and_C(
            m_T["topk10_jaccard_vs_T"],
            m["topk10_jaccard_vs_T"],
            m_S0["topk10_jaccard_vs_T"],
        ),
        "C_pairwise": headroom_and_C(
            m_T["pairwise_near_topk_vs_T"],
            m["pairwise_near_topk_vs_T"],
            m_S0["pairwise_near_topk_vs_T"],
        ),
    }


def _classify(rows: list[dict]) -> str:
    """Read the 1000-step (or nearest) points. Do not overclaim."""
    pts = [r for r in rows if r.get("step") in (1000, 5000) and r.get("kind") == "budget"]
    # prefer step 1000 for comparability; include k=32@1000
    pts1000 = [r for r in rows if r.get("kind") == "budget" and r.get("step") == 1000]
    if len(pts1000) < 3:
        pts1000 = [r for r in rows if r.get("kind") == "budget"]
    if len(pts1000) < 2:
        return "INCONCLUSIVE"
    ks = sorted(pts1000, key=lambda r: r["K"])
    c_a = np.array([r["C_available"] for r in ks], dtype=float)
    c_s = np.array([r["C_student"] for r in ks], dtype=float)
    d_a = float(c_a[-1] - c_a[0])
    d_s = float(c_s[-1] - c_s[0])
    s_max = float(np.nanmax(c_s))
    a_span = float(np.nanmax(c_a) - np.nanmin(c_a))
    # student tracks availability
    gap = np.abs(c_s - c_a)
    if np.nanmean(gap) < 0.10 and s_max > 0.05:
        return "TRACKS_AVAILABILITY_TEACHER_BUDGET"
    if a_span > 0.15 and s_max < 0.08 and d_s < 0.05:
        return "AVAILABILITY_RISES_ACQUISITION_FLAT"
    # student rises then flats while available keeps climbing
    if len(c_s) >= 4 and d_a > 0.15:
        mid = len(c_s) // 2
        if (c_s[-1] - c_s[mid]) < 0.04 and (c_a[-1] - c_a[mid]) > 0.08 and s_max > 0.08:
            return "LEARNABILITY_FRONTIER"
    if d_s > 0.08 and d_a > 0.08:
        return "BOTH_RISE"
    return "MIXED"


def run_audit(cfg: R4Config, *, ks: tuple[int, ...] = K_SWEEP_DEFAULT) -> dict:
    cfg.ensure_dirs()
    r2 = _r2cfg(cfg)
    v12_eval = _eval_v12(cfg)
    block = _try_load_r1_block(r2, v12_eval)
    if block is None:
        raise RuntimeError("R1 block required for R4")

    T, S0 = block.T, block.S
    gold, doc_rows = block.qrel_rows, block.doc_rows
    m_T = metric_bundle(T, T, doc_rows, gold)
    m_S0 = metric_bundle(S0, T, doc_rows, gold)
    Tr, svd_meta = factorized_oracle(T, cfg.rank_r)
    c_free = _c_from_scores(Tr, T, S0, doc_rows, gold, m_T, m_S0)
    print(
        f"[r4] C_free r={cfg.rank_r} Top-10={c_free['C_topk10']['C_r']:.3f} "
        f"M_S0={m_S0['topk10_jaccard_vs_T']:.3f} M_T={m_T['topk10_jaccard_vs_T']:.3f}",
        flush=True,
    )

    index = load_index(v12_eval)

    # --- C_available(K) from θ0 on-policy mask (cheap; no new training) ---
    available_theta0 = []
    for K in ks:
        M = topk_mask(S0, K)
        That, meta = masked_rank_softimpute(T, M, cfg.rank_r, n_iters=cfg.als_iters)
        pack = _c_from_scores(That, T, S0, doc_rows, gold, m_T, m_S0)
        row = {
            "K": int(K),
            "B_per_query": int(K),
            "n_obs": int(M.sum()),
            "mask_stats": mask_stats(M, cfg.rank_r),
            "C_available": pack["C_topk10"]["C_r"],
            "C_available_pairwise": pack["C_pairwise"]["C_r"],
            "M_That": pack["metrics"]["topk10_jaccard_vs_T"],
            "completion": meta,
        }
        available_theta0.append(row)
        print(
            f"[r4] C_available θ0 K={K} Top-10={row['C_available']:.3f} "
            f"obs/dof={row['mask_stats']['obs_over_dof']:.3f}",
            flush=True,
        )

    # Persist availability before the long train so a crash still leaves C_available(K).
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "r4_available_theta0.json").write_text(
        json.dumps(_jsonable({
            "C_free": c_free["C_topk10"],
            "available_theta0": available_theta0,
        }), indent=2),
        encoding="utf-8",
    )

    c_avail_map = {r["K"]: r["C_available"] for r in available_theta0}

    # --- Train / reuse students ---
    train_log = []
    for K in ks:
        train_log.append(ensure_trained(cfg, K))

    # --- C_student at checkpoints ---
    def resolve_ckpt(K: int, step: int) -> Path | None:
        if step <= 0:
            return None
        if K == 32:
            return vanilla_s13_ckpt(cfg.v12_root_path, step)
        return ckpt_path(make_train_cfg(cfg, K), step)

    eval_steps_by_k = {}
    for K in ks:
        steps = [0]
        if K == 32:
            steps.extend([500, 1000, 2000, 5000])
        else:
            steps.extend([s for s in (cfg.checkpoint_every, cfg.train_steps) if s > 0])
        eval_steps_by_k[K] = sorted(set(steps))

    budget_rows = []
    student_detail = []

    for K in ks:
        for step in eval_steps_by_k[K]:
            if step == 0:
                S = S0
            else:
                ck = resolve_ckpt(K, step)
                if ck is None:
                    print(f"[r4] missing ckpt k={K} step={step}", flush=True)
                    continue
                st, _, loaded = _load_student_at_ckpt(v12_eval, ck)
                print(f"[r4] scored student k={K} step={loaded} from {ck}", flush=True)
                S = score_student_block(st, index, block.qtexts, doc_rows)
            pack_s = _c_from_scores(S, T, S0, doc_rows, gold, m_T, m_S0)
            c_stu = pack_s["C_topk10"]["C_r"]
            # trained-policy availability (same K, current S mask)
            M = topk_mask(S, K)
            That, meta = masked_rank_softimpute(T, M, cfg.rank_r, n_iters=cfg.als_iters)
            pack_a = _c_from_scores(That, T, S0, doc_rows, gold, m_T, m_S0)
            c_av = pack_a["C_topk10"]["C_r"]
            c_av_theta0 = c_avail_map[int(K)]
            a_eff = float(c_stu / c_av) if abs(c_av) > 1e-8 else float("nan")
            a_eff0 = float(c_stu / c_av_theta0) if abs(c_av_theta0) > 1e-8 else float("nan")
            B = int(step * 64 * K)  # nominal teacher pairs (batch=64)
            row = {
                "kind": "budget",
                "K": int(K),
                "step": int(step),
                "B_nominal_pairs": B,
                "C_free": c_free["C_topk10"]["C_r"],
                "C_available": c_av,  # on-policy mask at this student
                "C_available_theta0_mask": c_av_theta0,
                "C_student": c_stu,
                "A": a_eff,
                "A_vs_theta0_mask": a_eff0,
                "M_S": pack_s["metrics"]["topk10_jaccard_vs_T"],
                "M_That": pack_a["metrics"]["topk10_jaccard_vs_T"],
                "M_S0": m_S0["topk10_jaccard_vs_T"],
                "M_T": m_T["topk10_jaccard_vs_T"],
            }
            budget_rows.append(row)
            student_detail.append({
                **row,
                "metrics_S": pack_s["metrics"],
                "C_student_pairwise": pack_s["C_pairwise"]["C_r"],
                "completion_onpolicy": meta,
            })
            print(
                f"[r4] K={K} step={step} C_free={row['C_free']:.3f} "
                f"C_avail={c_av:.3f} C_stu={c_stu:.3f} A={a_eff:.3f}",
                flush=True,
            )

    # Primary table: one row per K at comparable step (1000; k=32 also 5000)
    primary = [r for r in budget_rows if r["step"] == 1000]
    late32 = next((r for r in budget_rows if r["K"] == 32 and r["step"] == 5000), None)
    outcome = _classify(budget_rows)

    out = {
        "track": "exploratory",
        "stage": "R4",
        "label": "teacher_feedback_sufficiency_acquisition_scaling",
        "no_method": True,
        "no_uncertainty": True,
        "definitions": {
            "C_free": "headroom preserved by rank-r free SVD of dense T vs S_θ0",
            "C_available(K)": (
                "headroom preserved by rank-r completion on the student's "
                "on-policy Top-K teacher observations (block analog of OPD support)"
            ),
            "C_student(K)": "(M(S_{K,t}) - M(S_θ0)) / (M(T) - M(S_θ0)) on Top-10 teacher agreement",
            "A(K)": "C_student / C_available  (fraction of available structure acquired)",
            "B_nominal": "steps × batch_queries × K  (ignores teacher-cache hits)",
        },
        "protocol": {
            "K": list(ks),
            "rank_r": cfg.rank_r,
            "train_steps_new_K": cfg.train_steps,
            "k32": "reused confirmatory vanilla_s13; not retrained",
            "n": "min(10, K)",
            "metric": "Top-10 Jaccard vs teacher on the R1 512×512 block",
            "block_K_vs_train_K": (
                "C_available uses Top-K inside the shared 512-doc panel. "
                "C_student trains with corpus-level retrieve-K. Same K, different supports."
            ),
        },
        "C_free": c_free["C_topk10"],
        "svd": svd_meta,
        "available_theta0": available_theta0,
        "train_log": train_log,
        "budget_rows": budget_rows,
        "primary_step_1000": primary,
        "k32_step_5000": late32,
        "outcome_label": outcome,
        "interpretation_guide": {
            "TRACKS_AVAILABILITY_TEACHER_BUDGET": (
                "Student acquires about as much as the mask makes available. "
                "Bottleneck is teacher-call scarcity."
            ),
            "AVAILABILITY_RISES_ACQUISITION_FLAT": (
                "More K makes more student-compatible structure available, "
                "but the neural student does not internalize it."
            ),
            "LEARNABILITY_FRONTIER": (
                "Acquisition improves up to some K then saturates while "
                "availability keeps rising. representable ≠ observable ≠ learnable."
            ),
            "BOTH_RISE": "Both curves rise; need a wider K/step range to split the two.",
            "MIXED": "No sharp split on this sweep.",
        },
        "novelty_boundary": (
            "Not a first KD scaling law. Question is how teacher-feedback budget "
            "controls available vs acquired student-compatible knowledge in on-policy "
            "dense retrieval. Method deferred until the loss location is known. "
            "Uncertainty-aware KD is not introduced until acquisition failure is "
            "shown to correlate with teacher epistemic uncertainty."
        ),
        "student_detail": student_detail,
    }

    run_dir = cfg.runs_dir / "sufficiency"
    run_dir.mkdir(parents=True, exist_ok=True)
    sum_path = cfg.reports_dir / "r4_sufficiency_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    table = [
        {
            "K": r["K"], "step": r["step"], "B": r["B_nominal_pairs"],
            "C_free": r["C_free"], "C_available": r["C_available"],
            "C_available_theta0": r["C_available_theta0_mask"],
            "C_student": r["C_student"], "A": r["A"], "M_S": r["M_S"],
        }
        for r in budget_rows
    ]
    (run_dir / "curve_table.json").write_text(
        json.dumps(_jsonable(table), indent=2), encoding="utf-8"
    )
    print(f"[r4] wrote {sum_path}", flush=True)
    print(f"[r4] PRIMARY outcome={outcome}", flush=True)
    for r in primary:
        print(
            f"[r4]   K={r['K']:3d} C_avail={r['C_available']:.3f} "
            f"C_stu={r['C_student']:.3f} A={r['A']:.3f}",
            flush=True,
        )
    if late32:
        print(
            f"[r4]   K= 32 step=5000 C_avail={late32['C_available']:.3f} "
            f"C_stu={late32['C_student']:.3f} A={late32['A']:.3f}",
            flush=True,
        )
    return out
