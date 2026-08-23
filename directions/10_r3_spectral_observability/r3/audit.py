"""R3 audit: which teacher SVD modes are visible under equal-budget masks."""

from __future__ import annotations

import json

import numpy as np

from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12, _ckpt, _try_load_r1_block
from opera.r1.block import score_student_block
from opera.v12.config import H1_LATE_STEP
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.r2.mask import mask_stats
from opera.r3.complete import masked_rank_softimpute
from opera.r3.config import K_SWEEP_DEFAULT, MASKS_DEFAULT, R3Config, R_SWEEP_DEFAULT
from opera.r3.masks import build_mask, random_row_mask
from opera.r3.spectrum import (
    band_means,
    energy_weighted_recovery,
    mode_recovery,
    observed_mode_energy,
    teacher_svd,
)

MASK_SEED = {"student_topk": 1, "random": 2, "score_stratified": 3}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _mask_rng(cfg: R3Config, K: int, name: str) -> np.random.Generator:
    return np.random.default_rng(cfg.seed + 1000 * int(K) + MASK_SEED[name])


def _r2cfg(cfg: R3Config) -> R2Config:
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
        method_tag="r3_reuse",
    )


def _summarize_a(a: np.ndarray, s: np.ndarray) -> dict:
    return {
        "band_mean_a": band_means(a),
        "energy_weighted_a_1_64": energy_weighted_recovery(a, s, 0, 64),
        "energy_weighted_a_65_384": energy_weighted_recovery(a, s, 64, min(384, a.size)),
        "energy_weighted_a_129_384": energy_weighted_recovery(a, s, 128, min(384, a.size)),
        "mean_a_1_50": float(np.mean(a[:50])),
        "mean_a_150_384": float(np.mean(a[149:min(384, a.size)])),
    }


def _read_outcome(by_mask: dict) -> str:
    """Compare high-mode observability of student Top-K vs random/stratified."""
    st = by_mask.get("student_topk") or {}
    rnd = by_mask.get("random") or {}
    stf = by_mask.get("score_stratified") or {}
    # Prefer solver-free observed energy on modes 129–384
    def high(d):
        return float((d.get("obs_energy") or {}).get("mean_ell_129_384") or np.nan)

    hs, hr, ht = high(st), high(rnd), high(stf)
    if not np.isfinite(hs) or not np.isfinite(hr):
        return "INCONCLUSIVE"
    # Random expected baseline is K/m; we compare ratios of student vs controls
    ctrl = max(hr, ht if np.isfinite(ht) else hr)
    low_s = float((st.get("obs_energy") or {}).get("mean_ell_1_64") or np.nan)
    low_r = float((rnd.get("obs_energy") or {}).get("mean_ell_1_64") or np.nan)
    if hs < 0.7 * ctrl and np.isfinite(low_s) and np.isfinite(low_r) and low_s >= 0.8 * low_r:
        return "ENDOGENOUS_MASK_HIDES_HIGH_MODES"
    if abs(hs - hr) / (abs(hr) + 1e-12) < 0.2 and abs(hs - (ht if np.isfinite(ht) else hs)) / (
        abs(ht if np.isfinite(ht) else hs) + 1e-12
    ) < 0.2:
        return "SPARSE_BUDGET_NOT_MASK_STRUCTURE"
    return "MIXED_OR_WEAK"


def run_audit(
    cfg: R3Config,
    *,
    ranks: tuple[int, ...] = R_SWEEP_DEFAULT,
    ks: tuple[int, ...] = K_SWEEP_DEFAULT,
    masks: tuple[str, ...] = MASKS_DEFAULT,
) -> dict:
    cfg.ensure_dirs()
    r2 = _r2cfg(cfg)
    v12 = _as_v12(r2)
    block = _try_load_r1_block(r2, v12)
    if block is None:
        raise RuntimeError("R1 block required for R3; rerun R1 first")

    Tc, U, s, Vt = teacher_svd(block.T)
    n, m = Tc.shape
    energy = (s ** 2)
    energy /= energy.sum() + 1e-12

    m_T = metric_bundle(block.T, block.T, block.doc_rows, block.qrel_rows)
    m_S0 = metric_bundle(block.S, block.T, block.doc_rows, block.qrel_rows)

    # Optional late student scores (student mask only)
    S_late = None
    ck = _ckpt(v12, H1_LATE_STEP)
    if ck is not None:
        index = load_index(v12)
        st, _, loaded = _load_student_at_ckpt(v12, ck)
        assert int(loaded) == H1_LATE_STEP
        S_late = score_student_block(st, index, block.qtexts, block.doc_rows)
        print(f"[r3] scored student at step {H1_LATE_STEP}", flush=True)
    else:
        print("[r3] late ckpt missing; theta0 mask only", flush=True)

    cells = []
    primary_curves = {}  # mask -> a_ell list at K=64 r=384 theta0 zero-init

    def obs_pack(M: np.ndarray) -> dict:
        frac = observed_mode_energy(M, U, s, Vt)
        p = float(M.mean())
        return {
            "p_obs": p,
            "band_mean_obs_energy": band_means(frac),
            "mean_ell_1_64": float(np.mean(frac[:64])),
            "mean_ell_129_384": float(np.mean(frac[128:384])),
            "ratio_high_over_p": float(np.mean(frac[128:384]) / (p + 1e-12)),
            "ratio_low_over_p": float(np.mean(frac[:64]) / (p + 1e-12)),
            "frac_head": frac[:16].tolist(),
        }

    # Solver-free observed energy for all K × masks (theta0)
    for K in ks:
        for name in masks:
            M = build_mask(name, S=block.S, T=block.T, k=K, rng=_mask_rng(cfg, K, name))
            pack = obs_pack(M)
            print(
                f"[r3] obs {name} K={K} low/p={pack['ratio_low_over_p']:.2f} "
                f"high/p={pack['ratio_high_over_p']:.2f}",
                flush=True,
            )
            cells.append({
                "kind": "observed_energy",
                "tag": "theta0",
                "mask": name,
                "K": int(K),
                "mask_stats": mask_stats(M, 384),
                "obs_energy": pack,
            })

    # Completions: all K × r × masks, zero-init; restarts at primary
    for K in ks:
        for name in masks:
            M = build_mask(name, S=block.S, T=block.T, k=K, rng=_mask_rng(cfg, K, name))
            for r in ranks:
                That, meta = masked_rank_softimpute(
                    block.T, M, r, n_iters=cfg.als_iters, init="zero",
                )
                a = mode_recovery(That, U, s, Vt)
                m_hat = metric_bundle(That, block.T, block.doc_rows, block.qrel_rows)
                c_mask = headroom_and_C(
                    m_T["topk10_jaccard_vs_T"],
                    m_hat["topk10_jaccard_vs_T"],
                    m_S0["topk10_jaccard_vs_T"],
                )
                rec = _summarize_a(a, s)
                cell = {
                    "kind": "completion",
                    "tag": "theta0",
                    "mask": name,
                    "K": int(K),
                    "r": int(r),
                    "init": "zero",
                    "completion": meta,
                    "C_masked_topk_agree": c_mask,
                    "recovery": rec,
                    "obs_energy": obs_pack(M),
                }
                cells.append(cell)
                print(
                    f"[r3] {name} K={K} r={r} C_mask={c_mask['C_r']:.3f} "
                    f"a_1-50={rec['mean_a_1_50']:.3f} a_150-384={rec['mean_a_150_384']:.3f}",
                    flush=True,
                )
                if K == 64 and r == 384:
                    primary_curves[name] = {
                        "a_ell": a[:384].tolist(),
                        "obs_ell": observed_mode_energy(M, U, s, Vt)[:384].tolist(),
                    }

    # Restarts at primary K=64 r=384
    restart_rows = []
    K, r = 64, 384
    for name in masks:
        M = build_mask(name, S=block.S, T=block.T, k=K, rng=_mask_rng(cfg, K, name))
        a_stack = []
        for t in range(cfg.n_restarts):
            init = "zero" if t == 0 else "random"
            rng = np.random.default_rng(cfg.seed + 17 * t + 3)
            That, meta = masked_rank_softimpute(
                block.T, M, r, n_iters=cfg.als_iters, init=init, rng=rng,
            )
            a = mode_recovery(That, U, s, Vt)
            a_stack.append(a[:384])
            restart_rows.append({
                "mask": name,
                "restart": t,
                "init": init,
                "mean_a_1_50": float(np.mean(a[:50])),
                "mean_a_150_384": float(np.mean(a[149:384])),
                "obs_mse": meta["obs_mse_final"],
            })
        A = np.stack(a_stack, axis=0)
        print(
            f"[r3] restart-std {name} a_1-50={A[:, :50].std(0).mean():.4f} "
            f"a_150-384={A[:, 149:384].std(0).mean():.4f}",
            flush=True,
        )
        cells.append({
            "kind": "restarts",
            "mask": name,
            "K": 64,
            "r": 384,
            "n_restarts": cfg.n_restarts,
            "mean_a_1_50": float(A[:, :50].mean()),
            "std_across_restarts_mean_a_1_50": float(A[:, :50].mean(1).std()),
            "mean_a_150_384": float(A[:, 149:384].mean()),
            "std_across_restarts_mean_a_150_384": float(A[:, 149:384].mean(1).std()),
            "mean_per_mode_std_1_50": float(A[:, :50].std(0).mean()),
            "mean_per_mode_std_150_384": float(A[:, 149:384].std(0).mean()),
        })

    # Random-mask seed stability of observed energy (solver-free)
    rand_obs = []
    for seed_i in range(3):
        rng = np.random.default_rng(cfg.seed + 50 + seed_i)
        M = random_row_mask(n, m, 64, rng)
        frac = observed_mode_energy(M, U, s, Vt)
        rand_obs.append([float(np.mean(frac[:64])), float(np.mean(frac[128:384]))])
    rand_obs_arr = np.asarray(rand_obs)

    # Late student Top-K vs theta0 (solver-free + one completion)
    late_cmp = None
    if S_late is not None:
        from opera.r2.mask import topk_mask
        M0 = topk_mask(block.S, 64)
        ML = topk_mask(S_late, 64)
        overlap = float((M0 * ML).sum() / (M0.sum() + 1e-12))
        o0 = obs_pack(M0)
        oL = obs_pack(ML)
        ThatL, _ = masked_rank_softimpute(block.T, ML, 384, n_iters=cfg.als_iters, init="zero")
        aL = mode_recovery(ThatL, U, s, Vt)
        late_cmp = {
            "mask_overlap_with_theta0": overlap,
            "obs_theta0": o0,
            "obs_step_5000": oL,
            "recovery_step_5000": _summarize_a(aL, s),
        }
        print(f"[r3] late vs theta0 Top-K overlap={overlap:.3f}", flush=True)

    # Primary-cell reading from observed energy + completion at K=64 r=384
    by_mask = {}
    for name in masks:
        obs_cell = next(
            c for c in cells
            if c.get("kind") == "completion" and c.get("mask") == name
            and c.get("K") == 64 and c.get("r") == 384 and c.get("init") == "zero"
        )
        by_mask[name] = {
            "obs_energy": {
                "mean_ell_1_64": obs_cell["obs_energy"]["mean_ell_1_64"],
                "mean_ell_129_384": obs_cell["obs_energy"]["mean_ell_129_384"],
                "ratio_high_over_p": obs_cell["obs_energy"]["ratio_high_over_p"],
                "ratio_low_over_p": obs_cell["obs_energy"]["ratio_low_over_p"],
            },
            "recovery": obs_cell["recovery"],
            "C_masked": obs_cell["C_masked_topk_agree"]["C_r"],
        }

    outcome = _read_outcome(by_mask)

    # Persist curves
    run_dir = cfg.runs_dir / "spectral"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "mode_curves.npz",
        singular_values=s.astype(np.float32),
        energy_share=energy.astype(np.float32),
        **{f"a_{k}": np.asarray(v["a_ell"], dtype=np.float32) for k, v in primary_curves.items()},
        **{f"obs_{k}": np.asarray(v["obs_ell"], dtype=np.float32) for k, v in primary_curves.items()},
    )

    out = {
        "track": "exploratory",
        "stage": "R3",
        "label": "spectral_observability_of_teacher_feedback",
        "no_method": True,
        "r2_revision": (
            "R2 is representation-small, identification+amortization mixed. "
            "The interesting pattern is free-oracle rank climb vs K=64 mask saturation."
        ),
        "caveats": [
            "Completion has no query/doc text features; neural student can generalize.",
            "Student Top-K is MNAR; standard MC theory does not apply directly.",
            "r=384 is underdetermined (nK << r(n+m-r)); restarts test solver stability, not uniqueness.",
            "Random/stratified masks are diagnostic controls, not proposed methods.",
        ],
        "block": {"n_queries": n, "m_docs": m, "reused_r1": True},
        "spectrum": {
            "energy_share_head16": energy[:16].tolist(),
            "energy_share_1_64": float(energy[:64].sum()),
            "energy_share_1_128": float(energy[:128].sum()),
            "energy_share_1_256": float(energy[:256].sum()),
            "energy_share_1_384": float(energy[:384].sum()),
        },
        "primary_K64_r384_theta0": by_mask,
        "outcome_label": outcome,
        "interpretation_guide": {
            "ENDOGENOUS_MASK_HIDES_HIGH_MODES": (
                "Student Top-K observes coarse (low) modes comparably to random "
                "but systematically undersamples higher student-representable modes."
            ),
            "SPARSE_BUDGET_NOT_MASK_STRUCTURE": (
                "All equal-budget masks fail similarly on high modes — bottleneck "
                "is sparse measurements, not the student-induced support."
            ),
            "MIXED_OR_WEAK": "Mode-level gap is not sharp enough to pick a mechanism.",
        },
        "random_mask_obs_energy_seed_spread": {
            "mean_low": float(rand_obs_arr[:, 0].mean()),
            "std_low": float(rand_obs_arr[:, 0].std()),
            "mean_high": float(rand_obs_arr[:, 1].mean()),
            "std_high": float(rand_obs_arr[:, 1].std()),
        },
        "primary_curves_downsampled_every_8": {
            name: {
                "ell": list(range(0, 384, 8)),
                "a": v["a_ell"][::8],
                "obs": v["obs_ell"][::8],
            }
            for name, v in primary_curves.items()
        },
        "restarts": [c for c in cells if c.get("kind") == "restarts"],
        "late_student_mask": late_cmp,
        "cells": cells,
        "restart_detail": restart_rows,
        "novelty_boundary": (
            "Matrix completion / SVD primitives are not claimed. Potential "
            "contribution is an endogenous on-policy information bottleneck: "
            "the student's retrieval support may hide otherwise DE-compatible "
            "teacher modes. Method deferred until this is strong and a prior-art "
            "check on endogenous/active supervision is done."
        ),
        "publication_risk_estimate": {
            "better_candidate_sampling": "8-9/10",
            "matrix_completion_plus_distill": "9/10",
            "geometry_matching": "8/10",
            "rep_id_amort_audit": "4/10",
            "student_induced_spectral_observability": "3-4/10 provisional",
            "method_from_R3": "TBD",
        },
    }

    sum_path = cfg.reports_dir / "r3_spectral_observability_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    # Compact cells for Drive (drop huge nested hist)
    sum_path.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    # Small table
    table = []
    for c in cells:
        if c.get("kind") != "completion":
            continue
        table.append({
            "mask": c["mask"], "K": c["K"], "r": c["r"],
            "C_mask": c["C_masked_topk_agree"]["C_r"],
            "a_1_50": c["recovery"]["mean_a_1_50"],
            "a_150_384": c["recovery"]["mean_a_150_384"],
            "obs_high_over_p": c["obs_energy"]["ratio_high_over_p"],
            "obs_low_over_p": c["obs_energy"]["ratio_low_over_p"],
        })
    (run_dir / "gap_table.json").write_text(json.dumps(_jsonable(table), indent=2), encoding="utf-8")
    print(f"[r3] wrote {sum_path}", flush=True)
    print(f"[r3] PRIMARY outcome={outcome}", flush=True)
    for name, d in by_mask.items():
        print(
            f"[r3]   {name}: C={d['C_masked']:.3f} "
            f"obs_low/p={d['obs_energy']['ratio_low_over_p']:.2f} "
            f"obs_high/p={d['obs_energy']['ratio_high_over_p']:.2f} "
            f"a_1-50={d['recovery']['mean_a_1_50']:.3f} "
            f"a_150-384={d['recovery']['mean_a_150_384']:.3f}",
            flush=True,
        )
    return out
