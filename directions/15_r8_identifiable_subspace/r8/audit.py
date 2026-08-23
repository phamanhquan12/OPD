"""R8 audit: min-norm, min-change, and free-z RKL/FKL/score in the slate nullspace."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12 as _r2_as_v12
from opera.r2.decompose import _try_load_r1_block
from opera.r6.optimize import fit_free_query
from opera.r8.config import K_SWEEP_DEFAULT, R8Config
from opera.r8.subspace import (
    center_rows,
    min_change_from_z0,
    min_norm_from_zero,
    per_query_jaccard,
    projector_P,
    rewind_unidentified,
    spearman,
    unidentified_energy,
    unit_rows,
    unsupported_fraction,
)
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.train import load_taus

R5_C_FIXED_DOC = 0.703
R5_C_AVAILABLE_FIXED = {32: 0.226, 64: 0.427, 128: 0.621, 256: 0.700}
R6_C_RKL = {32: -0.013, 64: 0.072, 128: 0.192, 256: 0.309}
R6_C_FKL = {32: 0.188, 64: 0.316, 128: 0.433, 256: 0.510}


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


def _r2cfg(cfg: R8Config) -> R2Config:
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
        method_tag="r8_reuse",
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


def _topk_idx(S: np.ndarray, k: int) -> np.ndarray:
    k = int(min(max(k, 1), S.shape[1]))
    return np.argpartition(-S, kth=k - 1, axis=1)[:, :k].astype(np.int64)


def _encode_z0(student, qtexts, batch: int) -> np.ndarray:
    parts = []
    for s in range(0, len(qtexts), batch):
        parts.append(student.encode_queries_eval(qtexts[s:s + batch]).detach().cpu())
    return torch.cat(parts, 0).float().numpy()


def _solve_panel(
    V0: np.ndarray,
    T: np.ndarray,
    Z0: np.ndarray,
    idx: np.ndarray,
    rcond: float,
) -> dict:
    n, d = Z0.shape
    Z_mn = np.empty_like(Z0, dtype=np.float64)
    Z_mc = np.empty_like(Z0, dtype=np.float64)
    ranks, kers, slate_mn, slate_mc, slate0 = [], [], [], [], []
    e0, e_mc, nrm_mc, nrm_mn, nrm0 = [], [], [], [], []
    cos_mc0, cos_mn0, cos_mcmn, rewind_err = [], [], [], []
    for i in range(n):
        Vq = V0[idx[i]].astype(np.float64)
        tq = T[i, idx[i]].astype(np.float64)
        X = center_rows(Vq)
        y = tq - tq.mean()
        z0 = Z0[i].astype(np.float64)
        P, meta = projector_P(X, rcond)
        z_mn = min_norm_from_zero(X, y, rcond)
        z_mc = min_change_from_z0(X, y, z0, rcond)
        Z_mn[i] = z_mn
        Z_mc[i] = z_mc
        ranks.append(meta["rank"])
        kers.append(meta["dim_ker"])
        slate0.append(float(np.mean((X @ z0 - y) ** 2)))
        slate_mn.append(float(np.mean((X @ z_mn - y) ** 2)))
        slate_mc.append(float(np.mean((X @ z_mc - y) ** 2)))
        e0.append(unidentified_energy(z0, P))
        e_mc.append(unidentified_energy(z_mc, P))
        nrm0.append(float(np.linalg.norm(z0)))
        nrm_mn.append(float(np.linalg.norm(z_mn)))
        nrm_mc.append(float(np.linalg.norm(z_mc)))
        def _cos(a, b):
            da, db = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if da < 1e-12 or db < 1e-12:
                return float("nan")
            return float((a @ b) / (da * db))
        cos_mc0.append(_cos(z_mc, z0))
        cos_mn0.append(_cos(z_mn, z0))
        cos_mcmn.append(_cos(z_mc, z_mn))
        I = np.eye(d, dtype=np.float64)
        rewind_err.append(float(np.linalg.norm((I - P) @ (z_mc - z0))))
    return {
        "Z_min_norm": Z_mn,
        "Z_min_change": Z_mc,
        "mean_rank": float(np.mean(ranks)),
        "mean_dim_ker": float(np.mean(kers)),
        "min_dim_ker": int(np.min(kers)),
        "max_rank": int(np.max(ranks)),
        "slate_mse_z0": float(np.mean(slate0)),
        "slate_mse_min_norm": float(np.mean(slate_mn)),
        "slate_mse_min_change": float(np.mean(slate_mc)),
        "mean_unidentified_energy_z0": float(np.nanmean(e0)),
        "mean_unidentified_energy_min_change": float(np.nanmean(e_mc)),
        "mean_l2_z0": float(np.mean(nrm0)),
        "mean_l2_min_norm": float(np.mean(nrm_mn)),
        "mean_l2_min_change": float(np.mean(nrm_mc)),
        "mean_cos_min_change_z0": float(np.nanmean(cos_mc0)),
        "mean_cos_min_norm_z0": float(np.nanmean(cos_mn0)),
        "mean_cos_min_change_min_norm": float(np.nanmean(cos_mcmn)),
        "max_nullspace_leak_min_change": float(np.max(rewind_err)),
    }


def _unsupported_stats(Z: np.ndarray, Z0: np.ndarray, V0: np.ndarray, idx: np.ndarray, rcond: float) -> dict:
    fracs = np.empty(Z.shape[0], dtype=np.float64)
    for i in range(Z.shape[0]):
        X = center_rows(V0[idx[i]].astype(np.float64))
        P, _ = projector_P(X, rcond)
        fracs[i] = unsupported_fraction(Z[i], Z0[i], P)
    return {
        "mean": float(np.nanmean(fracs)),
        "median": float(np.nanmedian(fracs)),
        "fracs": fracs,
    }


def _rewind(Z: np.ndarray, Z0: np.ndarray, V0: np.ndarray, idx: np.ndarray, rcond: float) -> np.ndarray:
    out = np.empty_like(Z, dtype=np.float64)
    for i in range(Z.shape[0]):
        X = center_rows(V0[idx[i]].astype(np.float64))
        P, _ = projector_P(X, rcond)
        out[i] = rewind_unidentified(Z[i], Z0[i], P)
    return out


def _read_outcome(
    c_mc: float,
    c_mn: float,
    c_rkl: float,
    c_fkl: float,
    c_rw_rkl: float,
    c_rw_fkl: float,
) -> str:
    """Kill unless preserving ker(X) from z0 improves global teacher ranking."""
    ls_gap = c_mc - c_mn
    rw_rkl = c_rw_rkl - c_rkl
    rw_fkl = c_rw_fkl - c_fkl
    best_preserve = max(c_mc, c_rw_rkl, c_rw_fkl)
    if (ls_gap >= 0.08 or rw_rkl >= 0.08 or rw_fkl >= 0.08) and best_preserve >= 0.40:
        return "PRESERVE_UNIDENTIFIED_HELPS"
    if ls_gap >= 0.08 and rw_rkl < 0.05 and rw_fkl < 0.05:
        return "HELPS_VS_MINNORM_ONLY"
    if abs(ls_gap) < 0.05 and rw_rkl < 0.05 and rw_fkl < 0.05:
        return "KILL_SUBSPACE"
    return "MIXED"


def run_audit(cfg: R8Config, *, ks: tuple[int, ...] = K_SWEEP_DEFAULT) -> dict:
    cfg.ensure_dirs()
    r2 = _r2cfg(cfg)
    v12 = _r2_as_v12(r2)
    block = _try_load_r1_block(r2, v12)
    if block is None:
        raise RuntimeError("R1 block required for R8")

    T, S0 = block.T, block.S
    gold, doc_rows = block.qrel_rows, block.doc_rows
    m_T = metric_bundle(T, T, doc_rows, gold)
    m_S0 = metric_bundle(S0, T, doc_rows, gold)

    index = load_index(v12)
    V0 = index.doc_emb(doc_rows.reshape(1, -1))[0].cpu().numpy().astype(np.float64)
    student = make_student(v12)
    Z0 = _encode_z0(student, list(block.qtexts), cfg.encode_batch).astype(np.float64)
    del student
    tau_t, tau_s = load_taus(v12)
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    z0_t = torch.from_numpy(Z0.astype(np.float32)).to(device)
    V0_t = torch.from_numpy(V0.astype(np.float32)).to(device)
    Tt = torch.from_numpy(np.asarray(T, dtype=np.float32)).to(device)
    print(
        f"[r8] Z0 {Z0.shape} V0 {V0.shape} rcond={cfg.rcond} "
        f"steps={cfg.steps} lr={cfg.lr} tau_s={tau_s:.4f} tau_t={tau_t:.4f}",
        flush=True,
    )

    k_rows = []
    for K in ks:
        idx = _topk_idx(S0, int(K))
        panel = _solve_panel(V0, T, Z0, idx, cfg.rcond)
        pack_mn = _c_pack(panel["Z_min_norm"] @ V0.T, T, S0, doc_rows, gold, m_T, m_S0)
        pack_mc = _c_pack(panel["Z_min_change"] @ V0.T, T, S0, doc_rows, gold, m_T, m_S0)
        pack_mn_u = _c_pack(unit_rows(panel["Z_min_norm"]) @ V0.T, T, S0, doc_rows, gold, m_T, m_S0)
        pack_mc_u = _c_pack(unit_rows(panel["Z_min_change"]) @ V0.T, T, S0, doc_rows, gold, m_T, m_S0)
        print(
            f"[r8] K={K} rank={panel['mean_rank']:.1f} dim_ker={panel['mean_dim_ker']:.1f} "
            f"C_min-norm={pack_mn['C_topk10']['C_r']:.3f} "
            f"C_min-change={pack_mc['C_topk10']['C_r']:.3f} "
            f"unit C_mn={pack_mn_u['C_topk10']['C_r']:.3f} "
            f"unit C_mc={pack_mc_u['C_topk10']['C_r']:.3f} "
            f"e0_unid={panel['mean_unidentified_energy_z0']:.3f} "
            f"leak={panel['max_nullspace_leak_min_change']:.2e} "
            f"(bound ker≥{max(0, 384 - (int(K) - 1))})",
            flush=True,
        )

        idxt = torch.from_numpy(idx).to(device)
        opt_rows = []
        for loss_name, normalize in (
            ("reverse_kl", True),
            ("forward_kl", True),
            ("centered_mse", True),
            ("centered_mse", False),
        ):
            sphere = "unit-sphere" if normalize else "unconstrained"
            print(f"[r8] K={K} free-z {loss_name} ({sphere})", flush=True)
            fit = fit_free_query(
                z0_t, V0_t, Tt, idxt,
                loss_name=loss_name, tau_s=tau_s, tau_t=tau_t,
                lr=cfg.lr, steps=cfg.steps, grad_clip=cfg.grad_clip,
                normalize=normalize, seed=cfg.seed, log_every=250,
            )
            Z = fit["Z"].astype(np.float64)
            pack = _c_pack(fit["S"], T, S0, doc_rows, gold, m_T, m_S0)
            uns = _unsupported_stats(Z, Z0, V0, idx, cfg.rcond)
            Z_rw = _rewind(Z, Z0, V0, idx, cfg.rcond)
            pack_rw = _c_pack(Z_rw @ V0.T, T, S0, doc_rows, gold, m_T, m_S0)
            jq = per_query_jaccard(T, fit["S"])
            jq0 = per_query_jaccard(T, S0)
            djac = jq - jq0
            rho = spearman(uns["fracs"], djac)
            traj_uns = []
            for step_i, Zs in fit.get("snaps") or []:
                u = _unsupported_stats(Zs.astype(np.float64), Z0, V0, idx, cfg.rcond)
                pc = _c_pack(Zs.astype(np.float64) @ V0.T, T, S0, doc_rows, gold, m_T, m_S0)
                traj_uns.append({
                    "step": int(step_i),
                    "C": pc["C_topk10"]["C_r"],
                    "r_unsupported_mean": u["mean"],
                })
            row = {
                "loss": loss_name,
                "normalize": bool(normalize),
                "C": pack["C_topk10"]["C_r"],
                "C_rewind_unidentified_to_z0": pack_rw["C_topk10"]["C_r"],
                "r_unsupported_mean": uns["mean"],
                "r_unsupported_median": uns["median"],
                "spearman_unsupported_vs_dJaccard": rho,
                "loss0": fit["loss0"],
                "loss1": fit["loss1"],
                "steps": fit["steps_used"],
                "mean_cos_to_init": fit["mean_cos_to_init"],
                "trajectory": traj_uns,
            }
            opt_rows.append(row)
            print(
                f"[r8] K={K} {loss_name} {sphere} C={row['C']:.3f} "
                f"rewind C={row['C_rewind_unidentified_to_z0']:.3f} "
                f"r_unsup={uns['mean']:.3f} spearman={rho:.3f}",
                flush=True,
            )

        k_rows.append({
            "K": int(K),
            "mean_rank": panel["mean_rank"],
            "mean_dim_ker": panel["mean_dim_ker"],
            "min_dim_ker": panel["min_dim_ker"],
            "ker_lower_bound": int(max(0, 384 - (int(K) - 1))),
            "C_min_norm_from_zero": pack_mn["C_topk10"]["C_r"],
            "C_min_change_from_z0": pack_mc["C_topk10"]["C_r"],
            "C_min_norm_unit": pack_mn_u["C_topk10"]["C_r"],
            "C_min_change_unit": pack_mc_u["C_topk10"]["C_r"],
            "C_available_fixed_doc": R5_C_AVAILABLE_FIXED.get(int(K)),
            "slate_mse_z0": panel["slate_mse_z0"],
            "slate_mse_min_norm": panel["slate_mse_min_norm"],
            "slate_mse_min_change": panel["slate_mse_min_change"],
            "mean_unidentified_energy_z0": panel["mean_unidentified_energy_z0"],
            "mean_unidentified_energy_min_change": panel["mean_unidentified_energy_min_change"],
            "mean_l2_z0": panel["mean_l2_z0"],
            "mean_l2_min_norm": panel["mean_l2_min_norm"],
            "mean_l2_min_change": panel["mean_l2_min_change"],
            "mean_cos_min_change_z0": panel["mean_cos_min_change_z0"],
            "mean_cos_min_norm_z0": panel["mean_cos_min_norm_z0"],
            "mean_cos_min_change_min_norm": panel["mean_cos_min_change_min_norm"],
            "max_nullspace_leak_min_change": panel["max_nullspace_leak_min_change"],
            "free_z": opt_rows,
        })

    row256 = next((r for r in k_rows if r["K"] == 256), k_rows[-1])

    def _fz(loss, normalize=True):
        return next(
            x for x in row256["free_z"]
            if x["loss"] == loss and bool(x.get("normalize", True)) is bool(normalize)
        )

    c_rkl, c_fkl = _fz("reverse_kl")["C"], _fz("forward_kl")["C"]
    c_rw_rkl = _fz("reverse_kl")["C_rewind_unidentified_to_z0"]
    c_rw_fkl = _fz("forward_kl")["C_rewind_unidentified_to_z0"]
    outcome = _read_outcome(
        row256["C_min_change_from_z0"],
        row256["C_min_norm_from_zero"],
        c_rkl, c_fkl, c_rw_rkl, c_rw_fkl,
    )
    out = {
        "track": "exploratory",
        "stage": "R8",
        "label": "identifiable_subspace_audit",
        "no_method": True,
        "object": "z + ker(X_q) induced by a finite centered teacher slate",
        "not_v15": (
            "V15 was a parameter-update nullspace. R8 is the query-representation "
            "nullspace of the observed reranker operator X_q = C V_q."
        ),
        "primary_K": int(row256["K"]),
        "opt_steps": cfg.steps,
        "opt_lr": cfg.lr,
        "rcond": cfg.rcond,
        "by_K": k_rows,
        "outcome_label": outcome,
        "interpretation_guide": {
            "PRESERVE_UNIDENTIFIED_HELPS": (
                "Keeping z0 in ker(X_q) — either as min-change vs min-norm, or by "
                "rewinding free-z RKL/FKL — retains substantially more global "
                "teacher ranking. Unsupported commitments are a real failure mode."
            ),
            "HELPS_VS_MINNORM_ONLY": (
                "Keeping z0 in ker(X) beats wiping it for score-LS, but rewinding "
                "RKL/FKL does not recover ranking. Weak support for a method."
            ),
            "KILL_SUBSPACE": (
                "Neither min-change vs min-norm nor RKL/FKL rewind improves global "
                "teacher ranking. Kill identifiable-subspace as the next method."
            ),
            "MIXED": "Gaps exist but are not large enough for a keep decision.",
        },
        "novelty_boundary": (
            "Not a method. Not pairwise KD, not ReFIT, not EmbedDistill, not "
            "L2-to-z0 regularization by itself. Only evidence about whether "
            "preserving ker(X_q) matters for global teacher ranking."
        ),
        "reference": {
            "C_fixed_doc": R5_C_FIXED_DOC,
            "C_available_fixed": R5_C_AVAILABLE_FIXED,
            "C_RKL_freez_r6": R6_C_RKL,
            "C_FKL_freez_r6": R6_C_FKL,
        },
    }
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / "r8_identifiable_summary.json"
    path.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    print(f"[r8] wrote {path}", flush=True)
    print(
        f"[r8] K={row256['K']} C_min-change={row256['C_min_change_from_z0']:.3f} "
        f"C_min-norm={row256['C_min_norm_from_zero']:.3f} "
        f"C_RKL={c_rkl:.3f} rewind_RKL={c_rw_rkl:.3f} "
        f"C_FKL={c_fkl:.3f} rewind_FKL={c_rw_fkl:.3f} → {outcome}",
        flush=True,
    )
    return out
