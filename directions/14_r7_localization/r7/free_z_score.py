"""Control 2a: free-z centered score regression (not a method)."""

from __future__ import annotations

import numpy as np
import torch

from opera.r5.oracle import masked_query_truncated
from opera.r6.optimize import fit_free_query
from opera.r7.common import c_pack, topk_idx


def run_free_z_score(
    *,
    T: np.ndarray,
    S0: np.ndarray,
    V0_np: np.ndarray,
    Z0_np: np.ndarray,
    doc_rows,
    gold,
    m_T,
    m_S0,
    k: int,
    tau_s: float,
    tau_t: float,
    device: torch.device,
    seed: int,
) -> dict:
    """Closed-form R5 LS plus unconstrained iterative L_score. Unit-sphere MSE is R6's failed path."""
    M = np.zeros_like(T, dtype=np.float32)
    idx = topk_idx(S0, k)
    rows = np.arange(T.shape[0])[:, None]
    M[rows, idx] = 1.0
    That, meta = masked_query_truncated(T, V0_np, M, rel_tol=1e-4, center_observed=True)
    pack_cf = c_pack(That, T, S0, doc_rows, gold, m_T, m_S0)

    z0 = torch.from_numpy(Z0_np).to(device)
    V0 = torch.from_numpy(V0_np).to(device)
    Tt = torch.from_numpy(np.asarray(T, dtype=np.float32)).to(device)
    idxt = torch.from_numpy(idx).to(device)

    # Unconstrained z (ranking-invariant scale allowed) — matches the R5 family.
    fit_u = fit_free_query(
        z0, V0, Tt, idxt,
        loss_name="centered_mse",
        tau_s=tau_s, tau_t=tau_t,
        lr=0.05, steps=2000, grad_clip=1.0,
        normalize=False, seed=seed,
    )
    pack_u = c_pack(fit_u["S"], T, S0, doc_rows, gold, m_T, m_S0)

    fit_n = fit_free_query(
        z0, V0, Tt, idxt,
        loss_name="centered_mse",
        tau_s=tau_s, tau_t=tau_t,
        lr=0.05, steps=2000, grad_clip=1.0,
        normalize=True, seed=seed,
    )
    pack_n = c_pack(fit_n["S"], T, S0, doc_rows, gold, m_T, m_S0)

    out = {
        "K": int(k),
        "closed_form_obs_centered_LS": {
            "C": pack_cf["C_topk10"]["C_r"],
            "M": pack_cf["metrics"]["topk10_jaccard_vs_T"],
            "r_eff": meta.get("r_eff"),
            "note": "R5 C_available_fixed-doc: free U in col(V0), observed-only centering",
        },
        "iterative_unconstrained": {
            "C": pack_u["C_topk10"]["C_r"],
            "M": pack_u["metrics"]["topk10_jaccard_vs_T"],
            "loss0": fit_u["loss0"],
            "loss1": fit_u["loss1"],
            "steps": fit_u["steps_used"],
            "mean_cos_to_init": fit_u["mean_cos_to_init"],
        },
        "iterative_unit_sphere": {
            "C": pack_n["C_topk10"]["C_r"],
            "M": pack_n["metrics"]["topk10_jaccard_vs_T"],
            "loss0": fit_n["loss0"],
            "loss1": fit_n["loss1"],
            "steps": fit_n["steps_used"],
            "mean_cos_to_init": fit_n["mean_cos_to_init"],
            "note": "R6 path; interpolating on the sphere can wreck global ranking",
        },
    }
    print(
        f"[r7] free-z L_score K={k} closed-form C={out['closed_form_obs_centered_LS']['C']:.3f} "
        f"unconst C={out['iterative_unconstrained']['C']:.3f} "
        f"unit-sphere C={out['iterative_unit_sphere']['C']:.3f}",
        flush=True,
    )
    return out
