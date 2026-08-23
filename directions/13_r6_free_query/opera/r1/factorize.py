"""Optimistic free dual-encoder oracle via truncated SVD of row-centered teacher scores.

This is a diagnostic oracle (every query/doc embedding free), NOT a method.
Prior art (Yadav CUR/CE factorization) already uses CE matrix factorization for
retrieval; we only measure how much teacher ranking quality survives rank-r.
"""

from __future__ import annotations

import numpy as np


def row_center(T: np.ndarray) -> np.ndarray:
    return T - T.mean(axis=1, keepdims=True)


def factorized_oracle(T: np.ndarray, r: int) -> tuple[np.ndarray, dict]:
    """T_r* = best rank-r approx of row-centered T in Frobenius norm (truncated SVD)."""
    Tc = row_center(T.astype(np.float64))
    # economy SVD
    u, s, vt = np.linalg.svd(Tc, full_matrices=False)
    r_eff = min(r, s.shape[0])
    Tr = (u[:, :r_eff] * s[:r_eff]) @ vt[:r_eff, :]
    energy = float((s[:r_eff] ** 2).sum() / (s ** 2).sum()) if s.size else float("nan")
    fro_rel = float(np.linalg.norm(Tc - Tr) / (np.linalg.norm(Tc) + 1e-12))
    meta = {
        "r_requested": r,
        "r_used": int(r_eff),
        "spectral_energy_top_r": energy,
        "frobenius_rel_error": fro_rel,
        "singular_values_head": s[: min(16, len(s))].tolist(),
        "claim_boundary": (
            "Free dual-encoder oracle only. Does not imply a neural dual encoder "
            "can amortize these factors. Not proposed as a distillation algorithm."
        ),
    }
    return Tr.astype(np.float32), meta
