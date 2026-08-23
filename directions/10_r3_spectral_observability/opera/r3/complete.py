"""SoftImpute with optional random init (restart stability; not a method)."""

from __future__ import annotations

import numpy as np

from opera.r1.factorize import row_center


def masked_rank_softimpute(
    T: np.ndarray,
    M: np.ndarray,
    r: int,
    *,
    n_iters: int = 25,
    init: str = "zero",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    Tc = row_center(T.astype(np.float64))
    n, m = Tc.shape
    r_eff = int(min(r, n, m))
    Mb = M.astype(bool)
    n_obs = int(Mb.sum())
    if n_obs == 0:
        raise ValueError("empty observation mask")

    if init == "zero":
        X = np.zeros_like(Tc)
    elif init == "random":
        if rng is None:
            rng = np.random.default_rng(0)
        scale = float(np.std(Tc[Mb]) + 1e-6)
        X = rng.normal(0.0, 0.1 * scale, size=Tc.shape)
    else:
        raise ValueError(init)

    obs_mse_hist: list[float] = []
    for _ in range(int(n_iters)):
        Z = X.copy()
        Z[Mb] = Tc[Mb]
        u, sv, vt = np.linalg.svd(Z, full_matrices=False)
        X = (u[:, :r_eff] * sv[:r_eff]) @ vt[:r_eff, :]
        resid = Tc[Mb] - X[Mb]
        obs_mse_hist.append(float(np.mean(resid * resid)))

    return X.astype(np.float32), {
        "r_used": int(r_eff),
        "init": init,
        "n_iters": int(n_iters),
        "n_obs": n_obs,
        "obs_mse_final": obs_mse_hist[-1] if obs_mse_hist else float("nan"),
        "solver": "softimpute_svd_projection",
        "claim_boundary": (
            "Diagnostic completion only. Not a distillation algorithm. "
            "High-rank reconstructions are underdetermined; use restarts."
        ),
    }
