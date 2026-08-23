"""R14-A0 gate: is there measurable temporal forgetting of teacher corrections?"""

from __future__ import annotations

import json

import numpy as np

from opera.r13.metrics import json_clean
from opera.r14.config import (
    A0_HYPOTHESIS,
    A0_SEEDS,
    FHAT_MEDIAN_GO,
    FHAT_MEDIAN_KILL,
    FIT_RHO_MIN,
    R14Config,
    RCORR_KILL_MIN,
    cell_id,
)


def load_cell(cfg: R14Config, seed: int) -> dict | None:
    p = cfg.cells_dir / cell_id(seed) / "done.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _finite(xs) -> np.ndarray:
    return np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=np.float64)


def decide(cells: list[dict]) -> dict:
    fhats, gains, rhos = [], [], []
    rcorr_last = []
    per_seed = []
    for c in cells:
        d = c.get("derived") or {}
        f = _finite(d.get("Fhat") or [])
        g = _finite(d.get("G") or [])
        rho = float(c.get("rho_local_frac") or 0.0)
        rhos.append(rho)
        fhats.extend(f.tolist())
        gains.extend(g.tolist())
        lags = d.get("Rcorr_by_lag") or {}
        last = None
        if lags:
            last = lags[max(lags, key=int)]
        if last is not None and np.isfinite(last):
            rcorr_last.append(float(last))
        per_seed.append({
            "seed": c.get("seed"),
            "median_Fhat": d.get("median_Fhat"),
            "mean_G": d.get("mean_G"),
            "rho_local_frac": rho,
            "Rcorr_by_lag": lags,
        })
    f = _finite(fhats)
    g = _finite(gains)
    med_f = float(np.median(f)) if f.size else float("nan")
    mean_g = float(np.mean(g)) if g.size else float("nan")
    mean_rho = float(np.mean(rhos)) if rhos else float("nan")
    mean_rlast = float(np.mean(rcorr_last)) if rcorr_last else float("nan")
    n_fit = sum(1 for c in per_seed if (c.get("mean_G") or 0) > 0 and (c.get("rho_local_frac") or 0) >= FIT_RHO_MIN)
    n_forget = sum(
        1 for c in per_seed
        if c.get("median_Fhat") is not None and np.isfinite(c["median_Fhat"]) and c["median_Fhat"] >= FHAT_MEDIAN_GO
    )
    reasons = {
        "median_Fhat": med_f,
        "mean_G": mean_g,
        "mean_rho_local_frac": mean_rho,
        "mean_Rcorr_last_lag": mean_rlast,
        "n_seeds_fitted": n_fit,
        "n_seeds_Fhat_ge_GO": n_forget,
        "n_seeds": len(cells),
        "per_seed": per_seed,
        "thresholds": {
            "FHAT_MEDIAN_GO": FHAT_MEDIAN_GO,
            "FHAT_MEDIAN_KILL": FHAT_MEDIAN_KILL,
            "RCORR_KILL_MIN": RCORR_KILL_MIN,
            "FIT_RHO_MIN": FIT_RHO_MIN,
        },
    }
    fitted = n_fit >= max(2, len(cells) - 1) and mean_g > 0
    if (not fitted) or (not np.isfinite(med_f)):
        return {"decision": "PARK_R14_A0", "why": "current banks not cleanly fitted or F-hat undefined", **reasons}
    # Negative / near-zero F-hat: later OPD does not undo previous KL gains.
    # Replay is not motivated. Residual pair flips without Δt decay are not the
    # 0.91→0.55 correction-collapse curve that would unlock the method.
    if med_f <= FHAT_MEDIAN_KILL:
        return {
            "decision": "KILL_R14",
            "why": "no temporal KL forgetting; later stages keep lowering KL on earlier banks; do not implement replay",
            **reasons,
        }
    if med_f >= FHAT_MEDIAN_GO and n_forget >= 2 and fitted:
        return {
            "decision": "GO_R14_A0",
            "why": "current banks fit; earlier banks lose ≥20% of KL gain; unlock cheap near-policy replay",
            **reasons,
        }
    return {
        "decision": "PARK_R14_A0",
        "why": "forgetting present or mixed but below the 0.20 median F-hat bar / seed support",
        **reasons,
    }


def analyze_a0(cfg: R14Config) -> dict:
    cfg.ensure_dirs()
    cells, missing = [], []
    for z in A0_SEEDS:
        c = load_cell(cfg, z)
        if c is None:
            missing.append(cell_id(z))
        else:
            cells.append(c)
    gate = decide(cells) if cells else {"decision": "PARK_R14_A0", "why": "no cells", "missing": missing}
    out = {
        "hypothesis": A0_HYPOTHESIS,
        "missing": missing,
        "gate": gate,
        "n_cells": len(cells),
        "kl_matrices": [{"seed": c["seed"], "kl": c.get("kl"), "A": c.get("A")} for c in cells],
    }
    path = cfg.reports / "r14_a0_summary.json"
    path.write_text(json.dumps(json_clean(out), indent=2), encoding="utf-8")
    print(json.dumps(json_clean({"gate": gate, "missing": missing}), indent=2), flush=True)
    print(f"[r14-a0] wrote {path}", flush=True)
    return out
