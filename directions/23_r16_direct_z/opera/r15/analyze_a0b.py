"""R15-A0b gate: does teacher query geometry generalize beyond its probes?"""

from __future__ import annotations

import json

import numpy as np

from opera.r13.metrics import json_clean
from opera.r15.config import (
    A0B_HYPOTHESIS,
    METHOD_LONG,
    NN_PRIMARY_K,
    RHO_CROSSPROBE_MIN,
    RT_MEAN_MAX,
    RT_STD_MIN,
    R15Config,
)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def decide_a0b(raw: dict) -> dict:
    ra = raw.get("R_A") or {}
    std_a = _f(ra.get("std"))
    mean_a = _f(ra.get("mean"))
    null = raw.get("R_A_null") or {}
    std_null = _f(null.get("std"))
    rho = _f(raw.get("rho_crossprobe"))
    nn = (raw.get("nn_overlap") or {}).get(str(NN_PRIMARY_K)) or {}
    nn_ok = bool(nn.get("beats_p95"))
    gboot = raw.get("g_decile_boot") or {}
    g_ok = bool(gboot.get("excludes_zero"))
    delta = _f((raw.get("g_decile") or {}).get("delta"))

    q1_ok = std_a >= RT_STD_MIN and mean_a <= RT_MEAN_MAX and (
        not np.isfinite(std_null) or std_a > std_null
    )
    q2a_ok = rho >= RHO_CROSSPROBE_MIN
    q2a_dead = np.isfinite(rho) and rho < RHO_CROSSPROBE_MIN
    q2b_ok = g_ok and np.isfinite(delta) and delta > 0
    q2b_dead = (not g_ok) or (np.isfinite(delta) and delta <= 0)

    go = q1_ok and q2a_ok and nn_ok and q2b_ok
    kill = q2a_dead or q2b_dead
    if go:
        fork = "GO_R15_A0b"
    elif kill:
        fork = "KILL_R15_FINAL"
    else:
        fork = "PARK_R15_A0b"

    reasons = []
    if not q1_ok:
        reasons.append("R^A is not structured beyond shuffle (Q1)")
    if q2a_dead:
        reasons.append(f"ρ(R^A,R^B)={rho:.3f} < {RHO_CROSSPROBE_MIN} (geometry is probe-specific)")
    elif not q2a_ok:
        reasons.append("cross-probe Spearman missing")
    if not nn_ok:
        reasons.append(f"NNOverlap@{NN_PRIMARY_K} does not beat shuffle p95")
    if q2b_dead:
        reasons.append("high-R^A pairs do not have greater local-KL gradient alignment")
    if go:
        reasons.append("functional teacher geometry is stable across probes and related to student updates")

    return {
        "fork": fork,
        "hypothesis": A0B_HYPOTHESIS,
        "method_long": METHOD_LONG,
        "a0_remains": "KILL_R15_A0",
        "q1_ok": bool(q1_ok),
        "q2a_ok": bool(q2a_ok),
        "nn_ok": bool(nn_ok),
        "q2b_ok": bool(q2b_ok),
        "metrics": {
            "R_A_std": std_a,
            "R_A_mean": mean_a,
            "R_A_null_std": std_null,
            "rho_crossprobe": rho,
            "rho_boot": raw.get("rho_crossprobe_boot"),
            "nn": nn,
            "g_decile": raw.get("g_decile"),
            "g_decile_boot": gboot,
            "rho_RA_G": raw.get("rho_RA_G"),
        },
        "thresholds": {
            "RT_STD_MIN": RT_STD_MIN,
            "RHO_CROSSPROBE_MIN": RHO_CROSSPROBE_MIN,
            "NN_PRIMARY_K": NN_PRIMARY_K,
            "g_test": "E[G|top decile] > E[G|bottom decile], query-bootstrap 95% CI excludes 0",
        },
        "reasons": reasons,
        "b1": "locked until GO_R15_A0b. Do not implement CKA alignment yet.",
    }


def analyze_a0b(cfg: R15Config) -> dict:
    path = cfg.reports / "r15_a0b.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    gate = decide_a0b(raw)
    (cfg.reports / "r15_a0b_summary.json").write_text(
        json.dumps(json_clean(gate), indent=2), encoding="utf-8",
    )
    print(json.dumps(json_clean(gate), indent=2), flush=True)
    return gate
