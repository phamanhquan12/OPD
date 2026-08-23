"""R16-A0 gates. Direct-z ceiling vs frozen and vs trained Top32 OPD."""

from __future__ import annotations

import json

import numpy as np

from opera.r13.analyze_b1 import paired_bootstrap_ci
from opera.r13.metrics import json_clean
from opera.r16.config import (
    A0_HYPOTHESIS,
    DELTA_FROZEN_MIN,
    DELTA_OPD_MIN,
    KL_DEAD_DROP,
    KL_FIT_DROP,
    METHOD_LONG,
    R16Config,
)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def classify_case(kl_drop: float, d_ndcg: float) -> str:
    """A: KL fits and nDCG rises. B: KL fits, retrieval flat. C: cannot fit KL."""
    if not np.isfinite(kl_drop) or kl_drop < KL_DEAD_DROP:
        return "C"
    kl_ok = kl_drop >= KL_FIT_DROP
    ndcg_ok = np.isfinite(d_ndcg) and d_ndcg >= DELTA_FROZEN_MIN
    if kl_ok and ndcg_ok:
        return "A"
    if kl_ok:
        return "B"
    return "A" if ndcg_ok else "B"


def decide(raw: dict) -> dict:
    m = raw.get("marco") or {}
    d_frozen = _f(m.get("delta_zstar_vs_frozen"))
    d_opd = _f(m.get("delta_zstar_vs_opd"))
    kl0 = _f(m.get("kl0"))
    kl1 = _f(m.get("kl_star"))
    kl_drop = (kl0 - kl1) if np.isfinite(kl0) and np.isfinite(kl1) else float("nan")
    boot_f = m.get("boot_zstar_minus_frozen") or {}
    boot_o = m.get("boot_zstar_minus_opd") or {}
    frozen_real = boot_f.get("ci95_lo") is not None and _f(boot_f.get("ci95_lo")) > 0
    opd_real = boot_o.get("ci95_lo") is not None and _f(boot_o.get("ci95_lo")) > 0
    case = classify_case(kl_drop, d_frozen)
    go = (
        d_frozen >= DELTA_FROZEN_MIN
        and d_opd >= DELTA_OPD_MIN
        and frozen_real
        and opd_real
    )
    kill = d_frozen < DELTA_FROZEN_MIN
    if go:
        fork = "GO_R16_AMORTIZATION"
    elif kill:
        fork = "KILL_LOCAL_TOP32_PROGRAM"
    else:
        fork = "PARK_R16_A0"

    reasons = []
    if case == "A":
        reasons.append("Case A: KL falls and nDCG rises enough to suggest unused teacher signal")
    elif case == "B":
        reasons.append("Case B: KL fits local Top-32 but full-corpus nDCG stays near trained OPD")
    else:
        reasons.append("Case C: direct-z cannot meaningfully fit MiniLM on frozen document geometry")
    if go:
        reasons.append("amortization/optimization is the next method target; do not claim TOUR-like novelty")
    if kill:
        reasons.append("not enough unused Top-32 signal to justify another encoder-training method on this pair")

    return {
        "fork": fork,
        "case": case,
        "hypothesis": A0_HYPOTHESIS,
        "method_long": METHOD_LONG,
        "r15": "KILL_R15_FINAL remains. Relation idea closed.",
        "delta_frozen": d_frozen,
        "delta_opd": d_opd,
        "kl0": kl0,
        "kl_star": kl1,
        "kl_drop": kl_drop,
        "boot_vs_frozen": boot_f,
        "boot_vs_opd": boot_o,
        "thresholds": {
            "DELTA_FROZEN_MIN": DELTA_FROZEN_MIN,
            "DELTA_OPD_MIN": DELTA_OPD_MIN,
            "KL_FIT_DROP": KL_FIT_DROP,
            "KL_DEAD_DROP": KL_DEAD_DROP,
        },
        "reasons": reasons,
        "aqr": "locked until GO_R16_AMORTIZATION. Not implemented.",
    }


def analyze_a0(cfg: R16Config) -> dict:
    path = cfg.reports / "r16_a0.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    gate = decide(raw)
    (cfg.reports / "r16_a0_summary.json").write_text(
        json.dumps(json_clean(gate), indent=2), encoding="utf-8",
    )
    print(json.dumps(json_clean(gate), indent=2), flush=True)
    return gate
