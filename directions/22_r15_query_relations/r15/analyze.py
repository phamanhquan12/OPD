"""R15-A0 gate: is there unused teacher-induced query geometry?"""

from __future__ import annotations

import json

import numpy as np

from opera.r13.metrics import json_clean
from opera.r15.config import (
    A0_HYPOTHESIS,
    CKA_POST_KILL,
    CKA_POST_MAX,
    CKA_PRE_KILL,
    G_REL_KILL,
    G_REL_MAX,
    KL_DROP_MIN,
    METHOD_LONG,
    RT_MEAN_KILL,
    RT_MEAN_MAX,
    RT_STD_KILL,
    RT_STD_MIN,
    SPEARMAN_KILL,
    SPEARMAN_MIN,
    R15Config,
)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def decide(raw: dict) -> dict:
    rt = raw.get("R_T") or {}
    std_rt = _f(rt.get("std"))
    mean_rt = _f(rt.get("mean"))
    rho_local = _f(raw.get("spearman_local_jaccard"))
    rho_probe = _f(raw.get("spearman_probe_jaccard"))
    cka_pre = _f(raw.get("cka_pre"))
    cka_post = _f(raw.get("cka_post_mean"))
    g_rel = _f(raw.get("g_rel_mean"))
    kl_pre = _f(raw.get("kl_pre"))
    kl_post = _f(raw.get("kl_post_mean"))
    n_post = sum(1 for p in (raw.get("post") or []) if p.get("present"))

    structure_ok = std_rt >= RT_STD_MIN and mean_rt <= RT_MEAN_MAX
    structure_dead = std_rt < RT_STD_KILL or mean_rt > RT_MEAN_KILL

    if np.isfinite(rho_local):
        meaning_ok = rho_local >= SPEARMAN_MIN
        meaning_dead = rho_local < SPEARMAN_KILL
    else:
        meaning_ok = rho_probe >= SPEARMAN_MIN
        meaning_dead = (not np.isfinite(rho_probe)) or rho_probe < SPEARMAN_KILL

    has_post = n_post > 0 and np.isfinite(cka_post)
    kl_ok = has_post and np.isfinite(kl_pre) and np.isfinite(kl_post) and (kl_pre - kl_post) >= KL_DROP_MIN
    gap_ok = (
        has_post
        and cka_pre < CKA_PRE_KILL
        and cka_post < CKA_POST_MAX
        and g_rel < G_REL_MAX
    )
    gap_dead = has_post and (
        cka_pre >= CKA_PRE_KILL
        or cka_post >= CKA_POST_KILL
        or g_rel >= G_REL_KILL
    )

    reasons = []
    if structure_dead:
        reasons.append("R^T off-diagonal is nearly constant (no teacher query geometry)")
    elif not structure_ok:
        reasons.append("R^T structure is weak (below GO, above KILL)")
    if meaning_dead:
        reasons.append("R^T does not track teacher-preferred document overlap")
    elif not meaning_ok:
        reasons.append("R^T vs doc-overlap Spearman is below GO")
    if has_post and not kl_ok:
        reasons.append("Top-32 OPD did not drop local KL on this diagnostic set")
    if gap_dead:
        reasons.append("row-wise OPD already aligns CKA(Z_Q, T̃); no aux relation loss")
    elif has_post and not gap_ok:
        reasons.append("CKA gap is inconclusive")
    if not has_post:
        reasons.append("missing R13 Top-32 student checkpoint; cannot test Q3")

    go = structure_ok and meaning_ok and has_post and kl_ok and gap_ok
    kill = structure_dead or meaning_dead or gap_dead
    if go:
        fork = "GO_R15_A0"
    elif kill:
        fork = "KILL_R15_A0"
    else:
        fork = "PARK_R15_A0"

    return {
        "fork": fork,
        "hypothesis": A0_HYPOTHESIS,
        "method_long": METHOD_LONG,
        "structure_ok": bool(structure_ok),
        "structure_dead": bool(structure_dead),
        "meaning_ok": bool(meaning_ok),
        "meaning_dead": bool(meaning_dead),
        "gap_ok": bool(gap_ok),
        "gap_dead": bool(gap_dead),
        "kl_ok": bool(kl_ok),
        "n_post_students": int(n_post),
        "metrics": {
            "R_T_mean": mean_rt,
            "R_T_std": std_rt,
            "spearman_local": rho_local,
            "spearman_probe": rho_probe,
            "cka_pre": cka_pre,
            "cka_post": cka_post,
            "g_rel": g_rel,
            "kl_pre": kl_pre,
            "kl_post": kl_post,
        },
        "thresholds": {
            "RT_STD_MIN": RT_STD_MIN,
            "RT_STD_KILL": RT_STD_KILL,
            "RT_MEAN_MAX": RT_MEAN_MAX,
            "RT_MEAN_KILL": RT_MEAN_KILL,
            "SPEARMAN_MIN": SPEARMAN_MIN,
            "SPEARMAN_KILL": SPEARMAN_KILL,
            "CKA_PRE_KILL": CKA_PRE_KILL,
            "CKA_POST_MAX": CKA_POST_MAX,
            "CKA_POST_KILL": CKA_POST_KILL,
            "G_REL_MAX": G_REL_MAX,
            "G_REL_KILL": G_REL_KILL,
            "KL_DROP_MIN": KL_DROP_MIN,
        },
        "reasons": reasons,
        "b1": "locked until GO_R15_A0. Four arms × 3 seeds. No Qwen.",
    }


def analyze_a0(cfg: R15Config) -> dict:
    path = cfg.reports / "r15_a0.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    gate = decide(raw)
    (cfg.reports / "r15_a0_summary.json").write_text(
        json.dumps(json_clean(gate), indent=2), encoding="utf-8",
    )
    print(json.dumps(json_clean(gate), indent=2), flush=True)
    return gate
