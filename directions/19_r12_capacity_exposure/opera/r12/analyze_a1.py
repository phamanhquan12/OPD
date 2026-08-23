"""S×T×D analysis, preregistered contrasts, GO/PARK/KILL. No method."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from opera.r12.a1_config import D_HIGH, D_LOW, SEEDS, STUDENTS, TEACHERS, A1Config, cell_id


def _boot_mean(xs: list[float], rng: np.random.Generator, n=2000) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "std": float("nan"), "n": 0}
    if a.size == 1:
        return {"mean": float(a[0]), "lo": float(a[0]), "hi": float(a[0]), "std": 0.0, "n": 1}
    means = []
    for _ in range(n):
        means.append(float(a[rng.integers(0, a.size, a.size)].mean()))
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "n": int(a.size),
    }


def load_cells(a1: A1Config) -> list[dict]:
    rows = []
    for p in sorted(a1.cells_dir.glob("*/done.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def analyze(a1: A1Config) -> dict:
    a1.ensure_dirs()
    rows = load_cells(a1)
    ladder = {}
    lp = a1.reports / "r12_a1_ladder.json"
    if lp.exists():
        ladder = json.loads(lp.read_text(encoding="utf-8"))
    emp = (ladder.get("empirical_order") or {}).get("order") or list(TEACHERS)
    q = (ladder.get("quality") or {})

    by = defaultdict(list)
    for r in rows:
        by[(r["student_key"], r["teacher_key"], int(r["d_on_requested"]))].append(r)

    rng = np.random.default_rng(13)
    cells = {}
    for (s, t, d), rs in sorted(by.items()):
        deltas = [float(x["delta_ndcg@10"]) for x in rs]
        cells[f"{s}_{t}_{d}"] = {
            "student": s, "teacher": t, "d_on": d,
            "delta_ndcg@10": _boot_mean(deltas, rng),
            "delta_mrr@10": _boot_mean([float(x["delta_mrr@10"]) for x in rs], rng),
            "delta_recall@10": _boot_mean([float(x.get("delta_recall@10", 0)) for x in rs], rng),
            "d_on_unique": _boot_mean([float(x["d_on_unique"]) for x in rs], rng),
            "rho_fit": _boot_mean([float(x["rho_fit"]) for x in rs], rng),
            "nu": _boot_mean([float(x["diag0"]["nu"]) for x in rs], rng),
            "kappa": _boot_mean([float(x["diag0"]["kappa"]) for x in rs], rng),
            "r_perp": _boot_mean([float(x["diag0"]["r_perp"]) for x in rs], rng),
            "B": _boot_mean([float(x["crossings"]["B"]) for x in rs], rng),
            "H": _boot_mean([float(x["crossings"]["H"]) for x in rs], rng),
            "NetCross": _boot_mean([float(x["crossings"]["NetCross"]) for x in rs], rng),
            "seeds": [int(x["seed"]) for x in rs],
            "per_seed_delta": {str(x["seed"]): float(x["delta_ndcg@10"]) for x in rs},
        }

    def mu(s, t, d):
        k = f"{s}_{t}_{d}"
        return cells[k]["delta_ndcg@10"]["mean"] if k in cells else float("nan")

    heat = {}
    for d in (D_LOW, D_HIGH):
        heat[str(d)] = {s: {t: mu(s, t, d) for t in TEACHERS} for s in STUDENTS}

    tstar = {}
    for s in STUDENTS:
        for d in (D_LOW, D_HIGH):
            vals = {t: mu(s, t, d) for t in TEACHERS}
            if all(np.isfinite(v) for v in vals.values()):
                tstar[f"{s}_d{d}"] = max(vals, key=vals.get)

    # Preregistered L6−L4 contrast per student at D=8k (keys, not assumed match)
    contrasts = {}
    for s in STUDENTS:
        per_seed = {}
        for z in SEEDS:
            a = next((x for x in rows if x["student_key"]==s and x["teacher_key"]=="L4"
                      and int(x["d_on_requested"])==D_HIGH and int(x["seed"])==z), None)
            b = next((x for x in rows if x["student_key"]==s and x["teacher_key"]=="L6"
                      and int(x["d_on_requested"])==D_HIGH and int(x["seed"])==z), None)
            if a and b:
                per_seed[str(z)] = float(b["delta_ndcg@10"]) - float(a["delta_ndcg@10"])
        if per_seed:
            contrasts[s] = {
                "L6_minus_L4_d8k": _boot_mean(list(per_seed.values()), rng),
                "per_seed": per_seed,
            }

    sign_rev = False
    if "small" in contrasts and "large" in contrasts:
        sign_rev = (
            contrasts["small"]["L6_minus_L4_d8k"]["mean"] < 0
            and contrasts["large"]["L6_minus_L4_d8k"]["mean"] > 0
        )
    rel_shift = False
    if "small" in contrasts and "large" in contrasts:
        rel_shift = (
            contrasts["large"]["L6_minus_L4_d8k"]["mean"]
            - contrasts["small"]["L6_minus_L4_d8k"]["mean"]
        ) > 0.002
        same_dir = True
        # same direction of (large-small) contrast across seeds if possible
        cs = contrasts["small"]["per_seed"]
        cl = contrasts["large"]["per_seed"]
        diffs = [cl[z] - cs[z] for z in cs if z in cl]
        if diffs:
            same_dir = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        rel_shift = rel_shift and same_dir

    # Stronger teacher worse transfer
    quality_fails = []
    if q:
        ordered = emp
        for s in STUDENTS:
            for d in (D_LOW, D_HIGH):
                for i, ta in enumerate(ordered):
                    for tb in ordered[i + 1:]:
                        qa = q.get(ta, {}).get("ndcg@10", float("nan"))
                        qb = q.get(tb, {}).get("ndcg@10", float("nan"))
                        da, db = mu(s, ta, d), mu(s, tb, d)
                        if qb > qa + 0.005 and np.isfinite(da) and np.isfinite(db) and db < da - 0.002:
                            quality_fails.append({
                                "student": s, "d_on": d, "t_weak": ta, "t_strong": tb,
                                "q_weak": qa, "q_strong": qb, "delta_weak": da, "delta_strong": db,
                            })

    exposure = {}
    e_vals = []
    for s in STUDENTS:
        for t in TEACHERS:
            e = mu(s, t, D_HIGH) - mu(s, t, D_LOW)
            exposure[f"{s}_{t}"] = e
            if np.isfinite(e):
                e_vals.append(e)
    e_spread = float(np.std(e_vals)) if len(e_vals) >= 2 else 0.0
    e_mean = float(np.mean(e_vals)) if e_vals else 0.0
    exposure_nonuniform = e_spread > 0.25 * (abs(e_mean) + 0.004)

    monotone = True
    if q and emp:
        for s in STUDENTS:
            for d in (D_HIGH,):
                seq = [mu(s, t, d) for t in emp]
                if any(not np.isfinite(x) for x in seq):
                    monotone = False
                    break
                if not all(seq[i] <= seq[i + 1] + 0.002 for i in range(len(seq) - 1)):
                    monotone = False

    n_expected = len(STUDENTS) * len(TEACHERS) * 2 * len(SEEDS)
    complete = len(rows) >= n_expected

    q_ordered = bool((ladder.get("gate") or {}).get("q_ordered"))
    interaction = bool(rel_shift or sign_rev)
    noisy = False
    if "small" in contrasts and "large" in contrasts:
        lo_s = contrasts["small"]["L6_minus_L4_d8k"]["lo"]
        hi_s = contrasts["small"]["L6_minus_L4_d8k"]["hi"]
        lo_l = contrasts["large"]["L6_minus_L4_d8k"]["lo"]
        hi_l = contrasts["large"]["L6_minus_L4_d8k"]["hi"]
        # overlap of CIs around zero or each other
        noisy = (lo_s * hi_s < 0) or (lo_l * hi_l < 0)

    go = bool(complete and q_ordered and interaction and len(quality_fails) > 0 and exposure_nonuniform)
    kill = bool(complete and q_ordered and monotone and (not interaction) and (not exposure_nonuniform))
    park = bool(complete and interaction and noisy and not go and not kill)

    rhos = [float(x["rho_fit"]) for x in rows]
    deltas = [float(x["delta_ndcg@10"]) for x in rows]
    pipeline_unproven = bool(
        complete and rhos and deltas
        and max(rhos) < 0.02
        and max(deltas) < 0.0
    )

    if not complete:
        label = "INCOMPLETE_R12_A1"
        reason = f"{len(rows)}/{n_expected} cells. Do not call GO/KILL."
    elif go:
        label = "GO_R12_A1"
        reason = (
            "Teacher quality is ordered, S×T relative advantage changes with student, "
            "a stronger teacher transferred less for at least one student, and exposure "
            "gains are non-uniform. Still no method. Next is A2 external validation, not CE-OPD."
        )
    elif park:
        label = "PARK_R12_A1"
        reason = (
            "S×T is visible but seed CIs overlap. Rerun only small×{L4,L6} and "
            "large×{L4,L6} at D=8k with 7–10 seeds. Do not rerun all 18 cells."
        )
    elif kill:
        label = "KILL_R12"
        reason = (
            "After calibration and equal compute, stronger teachers transfer at least "
            "as well for every student and 8k−2k is a uniform offset. A0 matched peak "
            "does not survive real OPD. Do not invent CE-OPD."
        )
    else:
        label = "KILL_R12"
        reason = (
            "A1 did not establish a reproducible S×T×D interaction under the "
            "preregistered GO rule. Do not modify the objective to rescue it."
        )
        if not q_ordered:
            reason = "Teacher quality was not ordered on TREC. Do not interpret the grid as a capacity ladder."
            label = "KILL_R12"

    # Upstream of GO/PARK/KILL: OPD must actually fit a teacher. ρ≈0 and
    # uniformly negative ΔnDCG means the 54 cells do not test CE-OPD.
    if pipeline_unproven:
        label = "A1_PIPELINE_AUDIT"
        reason = (
            "Every cell has negative ΔnDCG@10 and ρ_fit≈0: training damages "
            "retrieval while barely imitating any teacher. Do not call GO, "
            "PARK, or KILL_R12. Do not start A2. Freeze the grid and run "
            "OVERFIT_ONE_SLATE, NOOP_CONTROL, TOWER_AUDIT, ONE_CELL_STABILITY."
        )

    payload = {
        "label": label,
        "reason": reason,
        "n_cells": len(rows),
        "n_expected": n_expected,
        "empirical_teacher_order": emp,
        "teacher_quality": q,
        "heatmaps": heat,
        "tstar": tstar,
        "contrasts_L6_minus_L4": contrasts,
        "sign_reversal_small_large": sign_rev,
        "relative_advantage_shifts": rel_shift,
        "quality_fails": quality_fails,
        "exposure_gain": exposure,
        "exposure_spread": e_spread,
        "exposure_nonuniform": exposure_nonuniform,
        "monotone_in_teacher": monotone,
        "pipeline_unproven": pipeline_unproven,
        "cells": cells,
        "no_method": True,
        "do_not": [
            "teacher router", "projected KD", "RankNet", "MC dropout",
            "per-edge filter", "capacity-matched L2/L4/L6 story",
            "A2", "KILL_R12 from an unproven OPD pipeline",
        ],
    }
    out = a1.reports / "r12_a1_summary.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_wrap(a1, payload)
    print(json.dumps({"label": label, "out": str(out), "reason": reason}, indent=2), flush=True)
    return payload


def _write_wrap(a1: A1Config, payload: dict) -> None:
    lines = [
        f"R12-A1 DONE  label={payload['label']}",
        "object: ΔM = f(S,T,D_on) on endogenous Top-32; is there an S×T interaction?",
        "vanilla reverse-KL only; equal compute 2k replay vs 8k unique; τ_T entropy-matched",
        "do not call L2/L4/L6 matched capacities",
        "if label=A1_PIPELINE_AUDIT: not GO, not KILL, no A2, freeze grid, audit pipeline",
        "",
        payload["reason"],
        "",
        f"empirical teacher order: {payload['empirical_teacher_order']}",
        f"T*: {json.dumps(payload['tstar'])}",
        f"sign reversal small/large L6-L4: {payload['sign_reversal_small_large']}",
        f"cells {payload['n_cells']}/{payload['n_expected']}",
        "",
        "Do not: router, projected KD, RankNet, critic, CE-OPD method.",
        "A2 (m3 + second corpus) only after GO_R12_A1.",
        "",
    ]
    for p in (
        a1.reports / "_r12_a1_wrap.txt",
        Path(r"D:\OPD\colab_logs\_r12_a1_wrap.txt"),
        Path("/mnt/d/OPD/colab_logs/_r12_a1_wrap.txt"),
    ):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(lines), encoding="utf-8")
        except OSError:
            continue
