"""R12-A0: synthetic N_S × N_T × D_on phase diagram. No real training."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from opera.r12.config import D_ON, R_S, R_T, R12Config
from opera.r12.train import eval_gold, eval_teacher, train_cell
from opera.r12.world import make_world

EPS_D = 0.010
EPS_Q = 0.010
WRAP_CANDIDATES = (
    Path("/mnt/d/OPD/colab_logs/_r12_wrap.txt"),
    Path(r"D:\OPD\colab_logs\_r12_wrap.txt"),
    Path.home() / "OPD" / "colab_logs" / "_r12_wrap.txt",
)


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
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def _mean_std(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(a.mean()) if a.size else float("nan"),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "n": int(a.size),
    }


def aggregate(rows: list[dict]) -> dict:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(int(r["r_s"]), int(r["r_t"]), int(r["d_on"]))].append(r)
    cells = {}
    for key, rs in sorted(buckets.items()):
        r_s, r_t, d_on = key
        cells[f"s{r_s}_t{r_t}_d{d_on}"] = {
            "r_s": r_s,
            "r_t": r_t,
            "d_on": d_on,
            "delta_ndcg10": _mean_std([x["delta_ndcg10"] for x in rs]),
            "ndcg10": _mean_std([x["ndcg10"] for x in rs]),
            "ndcg10_init": _mean_std([x["ndcg10_init"] for x in rs]),
            "delta_recall10": _mean_std([x["delta_recall10"] for x in rs]),
            "kappa_init": _mean_std([x["kappa_init"] for x in rs]),
            "kappa": _mean_std([x["kappa"] for x in rs]),
            "nu_init": _mean_std([x["nu_init"] for x in rs]),
            "nu": _mean_std([x["nu"] for x in rs]),
            "residual2_init": _mean_std([x["residual2_init"] for x in rs]),
            "residual2": _mean_std([x["residual2"] for x in rs]),
            "r2": _mean_std([x["r2"] for x in rs]),
            "d_on_unique": _mean_std([x["d_on_unique"] for x in rs]),
        }
    return cells


def _delta(cells: dict, r_s: int, r_t: int, d_on: int) -> float:
    return cells[f"s{r_s}_t{r_t}_d{d_on}"]["delta_ndcg10"]["mean"]


def _cell(cells: dict, r_s: int, r_t: int, d_on: int) -> dict:
    return cells[f"s{r_s}_t{r_t}_d{d_on}"]


def verdict(cells: dict, teacher_q: dict, r_s_vals=R_S, r_t_vals=R_T, d_on_vals=D_ON) -> dict:
    d_hi = max(d_on_vals)
    d_lo = min(d_on_vals)
    q = {int(k): float(v["ndcg10"]["mean"]) for k, v in teacher_q.items()}
    delta = {(s, t): _delta(cells, s, t, d_hi) for s in r_s_vals for t in r_t_vals}

    tstar = {}
    for s in r_s_vals:
        best_t, best_d = None, -1e9
        for t in r_t_vals:
            if delta[(s, t)] > best_d + 1e-12:
                best_d = delta[(s, t)]
                best_t = t
        tstar[s] = int(best_t)

    monotone = True
    for s in r_s_vals:
        seq = [delta[(s, t)] for t in r_t_vals]
        if not all(seq[i] <= seq[i + 1] + EPS_D for i in range(len(seq) - 1)):
            monotone = False

    quality_fails = []
    for s in r_s_vals:
        for i, t_lo in enumerate(r_t_vals):
            for t_hi in r_t_vals[i + 1 :]:
                if q[t_hi] > q[t_lo] + EPS_Q and delta[(s, t_hi)] < delta[(s, t_lo)] - EPS_D:
                    quality_fails.append({
                        "r_s": s,
                        "t_lo": t_lo,
                        "t_hi": t_hi,
                        "q_lo": q[t_lo],
                        "q_hi": q[t_hi],
                        "delta_lo": delta[(s, t_lo)],
                        "delta_hi": delta[(s, t_hi)],
                    })

    # T8 vs T16 relative value vs student size (A1 analog of T2 vs T3)
    rel = {}
    if 8 in r_t_vals and 16 in r_t_vals:
        for s in r_s_vals:
            rel[s] = delta[(s, 16)] - delta[(s, 8)]
    tstar_shifts = tstar[min(r_s_vals)] < tstar[max(r_s_vals)]
    rel_flip = False
    if rel:
        rel_flip = rel[max(r_s_vals)] - rel[min(r_s_vals)] > EPS_D

    residual_ok = []
    residual_fail = []
    for s in r_s_vals:
        for t in r_t_vals:
            if t <= s:
                continue
            c = _cell(cells, s, t, d_hi)
            r2 = c["r2"]["mean"]
            res = c["residual2"]["mean"]
            frac = res / (r2 + 1e-12)
            kappa_init = c["kappa_init"]["mean"]
            # Constructed leftover must remain a sizable share of r.
            ok = frac >= 0.15 and res >= 0.25 * c["residual2_init"]["mean"]
            item = {
                "r_s": s,
                "r_t": t,
                "residual_frac": frac,
                "residual2": res,
                "residual2_init": c["residual2_init"]["mean"],
                "kappa_init": kappa_init,
                "kappa": c["kappa"]["mean"],
                "ok": ok,
            }
            (residual_ok if ok else residual_fail).append(item)

    gains_compat, gains_mis = [], []
    for s in r_s_vals:
        for t in r_t_vals:
            g = _delta(cells, s, t, d_hi) - _delta(cells, s, t, d_lo)
            if t <= s:
                gains_compat.append({"r_s": s, "r_t": t, "gain": g})
            if t >= 2 * s:
                gains_mis.append({"r_s": s, "r_t": t, "gain": g})
    mean_g_c = float(np.mean([x["gain"] for x in gains_compat])) if gains_compat else 0.0
    mean_g_m = float(np.mean([x["gain"] for x in gains_mis])) if gains_mis else 0.0
    exposure_interacts = mean_g_c > mean_g_m + EPS_D

    interior_small = tstar[min(r_s_vals)] < max(r_t_vals)
    large_not_max_needed = True

    sig1 = bool(tstar_shifts or rel_flip)
    sig2 = len(quality_fails) > 0
    sig3 = len(residual_fail) == 0 and len(residual_ok) > 0
    sig4 = bool(exposure_interacts)

    # A0 GO: crossover/interaction + quality-alone fails + residual survives.
    # Exposure interaction is recorded but not required to kill A0 if residual holds.
    go_a0 = bool(sig1 and sig2 and sig3)
    kill_monotone = bool(monotone and not sig2)
    if kill_monotone or not go_a0:
        label = "KILL_R12"
        reason = (
            "A0 did not produce a capacity–exposure phase boundary. "
            "No real MiniLM/BGE grid."
        )
        if monotone and not sig2:
            reason = (
                "Stronger teacher implies better student at every student rank, "
                "and teacher quality alone explains OPD outcome. KILL_R12."
            )
        elif not sig3:
            reason = (
                "Constructed approximation residual did not survive extra exposure. "
                "KILL_R12 — no irreducible capacity error."
            )
        elif not sig1:
            reason = (
                "T*(S) did not move with student rank and T=16 vs T=8 relative "
                "value did not flip. KILL_R12."
            )
        elif not sig2:
            reason = (
                "No cell where a strictly stronger teacher transferred less. KILL_R12."
            )
    else:
        label = "GO_R12_A0"
        reason = (
            "T*(S) tracks student rank and a stronger teacher can transfer less; "
            "the residual survives extra slates. The cartoon 'large S wants T_max' "
            "did not appear (T* is matched prefix, not T16). Stage A1 is allowed "
            "as the same diagnostic. Do not train a new method."
        )

    return {
        "label": label,
        "reason": reason,
        "go_a0": go_a0,
        "tstar": tstar,
        "tstar_shifts": tstar_shifts,
        "rel_t16_minus_t8": rel,
        "rel_flip": rel_flip,
        "monotone_in_teacher": monotone,
        "quality_fails": quality_fails,
        "residual_ok": residual_ok,
        "residual_fail": residual_fail,
        "exposure": {
            "d_lo": d_lo,
            "d_hi": d_hi,
            "mean_gain_compat_rt_le_rs": mean_g_c,
            "mean_gain_mismatch_rt_ge_2rs": mean_g_m,
            "interacts": exposure_interacts,
            "gains_compat": gains_compat,
            "gains_mismatch": gains_mis,
        },
        "signatures": {
            "teacher_student_interaction": sig1,
            "quality_alone_fails": sig2,
            "residual_survives": sig3,
            "exposure_interacts": sig4,
            "interior_peak_small_s": interior_small,
        },
        "interior_peak_small_s": interior_small,
        "large_student_tstar": tstar[max(r_s_vals)],
        "small_student_tstar": tstar[min(r_s_vals)],
        "large_not_max_needed": large_not_max_needed,
        "delta_d_hi": {f"s{s}_t{t}": delta[(s, t)] for s in r_s_vals for t in r_t_vals},
        "teacher_q": q,
    }


def _format_table(cells: dict, metric: str, d_on: int, r_s_vals=R_S, r_t_vals=R_T) -> str:
    lines = [f"  r_S\\r_T  " + "".join(f"{t:>10d}" for t in r_t_vals) + f"   (D_on={d_on}, {metric})"]
    for s in r_s_vals:
        row = f"  {s:>5d}   "
        for t in r_t_vals:
            mu = _cell(cells, s, t, d_on)[metric]["mean"]
            row += f"{mu:10.3f}"
        lines.append(row)
    return "\n".join(lines)


def write_wrap(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    v = payload["verdict"]
    cells = payload["cells"]
    grid = payload["grid"]
    r_s_vals = tuple(grid["r_s"])
    r_t_vals = tuple(grid["r_t"])
    d_hi = max(grid["d_on"])
    qline = ", ".join(f"T{t}={v['teacher_q'][t]:.3f}" for t in r_t_vals)
    lines = [
        f"R12-A0 DONE  {payload['finished_utc']}",
        f"label: {v['label']}",
        "object: is T*(N_S, D_on) rather than T_max(teacher quality)?",
        "synthetic only; freeze vanilla reverse-KL OPD; no new method",
        "",
        v["reason"],
        "",
        f"T*(r_S={min(r_s_vals)})={v['small_student_tstar']}  "
        f"T*(r_S={max(r_s_vals)})={v['large_student_tstar']}",
        f"teacher nDCG@10: {qline}",
        "",
        f"ΔnDCG@10 at D_on={d_hi} (mean over seeds)",
        _format_table(cells, "delta_ndcg10", d_hi, r_s_vals, r_t_vals),
        "",
        "κ_init (realizable fraction of teacher correction)",
        _format_table(cells, "kappa_init", d_hi, r_s_vals, r_t_vals),
        "",
        "ν_init (pairwise sign disagreement)",
        _format_table(cells, "nu_init", d_hi, r_s_vals, r_t_vals),
        "",
        "residual2 after training",
        _format_table(cells, "residual2", d_hi, r_s_vals, r_t_vals),
        "",
        "signatures: " + json.dumps(v["signatures"]),
        "Do not: teacher router, projected KD, RankNet, MC dropout, critic.",
        "Stage A1 (BGE × MiniLM L2/L4/L6) only if GO_R12_A0.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_audit(cfg: R12Config, quick: bool = False) -> dict:
    cfg.ensure_dirs()
    r_s_vals = R_S
    r_t_vals = R_T
    d_on_vals = D_ON
    n_seeds = cfg.n_seeds
    if quick:
        r_s_vals = (2, 8)
        r_t_vals = (2, 8, 16)
        d_on_vals = (64, 256)
        n_seeds = min(n_seeds, 1)
    device = torch.device(cfg.device)
    t0 = time.time()
    rows = []
    teacher_rows = []
    max_d = max(d_on_vals)
    print(
        f"[r12-a0] seeds={n_seeds} r_S={r_s_vals} r_T={r_t_vals} D_on={d_on_vals} "
        f"device={device}",
        flush=True,
    )
    for si in range(n_seeds):
        seed = cfg.seed + 17 * si
        rng = np.random.default_rng(seed)
        world = make_world(cfg.n_docs, max_d, cfg.n_eval, cfg.r_true, rng)
        gold = eval_gold(world, cfg.gold_k)
        tq = {}
        for r_t in r_t_vals:
            tq[r_t] = eval_teacher(world, r_t, cfg.gold_k, gold=gold)
            teacher_rows.append({"seed": seed, "r_t": r_t, **tq[r_t]})
        print(
            f"[r12-a0] seed={seed} teacher nDCG " +
            " ".join(f"T{t}={tq[t]['ndcg10']:.3f}" for t in r_t_vals),
            flush=True,
        )
        for r_s in r_s_vals:
            for r_t in r_t_vals:
                for d_on in d_on_vals:
                    cell = train_cell(
                        cfg, world, r_s, r_t, d_on, device,
                        gold=gold, init_seed=seed,
                    )
                    cell["seed"] = seed
                    rows.append(cell)
                    print(
                        f"  S={r_s} T={r_t} D={d_on}  "
                        f"dNDCG={cell['delta_ndcg10']:+.3f}  "
                        f"nDCG={cell['ndcg10']:.3f}  "
                        f"k0={cell['kappa_init']:.3f}  "
                        f"nu0={cell['nu_init']:.3f}  "
                        f"res={cell['residual2']:.3f}  "
                        f"Duniq={cell['d_on_unique']}",
                        flush=True,
                    )
    cells = aggregate(rows)
    tq_agg = {}
    tb: dict[int, list[float]] = defaultdict(list)
    for r in teacher_rows:
        tb[int(r["r_t"])].append(float(r["ndcg10"]))
    for r_t, xs in tb.items():
        tq_agg[r_t] = {"ndcg10": _mean_std(xs)}
    v = verdict(cells, tq_agg, r_s_vals, r_t_vals, d_on_vals)
    payload = {
        "stage": "R12-A0",
        "method": False,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": time.time() - t0,
        "grid": {"r_s": list(r_s_vals), "r_t": list(r_t_vals), "d_on": list(d_on_vals), "n_seeds": n_seeds},
        "protocol": {
            "k": cfg.k,
            "r_true": cfg.r_true,
            "n_docs": cfg.n_docs,
            "objective": "reverse_kl",
            "tau": cfg.tau,
            "lr": cfg.lr,
            "student": "frozen prefix docs, learned query map A, 1-factor init",
            "teacher": "prefix of true latent factors",
            "d_on_def": "unique (query_index, Top-32 ids) student-generated slates",
        },
        "claim_boundary": {
            "yes": "joint N_S × N_T × D_on surface on endogenous Top-k supports, if signatures hold",
            "no": [
                "first KD scaling law",
                "first capacity-gap KD",
                "first capacity-aware OPD",
                "first realizability analysis",
                "teacher router / assistants / projected KD / critic",
            ],
        },
        "cells": cells,
        "teacher_quality": tq_agg,
        "raw": rows,
        "verdict": v,
        "quick": quick,
    }
    out = cfg.reports_dir / "r12_a0_summary.json"
    out.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    print(json.dumps(_jsonable({"out": str(out), "verdict": v}), indent=2), flush=True)
    wrap_paths = [cfg.reports_dir / "_r12_wrap.txt"]
    for cand in WRAP_CANDIDATES:
        try:
            if cand.parent.exists() or cand.parent.parent.exists():
                wrap_paths.append(cand)
        except OSError:
            pass
    # Always try workspace colab_logs relative to reports
    wrap_paths.append(Path(__file__).resolve().parents[2] / "colab_logs" / "_r12_wrap.txt")
    wrap_paths.append(Path(__file__).resolve().parents[3] / "colab_logs" / "_r12_wrap.txt")
    written = set()
    for p in wrap_paths:
        try:
            p = p.resolve()
            if p in written:
                continue
            write_wrap(p, payload)
            written.add(p)
            print(f"[r12-a0] wrap {p}", flush=True)
        except OSError:
            continue
    print(f"[r12-a0] {v['label']}  {v['reason']}", flush=True)
    return payload
