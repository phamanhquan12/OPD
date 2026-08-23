"""R13-B1 paired-seed analysis. Mechanism chain, then ΔnDCG."""

from __future__ import annotations

import json

import numpy as np

from opera.r13.config import (
    B1_ARMS,
    B1_HYPOTHESIS,
    B1_SEEDS,
    DELTA_SC_TOP32_MIN,
    FLAT_ABS,
    HEADRANDOM_EPS,
    RANK_WIN,
    R13Config,
)
from opera.r13.metrics import json_clean
from opera.r13.train_b1 import cell_id


def load_cell(cfg: R13Config, arm: str, seed: int) -> dict | None:
    p = cfg.cells_dir / cell_id(arm, seed) / "done.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _mean_stage(cell: dict, key: str, which: str = "pre") -> float:
    xs = []
    for st in cell.get("mechanism_stages") or []:
        v = (st.get(which) or {}).get(key)
        if v is not None and np.isfinite(v):
            xs.append(float(v))
    return float(np.mean(xs)) if xs else float("nan")


def _mean_da(cell: dict) -> float:
    xs = []
    for st in cell.get("mechanism_stages") or []:
        v = st.get("dA_cross")
        if v is not None and np.isfinite(v):
            xs.append(float(v))
    return float(np.mean(xs)) if xs else float("nan")


def paired_bootstrap_ci(a: list[float], b: list[float], n: int = 5000, seed: int = 13) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    nq = min(a.size, b.size)
    a, b = a[:nq], b[:nq]
    diffs = []
    for _ in range(n):
        ix = rng.integers(0, nq, size=nq)
        diffs.append(float(a[ix].mean() - b[ix].mean()))
    diffs = np.asarray(diffs)
    return {
        "mean": float(a.mean() - b.mean()),
        "ci95_lo": float(np.quantile(diffs, 0.025)),
        "ci95_hi": float(np.quantile(diffs, 0.975)),
        "n_queries": int(nq),
        "n_boot": n,
    }


def decide(means: dict[str, float], paired: dict[str, list[float]]) -> dict:
    sc = means.get("sc", float("nan"))
    top = means.get("top32", float("nan"))
    rnd = means.get("random32", float("nan"))
    hr = means.get("headrandom", float("nan"))
    rank = means.get("rankbands", float("nan"))
    d_sc = sc - top
    signs = [x - y for x, y in zip(paired.get("sc", []), paired.get("top32", []))]
    n_pos = sum(1 for x in signs if x > 0)
    all_flat = all(abs(v) <= FLAT_ABS for v in means.values() if np.isfinite(v))
    best = max(means, key=lambda a: means[a] if np.isfinite(means[a]) else -1e9)
    reasons = {
        "mean_delta": {a: means[a] for a in B1_ARMS if a in means},
        "D_SC_minus_Top32": signs,
        "mean_SC_minus_Top32": d_sc,
        "n_seeds_SC_gt_Top32": n_pos,
        "best_arm": best,
        "thresholds": {
            "DELTA_SC_TOP32_MIN": DELTA_SC_TOP32_MIN,
            "FLAT_ABS": FLAT_ABS,
            "HEADRANDOM_EPS": HEADRANDOM_EPS,
            "RANK_WIN": RANK_WIN,
        },
    }
    if all_flat:
        return {"decision": "KILL_R13", "why": "all arms |ΔnDCG|≤0.002; support diversity did not move retrieval", **reasons}
    if np.isfinite(rnd) and rnd >= sc + 0.001 and rnd >= top + DELTA_SC_TOP32_MIN:
        return {"decision": "KILL_SC_SELECTOR", "why": "Random wins; do not defend student-score coverage", **reasons}
    if np.isfinite(rank) and rank >= sc + RANK_WIN:
        return {"decision": "PARK_RANK", "why": "RankBands beat SC; investigate before adopting rank strata as the method", **reasons}
    if np.isfinite(hr) and abs(sc - hr) <= HEADRANDOM_EPS and hr >= top + DELTA_SC_TOP32_MIN:
        return {"decision": "PARK_HEADRANDOM", "why": "HeadRandom≈SC; simplify to Top-8 + random-24", **reasons}
    if d_sc >= DELTA_SC_TOP32_MIN and n_pos >= 2 and (not np.isfinite(hr) or sc >= hr + 0.001):
        return {"decision": "GO_R13_B1", "why": "SC beats Top32 by ≥0.003 with seed support; score geometry adds to head+random", **reasons}
    if d_sc >= DELTA_SC_TOP32_MIN and n_pos >= 2:
        return {"decision": "PARK_R13_B1", "why": "SC beats Top32 but score geometry vs HeadRandom is not established", **reasons}
    return {"decision": "PARK_R13_B1", "why": "signal present or mixed; below pre-registered SC−Top32 bar or seed signs disagree", **reasons}


def analyze_b1(cfg: R13Config) -> dict:
    cfg.ensure_dirs()
    table = {}
    missing = []
    for arm in B1_ARMS:
        for z in B1_SEEDS:
            cell = load_cell(cfg, arm, z)
            if cell is None:
                missing.append(cell_id(arm, z))
                continue
            table[(arm, z)] = cell
    means = {}
    paired = {}
    rows = []
    for arm in B1_ARMS:
        ds = []
        for z in B1_SEEDS:
            c = table.get((arm, z))
            if c is None:
                continue
            d = float(c.get("delta_ndcg@10") or 0)
            ds.append(d)
            rows.append({
                "arm": arm,
                "seed": z,
                "delta_ndcg@10": d,
                "delta_trec_ndcg@10": c.get("delta_trec_ndcg@10"),
                "Y_cross": _mean_stage(c, "Y_cross"),
                "N_cross_inv": _mean_stage(c, "N_cross_inv"),
                "dA_cross": _mean_da(c),
                "teacher_range": _mean_stage(c, "teacher_range"),
                "E_tail_rank": _mean_stage(c, "E_tail_rank"),
                "rho_local_frac": c.get("rho_local_frac"),
                "tcp@10": (c.get("promotions") or {}).get("tcp@10"),
                "trec_NetPromotion@10": ((c.get("promotions") or {}).get("trec@10") or {}).get("NetPromotion"),
                "trec_PromotionPrecision@10": ((c.get("promotions") or {}).get("trec@10") or {}).get("PromotionPrecision"),
            })
        paired[arm] = ds
        means[arm] = float(np.mean(ds)) if ds else float("nan")
    boot = None
    if (cfg.reports / "baseline_base_qonly_b1.json").exists():
        base = json.loads((cfg.reports / "baseline_base_qonly_b1.json").read_text(encoding="utf-8"))
        pre = base.get("msmarco_ndcg_perq")
        sc13 = table.get(("sc", 13))
        top13 = table.get(("top32", 13))
        if sc13 and top13 and pre:
            boot = {
                "sc_vs_init": paired_bootstrap_ci(sc13.get("msmarco_ndcg_perq_post") or [], pre),
                "top32_vs_init": paired_bootstrap_ci(top13.get("msmarco_ndcg_perq_post") or [], pre),
                "sc_vs_top32": paired_bootstrap_ci(
                    sc13.get("msmarco_ndcg_perq_post") or [],
                    top13.get("msmarco_ndcg_perq_post") or [],
                ),
            }
    gate = decide(means, paired)
    out = {
        "hypothesis": B1_HYPOTHESIS,
        "missing": missing,
        "means_delta_ndcg@10": means,
        "paired": paired,
        "rows": rows,
        "bootstrap_seed13": boot,
        "gate": gate,
        "n_cells": len(table),
    }
    path = cfg.reports / "r13_b1_summary.json"
    path.write_text(json.dumps(json_clean(out), indent=2), encoding="utf-8")
    print(json.dumps(json_clean({"gate": gate, "means": means, "missing": missing}), indent=2), flush=True)
    print(f"[r13-b1] wrote {path}", flush=True)
    return out
