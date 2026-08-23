"""R12-A1.2: targeted 2S×2T×2D×3z query-only exposure interaction.

Not a 54-cell grid. Not a method. Equal compute; nested 2k⊂8k; frozen θ_D.
Decisive statistic: paired I_STD = I_ST(8k)−I_ST(2k), not raw ΔnDCG.
"""

from __future__ import annotations

import json
from pathlib import Path

from opera.r12.a1_config import (
    D_HIGH,
    D_LOW,
    PROTOCOL,
    PROTOCOL_CLAIM,
    SEEDS,
    A1Config,
    cell_id,
)
from opera.r12.train_a1 import run_cell

A12_STUDENTS = ("small", "large")
A12_TEACHERS = ("L4", "L6")
RHO_MAJORITY = 0.75
COLLAPSE_ABS = 0.02
MATERIAL = 0.005  # above one-seed ~0.001 noise
STATUS = "R12_ALIVE_BUT_UNSUPPORTED"


def iter_a12_cells(smoke: bool = False):
    seeds = SEEDS[:1] if smoke else SEEDS
    dvals = (D_LOW,) if smoke else (D_LOW, D_HIGH)
    for s in A12_STUDENTS:
        for t in A12_TEACHERS:
            for d in dvals:
                for z in seeds:
                    yield s, t, d, z


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rho_local_frac(cell: dict) -> float:
    if cell.get("rho_local_frac") is not None:
        return float(cell["rho_local_frac"])
    logs = cell.get("log") or []
    if not logs:
        return 0.0
    return sum(1 for r in logs if float(r.get("rho_local") or 0) > 0) / len(logs)


def cell_valid(cell: dict) -> dict:
    frac = rho_local_frac(cell)
    d = float(cell.get("delta_ndcg@10") or 0)
    doc_ok = bool(cell.get("doc_tower_unchanged", True))
    ok = frac >= RHO_MAJORITY and abs(d) < COLLAPSE_ABS and doc_ok
    return {
        "rho_local_frac": frac,
        "delta_ndcg@10": d,
        "doc_tower_unchanged": doc_ok,
        "valid": ok,
    }


def load_cell(a1: A1Config, s: str, t: str, d: int, z: int) -> dict | None:
    p = a1.cells_dir / cell_id(s, t, d, z, protocol=PROTOCOL) / "done.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _m(tab: dict, s: str, t: str, d: int, z: int, metric: str) -> float:
    return float(tab[(s, t, d, z)][metric])


def analyze_a12(a1: A1Config) -> dict:
    """Paired-within-seed C, I_ST, I_STD. TREC is secondary."""
    missing = []
    tab = {}
    valid_rows = []
    for s, t, d, z in iter_a12_cells(a1.smoke):
        cell = load_cell(a1, s, t, d, z)
        if cell is None:
            missing.append(cell_id(s, t, d, z))
            continue
        v = cell_valid(cell)
        valid_rows.append({"cell": cell["cell"], **v})
        tab[(s, t, d, z)] = {
            "M": float(cell["delta_ndcg@10"]),
            "M_trec": float(cell.get("delta_trec_ndcg@10") or 0),
            **v,
        }
    if missing:
        payload = {
            "status": STATUS,
            "incomplete": True,
            "missing": missing,
            "n_done": len(tab),
            "n_planned": 4 if a1.smoke else 24,
        }
        _write(a1.reports / "r12_a12_summary.json", payload)
        print(json.dumps(payload, indent=2), flush=True)
        return payload

    seeds = SEEDS[:1] if a1.smoke else SEEDS
    dvals = (D_LOW,) if a1.smoke else (D_LOW, D_HIGH)

    def contrasts(metric: str) -> dict:
        per_seed = []
        for z in seeds:
            row = {"seed": z}
            for d in dvals:
                cs = _m(tab, "small", "L6", d, z, metric) - _m(tab, "small", "L4", d, z, metric)
                cl = _m(tab, "large", "L6", d, z, metric) - _m(tab, "large", "L4", d, z, metric)
                ist = cl - cs
                row[f"C_small_{d}"] = cs
                row[f"C_large_{d}"] = cl
                row[f"I_ST_{d}"] = ist
                for s in A12_STUDENTS:
                    for t in A12_TEACHERS:
                        row[f"M_{s}_{t}_{d}"] = _m(tab, s, t, d, z, metric)
            if D_LOW in dvals and D_HIGH in dvals:
                row["I_STD"] = row[f"I_ST_{D_HIGH}"] - row[f"I_ST_{D_LOW}"]
                for s in A12_STUDENTS:
                    for t in A12_TEACHERS:
                        row[f"E_{s}_{t}"] = (
                            _m(tab, s, t, D_HIGH, z, metric) - _m(tab, s, t, D_LOW, z, metric)
                        )
            per_seed.append(row)

        def mean_key(k: str):
            vals = [r[k] for r in per_seed if k in r]
            return float(sum(vals) / len(vals)) if vals else None

        keys = [k for k in per_seed[0] if k != "seed"]
        return {
            "per_seed": per_seed,
            "mean": {k: mean_key(k) for k in keys},
        }

    ms = contrasts("M")
    trec = contrasts("M_trec")
    n_valid = sum(1 for r in valid_rows if r["valid"])
    pipeline_ok = n_valid == len(valid_rows)

    mean = ms["mean"]
    i2 = mean.get(f"I_ST_{D_LOW}")
    i8 = mean.get(f"I_ST_{D_HIGH}")
    istd = mean.get("I_STD")
    cs8 = mean.get(f"C_small_{D_HIGH}")
    cl8 = mean.get(f"C_large_{D_HIGH}")

    def same_sign(key: str) -> int:
        vals = [r[key] for r in ms["per_seed"] if key in r]
        if not vals:
            return 0
        pos = sum(1 for v in vals if v > 0)
        neg = sum(1 for v in vals if v < 0)
        return max(pos, neg)

    sign_ok_d = False
    material_d = False
    for d in dvals:
        key = f"I_ST_{d}"
        val = mean.get(key)
        if val is not None and abs(val) >= MATERIAL:
            material_d = True
            if same_sign(key) >= 2:
                sign_ok_d = True
    istd_material = istd is not None and abs(istd) >= MATERIAL
    crossover = (
        cs8 is not None and cl8 is not None and cs8 < 0 < cl8
    )
    all_tiny = True
    for d in dvals:
        cs = mean.get(f"C_small_{d}")
        cl = mean.get(f"C_large_{d}")
        if cs is None or cl is None:
            all_tiny = False
            break
        if abs(cs) >= MATERIAL or abs(cl) >= MATERIAL or abs(cs - cl) >= MATERIAL:
            all_tiny = False

    if not pipeline_ok:
        label = "INVALID_A12_PIPELINE"
    elif all_tiny and (istd is None or abs(istd) < MATERIAL):
        label = "KILL_R12_CAPACITY"
    elif material_d and sign_ok_d and istd_material:
        label = "GO_R12_A1.2"
    elif (material_d or istd_material) and not sign_ok_d:
        label = "PARK_R12_A1.2"
    elif material_d and sign_ok_d and not istd_material:
        label = "PARK_R12_A1.2"
    else:
        label = "KILL_R12_CAPACITY"

    payload = {
        "status": STATUS,
        "label": label,
        "protocol": PROTOCOL,
        "protocol_claim": PROTOCOL_CLAIM,
        "n_cells": len(tab),
        "n_valid": n_valid,
        "pipeline_ok": pipeline_ok,
        "material_threshold": MATERIAL,
        "rho_majority": RHO_MAJORITY,
        "validity": valid_rows,
        "msmarco": ms,
        "trec": trec,
        "I_ST_2k_seed13_pilot": -0.0019,
        "crossover_8k_mean": crossover,
        "decision": {
            "GO_R12_A1.2": (
                "ρ_local majority + no collapse; |I_ST(D)|≥0.005 at some D "
                "with 2/3 seed sign agreement; |I_STD|≥0.005. Strongest: "
                "C_small(8k)<0<C_large(8k)."
            ),
            "PARK_R12_A1.2": "mean interaction interesting but seed signs disagree; add seeds on the four 8k cells only",
            "KILL_R12_CAPACITY": "C_small(D)≈C_large(D) at 2k and 8k, paired contrasts remain ~1e-3",
        },
        "no_54cell": True,
        "no_shared_tower_refresh": True,
        "no_a2": True,
        "object": "I_STD = I_ST(8k)−I_ST(2k); not ΔM>0, not L6>L4, not 8k>2k",
    }
    _write(a1.reports / "r12_a12_summary.json", payload)
    print(json.dumps({
        "label": label,
        "I_ST_2k": i2,
        "I_ST_8k": i8,
        "I_STD": istd,
        "C_small_8k": cs8,
        "C_large_8k": cl8,
        "pipeline_ok": pipeline_ok,
        "crossover_8k": crossover,
    }, indent=2), flush=True)
    for p in (
        Path(r"D:\OPD\colab_logs\_r12_a1_wrap.txt"),
        Path("/mnt/d/OPD/colab_logs/_r12_a1_wrap.txt"),
        a1.reports / "_r12_a1_wrap.txt",
    ):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "\n".join([
                    f"R12-A1.2  {label}",
                    STATUS,
                    PROTOCOL_CLAIM,
                    f"I_ST(2k)={i2} I_ST(8k)={i8} I_STD={istd}",
                    "54-cell not launched. Shared-tower refresh postponed.",
                    "Do not interpret the original 54 heatmap cells. Do not set τ_S=1.",
                ]),
                encoding="utf-8",
            )
        except OSError:
            continue
    return payload


def run_a12(a1: A1Config) -> dict:
    a1.ensure_dirs()
    print(
        f"[a12] {STATUS}  RUN_R12_A1.2_TARGETED_24  "
        f"small/large × L4/L6 × {D_LOW}/{D_HIGH} × {SEEDS}  "
        f"protocol={PROTOCOL} equal_compute=8192 nested_2k_in_8k",
        flush=True,
    )
    print(f"[a12] claim={PROTOCOL_CLAIM}", flush=True)
    gate_p = a1.reports / "r12_a11_validate.json"
    if not a1.smoke:
        if not gate_p.exists():
            raise SystemExit("A1.2 blocked until PASS_A1.1")
        gate = json.loads(gate_p.read_text(encoding="utf-8"))
        if not (gate.get("gate") or {}).get("pass"):
            raise SystemExit("A1.2 blocked: " + str((gate.get("gate") or {}).get("label")))
    n = 0
    skipped = 0
    for s, t, d, z in iter_a12_cells(a1.smoke):
        cid = cell_id(s, t, d, z)
        done = a1.cells_dir / cid / "done.json"
        if done.exists() and not a1.smoke:
            print(f"[a12] reuse {cid}", flush=True)
            skipped += 1
        else:
            print(f"[a12] run {cid}", flush=True)
        run_cell(a1, s, t, d, z, detail=False)
        n += 1
    print(f"[a12] finished {n} cells (reused {skipped})", flush=True)
    return analyze_a12(a1)
