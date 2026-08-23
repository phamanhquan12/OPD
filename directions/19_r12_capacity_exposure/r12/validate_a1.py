"""R12-A1.1: query-only OPD sentinel, then a four-cell L4/L6 pilot.

Do not interpret the invalid 54-cell heatmap. Do not set τ_S=1.
"""

from __future__ import annotations

import json
from pathlib import Path

from opera.r12.a1_config import D_LOW, PROTOCOL_CLAIM, A1Config
from opera.r12.train_a1 import run_cell

PILOT = (
    ("small", "L4"),
    ("small", "L6"),
    ("large", "L4"),
    ("large", "L6"),
)
SENTINEL = ("base", "L6", D_LOW, 13)
DELTA_MAX = 0.01


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def gate_sentinel(cell: dict) -> dict:
    d = float(cell["delta_ndcg@10"])
    logs = cell.get("log") or []
    rho_pos = bool(cell.get("rho_local_any_positive")) or any(
        float(x.get("rho_local") or 0) > 0 for x in logs
    )
    doc_ok = bool(cell.get("doc_tower_unchanged", True))
    passed = abs(d) < DELTA_MAX and rho_pos and doc_ok
    return {
        "label": "PASS_A1.1" if passed else "FAIL_A1.1",
        "delta_ndcg@10": d,
        "rho_local_any_positive": rho_pos,
        "doc_tower_unchanged": doc_ok,
        "rule": "|ΔnDCG@10|<0.01 and some ρ_local>0 and frozen doc tower unchanged",
        "protocol_claim": PROTOCOL_CLAIM,
        "pass": passed,
    }


def run_validate(a1: A1Config, *, run_pilot_on_pass: bool = True) -> dict:
    a1.ensure_dirs()
    print("[a11] R12-A1.1_VALIDATE sentinel base/L6/2k seed=13 query-only", flush=True)
    sent = run_cell(a1, *SENTINEL[:2], SENTINEL[2], SENTINEL[3], detail=True)
    gate = gate_sentinel(sent)
    print(json.dumps(gate, indent=2), flush=True)
    out = {
        "status": "R12 alive; A0 passed; A1 invalidated by implementation; A1.1 required",
        "sentinel": {
            "cell": sent.get("cell"),
            "delta_ndcg@10": sent.get("delta_ndcg@10"),
            "delta_trec_ndcg@10": sent.get("delta_trec_ndcg@10"),
            "rho_fixed": sent.get("rho_fixed"),
            "pre": sent.get("pre"),
            "post": sent.get("post"),
        },
        "gate": gate,
        "pilot": None,
        "no_a2": True,
        "no_54cell_until_pilot": True,
    }
    if gate["pass"] and run_pilot_on_pass:
        _write(a1.reports / "r12_a11_validate.json", out)
        out["pilot"] = run_pilot(a1, require_gate=False)
    elif not gate["pass"]:
        print("[a11] FAIL_A1.1 — not launching the four-cell pilot", flush=True)
    _write(a1.reports / "r12_a11_validate.json", out)
    for p in (
        Path(r"D:\OPD\colab_logs\_r12_a1_wrap.txt"),
        Path("/mnt/d/OPD/colab_logs/_r12_a1_wrap.txt"),
        a1.reports / "_r12_a1_wrap.txt",
    ):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "\n".join([
                    f"R12-A1.1  label={gate['label']}",
                    out["status"],
                    PROTOCOL_CLAIM,
                    f"sentinel ΔnDCG={gate['delta_ndcg@10']:+.4f} ρ_local>0={gate['rho_local_any_positive']}",
                    "Do not interpret the original 54 heatmap cells.",
                    "Do not set τ_S=1. Teacher ladder L2<L4<L6 is clean.",
                    "A2 only after a correct-τ query-only grid.",
                ]),
                encoding="utf-8",
            )
        except OSError:
            continue
    return out


def run_pilot(a1: A1Config, *, require_gate: bool = True) -> dict:
    if require_gate and not a1.smoke:
        gate_p = a1.reports / "r12_a11_validate.json"
        if not gate_p.exists():
            raise SystemExit("four-cell pilot blocked until R12-A1.1_VALIDATE")
        gate = json.loads(gate_p.read_text(encoding="utf-8"))
        if not (gate.get("gate") or {}).get("pass"):
            raise SystemExit(
                "four-cell pilot blocked: " + str((gate.get("gate") or {}).get("label"))
            )
    print("[a11] four-cell L4/L6 pilot at D_on=2000 seed=13", flush=True)
    rows = []
    for s, t in PILOT:
        cell = run_cell(a1, s, t, D_LOW, 13, detail=False)
        rows.append({
            "student": s,
            "teacher": t,
            "delta_ndcg@10": cell["delta_ndcg@10"],
            "delta_trec_ndcg@10": cell.get("delta_trec_ndcg@10"),
            "rho_fixed": cell.get("rho_fixed"),
            "rho_local_any_positive": cell.get("rho_local_any_positive"),
        })
        print(f"[a11] pilot {s}/{t} ΔnDCG={cell['delta_ndcg@10']:+.4f}", flush=True)
    by = {(r["student"], r["teacher"]): r["delta_ndcg@10"] for r in rows}
    c_small = by.get(("small", "L6"), float("nan")) - by.get(("small", "L4"), float("nan"))
    c_large = by.get(("large", "L6"), float("nan")) - by.get(("large", "L4"), float("nan"))
    payload = {
        "cells": rows,
        "C_small": c_small,
        "C_large": c_large,
        "note": "C = ΔM(S,L6)−ΔM(S,L4) at D=2k seed=13. Not a 54-cell result.",
    }
    _write(a1.reports / "r12_a11_pilot.json", payload)
    print(json.dumps({"C_small": c_small, "C_large": c_large}, indent=2), flush=True)
    return payload
