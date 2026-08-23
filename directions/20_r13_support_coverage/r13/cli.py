"""R13 CLI. A0 diagnostic + B1 factorial. No Qwen."""

from __future__ import annotations

import argparse
import json

from opera.r13.config import (
    B1_ARMS,
    B1_HYPOTHESIS,
    DELTA_SC_TOP32_MIN,
    add_r13_args,
    r13_from_args,
)


def cmd_status(_ns):
    print(json.dumps({
        "stage": "R13-B1 CLOSED",
        "working_name": "SC-OPD — Budgeted Support-Coverage On-Policy Distillation",
        "method_object": "Head-Anchored Student Support Coverage",
        "hypothesis": B1_HYPOTHESIS,
        "a0": "GO_R13_A0. Coverage_SC≈Random; Rank>SC on coverage; SC retains R⁺.",
        "b1_decision": "PARK_R13_B1. Top32≈ScoreCover≈SC≈RankBands; Random<0. Stop spatial selection. Next is R14-A0 forgetting matrix.",
        "b1_arms": list(B1_ARMS),
        "b1_isolates": {
            "top32": "standard OPD",
            "random32": "pure breadth",
            "scorecover32": "coverage without head",
            "headrandom": "head + breadth (mandatory confound)",
            "sc": "head + score support",
            "rankbands": "structured rank ablation",
        },
        "equal": "every arm retrieves Top-256; teacher budget K=32",
        "effect": f"mean_z (nDCG_SC - nDCG_Top32) >= {DELTA_SC_TOP32_MIN}",
        "fork": {
            "GO_R13_B1": "SC beats Top32 by ≥0.003 and beats HeadRandom",
            "PARK_HEADRANDOM": "HeadRandom≈SC; simplify to Top-8+Random-24",
            "PARK_RANK": "RankBands win retrieval",
            "KILL_SC_SELECTOR": "Random wins",
            "KILL_R13": "all |ΔnDCG|≤0.002",
        },
        "do_not": [
            "qrels or teacher scores of discarded docs in selection",
            "Qwen until B1 passes",
            "shared-tower 8.8M refresh",
            "reopen KILL_R12_CAPACITY",
            "optimize the selector against judged recall",
        ],
    }, indent=2), flush=True)


def cmd_a0(ns):
    from opera.r13.a0 import run_a0
    run_a0(r13_from_args(ns))


def cmd_b1(ns):
    from opera.r13.train_b1 import run_b1
    cfg = r13_from_args(ns)
    arms = (ns.arm,) if getattr(ns, "arm", None) else None
    seeds = (ns.cell_seed,) if getattr(ns, "cell_seed", None) else None
    run_b1(cfg, arms=arms, seeds=seeds)


def cmd_b1_analyze(ns):
    from opera.r13.analyze_b1 import analyze_b1
    analyze_b1(r13_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r13", description="R13 SC-OPD A0/B1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="R13 claim boundary")
    p = sub.add_parser("a0", help="Support-opportunity diagnostic (no training)")
    add_r13_args(p)
    p = sub.add_parser("b1", help="18-run factorial: Top32/Random/ScoreCover/HeadRandom/SC/RankBands")
    add_r13_args(p)
    p = sub.add_parser("b1-analyze", help="Paired-seed GO/KILL from B1 cells")
    add_r13_args(p)
    ns = ap.parse_args(argv)
    {
        "status": cmd_status,
        "a0": cmd_a0,
        "b1": cmd_b1,
        "b1-analyze": cmd_b1_analyze,
    }[ns.cmd](ns)


if __name__ == "__main__":
    main()
