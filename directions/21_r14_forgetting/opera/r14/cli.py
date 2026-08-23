"""R14 CLI. A0 forgetting matrix only. No replay until GO_R14_A0. No Qwen."""

from __future__ import annotations

import argparse
import json

from opera.r14.config import (
    A0_HYPOTHESIS,
    FHAT_MEDIAN_GO,
    FHAT_MEDIAN_KILL,
    METHOD_NAME,
    add_r14_args,
    r14_from_args,
)


def cmd_status(_ns):
    print(json.dumps({
        "stage": "R14-A0 CLOSED",
        "working_name": f"{METHOD_NAME} — Temporal Support Replay for Retrieval Distillation",
        "hypothesis": A0_HYPOTHESIS,
        "r13": "PARK_R13_B1 closed. Stop spatial support selection.",
        "a0_decision": "KILL_R14. Current banks fit; median F-hat=-0.081; later OPD keeps lowering KL on earlier banks. Do not implement replay.",
        "a0": "3× Top32 reverse-KL OPD. Retain B0..B3. Forgetting matrix. No replay.",
        "go": f"median F-hat ≥ {FHAT_MEDIAN_GO}, current banks fitted, ≥2 seeds",
        "kill": f"median F-hat ≤ {FHAT_MEDIAN_KILL} and pairwise corrections stable",
        "b1_if_unlocked": "strict / replay25 / replay50 / recent25; 256 steps shared; no extra teacher calls",
        "replay_claim": "current on-policy branch + teacher-labeled near-policy replay; not strict OPD",
        "do_not": [
            "implement replay before GO_R14_A0",
            "Qwen",
            "another R13 selector",
            "LambdaLoss as the R14 method",
            "age-decay γ in the first replay method",
            "double optimizer steps for replay",
        ],
    }, indent=2), flush=True)


def cmd_a0(ns):
    from opera.r14.a0 import run_a0
    cfg = r14_from_args(ns)
    seeds = (ns.cell_seed,) if getattr(ns, "cell_seed", None) else None
    run_a0(cfg, seeds=seeds)


def cmd_a0_analyze(ns):
    from opera.r14.analyze import analyze_a0
    analyze_a0(r14_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r14", description="R14 TSR-OPD A0 forgetting matrix")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="R14 claim boundary")
    p = sub.add_parser("a0", help="Top32 forgetting matrix, 3 seeds, no replay")
    add_r14_args(p)
    p = sub.add_parser("a0-analyze", help="GO/KILL from A0 cells")
    add_r14_args(p)
    ns = ap.parse_args(argv)
    {"status": cmd_status, "a0": cmd_a0, "a0-analyze": cmd_a0_analyze}[ns.cmd](ns)


if __name__ == "__main__":
    main()
