"""R16 CLI. Direct-z A0 only. AQR locked. R15 closed. No Qwen."""

from __future__ import annotations

import argparse
import json

from opera.r16.config import (
    A0_HYPOTHESIS,
    AQR_LOCKED,
    DELTA_FROZEN_MIN,
    DELTA_OPD_MIN,
    DO_NOT,
    EVAL_K,
    K_SLATE,
    METHOD_LONG,
    METHOD_NAME,
    N_MARCO,
    REFINE_LR,
    REFINE_OPT,
    REFINE_STEPS,
    add_r16_args,
    r16_from_args,
)


def cmd_status(_ns):
    print(json.dumps({
        "stage": "R16-A0 OPEN",
        "working_name": f"{METHOD_NAME} — {METHOD_LONG}",
        "hypothesis": A0_HYPOTHESIS,
        "closed": {
            "R11": "KILL_CP_OPD",
            "R12": "KILL_R12_CAPACITY",
            "R13": "PARK_R13_B1",
            "R14": "KILL_R14",
            "R15_A0": "KILL_R15_A0",
            "R15_A0b": "KILL_R15_FINAL",
        },
        "a0": (
            f"{N_MARCO} official MS MARCO dev queries + TREC DL; "
            f"K={K_SLATE}; eval_k={EVAL_K}; {REFINE_STEPS} {REFINE_OPT} steps lr={REFINE_LR}; "
            "frozen C_0; no encoder training."
        ),
        "systems": ["frozen BGE-base", "R13 Top32 OPD (3 seeds)", "MiniLM rerank Top32", "direct-z"],
        "go": f"ΔnDCG(z*, frozen) ≥ {DELTA_FROZEN_MIN} and ΔnDCG(z*, OPD) ≥ {DELTA_OPD_MIN}, bootstrap CI > 0",
        "kill": "KILL_LOCAL_TOP32_PROGRAM if ΔnDCG vs frozen < 0.010",
        "cases": {
            "A": "KL falls and nDCG ≥ +0.010 → amortization problem",
            "B": "KL falls, nDCG ~ trained OPD → reverse-KL vs retrieval misaligned",
            "C": "direct-z cannot fit teacher → representability ceiling",
        },
        "aqr_locked": AQR_LOCKED,
        "do_not": list(DO_NOT),
    }, indent=2), flush=True)


def cmd_a0(ns):
    from opera.r16.a0 import run_a0
    run_a0(r16_from_args(ns))


def cmd_a0_analyze(ns):
    from opera.r16.analyze import analyze_a0
    analyze_a0(r16_from_args(ns))


def cmd_aqr(_ns):
    raise SystemExit(
        "AQR-OPD is locked until GO_R16_AMORTIZATION. Do not amortize z* into the encoder yet."
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r16", description="R16 Direct-z oracle A0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="R16 claim boundary")
    p = sub.add_parser("a0", help="Query-embedding reverse-KL ceiling (no encoder training)")
    add_r16_args(p)
    p = sub.add_parser("a0-analyze", help="GO/KILL from A0 report")
    add_r16_args(p)
    sub.add_parser("aqr", help="Locked until GO_R16_AMORTIZATION")
    ns = ap.parse_args(argv)
    {
        "status": cmd_status,
        "a0": cmd_a0,
        "a0-analyze": cmd_a0_analyze,
        "aqr": cmd_aqr,
    }[ns.cmd](ns)


if __name__ == "__main__":
    main()
