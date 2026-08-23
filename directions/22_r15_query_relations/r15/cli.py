"""R15 CLI. KILL_R15_A0 registered. A0b allowed. B1 locked. No Qwen."""

from __future__ import annotations

import argparse
import json

from opera.r15.config import (
    A0B_HYPOTHESIS,
    A0B_ANCHOR_SEED,
    A0_HYPOTHESIS,
    B1_ARMS,
    B1_LAMBDA_REL,
    DELTA_OPERA_TOP32_MIN,
    DO_NOT,
    DO_NOT_COMPARE_AS_SAME,
    K_LOCAL_B1,
    M_A,
    M_B,
    M_SHARED_B1,
    METHOD_LONG,
    METHOD_NAME,
    N_QUERIES,
    R15_A0_CLOSED,
    R15_A0_DECISION,
    R15_A0B_CLOSED,
    R15_A0B_DECISION,
    RHO_CROSSPROBE_MIN,
    add_r15_args,
    r15_from_args,
)


def cmd_status(_ns):
    print(json.dumps({
        "stage": "KILL_R15_A0 registered; KILL_R15_FINAL (A0b); B1 locked",
        "a0_decision": R15_A0_DECISION,
        "a0_closed": R15_A0_CLOSED,
        "a0b_decision": R15_A0B_DECISION,
        "a0b_closed": R15_A0B_CLOSED,
        "working_name": f"{METHOD_NAME} — {METHOD_LONG}",
        "a0_hypothesis": A0_HYPOTHESIS,
        "a0b_hypothesis": A0B_HYPOTHESIS,
        "closed": {
            "R11": "KILL_CP_OPD",
            "R12": "KILL_R12_CAPACITY",
            "R13": "PARK_R13_B1",
            "R14": "KILL_R14",
            "R15_A0": "KILL_R15_A0",
        },
        "a0b": (
            f"same {N_QUERIES} queries; student-only disjoint A(|A|={M_A}) and "
            f"B(|B|={M_B}); anchor_seed={A0B_ANCHOR_SEED}; ρ(R^A,R^B) and "
            "NNOverlap vs shuffle; local reverse-KL ∇_z decile test. No CKA loss."
        ),
        "go_a0b": {
            "q1": "std(R^A) ≥ 0.08 and > column-shuffle null",
            "q2a": f"ρ(R^A,R^B) ≥ {RHO_CROSSPROBE_MIN}",
            "nn": "NNOverlap@10 > 95th percentile of query-shuffled B",
            "q2b": "E[G|R^A top decile] > E[G|bottom]; query-bootstrap 95% CI excludes 0",
        },
        "kill_final": "ρ < 0.20 (probe-specific) or no local-gradient association",
        "b1_if_unlocked": {
            "arms": list(B1_ARMS),
            "budget": f"K_local={K_LOCAL_B1} + m_shared={M_SHARED_B1} = 32",
            "seeds": 3,
            "lambda_rel": B1_LAMBDA_REL,
            "effect": f"mean(nDCG_OPERA - nDCG_Top32) ≥ {DELTA_OPERA_TOP32_MIN}",
        },
        "do_not_claim_same_as": list(DO_NOT_COMPARE_AS_SAME),
        "do_not": list(DO_NOT),
    }, indent=2), flush=True)


def cmd_a0(ns):
    from opera.r15.a0 import run_a0
    run_a0(r15_from_args(ns))


def cmd_a0_analyze(ns):
    from opera.r15.analyze import analyze_a0
    analyze_a0(r15_from_args(ns))


def cmd_a0_meaning(ns):
    from opera.r15.meaning import run_meaning
    run_meaning(r15_from_args(ns))


def cmd_a0b(ns):
    from opera.r15.a0b import run_a0b
    run_a0b(r15_from_args(ns))


def cmd_a0b_analyze(ns):
    from opera.r15.analyze_a0b import analyze_a0b
    analyze_a0b(r15_from_args(ns))


def cmd_b1(_ns):
    raise SystemExit(
        "R15-B1 is locked. KILL_R15_A0 and KILL_R15_FINAL are registered. "
        "Do not implement CKA alignment or the 12-run factorial."
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r15", description="R15 OPERA A0/A0b")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="R15 claim boundary")
    p = sub.add_parser("a0", help="Original geometry diagnostic (closed)")
    add_r15_args(p)
    p = sub.add_parser("a0-analyze", help="A0 GO/KILL from report")
    add_r15_args(p)
    p = sub.add_parser("a0-meaning", help="A0 gold-qrel check")
    add_r15_args(p)
    p = sub.add_parser("a0b", help="Cross-probe functional consistency (new Q2)")
    add_r15_args(p)
    p = sub.add_parser("a0b-analyze", help="GO_R15_A0b / KILL_R15_FINAL from A0b")
    add_r15_args(p)
    sub.add_parser("b1", help="Locked until GO_R15_A0b")
    ns = ap.parse_args(argv)
    {
        "status": cmd_status,
        "a0": cmd_a0,
        "a0-analyze": cmd_a0_analyze,
        "a0-meaning": cmd_a0_meaning,
        "a0b": cmd_a0b,
        "a0b-analyze": cmd_a0b_analyze,
        "b1": cmd_b1,
    }[ns.cmd](ns)


if __name__ == "__main__":
    main()
