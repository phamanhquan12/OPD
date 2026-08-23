"""R12 CLI — CE-OPD A0 synthetic + A1 real diagnostic. Not a method."""

from __future__ import annotations

import argparse
import json

from opera.r12.a1_config import add_a1_args, a1_from_args
from opera.r12.config import add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "KILL_R12_CAPACITY",
        "working_name": "CE-OPD — Capacity–Exposure On-Policy Distillation",
        "freeze": "KILL_R12_CAPACITY; A0 synthetic holds; A1.1 pipeline valid; T*(N_S,D_on) not supported on query-only BGE",
        "a1_54cell": "RETIRED. Invalid τ-swap grid. Do not interpret. Do not launch a corrected 54-cell.",
        "a11": "PASS_A1.1 query-only OPD. I_ST(2k)≈−0.0019. Not a capacity law.",
        "a12": "2S×2T×2D×3z; object I_STD=I_ST(8k)−I_ST(2k); query-only frozen-doc",
        "no_method": True,
        "a0": "synthetic nested-prefix; GO_R12_A0 with matched-capacity peak, not T_max",
        "a1_question": "ΔM=f(S,T,D_on); does ∂ΔM/∂T depend on S after score calibration and equal compute?",
        "not_preregistered": "S_small↔L2 or S_large↔L6",
        "tstar": "argmax_T ΔM(S,T,D) measured after the grid",
        "protocol": {
            "students": ["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5"],
            "teachers": [
                "cross-encoder/ms-marco-MiniLM-L-2-v2",
                "cross-encoder/ms-marco-MiniLM-L-4-v2",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ],
            "d_on": [2000, 8000],
            "consumed": 8192,
            "nested": "2k prefix of 8k at each of 4 refreshes",
            "loss": "vanilla reverse-KL, frozen",
            "tau_t": "median slate entropy matched; uncalibrated scale logged",
        },
        "do_not": [
            "bge-reranker-v2-m3 on the primary ladder",
            "teacher router / projected KD / RankNet / critic",
            "per-edge κ weighting",
        ],
        "fork": {
            "GO_R12_A1.2": "|I_ST(D)|≥0.005 at some D, 2/3 seed signs, |I_STD|≥0.005; strongest C_s(8k)<0<C_l(8k)",
            "PARK_R12_A1.2": "mean interaction interesting, seed signs disagree; more seeds on four 8k cells only",
            "KILL_R12_CAPACITY": "C_s(D)≈C_l(D) at 2k and 8k, paired contrasts remain ~1e-3",
        },
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r12.audit import run_audit
    run_audit(config_from_args(ns), quick=bool(ns.quick))


def cmd_ladder(ns):
    from opera.r12.ladder import run_ladder
    run_ladder(a1_from_args(ns))


def cmd_calibrate(ns):
    from opera.r12.ladder import run_calibrate_students
    run_calibrate_students(a1_from_args(ns))


def cmd_index(ns):
    from opera.r12.grid import run_indexes
    run_indexes(a1_from_args(ns), which=ns.which)


def cmd_train_cell(ns):
    from opera.r12.train_a1 import run_cell
    run_cell(a1_from_args(ns), ns.student, ns.teacher, ns.d_on, ns.cell_seed)


def cmd_grid(ns):
    from opera.r12.grid import run_grid
    run_grid(a1_from_args(ns))


def cmd_analyze(ns):
    from opera.r12.analyze_a1 import analyze
    analyze(a1_from_args(ns))


def cmd_pipeline_audit(ns):
    from opera.r12.audit_pipeline import run_pipeline_audit
    run_pipeline_audit(a1_from_args(ns))


def cmd_validate(ns):
    from opera.r12.validate_a1 import run_validate
    run_validate(a1_from_args(ns), run_pilot_on_pass=True)


def cmd_pilot(ns):
    from opera.r12.validate_a1 import run_pilot
    run_pilot(a1_from_args(ns))


def cmd_a12(ns):
    from opera.r12.a12 import run_a12
    run_a12(a1_from_args(ns))


def cmd_a12_analyze(ns):
    from opera.r12.a12 import analyze_a12
    analyze_a12(a1_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r12", description="R12 CE-OPD A0/A1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_a0(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    def add_a1(name, help_):
        p = sub.add_parser(name, help=help_)
        add_a1_args(p)
        return p

    add_a0("status", "R12 claim boundary")
    p = add_a0("audit-synthetic", "Stage A0 synthetic phase diagram")
    p.add_argument("--quick", action="store_true")

    add_a1("a1-ladder", "Teacher Q_T, agreement, uncalibrated scale, τ_T (before any A1 cell)")
    add_a1("a1-calibrate", "Fit τ_S per BGE student (needs indexes)")
    pidx = add_a1("a1-index", "Build frozen BGE document indexes")
    pidx.add_argument("--which", default="all", choices=["all", "small", "base", "large"])
    pcell = add_a1("a1-cell", "Train one A1 cell")
    pcell.add_argument("--student", required=True, choices=["small", "base", "large"])
    pcell.add_argument("--teacher", required=True, choices=["L2", "L4", "L6"])
    pcell.add_argument("--d-on", type=int, required=True, choices=[2000, 8000])
    pcell.add_argument("--cell-seed", type=int, required=True)
    add_a1("a1-grid", "RETIRED 54-cell grid; use a12")
    add_a1("a1-analyze", "Heatmaps, S×T contrasts, GO/PARK/KILL")
    add_a1("a1-pipeline-audit", "OVERFIT/NOOP/TOWER/STABILITY after uniformly negative grid")
    add_a1("a1-validate", "A1.1 query-only sentinel base/L6/2k then four-cell L4/L6 pilot on PASS")
    add_a1("a1-pilot", "Four-cell small/large × L4/L6 at D=2k seed=13 (after PASS_A1.1)")
    add_a1("a12", "A1.2 targeted 24: small/large × L4/L6 × 2k/8k × 13/17/29")
    add_a1("a12-analyze", "Paired I_ST / I_STD / E from A1.2 cells")

    ns = ap.parse_args(argv)
    {
        "status": cmd_status,
        "audit-synthetic": cmd_audit,
        "a1-ladder": cmd_ladder,
        "a1-calibrate": cmd_calibrate,
        "a1-index": cmd_index,
        "a1-cell": cmd_train_cell,
        "a1-grid": cmd_grid,
        "a1-analyze": cmd_analyze,
        "a1-pipeline-audit": cmd_pipeline_audit,
        "a1-validate": cmd_validate,
        "a1-pilot": cmd_pilot,
        "a12": cmd_a12,
        "a12-analyze": cmd_a12_analyze,
    }[ns.cmd](ns)


if __name__ == "__main__":
    main()
