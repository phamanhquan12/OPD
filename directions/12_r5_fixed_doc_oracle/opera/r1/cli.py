"""R1 CLI — Teacher Relevance Compressibility Audit."""

from __future__ import annotations

import argparse
import json

from opera.r1.config import add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R1 Teacher Relevance Compressibility Audit",
        "no_method": True,
        "central_question": "What teacher information can the dual-encoder student actually use?",
        "red_zones": [
            "better KL", "pairwise as novelty", "curriculum", "hard-example selection",
            "gradient gating", "transport matrix weighting", "CE SVD as method",
        ],
        "closed": {
            "V13": "NOT_SUPPORTED", "V14": "NULL", "V15": "NOT_SUPPORTED",
            "V16": "OUTCOME_2 analysis only",
        },
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r1.audit import run_audit
    cfg = config_from_args(ns)
    run_audit(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r1", description="R1 compressibility audit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "Program reset / red zones")
    add("audit-compressibility", "Build block, SVD-r oracle, C_r + checkpoint residuals")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-compressibility": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
