"""R7 CLI — localization controls (not methods)."""

from __future__ import annotations

import argparse
import json

from opera.r7.config import add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R7 localization controls",
        "no_method": True,
        "controls": [
            "shared encoder + forward KL at K=256, same vanilla budget",
            "free-z and neural centered teacher-score regression",
            "shared encoder memorization on the 512 R1 queries if held out",
        ],
        "not_a_method": [
            "use forward KL",
            "pairwise/score distillation",
            "solve z* and regress the encoder",
            "teacher-identifiable subspace (search only, not implemented)",
        ],
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r7.audit import run_audit
    run_audit(config_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r7", description="R7 localization controls")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R7 status")
    add("audit-controls", "Overlap, free-z L_score, memorize, neural FKL/score")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-controls": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
