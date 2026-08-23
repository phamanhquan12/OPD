"""R11 CLI — CP-OPD Stage A preference-stability diagnostic."""

from __future__ import annotations

import argparse
import json

from opera.r11.config import add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R11 CP-OPD Stage A",
        "no_method": True,
        "question": (
            "Are point-estimate teacher pair preferences uniformly stable under "
            "MC teacher variation, and does stability identify judged reliability "
            "better than margin or entropy?"
        ),
        "claim_boundary": {
            "yes": "teacher abstention / partial-order on student slates if H1–H2 pass",
            "no": [
                "first uncertainty-aware KD/OPD",
                "first pairwise retrieval KD",
                "first confidence filtering",
                "true epistemic uncertainty",
                "TU-OPD / cross-query ρ",
                "RankNet training (not this stage)",
            ],
        },
        "fork": {
            "GO": "preference stability separates reliability; train five-arm POC",
            "KILL": "do not train CP-OPD",
        },
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r11.audit import run_audit
    run_audit(config_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r11", description="R11 CP-OPD Stage A")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R11 status / claim boundary")
    add("audit-preferences", "H0 + MiniLM Top-32 × M teacher passes; risk–coverage")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-preferences": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
