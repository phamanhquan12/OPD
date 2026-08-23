"""R10 CLI — transfer-utility predictability POC."""

from __future__ import annotations

import argparse
import json

from opera.r10.config import add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R10 Transfer-Utility Predictability",
        "no_method": True,
        "question": (
            "Can a relational critic predict cross-query transfer utility ρ_ij "
            "substantially better than entropy, KL, and TA-style teachability?"
        ),
        "object": "ρ_ij = U(q_j; θ_i+) − U(q_j; θ); U = teacher-consistent boundary utility",
        "claim_boundary": {
            "yes": "cross-input transfer utility through shared parameters as an OPD failure variable",
            "no": [
                "first selective / uncertainty-aware / future-aware OPD",
                "generic virtual-update meta-reweighting",
                "gradient affinity / TAG",
                "TU-OPD training (not this POC)",
            ],
        },
        "fork": {
            "GO": "relational critic beats local selectors; implement TU-OPD",
            "KILL": "do not spend GPU-days on TU-OPD training",
        },
        "not_a_method": [
            "entropy-weighted OPD",
            "LCB probe-bank controller",
            "Jacobians / TAG",
            "identifiable subspace",
            "ReFIT / test-time query opt",
        ],
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r10.audit import run_audit
    run_audit(config_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r10", description="R10 transfer-utility critic")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R10 status / claim boundary")
    add("audit-transfer", "Collect ρ_ij and compare relational vs local/source-only critics")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-transfer": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
