"""R4 CLI — Teacher-Feedback Sufficiency / Acquisition Scaling."""

from __future__ import annotations

import argparse
import json

from opera.r4.config import K_SWEEP_DEFAULT, add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R4 Teacher-Feedback Sufficiency / Acquisition Scaling",
        "no_method": True,
        "no_uncertainty": True,
        "object": "A(B) = C_student(B) / C_available(B)",
        "red_zones": [
            "better candidate sampling as a method",
            "CE factorization distillation",
            "first KD scaling law claim",
            "uncertainty-aware KD imported without evidence",
        ],
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r4.audit import run_audit
    cfg = config_from_args(ns)
    ks = tuple(int(x) for x in ns.ks.split(",")) if ns.ks else K_SWEEP_DEFAULT
    run_audit(cfg, ks=ks)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r4", description="R4 sufficiency audit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R4 status / novelty boundary")
    p = add("audit-sufficiency", "C_free, C_available(K), train, C_student(K), A(K)")
    p.add_argument("--ks", default=",".join(str(x) for x in K_SWEEP_DEFAULT))

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-sufficiency": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
