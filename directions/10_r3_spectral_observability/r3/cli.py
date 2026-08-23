"""R3 CLI — Spectral Observability of Teacher Feedback."""

from __future__ import annotations

import argparse
import json

from opera.r3.config import (
    K_SWEEP_DEFAULT,
    MASKS_DEFAULT,
    R_SWEEP_DEFAULT,
    add_common_args,
    config_from_args,
)


def cmd_status(ns):
    print(json.dumps({
        "stage": "R3 Spectral Observability of Teacher Feedback",
        "no_method": True,
        "r2_revision": "representation-small, identification + amortization mixed",
        "question": (
            "Which student-compatible teacher modes are visible through "
            "on-policy Top-K feedback?"
        ),
        "red_zones": [
            "better candidate sampling",
            "matrix completion + distillation",
            "global embedding/geometry matching",
        ],
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r3.audit import run_audit
    cfg = config_from_args(ns)
    ranks = tuple(int(x) for x in ns.ranks.split(",")) if ns.ranks else R_SWEEP_DEFAULT
    ks = tuple(int(x) for x in ns.ks.split(",")) if ns.ks else K_SWEEP_DEFAULT
    masks = tuple(ns.masks.split(",")) if ns.masks else MASKS_DEFAULT
    run_audit(cfg, ranks=ranks, ks=ks, masks=masks)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r3", description="R3 spectral observability")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R3 status / novelty boundary")
    p = add("audit-observability", "Mode recovery under student / random / stratified masks")
    p.add_argument("--ranks", default=",".join(str(x) for x in R_SWEEP_DEFAULT))
    p.add_argument("--ks", default=",".join(str(x) for x in K_SWEEP_DEFAULT))
    p.add_argument("--masks", default=",".join(MASKS_DEFAULT))

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-observability": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
