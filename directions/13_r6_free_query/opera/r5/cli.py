"""R5 CLI — Fixed-Document Query Oracle."""

from __future__ import annotations

import argparse
import json

from opera.r5.config import K_SWEEP_DEFAULT, add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R5 Fixed-Document Query Oracle",
        "no_method": True,
        "r4_label": "AVAILABILITY RISES / VANILLA GLOBAL ACQUISITION FLAT",
        "question": (
            "How much teacher ranking is representable with frozen MiniLM "
            "document vectors and free per-query 384-d vectors?"
        ),
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r5.audit import run_audit
    cfg = config_from_args(ns)
    ks = tuple(int(x) for x in ns.ks.split(",")) if ns.ks else K_SWEEP_DEFAULT
    run_audit(cfg, ks=ks)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r5", description="R5 fixed-doc oracle")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R5 status")
    p = add("audit-fixed-doc", "Dense + masked query oracle in frozen V0")
    p.add_argument("--ks", default=",".join(str(x) for x in K_SWEEP_DEFAULT))

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-fixed-doc": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
