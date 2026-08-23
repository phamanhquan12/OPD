"""R6 CLI — Free-query acquisition audit."""

from __future__ import annotations

import argparse
import json

from opera.r6.config import K_SWEEP_DEFAULT, add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R6 Free-Query Acquisition Audit",
        "no_method": True,
        "question": (
            "Can independent per-query vectors extract the available teacher "
            "structure under reverse-KL OPD, or is the failure the shared encoder?"
        ),
        "fork": {
            "C_free_query_KL(256)≈0.70 and C_student≈0": "NEURAL_AMORTIZATION",
            "C_free_query_KL(256)≈0": "OPD_INTERFACE_FAILURE",
        },
        "novelty_boundary": (
            "Not a method. Do not ship query-vector optimization from reranker "
            "feedback (TOUR/ReFIT) from this audit."
        ),
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r6.audit import run_audit
    cfg = config_from_args(ns)
    ks = tuple(int(x) for x in ns.ks.split(",")) if ns.ks else K_SWEEP_DEFAULT
    run_audit(cfg, ks=ks, primary_only=bool(getattr(ns, "primary_only", False)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r6", description="R6 free-query audit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R6 status")
    p = add("audit-free-query", "Independent z_i under reverse-KL OPD")
    p.add_argument("--ks", default=",".join(str(x) for x in K_SWEEP_DEFAULT))
    p.add_argument("--primary-only", action="store_true")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-free-query": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
