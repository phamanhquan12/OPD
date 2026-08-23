"""R8 CLI — identifiable-subspace audit."""

from __future__ import annotations

import argparse
import json

from opera.r8.config import K_SWEEP_DEFAULT, add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R8 Identifiable-Subspace Audit",
        "no_method": True,
        "question": (
            "Does the min-change teacher-compatible correction in row(X_q), "
            "preserving ker(X_q) from z0, retain more of the 0.70 ranking oracle "
            "than min-norm-from-zero or free-z RKL/FKL/score?"
        ),
        "kill": (
            "If min-change does not beat min-norm, and RKL/FKL rewind does not "
            "recover ranking, stop this direction."
        ),
        "not_a_method": [
            "pairwise constraints",
            "ReFIT-style query-vector optimization",
            "L2 regularization to z0",
            "encoder regression onto z*",
        ],
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r8.audit import run_audit
    cfg = config_from_args(ns)
    ks = tuple(int(x) for x in ns.ks.split(",")) if ns.ks else K_SWEEP_DEFAULT
    run_audit(cfg, ks=ks)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r8", description="R8 identifiable subspace")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R8 status")
    p = add("audit-identifiable", "Min-norm vs min-change vs free-z RKL/FKL/score")
    p.add_argument("--ks", default=",".join(str(x) for x in K_SWEEP_DEFAULT))

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-identifiable": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
