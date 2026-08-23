"""V16 CLI — transport variance decomposition only."""

from __future__ import annotations

import argparse
import json

from opera.v16.config import add_common_args, config_from_args


def _cfg(ns):
    return config_from_args(ns)


def cmd_status(ns):
    print(json.dumps({
        "track": "V16-A Transport Variance Decomposition",
        "no_method": True,
        "closed": {
            "V15_QOPD": "NOT_SUPPORTED",
            "V13_SCT": "NOT_SUPPORTED",
            "V14_R_param": "NULL",
        },
        "question": "ICC: is harm intrinsic to source updates or A-B interaction?",
        "v12": {"h1": "PASS", "h2": "INCONCLUSIVE", "csr_unlocked": False},
    }, indent=2), flush=True)


def cmd_diagnose(ns):
    from opera.v16.diagnose import run_stage_a
    cfg = _cfg(ns)
    smoke = bool(getattr(ns, "smoke", False))
    outs = run_stage_a(cfg, smoke=smoke)
    print(f"[v16] diagnose-transport done n_ckpts={len(outs)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.v16", description="V16 transport variance")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "Lineage / locks")
    p = add("diagnose-transport", "V16-A repeated-probe mu/sigma/pi + ICC")
    p.add_argument("--smoke", action="store_true",
                   help="N=32 M=16 at step 2000 only")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "diagnose-transport": cmd_diagnose}[ns.cmd](ns)


if __name__ == "__main__":
    main()
