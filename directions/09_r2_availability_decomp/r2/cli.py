"""R2 CLI — Identifiability–Amortization Decomposition."""

from __future__ import annotations

import argparse
import json

from opera.r2.config import add_common_args, config_from_args, K_SWEEP_DEFAULT, R_SWEEP_DEFAULT


def cmd_status(ns):
    print(json.dumps({
        "stage": "R2 Identifiability–Amortization Decomposition",
        "no_method": True,
        "r1_revision": (
            "R1 shows free rank-384 DE factorization exists; does not prove "
            "amortization is the bottleneck (OPD only sees Top-K mask)."
        ),
        "three_gaps": ["representation", "identification", "amortization"],
        "red_zones": [
            "factorize CE then distill", "EmbedDistill geometry matching",
            "proKT-style projection", "generic capacity-but-KD-fails claim",
        ],
    }, indent=2), flush=True)


def cmd_decompose(ns):
    from opera.r2.decompose import run_decompose
    cfg = config_from_args(ns)
    ranks = tuple(int(x) for x in ns.ranks.split(",")) if ns.ranks else R_SWEEP_DEFAULT
    ks = tuple(int(x) for x in ns.ks.split(",")) if ns.ks else K_SWEEP_DEFAULT
    run_decompose(cfg, ranks=ranks, ks=ks)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r2", description="R2 identifiability audit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R2 status / novelty boundary")
    p = add("audit-identifiability", "Masked rank-r oracle + three-gap decomposition")
    p.add_argument("--ranks", default=",".join(str(x) for x in R_SWEEP_DEFAULT))
    p.add_argument("--ks", default=",".join(str(x) for x in K_SWEEP_DEFAULT))

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-identifiability": cmd_decompose}[ns.cmd](ns)


if __name__ == "__main__":
    main()
