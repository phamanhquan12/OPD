"""R9 CLI — oracle-correction amortizability."""

from __future__ import annotations

import argparse
import json

from opera.r9.config import add_common_args, config_from_args


def cmd_status(ns):
    print(json.dumps({
        "stage": "R9 Oracle-Correction Amortizability",
        "no_method": True,
        "question": (
            "Given a new query, can a shared function predict the R5 globally "
            "useful teacher correction without seeing that query's oracle z*?"
        ),
        "fork": {
            "C_amortized_oracle ≈ 0.5–0.7": "reusable correction; OPD interface failure",
            "C_amortized_oracle ≈ 0": "query-specific; do not go ReFIT / TTT-Embed / BAGEL",
        },
        "not_a_method": [
            "test-time query-vector optimization",
            "learned global/task/query correction state",
            "GP reconstruction of relevance",
            "N vs K budget allocation as a method",
            "encoder regression onto z* as a deployed method",
        ],
    }, indent=2), flush=True)


def cmd_audit(ns):
    from opera.r9.audit import run_audit
    run_audit(config_from_args(ns))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.r9", description="R9 amortizability")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "R9 status")
    add("audit-amortizability", "Cross-fit predictors of R5 z* from the query")

    ns = ap.parse_args(argv)
    {"status": cmd_status, "audit-amortizability": cmd_audit}[ns.cmd](ns)


if __name__ == "__main__":
    main()
