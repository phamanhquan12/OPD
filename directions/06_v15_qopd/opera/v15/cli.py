"""V15 CLI — Functional-Equivalence / Q-OPD diagnostics."""

from __future__ import annotations

import argparse
import json

from opera.v15.config import add_common_args, config_from_args


def _cfg(ns):
    return config_from_args(ns)


def cmd_status(ns):
    print(json.dumps({
        "track": "V15 Functional-Equivalence OPD",
        "candidate": "Q-OPD",
        "v13_sct": "NOT_SUPPORTED",
        "v14_realizability": "NULL",
        "v12": {"h1": "PASS", "h2": "INCONCLUSIVE", "csr_unlocked": False},
        "next": "diagnose-null on reconstructed H1 episodes",
        "not_claiming": [
            "first min-norm update",
            "ideal-gradient cosine (Unmasking OPD)",
            "CSR keep/reweight",
        ],
    }, indent=2), flush=True)


def cmd_diagnose(ns):
    from opera.v15.diagnose import run_stage_a
    cfg = _cfg(ns)
    cfg.ensure_dirs()
    cap = getattr(ns, "max_episodes", None) or None
    paths = run_stage_a(cfg, max_episodes=cap)
    print(f"[v15] diagnose-null done n_files={len(paths)}", flush=True)


def cmd_train(ns):
    raise SystemExit(
        "Q-OPD training LOCKED: V15-A did NOT support h_null tracking rho "
        "(see colab_logs/_v15_stage_a_summary.json). Do not invent Q-OPD v2 from this null."
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.v15", description="V15 Q-OPD / Functional Equivalence")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "Research lock / lineage")
    p = add("diagnose-null", "V15-A: p_null / h_null vs rho on H1 episodes")
    p.add_argument("--max-episodes", type=int, default=0)
    add("train-qopd", "Q-OPD training (locked until V15-A)")

    ns = ap.parse_args(argv)
    if getattr(ns, "max_episodes", None) == 0:
        ns.max_episodes = None
    {
        "status": cmd_status,
        "diagnose-null": cmd_diagnose,
        "train-qopd": cmd_train,
    }[ns.cmd](ns)


if __name__ == "__main__":
    main()
