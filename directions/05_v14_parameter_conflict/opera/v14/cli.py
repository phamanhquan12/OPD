"""V14 CLI — exploratory realizability diagnostics only."""

from __future__ import annotations

import argparse
import json

from opera.v14.config import add_common_args, config_from_args


def _cfg(ns):
    return config_from_args(ns)


def cmd_status(ns):
    print(json.dumps({
        "track": "V14-A Shared Parameter Realizability",
        "v13_sct": "NOT_SUPPORTED at Stage A; Stage B locked",
        "v12": {"h1": "PASS", "h2": "INCONCLUSIVE", "csr_unlocked": False},
        "next": "diagnose-realizability on reconstructed H1 episodes",
    }, indent=2), flush=True)


def cmd_diagnose(ns):
    from opera.v14.diagnose import run_stage_a
    cfg = _cfg(ns)
    cfg.ensure_dirs()
    cap = getattr(ns, "max_episodes", None) or None
    paths = run_stage_a(cfg, max_episodes=cap)
    print(f"[v14] diagnose-realizability done n_files={len(paths)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.v14", description="V14 realizability diagnostics")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "Research lock summary")
    p = add("diagnose-realizability", "V14-A: R_param on reconstructed H1 episodes")
    p.add_argument("--max-episodes", type=int, default=0)

    ns = ap.parse_args(argv)
    if getattr(ns, "max_episodes", None) == 0:
        ns.max_episodes = None
    {"status": cmd_status, "diagnose-realizability": cmd_diagnose}[ns.cmd](ns)


if __name__ == "__main__":
    main()
