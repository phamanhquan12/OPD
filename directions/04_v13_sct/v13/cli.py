"""Colab-safe V13 CLI. Paths via --root / V13_ROOT and --v12-root / V12_ROOT."""

from __future__ import annotations

import argparse
import json

from opera.v13.config import add_common_args, config_from_args
from opera.v13.theory import all_propositions


def _cfg(ns):
    return config_from_args(ns)


def cmd_test_solver(ns):
    from opera.v13.tests.test_solver import run_all
    run_all()


def cmd_test_theory(ns):
    for p in all_propositions():
        print(f"[v13-theory] {p['id']}: {p['statement']}", flush=True)
    print("[v13] test-theory OK (claim boundaries listed)", flush=True)


def cmd_diagnose_spectrum(ns):
    from opera.v13.diagnose import run_stage_a
    cfg = _cfg(ns)
    cfg.ensure_dirs()
    cap = getattr(ns, "max_episodes", None) or None
    paths = run_stage_a(cfg, max_episodes=cap)
    print(f"[v13] diagnose-spectrum done n_files={len(paths)}", flush=True)


def cmd_one_step(ns):
    raise SystemExit(
        "V13 Stage B LOCKED: SCT mechanism NOT_SUPPORTED at Stage A "
        "(see colab_logs/_v13_sct_not_supported.json). Do not run one-step SCT."
    )


def cmd_train(ns):
    raise SystemExit(
        "V13 Stage C LOCKED: SCT mechanism NOT_SUPPORTED at Stage A. "
        "No SCT training. Next exploratory track is V14-A realizability."
    )


def cmd_status(ns):
    """Print research lock / lineage without touching V12 artifacts."""
    out = {
        "method": "SCT-OPD",
        "version": "v13",
        "v12_lock": {
            "headroom": "PASS",
            "h1": "PASS",
            "h2": "INCONCLUSIVE",
            "csr_unlocked": False,
            "do_not_rerun_h1_h2": True,
            "status_artifact": "colab_logs/_v12_h2_confirmatory_status.json",
        },
        "next": "Stage A: diagnose-spectrum on reconstructed H1 geometry",
        "propositions": all_propositions(),
    }
    print(json.dumps(out, indent=2), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.v13", description="SCT-OPD / V13")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("status", "Show V12 lock + V13 lineage (read-only)")
    add("test-solver", "T1–T4 solver unit tests")
    add("test-theory", "Print claim boundaries")
    p_diag = add("diagnose-spectrum", "Stage A spectral diagnosis (reconstruct H1 geometry)")
    p_diag.add_argument("--max-episodes", type=int, default=0,
                        help="Optional cap per H1 CSV (0=all); for smoke only")
    add("one-step", "Stage B one-step causal comparison (not yet enabled)")
    p_tr = add("train", "Stage C exploratory train (gated)")
    p_tr.add_argument("--arm", required=True,
                      choices=("vanilla", "independent", "svd", "sct"))

    ns = ap.parse_args(argv)
    if getattr(ns, "max_episodes", None) == 0:
        ns.max_episodes = None
    {
        "status": cmd_status,
        "test-solver": cmd_test_solver,
        "test-theory": cmd_test_theory,
        "diagnose-spectrum": cmd_diagnose_spectrum,
        "one-step": cmd_one_step,
        "train": cmd_train,
    }[ns.cmd](ns)


if __name__ == "__main__":
    main()
