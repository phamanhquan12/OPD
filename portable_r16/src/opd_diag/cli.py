from __future__ import annotations

import argparse
import json
from pathlib import Path

from opd_diag import AQR_LOCKED, LATENT_R_LOCKED, QWEN_LOCKED
from opd_diag.config import load_yaml, protocol_path, repo_root
from opd_diag.data import prepare_smoke_corpus
from opd_diag.icrd.gate import NOT_RUN, refuse_downstream
from opd_diag.lifecycle import resume_identity_ok
from opd_diag.provenance import environment_record


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="opd_diag", description="Portable R16 / ICRD / ADC-OPRD")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_dirs(p):
        p.add_argument("--data-dir", type=Path, default=None)
        p.add_argument("--runs-dir", type=Path, default=None)
        p.add_argument("--cache-dir", type=Path, default=None)
        return p

    add_dirs(sub.add_parser("doctor"))
    add_dirs(sub.add_parser("prepare"))
    p = add_dirs(sub.add_parser("launch"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--profile", default="smoke")
    p.add_argument("--experiment", default="r16_repro")
    p.add_argument("--config", type=Path, default=None)
    p = add_dirs(sub.add_parser("status"))
    p.add_argument("--run-id", required=True)
    p = add_dirs(sub.add_parser("logs"))
    p.add_argument("--run-id", required=True)
    p = add_dirs(sub.add_parser("resume"))
    p.add_argument("--run-id", required=True)
    add_dirs(sub.add_parser("gates"))
    p = sub.add_parser("train-aqr")
    p.add_argument("--force-debug", action="store_true")

    ns = ap.parse_args(argv)
    root = repo_root()
    proto = load_yaml(protocol_path(root))
    data_dir = ns.data_dir if getattr(ns, "data_dir", None) else (root / "data")
    runs_dir = ns.runs_dir if getattr(ns, "runs_dir", None) else (root / "runs")
    cache_dir = ns.cache_dir if getattr(ns, "cache_dir", None) else (root / "cache")

    if ns.cmd == "doctor":
        print(json.dumps({"ok": True, "env": environment_record(), "locks": {
            "aqr": AQR_LOCKED, "qwen": QWEN_LOCKED, "latent_r": LATENT_R_LOCKED,
        }}, indent=2))
        return
    if ns.cmd == "prepare":
        path = prepare_smoke_corpus(data_dir)
        print(f"wrote {path}")
        return
    if ns.cmd == "gates":
        print(json.dumps({
            "r16_direct_z": NOT_RUN,
            "icrd": NOT_RUN,
            "adc_oprd": NOT_RUN,
            "aqr": "LOCKED",
            "protocol": proto["protocol"]["name"],
        }, indent=2))
        return
    if ns.cmd == "train-aqr":
        if not ns.force_debug:
            refuse_downstream(NOT_RUN)
        print(json.dumps({"invalid_for_reporting": True, "reason": "debug override"}, indent=2))
        return
    if ns.cmd in {"launch", "status", "logs", "resume"}:
        rid = ns.run_id
        if ns.cmd == "launch":
            rid = ns.run_id or f"{ns.experiment}-{ns.profile}"
        run_dir = runs_dir / rid
        if ns.cmd == "launch":
            from opd_diag.r16.experiment import launch_run
            payload = launch_run(
                run_id=rid,
                profile=ns.profile,
                experiment=ns.experiment,
                data_dir=data_dir,
                runs_dir=runs_dir,
                cache_dir=cache_dir,
                config_path=ns.config,
            )
            print(json.dumps(payload, indent=2, default=str))
            return
        if ns.cmd == "status":
            print((run_dir / "status.json").read_text(encoding="utf-8") if (run_dir / "status.json").exists() else "{}")
            return
        if ns.cmd == "logs":
            pth = run_dir / "events.jsonl"
            print(pth.read_text(encoding="utf-8") if pth.exists() else "")
            return
        if ns.cmd == "resume":
            if not (run_dir / "status.json").exists():
                raise SystemExit(f"no run {run_dir}")
            env_path = run_dir / "environment.json"
            current = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
            resume_identity_ok(run_dir, {k: str(v) for k, v in current.items() if v is not None})
            print(f"resume ok {run_dir}")
            return


if __name__ == "__main__":
    main()
