"""Launch one run. Failed runs are never overwritten."""

from __future__ import annotations

import hashlib
import json
import os
import signal
from pathlib import Path

import yaml

from opd_diag.config import load_yaml, protocol_path, repo_root
from opd_diag.data import prepare_smoke_corpus
from opd_diag.icrd.gate import NOT_RUN
from opd_diag.lifecycle import (
    append_event,
    atomic_write_json,
    atomic_write_text,
    heartbeat,
    mark,
    refuse_overwrite,
    resume_identity_ok,
)
from opd_diag.provenance import environment_record, sha256_file


def _config_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _install_stop(run_dir: Path) -> None:
    def handler(signum, _frame):
        heartbeat(run_dir, state="stopping", signal=int(signum))
        append_event(run_dir, {"event": "signal", "signum": int(signum)})
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGTERM, handler)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, handler)


def launch_run(
    *,
    run_id: str,
    profile: str,
    experiment: str,
    data_dir: Path,
    runs_dir: Path,
    cache_dir: Path,
    config_path: Path | None = None,
) -> dict:
    root = repo_root()
    proto_path = config_path or protocol_path(root)
    proto = load_yaml(proto_path)
    run_dir = runs_dir / run_id
    refuse_overwrite(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _install_stop(run_dir)

    prof = proto.get("profiles", {}).get(profile, {})
    resolved = {
        "run_id": run_id,
        "profile": profile,
        "experiment": experiment,
        "protocol": proto,
        "vram_frozen": {"batch": 16, "search_chunk": 4096},
        "image": os.environ.get("OPD_IMAGE", ""),
    }
    resolved_text = yaml.safe_dump(resolved, sort_keys=True)
    atomic_write_text(run_dir / "config.resolved.yaml", resolved_text)
    cfg_sha = _config_sha(resolved_text)

    manifest = prepare_smoke_corpus(data_dir)
    env = environment_record()
    env.update({
        "image_digest": os.environ.get("OPD_IMAGE", ""),
        "config_sha256": cfg_sha,
        "student_revision": proto.get("protocol", {}).get("pair", {}).get("student"),
        "corpus_sha256": json.loads(manifest.read_text(encoding="utf-8")).get("corpus_sha256"),
        "index_sha256": "exact-smoke",
        "query_split_sha256": json.loads(manifest.read_text(encoding="utf-8")).get("queries_sha256"),
    })
    resume_identity_ok(run_dir, {k: str(v) for k, v in env.items() if v is not None})
    atomic_write_json(run_dir / "environment.json", env)
    heartbeat(run_dir, state="running")
    append_event(run_dir, {"event": "launch", "profile": profile})

    from opd_diag.r16.smoke import pick_device, real_model_direct_z, synthetic_direct_z

    device = pick_device()
    steps = int(prof.get("refine_steps", proto["protocol"]["refine"]["steps"]))
    tau_s = float(proto["protocol"]["tau_s"])
    tau_t = float(proto["protocol"]["tau_t"])
    lr = float(proto["protocol"]["refine"]["lr"])
    pairs = load_yaml(root / "configs" / "model_pairs.yaml")["pairs"]["primary"]
    payload = None
    err = None
    try:
        payload = real_model_direct_z(
            device=device,
            student_id=pairs["student_id"],
            teacher_id=pairs["teacher_id"],
            k=min(8, int(proto["protocol"]["k"])),
            steps=min(steps, 8) if profile == "smoke" else min(steps, 16),
            lr=lr,
            tau_s=tau_s,
            tau_t=tau_t,
        )
        payload["student_revision"] = pairs.get("student_revision")
        payload["teacher_revision"] = pairs.get("teacher_revision")
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        payload = synthetic_direct_z(device=device, steps=min(steps, 8), lr=lr, tau_s=tau_s, tau_t=tau_t)
        payload["real_model_error"] = err

    atomic_write_json(run_dir / "smoke.json", payload)
    ok = bool(payload.get("kl_dropped") and payload.get("unit_norm_ok"))
    gates = {
        "r16_direct_z": NOT_RUN,
        "icrd": NOT_RUN,
        "adc_oprd": NOT_RUN,
    }
    status = {
        "run_id": run_id,
        "profile": profile,
        "experiment": experiment,
        "state": "completed" if ok else "failed",
        "gates": gates,
        "note": "smoke/pilot artifact; scientific nDCG gates need the MS MARCO slice",
        "invalid_for_reporting": bool(err),
    }
    atomic_write_json(run_dir / "status.json", status)
    sha_path = run_dir / "artifact.sha256"
    atomic_write_text(sha_path, sha256_file(run_dir / "smoke.json") + "  smoke.json\n")
    if ok:
        mark(run_dir, "SUCCESS")
    else:
        mark(run_dir, "FAILED")
    heartbeat(run_dir, state="idle")
    append_event(run_dir, {"event": "done", "ok": ok})
    return payload
