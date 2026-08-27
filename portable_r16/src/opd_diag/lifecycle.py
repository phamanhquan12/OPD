"""Atomic writes, heartbeats, resume identity."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def append_event(run_dir: Path, event: dict[str, Any]) -> None:
    event = dict(event)
    event.setdefault("ts", time.time())
    path = run_dir / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def heartbeat(run_dir: Path, **extra: Any) -> None:
    payload = {"ts": time.time(), **extra}
    atomic_write_json(run_dir / "heartbeat.json", payload)


def mark(run_dir: Path, name: str) -> None:
    (run_dir / name).write_text("", encoding="utf-8")


RESUME_KEYS = (
    "image_digest",
    "config_sha256",
    "student_revision",
    "corpus_sha256",
    "index_sha256",
    "query_split_sha256",
)


def resume_identity_ok(run_dir: Path, current: dict[str, str]) -> None:
    path = run_dir / "environment.json"
    if not path.exists():
        return
    prev = json.loads(path.read_text(encoding="utf-8"))
    for key in RESUME_KEYS:
        if prev.get(key) and current.get(key) and prev[key] != current[key]:
            raise RuntimeError(f"resume rejected: {key} changed ({prev[key]} != {current[key]})")


def refuse_overwrite(run_dir: Path) -> None:
    if (run_dir / "SUCCESS").exists() or (run_dir / "FAILED").exists():
        raise RuntimeError(
            f"refusing to overwrite finished run {run_dir}. Preserve failed runs; use a new --run-id."
        )
