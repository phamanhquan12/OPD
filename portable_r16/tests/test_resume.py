from __future__ import annotations

from pathlib import Path

from opd_diag.lifecycle import atomic_write_json, resume_identity_ok


def test_resume_rejects_changed_index_hash(tmp_path: Path):
    run = tmp_path / "run"
    atomic_write_json(run / "environment.json", {"index_sha256": "aaa"})
    try:
        resume_identity_ok(run, {"index_sha256": "bbb"})
        raised = False
    except RuntimeError:
        raised = True
    assert raised
