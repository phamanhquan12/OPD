from __future__ import annotations

from pathlib import Path

from opd_diag.data import prepare_smoke_corpus
from opd_diag.index.state_features import pre_posting_features, q_only_features
from opd_diag.lifecycle import atomic_write_json, refuse_overwrite, resume_identity_ok
import numpy as np


def test_hold_out_entire_state_no_query_leak_into_test_only():
    from opd_diag.icrd.splits import group_folds_by_query_hold_state
    tr, te = group_folds_by_query_hold_state(n_query=5, n_state=4, hold_state=2)
    assert te.size == 5
    assert tr.size == 5 * 3


def test_q_only_same_width_as_q_state():
    q = np.ones((2, 4), dtype=np.float32)
    c = np.zeros((2, 4), dtype=np.float32)
    a = q_only_features(q, c)
    b = pre_posting_features(q, c)
    assert a.shape == b.shape


def test_prepare_idempotent(tmp_path: Path):
    p1 = prepare_smoke_corpus(tmp_path)
    t1 = p1.read_text(encoding="utf-8")
    p2 = prepare_smoke_corpus(tmp_path)
    assert p1 == p2
    assert p2.read_text(encoding="utf-8") == t1


def test_paths_with_spaces(tmp_path: Path):
    d = tmp_path / "opd data dir"
    p = prepare_smoke_corpus(d)
    assert p.exists()
    assert " " in str(d)


def test_refuse_overwrite(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "SUCCESS").write_text("", encoding="utf-8")
    try:
        refuse_overwrite(run)
        raised = False
    except RuntimeError:
        raised = True
    assert raised


def test_resume_rejects_changed_index_hash(tmp_path: Path):
    run = tmp_path / "run"
    atomic_write_json(run / "environment.json", {"index_sha256": "aaa"})
    try:
        resume_identity_ok(run, {"index_sha256": "bbb"})
        raised = False
    except RuntimeError:
        raised = True
    assert raised


def test_no_credentials_in_tree():
    root = Path(__file__).resolve().parents[1]
    needles = ("hf_token=", "HF_TOKEN=", "vast_api_key", "BEGIN OPENSSH PRIVATE KEY")
    hits = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(p in path.parts for p in (".pytest_cache", "__pycache__", ".git")):
            continue
        if path.suffix.lower() not in {".py", ".sh", ".md", ".yaml", ".yml", ".txt", ".toml", ".example", ""}:
            if path.name not in {"Dockerfile", ".dockerignore", "run.sh"}:
                continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        for n in needles:
            if n in text and path.name != "test_mount_contract.py":
                hits.append(f"{path.name}:{n}")
    assert hits == []
