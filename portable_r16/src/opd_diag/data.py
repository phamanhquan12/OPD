"""Pinned corpus helpers. Smoke corpus is in-tree; full MS MARCO is opt-in."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from opd_diag.r16.smoke_texts import SMOKE_DOCS, SMOKE_QUERIES


def write_manifest(data_dir: Path, payload: dict) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare_smoke_corpus(data_dir: Path) -> Path:
    """Idempotent tiny corpus used by profile=smoke. Does not fetch MS MARCO."""
    data_dir.mkdir(parents=True, exist_ok=True)
    queries = [{"id": f"q{i}", "text": t} for i, t in enumerate(SMOKE_QUERIES)]
    docs = [{"id": f"d{i}", "text": t} for i, t in enumerate(SMOKE_DOCS)]
    q_path = data_dir / "queries.jsonl"
    d_path = data_dir / "corpus.jsonl"
    q_blob = "".join(json.dumps(r, sort_keys=True) + "\n" for r in queries)
    d_blob = "".join(json.dumps(r, sort_keys=True) + "\n" for r in docs)
    q_hash = _sha256_text(q_blob)
    d_hash = _sha256_text(d_blob)
    existing = data_dir / "manifest.json"
    if existing.exists():
        prev = json.loads(existing.read_text(encoding="utf-8"))
        if prev.get("queries_sha256") == q_hash and prev.get("corpus_sha256") == d_hash:
            return existing
    q_path.write_text(q_blob, encoding="utf-8")
    d_path.write_text(d_blob, encoding="utf-8")
    return write_manifest(
        data_dir,
        {
            "status": "smoke",
            "n_queries": len(queries),
            "n_docs": len(docs),
            "queries_sha256": q_hash,
            "corpus_sha256": d_hash,
            "note": "Full BeIR/msmarco + TREC DL is a later --download on a host with disk.",
        },
    )


def prepare_stub(data_dir: Path) -> Path:
    return prepare_smoke_corpus(data_dir)
