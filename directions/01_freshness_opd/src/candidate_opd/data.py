from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence


@dataclass(frozen=True)
class RetrievalDataset:
    """A small BEIR-style retrieval dataset held in memory."""

    corpus: Dict[str, str]
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, Dict[str, float]]]

    def query_ids(self, split: str) -> list[str]:
        if split not in self.qrels:
            raise KeyError(f"Unknown split {split!r}; available={sorted(self.qrels)}")
        return sorted(self.qrels[split])


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def _read_qrels(path: Path) -> Dict[str, Dict[str, float]]:
    qrels: Dict[str, Dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected qrels header in {path}: {reader.fieldnames}")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = float(row["score"])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return qrels


def load_beir_dataset(
    root: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> RetrievalDataset:
    """Load a BEIR dataset, optionally opening only named qrels splits."""

    root = Path(root)
    corpus_path = root / "corpus.jsonl"
    query_path = root / "queries.jsonl"
    qrels_dir = root / "qrels"
    if not corpus_path.exists() or not query_path.exists() or not qrels_dir.is_dir():
        raise FileNotFoundError(f"Not a BEIR dataset directory: {root}")

    corpus: Dict[str, str] = {}
    for row in _read_jsonl(corpus_path):
        did = str(row["_id"])
        title = str(row.get("title", "")).strip()
        text = str(row.get("text", "")).strip()
        corpus[did] = f"{title}\n{text}".strip()

    if splits is None:
        qrel_paths = sorted(qrels_dir.glob("*.tsv"))
    else:
        requested = tuple(dict.fromkeys(str(split) for split in splits))
        if not requested:
            raise ValueError("At least one qrels split must be requested")
        qrel_paths = [qrels_dir / f"{split}.tsv" for split in requested]
        missing = [str(path) for path in qrel_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing requested qrels files: {missing}")
    qrels = {path.stem: _read_qrels(path) for path in qrel_paths}
    requested_query_ids = (
        {qid for split_qrels in qrels.values() for qid in split_qrels}
        if splits is not None
        else None
    )
    queries = {
        str(row["_id"]): str(row["text"]).strip()
        for row in _read_jsonl(query_path)
        if requested_query_ids is None or str(row["_id"]) in requested_query_ids
    }
    if not corpus or not queries or not qrels:
        raise ValueError(f"Dataset is empty or incomplete: {root}")

    missing_queries = {
        qid for split in qrels.values() for qid in split if qid not in queries
    }
    missing_docs = {
        did for split in qrels.values() for rels in split.values() for did in rels if did not in corpus
    }
    if missing_queries or missing_docs:
        raise ValueError(
            f"Broken references: {len(missing_queries)} queries, {len(missing_docs)} documents"
        )
    return RetrievalDataset(corpus=corpus, queries=queries, qrels=qrels)
