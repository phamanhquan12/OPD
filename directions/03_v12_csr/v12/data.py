"""MS MARCO corpus + leakage-safe query partitions for V12.

Qrels are loaded only for evaluation and headroom gates. Training iterators
never attach labels. Official MS MARCO dev/test and TREC DL queries are
excluded. Cross-partition normalized-text duplicates are removed.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from opera.v12._opera_code import ensure_opera_code
from opera.v12.config import (
    N_DESIGN,
    N_HYPOTHESIS_CONFIRM,
    PARTITION_SEED,
    V12Config,
)

ensure_opera_code()
from prep_data import fetch_matching, iter_rows, open_maybe_gz  # noqa: E402
from prep_train import load_qrels  # noqa: E402
from eval_trecdl import YEARS, load_year  # noqa: E402
from opera.v12.trecdl import ensure_trecdl  # noqa: E402

_NORM_RE = re.compile(r"[^a-z0-9 ]+")
PARTITIONS = ("design", "hypothesis_confirm", "final_train")


def norm_text(t: str) -> str:
    return _NORM_RE.sub(" ", t.lower()).strip()


def read_jsonl(path: Path) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(str(r["id"]))
            texts.append(r["text"])
    return ids, texts


def iter_corpus_jsonl(path: Path, max_docs: int = 0) -> Iterable[tuple[str, str]]:
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs and i >= max_docs:
                break
            r = json.loads(line)
            if "id" in r:
                yield str(r["id"]), r["text"]
            else:
                yield str(r.get("_id", i)), r["t"] if "t" in r else r["text"]


def prepare_full_corpus(cfg: V12Config) -> dict:
    """Write data/corpus.jsonl + corpus_ids.json for the full MS MARCO collection."""
    cfg.ensure_dirs()
    idp = cfg.data_dir / "corpus_ids.json"
    cj = cfg.data_dir / "corpus.jsonl"
    meta_p = cfg.data_dir / "corpus_meta.json"
    if idp.exists() and cj.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if cfg.max_docs and meta.get("n_docs", 0) < cfg.max_docs:
            pass
        else:
            print(f"[v12-data] corpus already present: {meta}", flush=True)
            return meta

    t0 = time.time()
    cfiles = fetch_matching("BeIR/msmarco", "corpus", [".parquet", ".jsonl.gz", ".jsonl"])
    ids = []
    n = 0
    with cj.open("w", encoding="utf-8") as f:
        for r in iter_rows(cfiles, ["_id", "title", "text"]):
            txt = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
            did = str(r["_id"])
            ids.append(did)
            f.write(json.dumps({"id": did, "text": txt}, ensure_ascii=False) + "\n")
            n += 1
            if cfg.max_docs and n >= cfg.max_docs:
                break
            if n % 1_000_000 == 0:
                print(f"[v12-data] corpus rows {n} ({(time.time()-t0)/60:.1f} min)", flush=True)
    idp.write_text(json.dumps(ids), encoding="utf-8")
    meta = {
        "n_docs": len(ids),
        "source": "BeIR/msmarco",
        "max_docs": cfg.max_docs,
        "minutes": round((time.time() - t0) / 60, 2),
        "path": str(cj),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v12-data] corpus DONE {meta}", flush=True)
    return meta


def _trecdl_qids(cfg: V12Config) -> set[str]:
    ensure_trecdl(str(cfg.trecdl_dir))
    out: set[str] = set()
    for year in YEARS:
        qids, _, _ = load_year(str(cfg.trecdl_dir), year)
        out.update(qids)
    return out


def _load_all_query_texts() -> dict[str, str]:
    qfiles = fetch_matching("BeIR/msmarco", "queries", [".parquet", ".jsonl.gz", ".jsonl"])
    out = {}
    for r in iter_rows(qfiles, ["_id", "text"]):
        out[str(r["_id"])] = r["text"]
    return out


def prepare_partitions(cfg: V12Config, seed: int = PARTITION_SEED) -> dict:
    """Split MS MARCO train qids into design / hypothesis_confirm / final_train."""
    cfg.ensure_dirs()
    part_p = cfg.data_dir / "partitions.json"
    if part_p.exists():
        meta = json.loads(part_p.read_text(encoding="utf-8"))
        print(f"[v12-data] partitions already present: "
              f"design={meta['n_design']} confirm={meta['n_hypothesis_confirm']} "
              f"train={meta['n_final_train']}", flush=True)
        return meta

    t0 = time.time()
    train_qrels = load_qrels("train")
    if not train_qrels:
        raise SystemExit("[v12-data] could not load MS MARCO train qrels")
    blocked = set()
    for sp in ("dev", "test"):
        blocked |= set(load_qrels(sp))
    blocked |= _trecdl_qids(cfg)

    qtext = _load_all_query_texts()
    blocked_texts = {norm_text(qtext[q]) for q in blocked if q in qtext}

    cand = sorted((set(train_qrels) - blocked) & set(qtext))
    rng = random.Random(seed)
    rng.shuffle(cand)

    assigned_text: set[str] = set(blocked_texts)
    buckets = {name: [] for name in PARTITIONS}
    targets = {
        "design": N_DESIGN,
        "hypothesis_confirm": N_HYPOTHESIS_CONFIRM,
        "final_train": 10 ** 12,
    }
    dropped_text = 0
    for qid in cand:
        t = qtext[qid]
        nt = norm_text(t)
        if not nt or nt in assigned_text:
            dropped_text += 1
            continue
        for name in PARTITIONS:
            if len(buckets[name]) < targets[name]:
                buckets[name].append({"id": qid, "text": t})
                assigned_text.add(nt)
                break

    for name in PARTITIONS:
        path = cfg.data_dir / f"queries_{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in buckets[name]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # qrels are stored for evaluation/headroom only — never consumed by the train rule
    eval_qrels = {qid: train_qrels[qid] for name in PARTITIONS for qid, _ in
                  ((r["id"], r["text"]) for r in buckets[name]) if qid in train_qrels}
    (cfg.data_dir / "eval_qrels_trainqueries.json").write_text(
        json.dumps(eval_qrels), encoding="utf-8"
    )

    meta = {
        "seed": seed,
        "n_design": len(buckets["design"]),
        "n_hypothesis_confirm": len(buckets["hypothesis_confirm"]),
        "n_final_train": len(buckets["final_train"]),
        "n_blocked_dev_test_trec": len(blocked),
        "n_dropped_text_dup": dropped_text,
        "n_train_qrels_total": len(train_qrels),
        "minutes": round((time.time() - t0) / 60, 2),
        "note": "qrels written to eval_qrels_trainqueries.json for evaluation only",
    }
    part_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v12-data] partitions DONE {meta}", flush=True)
    return meta


def load_partition(cfg: V12Config, name: str, max_queries: int = 0) -> tuple[list[str], list[str]]:
    path = cfg.data_dir / f"queries_{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run prepare-data")
    ids, texts = read_jsonl(path)
    n = max_queries or cfg.max_queries
    if n:
        ids, texts = ids[:n], texts[:n]
    return ids, texts


def load_eval_qrels(cfg: V12Config) -> dict[str, list[str]]:
    path = cfg.data_dir / "eval_qrels_trainqueries.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_corpus_ids(cfg: V12Config) -> list[str]:
    return json.loads((cfg.data_dir / "corpus_ids.json").read_text(encoding="utf-8"))


class CorpusTexts:
    """Row-aligned passage text. Offsets avoid loading 8.8M strings until needed."""

    def __init__(self, jsonl: Path, n_docs: int):
        self.path = Path(jsonl)
        off_path = self.path.with_suffix(".offsets.npy")
        if off_path.exists():
            self.offsets = np.load(off_path)
        else:
            print(f"[v12-data] building corpus offsets for {n_docs} docs from {self.path}",
                  flush=True)
            offsets = np.zeros(n_docs, dtype=np.int64)
            with self.path.open("rb") as f:
                for i in range(n_docs):
                    offsets[i] = f.tell()
                    f.readline()
                    if (i + 1) % 1_000_000 == 0:
                        print(f"[v12-data] offsets {i+1}/{n_docs}", flush=True)
            np.save(off_path, offsets)
            self.offsets = offsets
            print(f"[v12-data] wrote {off_path}", flush=True)
        self.n = n_docs
        self._fh = None

    def _file(self):
        if self._fh is None or self._fh.closed:
            self._fh = self.path.open("rb")
        return self._fh

    def get(self, row: int) -> str:
        f = self._file()
        f.seek(int(self.offsets[row]))
        return json.loads(f.readline())["text"]

    def gather(self, rows: np.ndarray) -> list[list[str]]:
        flat = rows.reshape(-1)
        uniq = np.unique(flat)
        f = self._file()
        table = {}
        for i in uniq:
            i = int(i)
            f.seek(int(self.offsets[i]))
            table[i] = json.loads(f.readline())["text"]
        out = []
        for r in rows:
            out.append([table[int(j)] for j in r])
        return out


def load_corpus_texts(cfg: V12Config) -> CorpusTexts:
    ids = load_corpus_ids(cfg)
    n = cfg.max_docs or len(ids)
    return CorpusTexts(cfg.data_dir / "corpus.jsonl", n)


def load_msmarco_dev(cfg: V12Config) -> tuple[list[str], list[str], dict[str, set[str]]]:
    """Official MS MARCO passage dev queries + qrels. Untouched by partitions."""
    qrels_map = load_qrels("dev")
    qtext = _load_all_query_texts()
    qids, qtexts = [], []
    gold: dict[str, set[str]] = {}
    for qid, docs in qrels_map.items():
        if qid not in qtext:
            continue
        qids.append(qid)
        qtexts.append(qtext[qid])
        gold[qid] = set(docs)
    return qids, qtexts, gold
