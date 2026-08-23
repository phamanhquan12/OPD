"""Disk-backed teacher score cache. Frozen teacher => T(q,d) never changes.

Keyed by teacher_id | qid | docid. SQLite for lookup plus an append-only JSONL
so a Colab interrupt can rebuild the DB. Recurring pairs are never rescored.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

from opera.v12._opera_code import ensure_opera_code
from opera.v12.config import V12Config, slug

ensure_opera_code()
from ce_score import Reranker  # noqa: E402


class TeacherCache:
    def __init__(self, path: Path, teacher_id: str):
        self.teacher_id = teacher_id
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.path.with_suffix(".jsonl")
        self.conn = sqlite3.connect(str(self.path), timeout=60.0)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS scores (
                   teacher_id TEXT NOT NULL,
                   qid TEXT NOT NULL,
                   docid TEXT NOT NULL,
                   score REAL NOT NULL,
                   PRIMARY KEY (teacher_id, qid, docid)
               )"""
        )
        self.conn.commit()
        self.hits = 0
        self.misses = 0
        self.mem: dict[tuple[str, str], float] = {}
        if os.environ.get("V12_TEACHER_WARM", "0") == "1":
            n = self.warm_mem()
            print(f"[v12-cache] warmed {n} scores into RAM from {self.path}", flush=True)

    def warm_mem(self) -> int:
        """Load sqlite into RAM so collect never blocks on a 512MB DB lookup."""
        n = 0
        for qid, docid, score in self.conn.execute(
            "SELECT qid, docid, score FROM scores WHERE teacher_id=?",
            (self.teacher_id,),
        ):
            self.mem[(str(qid), str(docid))] = float(score)
            n += 1
        return n

    def close(self) -> None:
        self.conn.close()

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
            "path": str(self.path),
        }

    def get_many(self, qid: str, docids: list[str]) -> dict[str, float]:
        out = {}
        missing = []
        for d in docids:
            key = (qid, d)
            if key in self.mem:
                out[d] = self.mem[key]
                self.hits += 1
            else:
                missing.append(d)
        if not missing:
            return out
        qmarks = ",".join("?" * len(missing))
        rows = self.conn.execute(
            f"SELECT docid, score FROM scores WHERE teacher_id=? AND qid=? "
            f"AND docid IN ({qmarks})",
            [self.teacher_id, qid, *missing],
        ).fetchall()
        found = {d for d, _ in rows}
        for d, s in rows:
            self.mem[(qid, d)] = float(s)
            out[d] = float(s)
            self.hits += 1
        self.misses += len(missing) - len(found)
        return out

    def put_many(self, qid: str, pairs: list[tuple[str, float]]) -> None:
        if not pairs:
            return
        self.conn.executemany(
            "INSERT OR IGNORE INTO scores(teacher_id, qid, docid, score) VALUES (?,?,?,?)",
            [(self.teacher_id, qid, d, float(s)) for d, s in pairs],
        )
        self.conn.commit()
        for d, s in pairs:
            self.mem[(qid, d)] = float(s)
        if os.environ.get("V12_TEACHER_JSONL", "1") == "0":
            return
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            for d, s in pairs:
                f.write(json.dumps({"t": self.teacher_id, "q": qid, "d": d, "s": float(s)}) + "\n")


class CachedReranker:
    def __init__(self, cfg: V12Config):
        self.cfg = cfg
        device = cfg.compute_device if torch.cuda.is_available() else "cpu"
        self.reranker = Reranker(cfg.teacher, cfg.teacher_max_length, device=device)
        cache_path = cfg.cache_dir / f"{slug(cfg.teacher)}.sqlite"
        self.cache = TeacherCache(cache_path, cfg.teacher)
        self.forward_s = 0.0
        self.n_scored = 0

    def close(self) -> None:
        self.cache.close()

    def score_slates(
        self,
        qids: list[str],
        qtexts: list[str],
        doc_ids: list[list[str]],
        doc_texts: list[list[str]],
    ) -> np.ndarray:
        """Return float32 (B, K) teacher logits. Cache hits skip the model."""
        b = len(qids)
        k = len(doc_ids[0])
        out = np.full((b, k), np.nan, dtype=np.float32)
        need_pairs: list[tuple[str, str]] = []
        need_pos: list[tuple[int, int]] = []
        for i, qid in enumerate(qids):
            got = self.cache.get_many(qid, doc_ids[i])
            for j, did in enumerate(doc_ids[i]):
                if did in got:
                    out[i, j] = got[did]
                else:
                    need_pairs.append((qtexts[i], doc_texts[i][j]))
                    need_pos.append((i, j))
        if need_pairs:
            t0 = time.time()
            scores = []
            bs = self.cfg.teacher_batch
            for s in range(0, len(need_pairs), bs):
                chunk = need_pairs[s:s + bs]
                scores.append(self.reranker.score(chunk))
            scores = np.concatenate(scores, 0)
            self.forward_s += time.time() - t0
            self.n_scored += len(need_pairs)
            grouped: dict[str, list[tuple[str, float]]] = {}
            for (i, j), sc in zip(need_pos, scores):
                out[i, j] = float(sc)
                grouped.setdefault(qids[i], []).append((doc_ids[i][j], float(sc)))
            for qid, pairs in grouped.items():
                self.cache.put_many(qid, pairs)
        if np.isnan(out).any():
            raise RuntimeError("teacher cache returned incomplete slate scores")
        return out


class FakeTeacher:
    """Deterministic stand-in for Stage-0 CPU smoke. Illegal for H1/H2/H3."""

    def __init__(self, cfg: V12Config):
        self.cfg = cfg
        self.forward_s = 0.0
        self.n_scored = 0
        self.cache = TeacherCache(cfg.cache_dir / "fake_teacher.sqlite", "fake")

    def close(self) -> None:
        self.cache.close()

    def score_slates(self, qids, qtexts, doc_ids, doc_texts) -> np.ndarray:
        out = np.empty((len(qids), len(doc_ids[0])), dtype=np.float32)
        for i, qid in enumerate(qids):
            got = self.cache.get_many(qid, doc_ids[i])
            missing = []
            for j, did in enumerate(doc_ids[i]):
                if did in got:
                    out[i, j] = got[did]
                else:
                    h = hash((qid, did)) % 100000
                    out[i, j] = (h / 100000.0) * 4.0 - 2.0
                    missing.append((did, float(out[i, j])))
            if missing:
                self.cache.put_many(qid, missing)
                self.n_scored += len(missing)
        return out


def make_teacher(cfg: V12Config, fake: bool = False):
    if fake:
        print("[v12] WARNING: FakeTeacher is illegal for H1/H2/H3", flush=True)
        return FakeTeacher(cfg)
    return CachedReranker(cfg)
