"""SQLite teacher cache. Frozen teacher => scores never change."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class TeacherCache:
    def __init__(self, path: Path, teacher_id: str):
        self.teacher_id = teacher_id
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=60.0)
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

    def get(self, qid: str, docid: str):
        row = self.conn.execute(
            "SELECT score FROM scores WHERE teacher_id=? AND qid=? AND docid=?",
            (self.teacher_id, qid, docid),
        ).fetchone()
        return None if row is None else float(row[0])

    def put(self, qid: str, docid: str, score: float) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO scores(teacher_id, qid, docid, score) VALUES (?,?,?,?)",
            (self.teacher_id, qid, docid, float(score)),
        )
        self.conn.commit()
