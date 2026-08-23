"""Put shared download/eval helpers (ce_score, prep_data, …) on sys.path."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_shared_code() -> Path:
    start = Path(__file__).resolve().parent
    for base in [start, *start.parents]:
        for cand in (
            base / "code",
            base / "_shared" / "scripts" / "code",
            base / "scripts" / "code",
        ):
            if (cand / "ce_score.py").is_file():
                path = str(cand)
                if path not in sys.path:
                    sys.path.insert(0, path)
                return cand
    raise FileNotFoundError(
        "shared scripts/code (ce_score.py). "
        "Set PYTHONPATH to directions/_shared/scripts (see directions/REPRODUCE.md)."
    )


