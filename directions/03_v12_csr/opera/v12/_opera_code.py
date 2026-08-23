"""Import helpers for reusable OPERA utilities. Does not modify opera/code."""

from __future__ import annotations

import sys
from pathlib import Path

_CODE = Path(__file__).resolve().parent.parent / "code"


def ensure_opera_code() -> Path:
    path = str(_CODE)
    if path not in sys.path:
        sys.path.insert(0, path)
    return _CODE
