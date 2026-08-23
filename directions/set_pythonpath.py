#!/usr/bin/env python3
"""Print a PYTHONPATH that makes ``python -m v12`` / ``python -m qopd`` work.

Usage (bash):
  export PYTHONPATH="$(python directions/set_pythonpath.py)${PYTHONPATH:+:$PYTHONPATH}"

Usage (PowerShell):
  $env:PYTHONPATH = python directions/set_pythonpath.py
"""

from __future__ import annotations

import os
from pathlib import Path

SKIP = {"01_freshness_opd", "02_v1_v11_fpd"}


def parts(root: Path | None = None) -> list[str]:
    here = root or Path(__file__).resolve().parent
    out = [str(here / "_shared" / "scripts"), str(here / "_shared")]
    for child in sorted(here.iterdir()):
        if child.is_dir() and child.name[:2].isdigit() and child.name not in SKIP:
            out.append(str(child))
    return out


def main() -> None:
    print(os.pathsep.join(parts()))


if __name__ == "__main__":
    main()
