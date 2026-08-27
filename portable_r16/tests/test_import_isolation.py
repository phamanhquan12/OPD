from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN = {
    "v12", "v13", "v14", "v15", "v16", "qopd",
    "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9",
    "r10", "r11", "r12", "r13", "r14", "r15", "r16",
    "opera", "directions",
}


def test_no_sibling_imports():
    root = Path(__file__).resolve().parents[1] / "src"
    hits = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            for n in names:
                if n in FORBIDDEN:
                    hits.append(f"{path.name}: import {n}")
    assert hits == []


def test_help():
    from opd_diag.cli import main
    try:
        main(["--help"])
    except SystemExit as e:
        assert e.code in (0, None)
