"""Pack snapshot packages into a Colab self-extracting tarball.

GitHub layout: ``directions/_shared/scripts/{v12,code}`` plus one unique
package per direction folder (``qopd/``, ``r16/``, …). Unpacks as sibling
top-level packages so ``import v12`` / ``import qopd`` work with PYTHONPATH
set to the extract root.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

DIRECTIONS = Path(__file__).resolve().parent.parent

CODE_FILES_DEFAULT = (
    "encode.py",
    "a0.py",
    "ce_score.py",
    "prep_data.py",
    "prep_train.py",
    "eval_trecdl.py",
)


def find_pkg(name: str, directions: Path | None = None) -> Path:
    root = directions or DIRECTIONS
    if name == "v12":
        shared = root / "_shared" / "scripts" / "v12"
        if shared.is_dir():
            return shared
        csr = root / "03_v12_csr" / "v12"
        if csr.is_dir():
            return csr
    elif name == "code":
        code = root / "_shared" / "scripts" / "code"
        if code.is_dir():
            return code
    elif name == "qopd":
        q = root / "06_v15_qopd" / "qopd"
        if q.is_dir():
            return q
    hits = sorted(p for p in root.glob(f"[0-9][0-9]_*/{name}") if p.is_dir())
    if hits:
        return hits[0]
    raise FileNotFoundError(f"package {name!r} not found under {root}")


def add_tree(tar: tarfile.TarFile, src: Path, arcname: str) -> None:
    for path in sorted(src.rglob("*")):
        if path.name.startswith(".") or "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix in {".py", ".md", ".sh"}:
            tar.add(path, arcname=f"{arcname}/{path.relative_to(src).as_posix()}")


def build_payload(
    pkgs: tuple[str, ...] | list[str],
    code_files: tuple[str, ...] | list[str] = CODE_FILES_DEFAULT,
    *,
    directions: Path | None = None,
) -> bytes:
    root = directions or DIRECTIONS
    mapped = tuple("qopd" if p == "v15" else p for p in pkgs)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for pkg in mapped:
            add_tree(tar, find_pkg(pkg, root), pkg)
        code = find_pkg("code", root)
        for name in code_files:
            src = code / name
            if src.is_file():
                tar.add(src, arcname=f"code/{name}")
    return buf.getvalue()
