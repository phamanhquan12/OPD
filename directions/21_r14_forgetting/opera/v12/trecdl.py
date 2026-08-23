"""Fetch TREC DL 2019/2020 files without modifying opera/code/eval_trecdl.py.

NIST often returns HTTP 403 to Colab's default urllib User-Agent. Query TSVs
come from Azure; graded qrels use NIST first, then the ir-datasets mirror of
the same official files.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS  # noqa: E402

UA = "Mozilla/5.0 (compatible; CSR-OPD-v12; research download)"
TIMEOUT = 60

QREL_MIRRORS = {
    "2019qrels-pass.txt": (
        "https://mirror.ir-datasets.com/2f4be390198da108f6845c822e5ada14",
        "https://trec.nist.gov/data/deep/2019qrels-pass.txt",
    ),
    "2020qrels-pass.txt": (
        "https://mirror.ir-datasets.com/0355ccee7509ac0463e8278186cdd8d1",
        "https://trec.nist.gov/data/deep/2020qrels-pass.txt",
    ),
}


def _looks_like_qrels(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 64:
        return False
    first = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    parts = first.split()
    return len(parts) >= 4 and parts[0].isdigit() and parts[-1].lstrip("-").isdigit()


def _looks_like_queries(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 100


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        data = resp.read()
    if not data:
        raise RuntimeError(f"empty download from {url}")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


def _try_urls(urls: tuple[str, ...] | list[str], dest: Path) -> None:
    last: Exception | None = None
    for url in urls:
        print(f"[v12-trecdl] fetch {url}", flush=True)
        try:
            _download(url, dest)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last = exc
            print(f"[v12-trecdl] failed {url}: {exc}", flush=True)
            if dest.exists():
                dest.unlink()
    raise RuntimeError(f"could not download {dest.name}") from last


def ensure_trecdl(data_dir: str | os.PathLike) -> None:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for spec in YEARS.values():
        for fn, url in spec["urls"].items():
            dest = root / fn
            if fn in QREL_MIRRORS:
                if _looks_like_qrels(dest):
                    continue
                _try_urls(QREL_MIRRORS[fn], dest)
                if not _looks_like_qrels(dest):
                    raise RuntimeError(f"downloaded {fn} is not TREC qrels")
            else:
                if _looks_like_queries(dest):
                    continue
                _try_urls((url,), dest)
                if not _looks_like_queries(dest):
                    raise RuntimeError(f"downloaded {fn} is empty")
