from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import requests


BEIR_BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, *, timeout: int = 600) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, timeout)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            shutil.copyfileobj(response.raw, handle)
    temporary.replace(destination)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if resolved not in target.parents and target != resolved:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        bundle.extractall(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="BEIR corpus name, e.g. scifact")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    corpus = args.corpus
    archive = args.data_dir / f"{corpus}.zip"
    root = args.data_dir / corpus
    url = BEIR_BASE + f"{corpus}.zip"
    if not archive.exists():
        print(f"downloading {url}", flush=True)
        download(url, archive)
    if not (root / "corpus.jsonl").exists():
        print(f"extracting {archive}", flush=True)
        safe_extract(archive, args.data_dir)
        # BEIR archives extract to a nested folder named <corpus>; flatten if needed.
        nested = args.data_dir / corpus
        if not (nested / "corpus.jsonl").exists():
            # Some archives extract to beir/<corpus>; handle one level.
            for candidate in (
                args.data_dir / "beir" / corpus,
                nested / corpus,
            ):
                if (candidate / "corpus.jsonl").exists():
                    for item in candidate.iterdir():
                        shutil.move(str(item), str(nested / item.name))
                    if candidate.parent != nested:
                        candidate.parent.rmdir() if False else None

    manifest = {
        "corpus": corpus,
        "dataset_url": url,
        "dataset_archive": str(archive.resolve()),
        "dataset_archive_sha256": sha256(archive),
        "corpus_root": str(root.resolve()),
        "corpus_sha256": sha256(root / "corpus.jsonl"),
        "queries_sha256": sha256(root / "queries.jsonl"),
        "qrels": {
            split: sha256(root / "qrels" / f"{split}.tsv")
            for split in ("train", "dev", "test")
            if (root / "qrels" / f"{split}.tsv").exists()
        },
    }
    out = args.data_dir / f"{corpus}_asset_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())