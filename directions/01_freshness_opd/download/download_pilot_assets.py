from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from huggingface_hub import snapshot_download


DATASET_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
TEACHER_REPO = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            shutil.copyfileobj(response.raw, handle)
    temporary.replace(destination)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if resolved_destination not in target.parents and target != resolved_destination:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        bundle.extractall(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    archive = args.data_dir / "nfcorpus.zip"
    dataset_root = args.data_dir / "nfcorpus"
    if not archive.exists():
        print(f"Downloading {DATASET_URL}")
        download(DATASET_URL, archive)
    if not (dataset_root / "corpus.jsonl").exists():
        print(f"Extracting {archive}")
        safe_extract(archive, args.data_dir)

    teacher_dir = args.model_dir / "ms-marco-MiniLM-L-6-v2"
    if not (teacher_dir / "model.safetensors").exists() and not (
        teacher_dir / "pytorch_model.bin"
    ).exists():
        print(f"Downloading {TEACHER_REPO}")
        snapshot_download(
            repo_id=TEACHER_REPO,
            local_dir=teacher_dir,
            allow_patterns=[
                "*.json",
                "*.txt",
                "*.model",
                "*.safetensors",
                "*.bin",
            ],
        )

    manifest = {
        "dataset_url": DATASET_URL,
        "dataset_archive": str(archive.resolve()),
        "dataset_sha256": sha256(archive),
        "teacher_repo": TEACHER_REPO,
        "teacher_dir": str(teacher_dir.resolve()),
        "teacher_files": {
            path.name: sha256(path)
            for path in sorted(teacher_dir.iterdir())
            if path.is_file()
        },
    }
    manifest_path = args.data_dir / "pilot_asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

