#!/usr/bin/env python3
"""Build self-extracting Colab exec for V13 Stage A (spectrum diagnosis).

Packs opera/v12 + opera/v13. Reuses V12 hot root / checkpoints / H1 CSVs.
Does not modify V12 confirmatory verdicts.
"""

from __future__ import annotations

import argparse
import base64
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPD = ROOT / "On-Policy-Distill"
CODE_FILES = (
    "encode.py",
    "a0.py",
    "ce_score.py",
    "prep_data.py",
    "prep_train.py",
    "eval_trecdl.py",
)
PLACEHOLDER = "@@PAYLOAD_B64@@"


def build_payload() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(OPD / "opera" / "__init__.py", arcname="opera/__init__.py")
        for pkg in ("v12", "v13"):
            base = OPD / "opera" / pkg
            for p in sorted(base.rglob("*")):
                if p.name.startswith(".") or "__pycache__" in p.parts:
                    continue
                if p.is_file() and p.suffix in {".py", ".md", ".sh"}:
                    tar.add(p, arcname=p.relative_to(OPD).as_posix())
        code = OPD / "opera" / "code"
        for name in CODE_FILES:
            tar.add(code / name, arcname=f"opera/code/{name}")
    return buf.getvalue()


RUNNER = r'''
from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

PAYLOAD_B64 = "@@PAYLOAD_B64@@"

V12_ROOT = "/content/drive/MyDrive/OPD/v12"
V13_ROOT = "/content/drive/MyDrive/OPD/v13"
SRC = Path("/content/v12src")
HF_HOME = V12_ROOT + "/hf"


def unpack() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(PAYLOAD_B64)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        try:
            tar.extractall(SRC, filter="data")
        except TypeError:
            tar.extractall(SRC)
    drop = [n for n in sys.modules
            if n == "opera" or n.startswith("opera.")
            or n in {"eval_trecdl", "prep_data", "prep_train", "encode", "a0", "ce_score"}]
    for name in drop:
        del sys.modules[name]


def pip_extra() -> None:
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        print("[v13-colab] pandas/pyarrow already present", flush=True)
        return
    except ImportError:
        pass
    print("[v13-colab] installing pandas pyarrow", flush=True)
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"],
        capture_output=True, text=True,
    )
    if r.stdout:
        print(r.stdout, flush=True)
    if r.stderr:
        print(r.stderr, flush=True)
    r.check_returncode()


def materialize_hot_root(drive_root: str) -> str:
    import shutil
    import time

    drive = Path(drive_root)
    hot = Path("/content/v12hot")
    marker = hot / ".ready"
    if marker.exists() and (hot / "data" / "corpus.jsonl").exists() and (hot / "index").exists():
        print(f"[v13-colab] hot root ready: {hot}", flush=True)
        return str(hot)

    print("[v13-colab] materializing Drive corpus/index to local SSD...", flush=True)
    t0 = time.time()
    hot.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "teacher_cache", "hf", "trecdl", "beir"):
        src, dst = drive / name, hot / name
        src.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            continue
        dst.symlink_to(src, target_is_directory=True)

    dsrc, ddst = drive / "data", hot / "data"
    ddst.mkdir(parents=True, exist_ok=True)
    heavy = {"corpus.jsonl", "corpus.offsets.npy", "corpus_ids.json"}
    for p in sorted(dsrc.iterdir()):
        target = ddst / p.name
        if target.exists():
            continue
        if p.name in heavy:
            print(f"[v13-colab] copy {p.name}...", flush=True)
            shutil.copy2(p, target)
        else:
            if p.is_file():
                shutil.copy2(p, target)
            else:
                shutil.copytree(p, target, dirs_exist_ok=True)

    isrc, idst = drive / "index", hot / "index"
    if not idst.exists():
        print("[v13-colab] copy index...", flush=True)
        shutil.copytree(isrc, idst, dirs_exist_ok=True)
    marker.write_text("ok", encoding="utf-8")
    print(f"[v13-colab] hot ready in {time.time()-t0:.1f}s", flush=True)
    return str(hot)


def run_v13(args: list[str]) -> None:
    from opera.v13.cli import main as v13main
    print("[v13-colab] python -m opera.v13 " + " ".join(args), flush=True)
    try:
        v13main(args)
    except SystemExit as exc:
        if exc.code in (0, None):
            return
        raise RuntimeError(f"opera.v13 {args[0]} failed: {exc.code!r}") from exc


def main() -> None:
    import torch

    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive is not mounted at /content/drive/MyDrive")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[v13-colab] Drive OK cuda={torch.cuda.is_available()} gpu={gpu}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    Path(V13_ROOT).mkdir(parents=True, exist_ok=True)
    Path(HF_HOME).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    pip_extra()

    # Solver gate before science
    run_v13(["test-solver"])

    hot = materialize_hot_root(V12_ROOT)
    os.environ["V12_ROOT"] = hot
    os.environ["V13_ROOT"] = V13_ROOT
    index_device = "cuda" if torch.cuda.is_available() else "cpu"

    # Confirm H1 artifacts exist (frozen; do not recollect)
    h1 = Path(hot) / "runs" / "h1"
    csvs = sorted(h1.glob("*.csv")) if h1.is_dir() else []
    print(f"[v13-colab] H1 CSVs under {h1}: {[p.name for p in csvs]}", flush=True)
    if not csvs:
        raise RuntimeError("missing V12 H1 CSVs — cannot run Stage A reconstruction")

    run_v13([
        "diagnose-spectrum",
        "--root", V13_ROOT,
        "--v12-root", hot,
        "--device", "cuda",
        "--index-device", index_device,
        "--encode-batch", "512",
        "--teacher-batch", "64",
        "--seed", "13",
    ])
    marker = Path(V13_ROOT) / "stage_a_done.json"
    marker.write_text(
        '{"status":"ok","label":"v13_reconstruct_v12_h1_geometry","track":"exploratory"}',
        encoding="utf-8",
    )
    print("[v13-colab] STAGE A DONE", flush=True)


if __name__ == "__main__":
    main()
'''.lstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/_gen_v13_stage_a.py")
    args = ap.parse_args()
    out = Path(args.out)
    payload = base64.b64encode(build_payload()).decode("ascii")
    if PLACEHOLDER not in RUNNER:
        raise SystemExit("runner placeholder missing")
    text = RUNNER.replace(PLACEHOLDER, payload)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
