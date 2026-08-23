#!/usr/bin/env python3
"""Build a self-extracting Colab exec script for V12 Stage 0."""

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
        v12 = OPD / "opera" / "v12"
        for p in sorted(v12.rglob("*")):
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
STAGE = "@@STAGE@@"

V12_ROOT = "/content/drive/MyDrive/OPD/v12"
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
    # Persistent Colab kernels keep old opera.* imports; drop them so this
    # extract is what actually runs.
    drop = []
    for name in sys.modules:
        if name == "opera" or name.startswith("opera."):
            drop.append(name)
        elif name in {"eval_trecdl", "prep_data", "prep_train", "encode", "a0", "ce_score"}:
            drop.append(name)
    for name in drop:
        del sys.modules[name]


def pip_extra() -> None:
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        print("[v12-colab] pandas/pyarrow already present", flush=True)
        return
    except ImportError:
        pass
    print("[v12-colab] installing pandas pyarrow", flush=True)
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"],
        capture_output=True, text=True,
    )
    if r.stdout:
        print(r.stdout, flush=True)
    if r.stderr:
        print(r.stderr, flush=True)
    r.check_returncode()


def run_cli(args: list[str]) -> None:
    from opera.v12.cli import main as v12main

    print("[v12-colab] python -m opera.v12 " + " ".join(args), flush=True)
    try:
        v12main(args)
    except SystemExit as exc:
        if exc.code in (0, None):
            return
        print(f"[v12-colab] SystemExit: {exc.code!r}", flush=True)
        raise RuntimeError(f"opera.v12 {args[0]} failed: {exc.code!r}") from exc


def materialize_hot_root(drive_root: str) -> str:
    """Copy corpus+index to local SSD; keep runs/teacher_cache on Drive via symlink."""
    import shutil
    import time

    drive = Path(drive_root)
    hot = Path("/content/v12hot")
    marker = hot / ".ready"
    if marker.exists() and (hot / "data" / "corpus.jsonl").exists() and (hot / "index").exists():
        print(f"[v12-colab] hot root ready: {hot}", flush=True)
        return str(hot)

    print("[v12-colab] materializing Drive corpus/index to local SSD (one-time)...", flush=True)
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
        if p.name in heavy:
            if target.exists() and target.stat().st_size == p.stat().st_size:
                print(f"[v12-colab] reuse {p.name}", flush=True)
                continue
            print(f"[v12-colab] copy {p.name} ({p.stat().st_size / 1e9:.2f} GB)...", flush=True)
            shutil.copy2(p, target)
        elif not target.exists():
            target.symlink_to(p)

    isrc, idst = drive / "index", hot / "index"
    idst.mkdir(parents=True, exist_ok=True)
    for p in sorted(isrc.iterdir()):
        target = idst / p.name
        if target.exists() and target.stat().st_size == p.stat().st_size:
            print(f"[v12-colab] reuse index/{p.name}", flush=True)
            continue
        print(f"[v12-colab] copy index/{p.name} ({p.stat().st_size / 1e9:.2f} GB)...", flush=True)
        shutil.copy2(p, target)

    for name in ("stage0_done.json",):
        src = drive / name
        if src.exists() and not (hot / name).exists():
            (hot / name).symlink_to(src)

    marker.write_text("ok", encoding="utf-8")
    print(f"[v12-colab] hot root ready in {(time.time()-t0)/60:.1f} min: {hot}", flush=True)
    return str(hot)


def main() -> None:
    import traceback
    import torch

    try:
        _main()
    except Exception:
        traceback.print_exc()
        raise


def _main() -> None:
    import torch

    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive is not mounted at /content/drive/MyDrive")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[v12-colab] Drive OK cuda={torch.cuda.is_available()} gpu={gpu}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["V12_ROOT"] = V12_ROOT
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    Path(V12_ROOT).mkdir(parents=True, exist_ok=True)
    Path(HF_HOME).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    pip_extra()

    root = V12_ROOT
    index_device = "cpu"
    if STAGE in ("1", "2", "3", "4"):
        root = materialize_hot_root(V12_ROOT)
        os.environ["V12_ROOT"] = root
        index_device = "cuda" if torch.cuda.is_available() else "cpu"

    common = [
        "--root", root, "--device", "cuda", "--index-device", index_device,
        "--encode-batch", "512", "--teacher-batch", "64",
    ]
    if STAGE == "0":
        run_cli(["test-virtual-adamw", *common])
        run_cli(["test-theory", *common])
        run_cli(["prepare-data", *common])
        run_cli(["build-index", *common])
        run_cli(["calibrate", *common])
        run_cli([
            "train", *common, "--arm", "vanilla", "--steps", "50",
            "--checkpoint-every", "50", "--method-tag", "stage0_smoke_s13", "--seed", "13",
        ])
        marker = Path(V12_ROOT) / "stage0_done.json"
        marker.write_text('{"status":"ok"}', encoding="utf-8")
        print("[v12-colab] STAGE0 DONE", flush=True)
        return
    if STAGE == "1":
        run_cli(["headroom", *common])
        marker = Path(V12_ROOT) / "stage1_done.json"
        marker.write_text('{"status":"ok"}', encoding="utf-8")
        print("[v12-colab] STAGE1 DONE", flush=True)
        return
    if STAGE == "2":
        # Protocol: vanilla OPD 5000 steps; ckpts at 0/500/2000/5000 for H1.
        run_cli([
            "train", *common,
            "--arm", "vanilla", "--steps", "5000",
            "--checkpoint-every", "500",
            "--method-tag", "vanilla_s13", "--seed", "13",
        ])
        marker = Path(V12_ROOT) / "stage2_done.json"
        marker.write_text('{"status":"ok","arm":"vanilla","steps":5000,"seed":13}', encoding="utf-8")
        print("[v12-colab] STAGE2 DONE", flush=True)
        return
    if STAGE == "3":
        run_cli(["h1", *common, "--method-tag", "h1_s13", "--seed", "13"])
        marker = Path(V12_ROOT) / "stage3_h1_done.json"
        marker.write_text('{"status":"ok"}', encoding="utf-8")
        print("[v12-colab] STAGE3 H1 DONE", flush=True)
        return
    if STAGE == "4":
        # Protocol H2: held-out value of rho at mid vanilla ckpt (step 2000).
        ckpt = str(Path(root) / "runs" / "vanilla_s13" / "ckpt" / "step_002000")
        run_cli([
            "h2", *common,
            "--ckpt", ckpt,
            "--episodes", "128",
            "--tag", "h2_s13",
            "--seed", "13",
        ])
        marker = Path(V12_ROOT) / "stage4_h2_done.json"
        marker.write_text('{"status":"ok","ckpt":"step_002000","episodes":128}', encoding="utf-8")
        print("[v12-colab] STAGE4 H2 DONE", flush=True)
        return
    raise RuntimeError(f"unknown STAGE={STAGE!r}")


if __name__ == "__main__":
    main()
'''.lstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="0", choices=("0", "1", "2", "3", "4"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "scripts" / f"_gen_v12_stage{args.stage}.py"
    payload = base64.b64encode(build_payload()).decode("ascii")
    if PLACEHOLDER not in RUNNER or "@@STAGE@@" not in RUNNER:
        raise SystemExit("runner placeholder missing")
    text = RUNNER.replace(PLACEHOLDER, payload).replace("@@STAGE@@", args.stage)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) stage={args.stage}")


if __name__ == "__main__":
    main()
