#!/usr/bin/env python3
"""Build Colab exec for R6 Free-Query Acquisition Audit."""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path


_DIRECTIONS = Path(__file__).resolve().parents[2]
_SHARED = _DIRECTIONS / "_shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))
from colab_payload import build_payload as _snapshot_payload

PKGS = ('v12', 'r1', 'r2', 'r6')
CODE_FILES = (
    "encode.py",
    "a0.py",
    "ce_score.py",
    "prep_data.py",
    "prep_train.py",
    "eval_trecdl.py",
)


def build_payload() -> bytes:
    return _snapshot_payload(PKGS, CODE_FILES)



RUNNER = r'''
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

PAYLOAD_B64 = "@@PAYLOAD_B64@@"
V12_ROOT = "/content/drive/MyDrive/OPD/v12"
R1_ROOT = "/content/drive/MyDrive/OPD/r1"
R6_ROOT = "/content/drive/MyDrive/OPD/r6"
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
    drop = [n for n in list(sys.modules)
            if n.split('.', 1)[0] in {'r14', 'qopd', 'r11', 'v14', 'r8', 'r2', 'r16', 'r12', 'v13', 'r6', 'r10', 'r7', 'r13', 'r5', 'r9', 'r3', 'r4', 'v12', 'r15', 'v16', 'r1'}
            or n in {"eval_trecdl", "prep_data", "prep_train", "encode", "a0", "ce_score"}]
    for name in drop:
        del sys.modules[name]


def pip_extra() -> None:
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        print("[r6-colab] pandas/pyarrow already present", flush=True)
        return
    except ImportError:
        pass
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"],
        capture_output=True, text=True,
    )
    r.check_returncode()


def main() -> None:
    import torch
    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive not mounted")
    print(f"[r6-colab] Drive OK cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    Path(R6_ROOT).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    pip_extra()

    hot = Path("/content/v12hot")
    if not (hot / ".ready").exists():
        raise RuntimeError("hot root missing — rebind Stage-2 and remount hot cache")
    os.environ["V12_ROOT"] = str(hot)
    os.environ["R1_ROOT"] = R1_ROOT
    os.environ["R6_ROOT"] = R6_ROOT
    index_device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[r6-colab] R6 only: free-query reverse-KL audit (no method, no Transformer train).", flush=True)

    from r6.cli import main as r6main
    args = [
        "audit-free-query",
        "--root", R6_ROOT,
        "--v12-root", str(hot),
        "--r1-root", R1_ROOT,
        "--device", "cuda",
        "--index-device", index_device,
        "--encode-batch", "256",
        "--seed", "13",
        "--lr", "0.05",
        "--steps", "@@R6_STEPS@@",
        "--ks", "@@R6_KS@@",
    ]
    if "@@R6_PRIMARY@@" == "1":
        args.append("--primary-only")
    print("[r6-colab] python -m r6 " + " ".join(args), flush=True)
    try:
        r6main(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise RuntimeError(f"r6 failed: {exc.code!r}") from exc

    (Path(R6_ROOT) / "r6_done.json").write_text(
        json.dumps({"status": "ok", "label": "free_query_acquisition_audit"}),
        encoding="utf-8",
    )
    print("[r6-colab] R6 AUDIT DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
'''.lstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/_gen_r6_audit.py")
    ap.add_argument("--steps", default="2000")
    ap.add_argument("--ks", default="32,64,128,256")
    ap.add_argument("--primary-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    text = RUNNER.replace(PLACEHOLDER, base64.b64encode(build_payload()).decode("ascii"))
    text = text.replace("@@R6_STEPS@@", args.steps)
    text = text.replace("@@R6_KS@@", args.ks)
    text = text.replace("@@R6_PRIMARY@@", "1" if args.primary_only else "0")
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
