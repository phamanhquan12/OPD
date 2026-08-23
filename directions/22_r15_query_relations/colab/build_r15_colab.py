#!/usr/bin/env python3
"""Build Colab exec for R15-A0 (OPERA geometry preflight). Packs v12+r12+r13+r14+r15."""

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

PKGS = ('v12', 'r12', 'r13', 'r14', 'r15')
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
import os
import sys
import tarfile
from pathlib import Path

PAYLOAD_B64 = "@@PAYLOAD_B64@@"
ACTION = "@@R15_ACTION@@"
SMOKE = "@@R15_SMOKE@@"

V12_DRIVE = Path("/content/drive/MyDrive/OPD/v12")
R12_DRIVE = Path("/content/drive/MyDrive/OPD/r12")
R13_DRIVE = Path("/content/drive/MyDrive/OPD/r13")
R14_DRIVE = Path("/content/drive/MyDrive/OPD/r14")
R15_DRIVE = Path("/content/drive/MyDrive/OPD/r15")
SRC = Path("/content/v12src")
HF_HOME = str(V12_DRIVE / "hf")
HOT = Path("/content/v12hot")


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


def main() -> None:
    import torch
    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive not mounted")
    print(f"[r15-colab] Drive OK cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    R15_DRIVE.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    if not (HOT / ".ready").exists():
        raise RuntimeError("hot root missing — remount Drive and bootstrap /content/v12hot")
    os.environ["V12_ROOT"] = str(HOT)
    os.environ["R12_ROOT"] = str(R12_DRIVE)
    os.environ["R13_ROOT"] = str(R13_DRIVE)
    os.environ["R14_ROOT"] = str(R14_DRIVE)
    os.environ["R15_ROOT"] = str(R15_DRIVE)
    tcache = HOT / "r13_tcache"
    tcache.mkdir(parents=True, exist_ok=True)
    os.environ["V12_CACHE_DIR"] = str(tcache)
    os.environ["V12_TEACHER_JSONL"] = "0"
    os.environ["V12_TEACHER_WARM"] = "1"
    print(f"[r15-colab] V12_CACHE_DIR={tcache} jsonl=0 warm=1", flush=True)
    index_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from r15.cli import main as r15main
    common = [
        "--v12-root", str(HOT), "--r12-root", str(R12_DRIVE),
        "--r13-root", str(R13_DRIVE), "--r15-root", str(R15_DRIVE),
        "--device", device, "--index-device", index_device,
        "--encode-batch", "256", "--teacher-batch", "128", "--seed", "13",
    ]
    if SMOKE == "1":
        common.append("--smoke")

    def run(args):
        print("[r15-colab] python -m r15 " + " ".join(args), flush=True)
        try:
            r15main(args)
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise RuntimeError(f"r15 failed: {exc.code!r}") from exc

    action = ACTION
    if action == "a0":
        run(["a0", *common])
    elif action == "a0-analyze":
        run(["a0-analyze", *common])
    elif action == "a0-meaning":
        run(["a0-meaning", *common])
    elif action == "a0b":
        run(["a0b", *common])
    elif action == "a0b-analyze":
        run(["a0b-analyze", *common])
    elif action == "status":
        run(["status"])
    else:
        raise RuntimeError(f"unknown action {action}")

    print("[r15-colab] ACTION DONE " + action, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1) from None
'''.lstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/_gen_r15.py")
    ap.add_argument("--action", default="a0", choices=["a0", "status", "a0-analyze", "a0-meaning", "a0b", "a0b-analyze"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    text = RUNNER.replace(PLACEHOLDER, base64.b64encode(build_payload()).decode("ascii"))
    text = text.replace(ACTION_PH, args.action)
    text = text.replace(SMOKE_PH, "1" if args.smoke else "0")
    out = Path(args.out)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) action={args.action}")


if __name__ == "__main__":
    main()
