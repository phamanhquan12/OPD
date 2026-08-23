#!/usr/bin/env python3
"""Build Colab exec for R12-A1 (ladder / index / calibrate / grid / analyze)."""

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

PKGS = ('v12', 'r12')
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
import shutil
import sys
import tarfile
from pathlib import Path

PAYLOAD_B64 = "@@PAYLOAD_B64@@"
ACTION = "@@R12_ACTION@@"
WHICH = "@@R12_WHICH@@"
SMOKE = "@@R12_SMOKE@@"

V12_DRIVE = Path("/content/drive/MyDrive/OPD/v12")
R12_DRIVE = Path("/content/drive/MyDrive/OPD/r12")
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


def sync_indexes_to_drive() -> None:
    src = HOT / "index"
    dst = V12_DRIVE / "index"
    dst.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        return
    for p in src.iterdir():
        if p.suffix not in {".npy", ".json"}:
            continue
        target = dst / p.name
        if target.exists() and target.stat().st_size == p.stat().st_size:
            continue
        print(f"[r12-colab] copy index {p.name} -> Drive ({p.stat().st_size/1e9:.2f} GB)", flush=True)
        shutil.copy2(p, target)


def main() -> None:
    import torch
    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive not mounted")
    print(f"[r12-colab] Drive OK cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    R12_DRIVE.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    if not (HOT / ".ready").exists():
        raise RuntimeError("hot root missing — remount Drive and bootstrap /content/v12hot")
    os.environ["V12_ROOT"] = str(HOT)
    os.environ["R12_ROOT"] = str(R12_DRIVE)
    index_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from r12.cli import main as r12main
    common = [
        "--v12-root", str(HOT), "--r12-root", str(R12_DRIVE),
        "--device", device, "--index-device", index_device,
        "--encode-batch", "256", "--teacher-batch", "128", "--seed", "13",
    ]
    if SMOKE == "1":
        common.append("--smoke")

    def run(args):
        print("[r12-colab] python -m r12 " + " ".join(args), flush=True)
        try:
            r12main(args)
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise RuntimeError(f"r12 failed: {exc.code!r}") from exc

    action = ACTION
    if action == "ladder":
        run(["a1-ladder", *common])
    elif action == "index":
        run(["a1-index", *common, "--which", WHICH])
        sync_indexes_to_drive()
    elif action == "calibrate":
        run(["a1-calibrate", *common])
    elif action == "grid":
        run(["a1-grid", *common])
        sync_indexes_to_drive()
    elif action == "analyze":
        run(["a1-analyze", *common])
    elif action == "audit":
        run(["a1-pipeline-audit", *common])
    elif action == "validate":
        run(["a1-validate", *common])
    elif action == "pilot":
        run(["a1-pilot", *common])
    elif action == "a12":
        run(["a12", *common])
    elif action == "all":
        run(["a1-ladder", *common])
        gate = json.loads((R12_DRIVE / "reports" / "r12_a1_ladder.json").read_text(encoding="utf-8"))
        if not gate.get("gate", {}).get("proceed_to_indexes"):
            print("[r12-colab] ladder gate failed; stopping before indexes", flush=True)
            return
        run(["a1-index", *common, "--which", "all"])
        sync_indexes_to_drive()
        run(["a1-calibrate", *common])
        run(["a1-validate", *common])
        print("[r12-colab] A1.1 finished; 54-cell grid is not auto-launched", flush=True)
    else:
        raise RuntimeError(f"unknown action {action}")

    print("[r12-colab] ACTION DONE " + action, flush=True)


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
    ap.add_argument("--out", default="/tmp/_gen_r12.py")
    ap.add_argument("--action", default="ladder",
                    choices=["ladder", "index", "calibrate", "grid", "analyze",
                             "audit", "validate", "pilot", "a12", "all"])
    ap.add_argument("--which", default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    text = RUNNER.replace(PLACEHOLDER, base64.b64encode(build_payload()).decode("ascii"))
    text = text.replace(ACTION_PH, args.action)
    text = text.replace(WHICH_PH, args.which)
    text = text.replace(SMOKE_PH, "1" if args.smoke else "0")
    out = Path(args.out)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) action={args.action}")


if __name__ == "__main__":
    main()
