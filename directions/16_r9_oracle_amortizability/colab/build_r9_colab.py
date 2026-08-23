#!/usr/bin/env python3
"""Build Colab exec for R9 oracle-correction amortizability."""

from __future__ import annotations

import argparse
import base64
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPD = ROOT / "On-Policy-Distill"
CODE_FILES = (
    "encode.py", "a0.py", "ce_score.py", "prep_data.py", "prep_train.py", "eval_trecdl.py",
)
PLACEHOLDER = "@@PAYLOAD_B64@@"


def build_payload() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(OPD / "opera" / "__init__.py", arcname="opera/__init__.py")
        for pkg in ("v12", "r1", "r2", "r5", "r9"):
            base = OPD / "opera" / pkg
            if not base.is_dir():
                continue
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
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

PAYLOAD_B64 = "@@PAYLOAD_B64@@"
V12_ROOT = "/content/drive/MyDrive/OPD/v12"
R1_ROOT = "/content/drive/MyDrive/OPD/r1"
R9_ROOT = "/content/drive/MyDrive/OPD/r9"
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
            if n == "opera" or n.startswith("opera.")
            or n in {"eval_trecdl", "prep_data", "prep_train", "encode", "a0", "ce_score"}]
    for name in drop:
        del sys.modules[name]


def pip_extra() -> None:
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        print("[r9-colab] pandas/pyarrow already present", flush=True)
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
    print(f"[r9-colab] Drive OK cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    Path(R9_ROOT).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    pip_extra()

    hot = Path("/content/v12hot")
    if not (hot / ".ready").exists():
        raise RuntimeError("hot root missing — rebind Stage-2 and remount hot cache")
    os.environ["V12_ROOT"] = str(hot)
    os.environ["R1_ROOT"] = R1_ROOT
    os.environ["R9_ROOT"] = R9_ROOT
    index_device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[r9-colab] R9 only: oracle-correction amortizability (no method).", flush=True)

    from opera.r9.cli import main as r9main
    args = [
        "audit-amortizability",
        "--root", R9_ROOT,
        "--v12-root", str(hot),
        "--r1-root", R1_ROOT,
        "--device", "cuda",
        "--index-device", index_device,
        "--encode-batch", "256",
        "--seed", "13",
        "--k", "256",
        "--n-folds", "4",
        "--encoder-steps", "@@R9_ENC_STEPS@@",
        "--mlp-steps", "2000",
    ]
    if "@@R9_SKIP_ENC@@" == "1":
        args.append("--skip-encoder")
    print("[r9-colab] python -m opera.r9 " + " ".join(args), flush=True)
    try:
        r9main(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise RuntimeError(f"r9 failed: {exc.code!r}") from exc

    (Path(R9_ROOT) / "r9_done.json").write_text(
        json.dumps({"status": "ok", "label": "oracle_correction_amortizability"}),
        encoding="utf-8",
    )
    print("[r9-colab] R9 AUDIT DONE", flush=True)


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
    ap.add_argument("--out", default="/tmp/_gen_r9_audit.py")
    ap.add_argument("--skip-encoder", action="store_true")
    ap.add_argument("--encoder-steps", default="2000")
    args = ap.parse_args()
    out = Path(args.out)
    text = RUNNER.replace(PLACEHOLDER, base64.b64encode(build_payload()).decode("ascii"))
    text = text.replace("@@R9_SKIP_ENC@@", "1" if args.skip_encoder else "0")
    text = text.replace("@@R9_ENC_STEPS@@", args.encoder_steps)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
