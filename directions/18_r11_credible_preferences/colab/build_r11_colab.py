#!/usr/bin/env python3
"""Build Colab exec for R11 CP-OPD Stage A diagnostic."""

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
        for pkg in ("v12", "r10", "r11"):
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
import sys
import tarfile
from pathlib import Path

PAYLOAD_B64 = "@@PAYLOAD_B64@@"
V12_ROOT = "/content/drive/MyDrive/OPD/v12"
R11_ROOT = "/content/drive/MyDrive/OPD/r11"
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


def main() -> None:
    import torch
    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive not mounted")
    print(f"[r11-colab] Drive OK cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    Path(R11_ROOT).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)

    hot = Path("/content/v12hot")
    if not (hot / ".ready").exists():
        raise RuntimeError("hot root missing — remount Drive and bootstrap /content/v12hot")
    os.environ["V12_ROOT"] = str(hot)
    os.environ["R11_ROOT"] = R11_ROOT
    index_device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[r11-colab] Stage A diagnostic only; no RankNet / CP-OPD training.", flush=True)

    from opera.r11.cli import main as r11main
    args = [
        "audit-preferences",
        "--root", R11_ROOT, "--v12-root", str(hot),
        "--device", "cuda", "--index-device", index_device,
        "--encode-batch", "256", "--teacher-batch", "64",
        "--seed", "13", "--k", "32", "--m", "@@R11_M@@",
        "--n-queries", "@@R11_NQ@@",
    ]
    if "@@R11_SMOKE@@" == "1":
        args.append("--smoke")
    print("[r11-colab] python -m opera.r11 " + " ".join(args), flush=True)
    try:
        r11main(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise RuntimeError(f"r11 failed: {exc.code!r}") from exc

    (Path(R11_ROOT) / "r11_done.json").write_text(
        json.dumps({"status": "ok", "label": "cp_opd_stage_a"}),
        encoding="utf-8",
    )
    print("[r11-colab] R11 AUDIT DONE", flush=True)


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
    ap.add_argument("--out", default="/tmp/_gen_r11_audit.py")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-queries", default="2048")
    ap.add_argument("--m", default="8")
    args = ap.parse_args()
    out = Path(args.out)
    text = RUNNER.replace(PLACEHOLDER, base64.b64encode(build_payload()).decode("ascii"))
    text = text.replace("@@R11_SMOKE@@", "1" if args.smoke else "0")
    text = text.replace("@@R11_NQ@@", args.n_queries)
    text = text.replace("@@R11_M@@", args.m)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
