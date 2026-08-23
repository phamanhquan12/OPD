#!/usr/bin/env python3
"""Build Colab exec for V14-A shared parameter realizability diagnostic."""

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
        for pkg in ("v12", "v13", "v14"):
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
V14_ROOT = "/content/drive/MyDrive/OPD/v14"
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
        print("[v14-colab] pandas/pyarrow already present", flush=True)
        return
    except ImportError:
        pass
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"],
        capture_output=True, text=True,
    )
    r.check_returncode()


def materialize_hot_root(drive_root: str) -> str:
    drive = Path(drive_root)
    hot = Path("/content/v12hot")
    marker = hot / ".ready"
    if marker.exists() and (hot / "data" / "corpus.jsonl").exists() and (hot / "index").exists():
        print(f"[v14-colab] hot root ready: {hot}", flush=True)
        return str(hot)
    raise RuntimeError("hot root missing — rematerialize via a prior v12/v13 stage first")


def run_v14(args: list[str]) -> None:
    from opera.v14.cli import main as v14main
    print("[v14-colab] python -m opera.v14 " + " ".join(args), flush=True)
    try:
        v14main(args)
    except SystemExit as exc:
        if exc.code in (0, None):
            return
        raise RuntimeError(f"opera.v14 failed: {exc.code!r}") from exc


def main() -> None:
    import torch
    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        raise RuntimeError("Drive not mounted")
    print(f"[v14-colab] Drive OK cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    unpack()
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = HF_HOME
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    Path(V14_ROOT).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)
    pip_extra()

    hot = materialize_hot_root(V12_ROOT)
    os.environ["V12_ROOT"] = hot
    os.environ["V14_ROOT"] = V14_ROOT
    index_device = "cuda" if torch.cuda.is_available() else "cpu"

    h1 = Path(hot) / "runs" / "h1"
    csvs = sorted(h1.glob("*.csv")) if h1.is_dir() else []
    print(f"[v14-colab] H1 CSVs: {[p.name for p in csvs]}", flush=True)
    if not csvs:
        raise RuntimeError("missing V12 H1 CSVs")

    # Confirm V13 lock marker context
    print("[v14-colab] V13 SCT Stage B remains LOCKED (NOT_SUPPORTED). "
          "This run is realizability diagnostic only.", flush=True)

    run_v14([
        "diagnose-realizability",
        "--root", V14_ROOT,
        "--v12-root", hot,
        "--device", "cuda",
        "--index-device", index_device,
        "--encode-batch", "512",
        "--teacher-batch", "64",
        "--seed", "13",
        "--param-scope", "last2",
        "--cg-iters", "25",
        "--lambda-p", "0.01",
    ])
    marker = Path(V14_ROOT) / "stage_a_done.json"
    marker.write_text(
        '{"status":"ok","label":"v14a_shared_param_realizability","track":"exploratory",'
        '"v13_sct":"NOT_SUPPORTED"}',
        encoding="utf-8",
    )
    print("[v14-colab] STAGE A (realizability) DONE", flush=True)


if __name__ == "__main__":
    main()
'''.lstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/_gen_v14_stage_a.py")
    args = ap.parse_args()
    out = Path(args.out)
    text = RUNNER.replace(PLACEHOLDER, base64.b64encode(build_payload()).decode("ascii"))
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
