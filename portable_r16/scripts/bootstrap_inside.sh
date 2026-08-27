#!/usr/bin/env bash
# Bare Vast/SSH GPU image: system Python is often 3.8 and has no torch.
# Latest Miniforge ships 3.14, which has no PyTorch wheels — pin 3.11.
set -euo pipefail

CONDA_ROOT="${CONDA_ROOT:-/opt/conda}"
PREFIX="${CONDA_PREFIX:-/opt/opd-py}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

if [[ ! -x "${CONDA_ROOT}/bin/conda" ]]; then
  apt-get update
  apt-get install -y --no-install-recommends wget bzip2 ca-certificates git
  wget -q "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "${CONDA_ROOT}"
fi

if [[ ! -x "${PREFIX}/bin/python" ]]; then
  "${CONDA_ROOT}/bin/conda" create -y -p "${PREFIX}" python=3.11 pip
fi

export PATH="${PREFIX}/bin:${PATH}"
python -m pip install -U pip
python -m pip install numpy pyyaml
python -m pip install torch --index-url "${TORCH_INDEX}"
if [[ "${1:-}" == "--hf" ]]; then
  python -m pip install sentence-transformers transformers huggingface_hub
fi
python - <<'PY'
import sys, torch
print("python_ok", sys.version.split()[0], torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY
