#!/usr/bin/env bash
# V12 Colab session wrapper. Avoids `bash -lc` (login shells cd to $HOME and
# drop this repo). Use from PowerShell:
#   wsl --cd /mnt/d/OPD bash scripts/v12_colab.sh mount
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
export COLAB_GPU_TYPE="${COLAB_GPU_TYPE:-G4}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${HERE}/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"

if [[ "${ACTION}" == "probe" ]]; then
  exec colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "${ROOT_DIR}/scripts/v12_colab_probe.py" --timeout 120
fi

if [[ "${ACTION}" == "stage0" || "${ACTION}" == "stage1" || "${ACTION}" == "stage2" || "${ACTION}" == "stage3" || "${ACTION}" == "stage4" ]]; then
  stage="${ACTION#stage}"
  python3 "${HERE}/build_v12_colab_stage0.py" \
    --stage "${stage}" --out "/tmp/_gen_v12_stage${stage}.py"
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-stage${stage}-$(date -u +%Y%m%dT%H%M%SZ).txt"
  echo "Executing Stage ${stage} on ${COLAB_SESSION_NAME}; log=${log}"
  set +e
  # Stage 2 train ~hours; Stage 3/4 H1/H2 also long. Default 12h.
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "/tmp/_gen_v12_stage${stage}.py" \
    --timeout "${COLAB_EXEC_TIMEOUT:-43200}" 2>&1 | tee "${log}"
  rc="${PIPESTATUS[0]}"
  set -e
  exit "${rc}"
fi

exec bash "${ROOT_DIR}/scripts/colab_session.sh" "$@"
