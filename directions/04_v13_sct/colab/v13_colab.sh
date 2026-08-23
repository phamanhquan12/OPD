#!/usr/bin/env bash
# V13 Colab wrapper. Prefer rebound Stage-2 session; never allocate a new GPU
# just because probe 404'd local CLI state.
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"

if [[ "${ACTION}" == "stage-a" || "${ACTION}" == "stage_a" || "${ACTION}" == "a" ]]; then
  python3 "${ROOT_DIR}/scripts/build_v13_colab_stage_a.py" --out "/tmp/_gen_v13_stage_a.py"
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-v13a-$(date -u +%Y%m%dT%H%M%SZ).txt"
  echo "Executing V13 Stage A on ${COLAB_SESSION_NAME}; log=${log}"
  set +e
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "/tmp/_gen_v13_stage_a.py" \
    --timeout "${COLAB_EXEC_TIMEOUT:-43200}" 2>&1 | tee "${log}"
  rc="${PIPESTATUS[0]}"
  set -e
  exit "${rc}"
fi

if [[ "${ACTION}" == "status" ]]; then
  exec colab --auth=adc status -s "${COLAB_SESSION_NAME}"
fi

echo "usage: $0 {stage-a|status}"
exit 2
