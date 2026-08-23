#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"

if [[ "${ACTION}" == "audit" || "${ACTION}" == "r2" ]]; then
  python3 "${ROOT_DIR}/scripts/build_r2_colab.py" --out "/tmp/_gen_r2_audit.py"
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r2-$(date -u +%Y%m%dT%H%M%SZ).txt"
  echo "Executing R2 on ${COLAB_SESSION_NAME}; log=${log}"
  set +e
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "/tmp/_gen_r2_audit.py" \
    --timeout "${COLAB_EXEC_TIMEOUT:-43200}" 2>&1 | tee "${log}"
  rc="${PIPESTATUS[0]}"
  set -e
  exit "${rc}"
fi

echo "usage: $0 audit"
exit 2
