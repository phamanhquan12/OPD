#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"

run_exec() {
  local gen="$1"
  local log="$2"
  local timeout="${3:-10800}"
  echo "Executing R11 on ${COLAB_SESSION_NAME}; log=${log}"
  set +e
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "${gen}" \
    --timeout "${timeout}" 2>&1 | tee "${log}"
  rc="${PIPESTATUS[0]}"
  set -e
  exit "${rc}"
}

if [[ "${ACTION}" == "smoke" ]]; then
  python3 "${ROOT_DIR}/scripts/build_r11_colab.py" --out "/tmp/_gen_r11_smoke.py" --smoke
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r11-smoke-$(date -u +%Y%m%dT%H%M%SZ).txt"
  run_exec "/tmp/_gen_r11_smoke.py" "${log}" 1800
fi

if [[ "${ACTION}" == "audit" || "${ACTION}" == "r11" ]]; then
  python3 "${ROOT_DIR}/scripts/build_r11_colab.py" --out "/tmp/_gen_r11_audit.py"
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r11-$(date -u +%Y%m%dT%H%M%SZ).txt"
  run_exec "/tmp/_gen_r11_audit.py" "${log}" "${COLAB_EXEC_TIMEOUT:-10800}"
fi

echo "usage: $0 smoke|audit"
exit 2
