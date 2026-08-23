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
  local timeout="${3:-43200}"
  echo "Executing R7 on ${COLAB_SESSION_NAME}; log=${log}"
  set +e
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "${gen}" \
    --timeout "${timeout}" 2>&1 | tee "${log}"
  rc="${PIPESTATUS[0]}"
  set -e
  exit "${rc}"
}

if [[ "${ACTION}" == "cheap" ]]; then
  python3 "${ROOT_DIR}/scripts/build_r7_colab.py" --out "/tmp/_gen_r7_cheap.py" --skip-neural
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r7-cheap-$(date -u +%Y%m%dT%H%M%SZ).txt"
  run_exec "/tmp/_gen_r7_cheap.py" "${log}" 3600
fi

if [[ "${ACTION}" == "audit" || "${ACTION}" == "r7" ]]; then
  python3 "${ROOT_DIR}/scripts/build_r7_colab.py" --out "/tmp/_gen_r7_audit.py"
  mkdir -p "${ROOT_DIR}/colab_logs"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r7-$(date -u +%Y%m%dT%H%M%SZ).txt"
  run_exec "/tmp/_gen_r7_audit.py" "${log}" "${COLAB_EXEC_TIMEOUT:-43200}"
fi

echo "usage: $0 cheap|audit"
exit 2
