#!/usr/bin/env bash
# R15-A0 Colab. Do not allocate a new VM; reuse COLAB_SESSION_NAME.
# Usage (WSL):
#   wsl --cd /mnt/d/OPD bash scripts/r15_colab.sh a0
#   wsl --cd /mnt/d/OPD bash scripts/r15_colab.sh status
#   wsl --cd /mnt/d/OPD bash scripts/r15_colab.sh a0-analyze
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"

run_exec() {
  local gen="$1"
  local log="$2"
  local timeout="${3:-7200}"
  local tmp_log="/tmp/$(basename "$log")"
  echo "Executing R15 ${ACTION} on ${COLAB_SESSION_NAME}; log=${log}"
  : > "${tmp_log}"
  tail -F "${tmp_log}" > "${log}" 2>/dev/null &
  local tail_pid=$!
  set +e
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "${gen}" \
    --timeout "${timeout}" 2>&1 | tee "${tmp_log}"
  rc="${PIPESTATUS[0]}"
  set -e
  sleep 1
  kill "${tail_pid}" 2>/dev/null || true
  wait "${tail_pid}" 2>/dev/null || true
  cp -f "${tmp_log}" "${log}" || true
  exit "${rc}"
}

mkdir -p "${ROOT_DIR}/colab_logs"

if [[ "${ACTION}" == "a0" || "${ACTION}" == "status" || "${ACTION}" == "a0-analyze" || "${ACTION}" == "a0-meaning" || "${ACTION}" == "a0b" || "${ACTION}" == "a0b-analyze" ]]; then
  extra=()
  if [[ "${ACTION}" == "a0" || "${ACTION}" == "a0b" ]] && [[ "${2:-}" == "smoke" ]]; then
    extra+=(--smoke)
  fi
  python3 "${ROOT_DIR}/scripts/build_r15_colab.py" --out "/tmp/_gen_r15.py" \
    --action "${ACTION}" "${extra[@]+"${extra[@]}"}"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r15-${ACTION}-$(date -u +%Y%m%dT%H%M%SZ).txt"
  timeout=7200
  if [[ "${ACTION}" == "status" || "${ACTION}" == "a0-analyze" || "${ACTION}" == "a0-meaning" || "${ACTION}" == "a0b-analyze" ]]; then
    timeout=180
  fi
  run_exec "/tmp/_gen_r15.py" "${log}" "${timeout}"
fi

echo "usage: $0 a0|status|a0-analyze|a0-meaning|a0b|a0b-analyze"
exit 2
