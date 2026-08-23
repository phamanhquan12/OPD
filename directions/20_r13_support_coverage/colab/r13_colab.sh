#!/usr/bin/env bash
# R13-A0 Colab. Do not allocate a new VM; reuse COLAB_SESSION_NAME.
# Usage (WSL):
#   wsl --cd /mnt/d/OPD bash scripts/r13_colab.sh a0
#   wsl --cd /mnt/d/OPD bash scripts/r13_colab.sh status
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"

run_exec() {
  local gen="$1"
  local log="$2"
  local timeout="${3:-14400}"
  # Tee to WSL ext4 first. Direct tee onto /mnt/d (DrvFS) can block the Colab
  # stdout pipe for hours while the kernel keeps running.
  local tmp_log="/tmp/$(basename "$log")"
  echo "Executing R13 ${ACTION} on ${COLAB_SESSION_NAME}; log=${log}"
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

if [[ "${ACTION}" == "a0" || "${ACTION}" == "status" || "${ACTION}" == "b1" \
   || "${ACTION}" == "b1-analyze" ]]; then
  extra=()
  if [[ "${ACTION}" == "a0" && "${2:-}" == "smoke" ]]; then
    extra+=(--smoke)
  fi
  if [[ "${ACTION}" == "b1" && "${2:-}" == "smoke" ]]; then
    extra+=(--smoke)
  fi
  python3 "${ROOT_DIR}/scripts/build_r13_colab.py" --out "/tmp/_gen_r13.py" \
    --action "${ACTION}" "${extra[@]+"${extra[@]}"}"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r13-${ACTION}-$(date -u +%Y%m%dT%H%M%SZ).txt"
  timeout=14400
  if [[ "${ACTION}" == "status" || "${ACTION}" == "b1-analyze" ]]; then
    timeout=180
  fi
  if [[ "${ACTION}" == "b1" ]]; then
    timeout=43200
  fi
  run_exec "/tmp/_gen_r13.py" "${log}" "${timeout}"
fi

echo "usage: $0 a0|status|b1|b1-analyze"
exit 2
