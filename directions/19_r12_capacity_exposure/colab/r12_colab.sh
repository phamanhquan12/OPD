#!/usr/bin/env bash
# R12-A1 Colab. Do not allocate a new VM here; reuse COLAB_SESSION_NAME.
# Usage (WSL):
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh ladder
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh index
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh calibrate
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh grid
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh analyze
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh validate
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh pilot
#   wsl --cd /mnt/d/OPD bash scripts/r12_colab.sh a12
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
export COLAB_SESSION_NAME="${COLAB_SESSION_NAME:-v12-csropd}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
ACTION="${1:-help}"
WHICH="${2:-all}"

run_exec() {
  local gen="$1"
  local log="$2"
  local timeout="${3:-43200}"
  echo "Executing R12 ${ACTION} on ${COLAB_SESSION_NAME}; log=${log}"
  set +e
  colab --auth=adc exec -s "${COLAB_SESSION_NAME}" \
    -f "${gen}" \
    --timeout "${timeout}" 2>&1 | tee "${log}"
  rc="${PIPESTATUS[0]}"
  set -e
  exit "${rc}"
}

mkdir -p "${ROOT_DIR}/colab_logs"

if [[ "${ACTION}" == "ladder" || "${ACTION}" == "index" || "${ACTION}" == "calibrate" \
   || "${ACTION}" == "grid" || "${ACTION}" == "analyze" || "${ACTION}" == "audit" \
   || "${ACTION}" == "validate" || "${ACTION}" == "pilot" || "${ACTION}" == "a12" \
   || "${ACTION}" == "all" ]]; then
  extra=()
  if [[ "${ACTION}" == "index" ]]; then
    extra+=(--which "${WHICH}")
  fi
  python3 "${ROOT_DIR}/scripts/build_r12_colab.py" --out "/tmp/_gen_r12.py" \
    --action "${ACTION}" "${extra[@]+"${extra[@]}"}"
  log="${ROOT_DIR}/colab_logs/${COLAB_SESSION_NAME}-r12-${ACTION}-$(date -u +%Y%m%dT%H%M%SZ).txt"
  # ladder ~30-90m; index hours; grid many hours
  timeout=43200
  if [[ "${ACTION}" == "ladder" || "${ACTION}" == "calibrate" || "${ACTION}" == "analyze" ]]; then
    timeout=10800
  fi
  if [[ "${ACTION}" == "audit" || "${ACTION}" == "validate" || "${ACTION}" == "pilot" ]]; then
    timeout=21600
  fi
  if [[ "${ACTION}" == "a12" ]]; then
    timeout=43200
  fi
  run_exec "/tmp/_gen_r12.py" "${log}" "${timeout}"
fi

echo "usage: $0 ladder|index [small|base|large]|calibrate|grid|analyze|audit|validate|pilot|a12|all"
exit 2
