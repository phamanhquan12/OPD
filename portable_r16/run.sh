#!/usr/bin/env bash
# Provider-neutral launcher. This file never docker-builds on the GPU host.
# Host (Dockerfile + this script only): pull the digest-pinned image and execute.
# Inside the image: run the experiment. Nested docker is refused.
set -euo pipefail
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL='*'

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

# Immutable lab image. Override with OPD_IMAGE only to pin a newer digest.
# scripts/release_image.sh rewrites this after a successful push.
PINNED_IMAGE='ghcr.io/phamanhquan12/opd-retrieval-lab:git-local'

DATA_DIR="${DATA_DIR:-${OPD_DATA_DIR:-${ROOT}/data}}"
RUNS_DIR="${RUNS_DIR:-${OPD_RUNS_DIR:-${ROOT}/runs}}"
CACHE_DIR="${CACHE_DIR:-${OPD_CACHE_DIR:-${ROOT}/cache}}"
SCRATCH_DIR="${SCRATCH_DIR:-${OPD_SCRATCH_DIR:-${ROOT}/scratch}}"
CONTEXT="${OPD_EXECUTION_CONTEXT:-auto}"
IMAGE="${OPD_IMAGE:-${IMAGE:-${PINNED_IMAGE}}}"
GPU="${GPU:-0}"
CONTAINER_NAME="${OPD_CONTAINER_NAME:-opd-lab}"
OPD_UID="${OPD_UID:-0}"
OPD_GID="${OPD_GID:-0}"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /opt/opd-py/bin/python ]]; then
    PYTHON=/opt/opd-py/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  else
    PYTHON=python
  fi
fi
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${CACHE_DIR}/huggingface}"
export DATA_DIR RUNS_DIR CACHE_DIR SCRATCH_DIR

in_lab_image() {
  [[ -f "${ROOT}/src/opd_diag/__init__.py" ]] || [[ -f /opt/opd/src/opd_diag/__init__.py ]]
}

docker_ok() {
  command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1
}

detect_context() {
  if [[ "${CONTEXT}" != "auto" ]]; then
    echo "${CONTEXT}"
    return
  fi
  if in_lab_image && { [[ -f /.dockerenv ]] || [[ "${OPD_EXECUTION_CONTEXT:-}" == "inside" ]]; }; then
    echo inside
    return
  fi
  if docker_ok; then
    echo host
    return
  fi
  if in_lab_image; then
    echo inside
    return
  fi
  echo host
}

usage() {
  cat <<'EOF'
Usage: ./run.sh <doctor|test|prepare|start|launch|status|logs|resume|gates|host|inside> [args]

Host (this directory should contain only Dockerfile + run.sh):
  ./run.sh doctor
  ./run.sh start --profile smoke --experiment r16_repro --run-id smoke1

The host path always `docker pull`s the digest-pinned image. It never `docker build`s.

Inside the image (Vast custom image, or docker run):
  ./run.sh inside start --profile smoke --experiment r16_repro --run-id smoke1
EOF
}

record_digest() {
  mkdir -p "${RUNS_DIR}"
  local digest=""
  digest="$(docker image inspect --format '{{index .RepoDigests 0}}' "${IMAGE}" 2>/dev/null || true)"
  if [[ -z "${digest}" ]]; then
    digest="$(docker image inspect --format '{{.Id}}' "${IMAGE}" 2>/dev/null || true)"
  fi
  if [[ -n "${digest}" ]]; then
    printf '%s\n' "${digest}" > "${RUNS_DIR}/image.digest"
    echo "image_digest=${digest}"
  fi
}

host_forward() {
  if ! docker_ok; then
    echo "host mode needs a working docker daemon so this directory can stay Dockerfile+run.sh only." >&2
    echo "set OPD_IMAGE='${IMAGE}' and either install docker, or launch the Vast/SSH instance FROM that image (no nested docker)." >&2
    exit 2
  fi
  if [[ "${IMAGE}" == *":pending" ]] || [[ -z "${IMAGE}" ]]; then
    echo "OPD_IMAGE is not digest-pinned yet (still '${IMAGE}'). Build/push happens off this GPU box." >&2
    exit 2
  fi
  echo "pulling ${IMAGE}"
  if docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "local image present; skip pull"
  else
    docker pull "${IMAGE}"
  fi
  record_digest
  mkdir -p "${DATA_DIR}" "${RUNS_DIR}" "${CACHE_DIR}" "${SCRATCH_DIR}"
  local args=("$@")
  local detach=0
  case "${args[0]:-}" in
    start|launch) detach=1 ;;
  esac
  local gpu_args=()
  if docker info 2>/dev/null | grep -qi nvidia; then
    gpu_args=(--gpus="device=${GPU}")
  else
    echo "warning: docker has no nvidia runtime; running without --gpus"
  fi
  local common=(
    "${gpu_args[@]}"
    --user "${OPD_UID}:${OPD_GID}"
    -e OPD_EXECUTION_CONTEXT=inside
    -e DATA_DIR=/data
    -e RUNS_DIR=/runs
    -e CACHE_DIR=/cache
    -e SCRATCH_DIR=/scratch
    -e HF_HOME=/cache/huggingface
    -e NVIDIA_VISIBLE_DEVICES=all
    -v "${DATA_DIR}:/data"
    -v "${RUNS_DIR}:/runs"
    -v "${CACHE_DIR}:/cache"
    -v "${SCRATCH_DIR}:/scratch"
    "${IMAGE}"
  )
  if [[ "${detach}" -eq 1 ]]; then
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker run -d --name "${CONTAINER_NAME}" "${common[@]}" "${args[@]}"
    echo "container=${CONTAINER_NAME}"
    docker logs -f "${CONTAINER_NAME}" &
    local logpid=$!
    code="$(docker wait "${CONTAINER_NAME}")"
    kill "${logpid}" >/dev/null 2>&1 || true
    wait "${logpid}" >/dev/null 2>&1 || true
    return "${code}"
  fi
  docker run --rm --name "${CONTAINER_NAME}-$$" "${common[@]}" "${args[@]}"
}

inside_python() {
  if [[ -x /opt/opd-py/bin/python ]]; then
    PYTHON=/opt/opd-py/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  fi
  "${PYTHON}" "$@"
}

inside_cmd() {
  local cmd="${1:-}"
  shift || true
  mkdir -p "${DATA_DIR}" "${RUNS_DIR}" "${CACHE_DIR}" "${SCRATCH_DIR}"
  case "${cmd}" in
    ""|-h|--help) usage; return 0 ;;
    doctor)
      echo "context=inside"
      echo "root=${ROOT}"
      echo "DATA_DIR=${DATA_DIR}"
      echo "RUNS_DIR=${RUNS_DIR}"
      echo "CACHE_DIR=${CACHE_DIR}"
      echo "SCRATCH_DIR=${SCRATCH_DIR}"
      echo "IMAGE=${IMAGE}"
      inside_python - <<'PY'
import os, sys
print("python", sys.version.split()[0])
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch", type(e).__name__, e)
print("image_digest_env", os.environ.get("OPD_IMAGE", ""))
PY
      if [[ -f "${RUNS_DIR}/image.digest" ]]; then
        echo "recorded_digest=$(cat "${RUNS_DIR}/image.digest")"
      fi
      echo "doctor_ok"
      ;;
    test)
      inside_python tests/run_cpu.py
      ;;
    start)
      inside_python -m opd_diag launch --data-dir "${DATA_DIR}" --runs-dir "${RUNS_DIR}" --cache-dir "${CACHE_DIR}" "$@"
      ;;
    prepare|launch|status|logs|resume|gates)
      inside_python -m opd_diag "${cmd}" --data-dir "${DATA_DIR}" --runs-dir "${RUNS_DIR}" --cache-dir "${CACHE_DIR}" "$@"
      ;;
    train-aqr)
      inside_python -m opd_diag train-aqr "$@"
      ;;
    *)
      usage
      return 2
      ;;
  esac
}

cmd="${1:-}"
shift || true
CTX="$(detect_context)"

case "${cmd}" in
  ""|-h|--help) usage; exit 0 ;;
  host)
    if [[ "${CTX}" == "inside" ]] && in_lab_image && { [[ -f /.dockerenv ]] || [[ ! -S /var/run/docker.sock ]]; }; then
      echo "refusing nested docker (context=inside). Run without 'host'." >&2
      exit 2
    fi
    host_forward "$@"
    ;;
  inside)
    if [[ "${CTX}" == "host" ]] && docker_ok && ! in_lab_image; then
      host_forward inside "$@"
      exit $?
    fi
    inside_cmd "$@"
    ;;
  *)
    if [[ "${CTX}" == "host" ]]; then
      host_forward "${cmd}" "$@"
    else
      inside_cmd "${cmd}" "$@"
    fi
    ;;
esac
