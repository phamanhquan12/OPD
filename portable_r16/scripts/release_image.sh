#!/usr/bin/env bash
# Build and push the lab image FROM A BUILD MACHINE. Never run this on the GPU host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
IMAGE_NAME="${IMAGE_NAME:-ghcr.io/phamanhquan12/opd-retrieval-lab}"
GIT_SHA="$(git -C "${ROOT}" rev-parse --short HEAD 2>/dev/null || python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('.').resolve().as_posix().encode()).hexdigest()[:12])")"
TAG="git-${GIT_SHA}"
REF="${IMAGE_NAME}:${TAG}"

echo "building ${REF} (no GPU host build)"
docker build --pull -t "${REF}" -t "${IMAGE_NAME}:latest" "${ROOT}"
echo "pushing ${REF}"
docker push "${REF}"
docker push "${IMAGE_NAME}:latest"
DIGEST="$(docker image inspect --format '{{index .RepoDigests 0}}' "${REF}")"
if [[ -z "${DIGEST}" ]]; then
  DIGEST="$(docker pull "${REF}" >/dev/null && docker image inspect --format '{{index .RepoDigests 0}}' "${REF}")"
fi
echo "DIGEST=${DIGEST}"
python - <<PY
from pathlib import Path
p = Path(r"${ROOT}/run.sh")
text = p.read_text(encoding="utf-8")
old = "PINNED_IMAGE='ghcr.io/phamanhquan12/opd-retrieval-lab:pending'"
# keep whatever current pin is
import re
new = "PINNED_IMAGE='${DIGEST}'"
text2, n = re.subn(r"PINNED_IMAGE='[^']+'", new, text, count=1)
if n != 1:
    raise SystemExit("failed to rewrite PINNED_IMAGE in run.sh")
p.write_text(text2, encoding="utf-8", newline="\n")
print("rewrote run.sh PINNED_IMAGE")
PY
echo "PINNED ${DIGEST}"
echo "Host deploy is only Dockerfile + run.sh. GPU boxes pull; they do not build."
