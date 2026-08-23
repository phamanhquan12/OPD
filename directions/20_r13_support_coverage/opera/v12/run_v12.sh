#!/usr/bin/env bash
# CSR-OPD / V12 entrypoint for Colab. All paths via V12_ROOT.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8
V12_ROOT="${V12_ROOT:-$ROOT/v12_work}"
export V12_ROOT
cd "$ROOT"
exec python -m opera.v12 "$@"
