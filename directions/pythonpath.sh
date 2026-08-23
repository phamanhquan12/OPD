#!/usr/bin/env bash
# source this file, or: export PYTHONPATH="$(python "$(dirname "$0")/set_pythonpath.py"):$PYTHONPATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$(python "${ROOT}/set_pythonpath.py")${PYTHONPATH:+:$PYTHONPATH}"
echo "PYTHONPATH=$PYTHONPATH"
