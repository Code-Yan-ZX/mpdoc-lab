#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec /home/yzx/doct/artifacts/T057/venv/bin/python -u -m src.t062.workflow --execute "$@"
