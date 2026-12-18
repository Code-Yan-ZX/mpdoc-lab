#!/usr/bin/env bash
set -euo pipefail
cd /home/yzx/doct/mpdoc-lab
export PYTHONPATH="/home/yzx/doct/artifacts/T063/deps:/home/yzx/doct/artifacts/T057/extractor_deps:/home/yzx/doct/mpdoc-lab${PYTHONPATH:+:$PYTHONPATH}"
exec /home/yzx/doct/artifacts/T057/venv/bin/python -m src.t064.workflow "$@"
