#!/usr/bin/env bash
set -euo pipefail
cd /home/yzx/doct/mpdoc-lab
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY=127.0.0.1,localhost
T061_PYTHON=/home/yzx/doct/artifacts/T061/env/bin/python
if [[ ! -f research/results/T061_r2/selection.json ]]; then
  "$T061_PYTHON" -m src.t061.prepare prepare
fi
"$T061_PYTHON" -m unittest discover -s src/t061 -t . -p 'test_*.py' -q
if [[ ! -f research/results/T061_r2/plan.json ]]; then
  "$T061_PYTHON" -m src.t061.prepare freeze
fi
exec "$T061_PYTHON" -u -m src.t061.controller --execute
