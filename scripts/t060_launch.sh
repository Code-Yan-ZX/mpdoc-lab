#!/usr/bin/env bash
set -euo pipefail
cd /home/yzx/doct/mpdoc-lab
T060_PYTHON=/home/yzx/doct/artifacts/T057/venv/bin/python
T060_TRAIN_PYTHON=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
if [[ ! -f research/results/T060/selection.json ]]; then
  "$T060_PYTHON" -m src.t060.prepare prepare
fi
if [[ ! -f /home/yzx/doct/artifacts/T060/vision/data_manifest.json ]]; then
  "$T060_TRAIN_PYTHON" -m src.t060.train_equivariance prepare
fi
if [[ ! -f /home/yzx/doct/artifacts/T060/vision/selectors/relation.json ]]; then
  "$T060_TRAIN_PYTHON" -m src.t060.vision train-selector
fi
"$T060_PYTHON" -m unittest src.t060.test_inference src.t060.test_navigation src.t060.test_client src.t060.test_analysis -q
"$T060_TRAIN_PYTHON" -m unittest src.t060.test_vision -q
if [[ ! -f research/results/T060/plan.json ]]; then
  "$T060_PYTHON" -m src.t060.prepare freeze
fi
exec "$T060_PYTHON" -u -m src.t060.controller --execute
