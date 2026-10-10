#!/bin/bash
# T005 chain: wait for contrastive gen -> run contrastive pipeline -> judge with deepseek-flash
cd /home/yzx/doct/mpdoc-lab
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
# 1. wait for generation to finish (ok or >=1085 ok lines)
until grep -q "^\[done\]" research/results/T005/logs/gen_contrastive.log 2>/dev/null; do sleep 60; done
N_OK=$($PY -c "
import json
n=0
for l in open('research/results/T005/contrastive_summaries.jsonl'):
    try: n+=bool(json.loads(l).get('ok'))
    except: pass
print(n)")
echo "[chain] gen done, ok=$N_OK" >> research/results/T005/logs/chain.log
# 2. run the contrastive pipeline (identical config to R2)
env -u http_proxy -u https_proxy -u all_proxy PYTHONPATH=/home/yzx/doct/mpdoc-lab \
  $PY src/t005/run_contrastive_pipeline.py \
  >> research/results/T005/logs/pipeline.log 2>&1
echo "[chain] pipeline done $(date)" >> research/results/T005/logs/chain.log
# 3. judge with deepseek-flash
env -u http_proxy -u https_proxy -u all_proxy \
  $PY evaluation/evaluate_responses.py \
  --results_file research/results/T005/contrastive_results.json \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file research/results/T005/contrastive_eval_deepseekflash.jsonl \
  --model deepseek-flash --base_url https://api.deepseek.com \
  --api_key_file .deepseek_api_key --max_tokens 4096 \
  --add_notanswerable --n_jobs 256 \
  >> research/results/T005/logs/judge.log 2>&1
echo "[chain] judge done $(date)" >> research/results/T005/logs/chain.log
# 4. selection metrics (local)
$PY scripts/t005_selection_metrics.py >> research/results/T005/logs/chain.log 2>&1
echo "[chain] all done $(date)" >> research/results/T005/logs/chain.log
