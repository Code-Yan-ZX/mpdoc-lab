#!/bin/bash
# T005 sharded chain: 3 parallel pipeline shards -> merge -> judge -> selection metrics -> free GPUs
cd /home/yzx/doct/mpdoc-lab
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
for i in 1 2 3; do
  env -u http_proxy -u https_proxy -u all_proxy PYTHONPATH=/home/yzx/doct/mpdoc-lab \
    $PY src/t005/run_contrastive_pipeline.py \
    --input_file research/results/T005/samples_shard${i}.json \
    --output_file research/results/T005/contrastive_results_shard${i}.json \
    --tmp_summaries_dir research/results/T005/tmp_summaries_shard${i} \
    > research/results/T005/logs/pipeline_shard${i}.log 2>&1 &
  PIDS="$PIDS $!"
done
echo "[chain] 3 shards launched:[$PIDS] $(date)" >> research/results/T005/logs/chain.log
wait
echo "[chain] shards done $(date)" >> research/results/T005/logs/chain.log
# merge (dedupe by input key, shard order)
$PY - <<'PYEOF'
import json
seen, merged = set(), []
for i in (1, 2, 3):
    for r in json.load(open(f'research/results/T005/contrastive_results_shard{i}.json')):
        k = json.dumps(r['input'], sort_keys=True)
        if k not in seen:
            seen.add(k)
            merged.append(r)
with open('research/results/T005/contrastive_results.json', 'w') as f:
    json.dump(merged, f, indent=2, ensure_ascii=False)
print('merged', len(merged))
PYEOF
echo "[chain] merged $(date)" >> research/results/T005/logs/chain.log
env -u http_proxy -u https_proxy -u all_proxy \
  $PY evaluation/evaluate_responses.py \
  --results_file research/results/T005/contrastive_results.json \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file research/results/T005/contrastive_eval_deepseekflash.jsonl \
  --model deepseek-flash --base_url https://api.deepseek.com \
  --api_key_file .deepseek_api_key --max_tokens 4096 \
  --add_notanswerable --n_jobs 256 \
  > research/results/T005/logs/judge.log 2>&1
echo "[chain] judge done $(date)" >> research/results/T005/logs/chain.log
$PY scripts/t005_selection_metrics.py >> research/results/T005/logs/chain.log 2>&1
echo "[chain] all done $(date)" >> research/results/T005/logs/chain.log
