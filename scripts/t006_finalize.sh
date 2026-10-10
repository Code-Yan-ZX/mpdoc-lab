#!/bin/bash
# T006 finalizer: wait for pilot -> results file -> judge with deepseek-flash -> compare vs R2 subset
cd /home/yzx/doct/mpdoc-lab
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
until grep -q "^\[done\]" research/results/T006/logs/pilot.log 2>/dev/null; do sleep 60; done
$PY - <<'PYEOF'
import json
recs=[json.loads(l) for l in open('research/results/T006/sufficiency_results.jsonl')]
out=[{"input":{"doc_id":r["doc_id"],"question":r["question"],"evidence_pages":r.get("gt_evidence_pages") or []},
      "final_answer":r.get("final_answer") or "",
      "relevant_pages":r.get("pages_used") or []} for r in recs if not r.get("skip")]
with open('research/results/T006/sufficiency_results.json','w') as f:
    json.dump(out,f,ensure_ascii=False,indent=1)
print("converted", len(out))
PYEOF
env -u http_proxy -u https_proxy -u all_proxy \
  $PY evaluation/evaluate_responses.py \
  --results_file research/results/T006/sufficiency_results.json \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file research/results/T006/sufficiency_eval_deepseekflash.jsonl \
  --model deepseek-flash --base_url https://api.deepseek.com \
  --api_key_file .deepseek_api_key --max_tokens 4096 \
  --add_notanswerable --n_jobs 256 \
  >> research/results/T006/logs/judge.log 2>&1
$PY scripts/t006_compare.py >> research/results/T006/logs/compare.log 2>&1
echo "[t006] finalize done $(date)" >> research/results/T006/logs/pilot.log
