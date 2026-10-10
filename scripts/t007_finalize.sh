#!/bin/bash
# T007 finalizer: wait for diag -> per-condition results files -> judge x3 -> flip analysis
cd /home/yzx/doct/mpdoc-lab
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
until grep -q "^\[done\]" research/results/T007/logs/diag.log 2>/dev/null; do sleep 60; done
$PY - <<'PYEOF'
import json
recs=[json.loads(l) for l in open('research/results/T007/swap_diag_results.jsonl')]
for cond in ["control","swap","none"]:
    out=[{"input":{"doc_id":r["doc_id"],"question":r["question"],"evidence_pages":[]},
          "final_answer":r["conditions"][cond]["final_answer"],
          "relevant_pages":r["pages"]} for r in recs if cond in r.get("conditions",{})]
    with open(f'research/results/T007/diag_{cond}_results.json','w') as f:
        json.dump(out,f,ensure_ascii=False,indent=1)
    print(cond, len(out))
PYEOF
for cond in control swap none; do
  env -u http_proxy -u https_proxy -u all_proxy \
    $PY evaluation/evaluate_responses.py \
    --results_file research/results/T007/diag_${cond}_results.json \
    --ground_truth_file data/MMLongBench/samples.json \
    --output_file research/results/T007/diag_${cond}_eval_deepseekflash.jsonl \
    --model deepseek-flash --base_url https://api.deepseek.com \
    --api_key_file .deepseek_api_key --max_tokens 4096 \
    --add_notanswerable --n_jobs 256 \
    >> research/results/T007/logs/judge.log 2>&1
done
echo "[t007] judged $(date)" >> research/results/T007/logs/diag.log
