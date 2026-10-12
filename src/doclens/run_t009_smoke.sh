#!/bin/bash
# T009 - smoke run: parse 2 docs (MinerU) -> 1 vLLM server -> 5 questions
# end-to-end (nav n=8 -> answer n=8 -> adjudicate) -> metrics + judge check.
set -u
REPO=/home/yzx/doct/mpdoc-lab
ART=/home/yzx/doct/artifacts
MP=$ART/envs/mpdoc/bin
LOGDIR=$ART/doclens/logs
OUT=$REPO/research/results/T009
mkdir -p "$LOGDIR" "$OUT/nav" "$OUT/answer" "$OUT/final" "$OUT/eval" "$OUT/smoke"
cd "$REPO"

# 1. parse 2 docs on GPU0 (skipped if already parsed)
env MINERU_MODEL_SOURCE=modelscope "$MP/python" src/doclens/parse_docs.py \
  --limit 2 --device 0 2>&1 | tee "$LOGDIR/parse_smoke.log"

# 2. one server on GPU0 port 8000
if ! curl -s --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
    CUDA_VISIBLE_DEVICES=0 nohup "$MP/vllm" serve /home/yzx/doct/artifacts/models/Qwen3.5-9B \
      --served-model-name docmemo-model --max-model-len 131072 \
      --gpu-memory-utilization 0.92 --trust-remote-code --port 8000 \
      --limit-mm-per-prompt '{"image":128}' --enable-prefix-caching \
      > "$LOGDIR/vllm_smoke.log" 2>&1 &
  until curl -s --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; do sleep 10; done
fi
echo "server READY"

# 3. pipeline on first 5 questions (single shard)
for stage in nav answer adjudicate; do
  "$MP/python" src/doclens/run_doclens.py --stage $stage --shard 0 --n_shards 1 \
    --workers 5 --n_samples 8 --limit 5 \
    --base_url http://127.0.0.1:8000/v1 2>&1 | tee "$LOGDIR/smoke_$stage.log"
done

# 4. metrics (1 shard) + move smoke artefacts aside
"$MP/python" src/doclens/t009_metrics.py 1
cp "$OUT/eval/doclens_results.json" "$OUT/smoke/doclens_results.json"
cp "$OUT/metrics.json" "$OUT/smoke/metrics.json"

# 5. judge the 5 smoke answers
env PYTHONPATH=$REPO "$MP/python" evaluation/evaluate_responses.py \
  --results_file "$OUT/smoke/doclens_results.json" \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file "$OUT/smoke/doclens_eval_gpt6luna.jsonl" \
  --model gpt-6-luna --base_url https://llm-api.net/v1 \
  --api_key_file "$ART/secrets/gpt41_key" \
  --max_tokens 512 --add_notanswerable --n_jobs 8

python3 - <<'EOF'
import json
rows=[json.loads(l) for l in open('/home/yzx/doct/mpdoc-lab/research/results/T009/smoke/doclens_eval_gpt6luna.jsonl')]
for r in rows:
    print(r.get('doc_id','')[:20], '| gt:', r.get('ground_truth'), '| pred:', r.get('predicted_answer'), '| score:', r.get('score'))
EOF
echo "SMOKE DONE"
