#!/bin/bash
# T009 - full DocLens pipeline: parse (MinerU) -> nav -> answer -> adjudicate
# -> assemble -> gpt-6-luna judge. 3 GPUs; resumable at every stage.
set -u
REPO=/home/yzx/doct/mpdoc-lab
ART=/home/yzx/doct/artifacts
MP=$ART/envs/mpdoc/bin
LOGDIR=$ART/doclens/logs
OUT=$REPO/research/results/T009
mkdir -p "$LOGDIR" "$OUT/nav" "$OUT/answer" "$OUT/final" "$OUT/eval"

cd "$REPO"

# ---------- Phase 1: document parsing (MinerU, one process per GPU) ----------
n_parsed=$(ls "$ART/doclens/parse" 2>/dev/null | wc -l)
if [ "$n_parsed" -lt 135 ]; then
  echo "=== parsing documents with MinerU ($n_parsed/135 done) ==="
  for s in 0 1 2; do
    env MINERU_MODEL_SOURCE=modelscope \
      nohup "$MP/python" src/doclens/parse_docs.py --shard $s --n_shards 3 \
      --device $s > "$LOGDIR/parse_shard$s.log" 2>&1 &
  done
  wait
  echo "parsing done: $(ls "$ART/doclens/parse" | wc -l)/135"
fi

# ---------- Phase 2: launch QA servers ----------
bash src/doclens/serve_t009.sh || exit 1

# ---------- Phase 3: pipeline stages (shard s -> server port 8000+s) ----------
for stage in nav answer adjudicate; do
  echo "=== stage $stage $(date) ==="
  for s in 0 1 2; do
    nohup "$MP/python" src/doclens/run_doclens.py --stage $stage \
      --shard $s --n_shards 3 --workers 8 --n_samples 8 \
      --base_url "http://127.0.0.1:$((8000 + s))/v1" \
      > "$LOGDIR/${stage}_shard$s.log" 2>&1 &
  done
  wait
done

# ---------- Phase 4: assemble + judge ----------
"$MP/python" src/doclens/t009_metrics.py 3
env PYTHONPATH=$REPO "$MP/python" evaluation/evaluate_responses.py \
  --results_file "$OUT/eval/doclens_results.json" \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file "$OUT/eval/doclens_eval_gpt6luna.jsonl" \
  --model gpt-6-luna --base_url https://llm-api.net/v1 \
  --api_key_file "$ART/secrets/gpt41_key" \
  --max_tokens 512 --add_notanswerable --n_jobs 64 \
  > "$LOGDIR/eval_gpt6luna.log" 2>&1

echo "=== final metrics ==="
python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open('/home/yzx/doct/mpdoc-lab/research/results/T009/eval/doclens_eval_gpt6luna.jsonl')]
scores = [r['score'] for r in rows if 'score' in r]
print('n =', len(scores), 'acc =', round(100*sum(scores)/len(scores), 2))
EOF

# ---------- Phase 5: free GPUs ----------
pkill -f "vllm serve /home/yzx/doct/artifacts/models/Qwen3.5-9B" 2>/dev/null
echo "=== T009 complete, GPUs freed $(date) ==="
