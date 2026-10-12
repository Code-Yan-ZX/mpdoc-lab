#!/bin/bash
# T009 - full DocLens reproduction with the OFFICIAL code (github.com/dwzhu-pku/DocLens
# @ 1d7e6e64, see $ARTIFACT_ROOT/DocLens/OFFICIAL_COMMIT.txt + T009 PATCH markers).
# Config: backbone = our Qwen3.5-9B on vLLM (3 GPUs), data = our 1091-question
# samples.json, judge = gpt-6-luna via evaluation/evaluate_responses.py.
# Stages are resumable: conversion / MinerU parse / shards skip finished work.
set -u
REPO=/home/yzx/doct/mpdoc-lab
ART=/home/yzx/doct/artifacts
DL=$ART/DocLens
MP=$ART/envs/mpdoc/bin
DP=$ART/envs/doclens/bin
LOGS=$ART/doclens/logs
OUT=$REPO/research/results/T009
N_SHARDS=3
MODEL_NAME="qwen3.5-9b"
SERVED="Qwen/Qwen3-VL-8B-Instruct"   # name hardcoded upstream; we serve our Qwen3.5-9B under it
mkdir -p "$LOGS" "$OUT/eval"

cd "$DL"

# ---------- 0. wait for pdf->jpeg conversion ----------
until [ "$(find data/MMLongBenchDoc/documents -mindepth 2 -maxdepth 2 -name '*.jpeg' | wc -l)" -ge 6522 ]; do
  sleep 30
done
echo "conversion complete: $(find data/MMLongBenchDoc/documents -mindepth 2 -maxdepth 2 -name '*.jpeg' | wc -l) jpegs"

# ---------- 1. MinerU parse (official script, 3 GPUs) ----------
N_DOCS=$(ls data/MMLongBenchDoc/documents/*.pdf | wc -l)
N_PARSED=$(ls data/MMLongBenchDoc/documents/*/MinerU_Page1 2>/dev/null | wc -l)
if [ "$N_PARSED" -lt "$N_DOCS" ]; then
  echo "=== MinerU parsing ($N_PARSED/$N_DOCS docs done) ==="
  env PATH="$ART/envs/mineru/bin:$PATH" MINERU_MODEL_SOURCE=modelscope \
    "$DP/python" preprocess/doc_parse_parallel_mineru.py \
    --dataset_folder data/MMLongBenchDoc/documents \
    --num_gpus 3 --max_workers 6 > "$LOGS/mineru_parse.log" 2>&1
fi
echo "MinerU done: $(ls data/MMLongBenchDoc/documents/*/MinerU_Page1 2>/dev/null | wc -l)/$N_DOCS"

# ---------- 2. shard samples (if not present) ----------
for s in $(seq 0 $((N_SHARDS-1))); do
  if [ ! -f "data/MMLongBenchDoc/samples_shard$s.json" ]; then
    "$DP/python" - "$s" "$N_SHARDS" <<'EOF'
import json, sys
s, n = int(sys.argv[1]), int(sys.argv[2])
rows = json.load(open('data/MMLongBenchDoc/samples.json'))
# round-robin over docs so each shard sees whole documents (better vLLM prefix reuse)
docs = sorted({r['doc_id'] for r in rows})
shard_docs = set(docs[s::n])
out = [r for r in rows if r['doc_id'] in shard_docs]
json.dump(out, open(f'data/MMLongBenchDoc/samples_shard{s}.json', 'w'), ensure_ascii=False, indent=1)
print(f'shard {s}: {len(out)} questions, {len(shard_docs)} docs')
EOF
  fi
done

# ---------- 3. launch vLLM servers ----------
for i in 0 1 2; do
  port=$((8000+i))
  if curl -s --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then continue; fi
  env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
    CUDA_VISIBLE_DEVICES=$i nohup "$MP/vllm" serve /home/yzx/doct/artifacts/models/Qwen3.5-9B \
      --served-model-name "$SERVED" --max-model-len 131072 \
      --gpu-memory-utilization 0.92 --trust-remote-code --port "$port" \
      --limit-mm-per-prompt '{"image":128}' --enable-prefix-caching \
      > "$LOGS/vllm_gpu$i.log" 2>&1 &
done
for i in 0 1 2; do
  port=$((8000+i))
  until curl -s --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; do sleep 10; done
  echo "vLLM port $port READY"
done

# ---------- 4. DocLens end-to-end per shard ----------
for s in $(seq 0 $((N_SHARDS-1))); do
  port=$((8000+s))
  env QWEN_BASE_URL="http://127.0.0.1:$port/v1" QWEN_API_KEY=EMPTY QWEN_MODEL_NAME="$SERVED" \
    nohup "$DP/python" main.py \
      --dataset_name MMLongBenchDoc --split_name "samples_shard$s" \
      --phase1_input_mode use_ocr --phase1_input_pages all --phase1_candidate_num 8 \
      --phase2_input_mode use_element_localizer --phase2_input_pages pgnav_all_located_pages \
      --phase2_candidate_num 8 \
      --model_name "$MODEL_NAME" --phase_name end2end \
      --exp_name "t009_shard$s" > "$LOGS/end2end_shard$s.log" 2>&1 &
done
wait
echo "end2end done: $(ls results_*/MMLongBenchDoc/t009_shard*.json 2>/dev/null | wc -l)/3 shards"

# ---------- 5. merge + build judge input ----------
"$DP/python" "$REPO/src/doclens/t009_official_metrics.py" 3

# ---------- 6. judge with gpt-6-luna ----------
env PYTHONPATH=$REPO "$MP/python" evaluation/evaluate_responses.py \
  --results_file "$OUT/eval/doclens_results.json" \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file "$OUT/eval/doclens_eval_gpt6luna.jsonl" \
  --model gpt-6-luna --base_url https://llm-api.net/v1 \
  --api_key_file "$ART/secrets/gpt41_key" \
  --max_tokens 512 --add_notanswerable --n_jobs 64 \
  > "$LOGS/eval_gpt6luna.log" 2>&1

python3 - <<'EOF'
import json
rows=[json.loads(l) for l in open('/home/yzx/doct/mpdoc-lab/research/results/T009/eval/doclens_eval_gpt6luna.jsonl')]
sc=[r['score'] for r in rows if 'score' in r]
print('FINAL gpt-6-luna acc =', round(100*sum(sc)/len(sc),2), f'({len(sc)} rows)')
EOF

# ---------- 7. free GPUs ----------
pkill -f "vllm serve /home/yzx/doct/artifacts/models/Qwen3.5-9B" 2>/dev/null
echo "=== T009 complete, GPUs freed $(date) ==="
