#!/bin/bash
# T009 smoke run with OFFICIAL DocLens code:
#   1 doc MinerU parse -> 1 vLLM server -> 5 questions end2end -> metrics -> judge.
set -u
REPO=/home/yzx/doct/mpdoc-lab
ART=/home/yzx/doct/artifacts
DL=$ART/DocLens
MP=$ART/envs/mpdoc/bin
DP=$ART/envs/doclens/bin
LOGS=$ART/doclens/logs
OUT=$REPO/research/results/T009
SERVED="Qwen/Qwen3-VL-8B-Instruct"
mkdir -p "$LOGS" "$OUT/smoke"
cd "$DL"

# 1. MinerU-parse the first 1 doc not yet parsed (official script, 1 GPU)
DOC=$(for d in data/MMLongBenchDoc/documents/*/; do
  [ -d "$d/MinerU_Page1" ] || { echo "$d"; break; }
done)
echo "smoke parsing: $DOC"
env PATH="$ART/envs/mineru/bin:$PATH" MINERU_MODEL_SOURCE=modelscope CUDA_VISIBLE_DEVICES=0 \
  "$DP/python" - "$DOC" <<'EOF'
import sys, subprocess, os, glob
doc = sys.argv[1].rstrip('/')
env = dict(os.environ, MINERU_TABLE_ENABLE='false')
r = subprocess.run(['/home/yzx/doct/artifacts/envs/mineru/bin/mineru', '-p', doc, '-o', doc],
                   env=env, text=True, capture_output=True)
print('mineru rc:', r.returncode)
print(r.stderr[-800:] if r.returncode else 'OK')
EOF
echo "--- MinerU output structure:"
ls "$DOC" | head -8
ls "$DOC/MinerU_Page1/" 2>/dev/null || echo "MISSING MinerU_Page1"

# 2. one vLLM server (GPU0)
if ! curl -s --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
    CUDA_VISIBLE_DEVICES=0 nohup "$MP/vllm" serve /home/yzx/doct/artifacts/models/Qwen3.5-9B \
      --served-model-name "$SERVED" --max-model-len 131072 \
      --gpu-memory-utilization 0.92 --trust-remote-code --port 8000 \
      --limit-mm-per-prompt '{"image":128}' --enable-prefix-caching \
      > "$LOGS/vllm_smoke.log" 2>&1 &
  until curl -s --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; do sleep 10; done
fi
echo "vLLM READY"

# 3. 5-question smoke shard (questions from the parsed doc)
"$DP/python" - <<'EOF'
import json
rows = json.load(open('data/MMLongBenchDoc/samples.json'))
doc = None
import os, glob
for d in sorted(glob.glob('data/MMLongBenchDoc/documents/*/MinerU_Page1')):
    doc = os.path.basename(os.path.dirname(d)); break
sub = [r for r in rows if r['doc_id'] == doc][:5]
json.dump(sub, open('data/MMLongBenchDoc/samples_smoke.json', 'w'), ensure_ascii=False, indent=1)
print(f'smoke shard: doc={doc} n={len(sub)}')
EOF

env QWEN_BASE_URL=http://127.0.0.1:8000/v1 QWEN_API_KEY=EMPTY QWEN_MODEL_NAME="$SERVED" \
  "$DP/python" main.py \
    --dataset_name MMLongBenchDoc --split_name samples_smoke \
    --phase1_input_mode use_ocr --phase1_input_pages all --phase1_candidate_num 8 \
    --phase2_input_mode use_element_localizer --phase2_input_pages pgnav_all_located_pages \
    --phase2_candidate_num 8 \
    --model_name qwen3.5-9b --phase_name end2end \
    --exp_name t009_smoke 2>&1 | tail -30

# 4. metrics + judge
cp results_qwen3.5-9b/MMLongBenchDoc/t009_smoke.json "$OUT/smoke/"
"$DP/python" - "$OUT" <<'EOF'
import json, sys
from ast import literal_eval
out = sys.argv[1]
rows = json.load(open(f'{out}/smoke/t009_smoke.json'))
res = [{'doc_id': r['doc_id'], 'question': r['question'],
        'predicted_answer': (r.get('adjudicator_prediction') or '').strip(),
        'pages_used': literal_eval(r.get('pgnav_all_located_pages', '[]')),
        'arm': 'doclens'} for r in rows]
json.dump(res, open(f'{out}/smoke/doclens_results.json', 'w'), ensure_ascii=False, indent=1)
for r in rows:
    print('Q:', r['question'][:60].replace('\n', ' '))
    print('   gt:', r['answer'], '| pred:', (r.get('adjudicator_prediction') or '')[:60])
    print('   pages:', r.get('pgnav_all_located_pages'), '| gt_pages:', r.get('evidence_pages'))
EOF

env PYTHONPATH=$REPO "$MP/python" evaluation/evaluate_responses.py \
  --results_file "$OUT/smoke/doclens_results.json" \
  --ground_truth_file data/MMLongBench/samples.json \
  --output_file "$OUT/smoke/doclens_eval_gpt6luna.jsonl" \
  --model gpt-6-luna --base_url https://llm-api.net/v1 \
  --api_key_file "$ART/secrets/gpt41_key" \
  --max_tokens 512 --add_notanswerable --n_jobs 8 2>&1 | tail -3

python3 - <<'EOF'
import json
rows=[json.loads(l) for l in open('/home/yzx/doct/mpdoc-lab/research/results/T009/smoke/doclens_eval_gpt6luna.jsonl')]
for r in rows:
    print('score:', r.get('score'), '| gt:', r.get('ground_truth'), '| pred:', str(r.get('predicted_answer'))[:50])
EOF
echo "SMOKE DONE"
