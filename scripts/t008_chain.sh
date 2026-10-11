#!/bin/bash
# T008 - MoLoRAG reproduction chain (user-directed 2026-10-12)
# Usage: t008_chain.sh smoke|full
#  Phase A: ColPali page indexing (GPU0, docmemo env)
#  Phase B: retrieval  - scorer vLLMs: Qwen2.5-VL-3B (GPU1, :8010), MoLoRAG-QwenVL-3B (GPU2, :8020)
#                      - base ranking (GPU0); beamsearch x3 shards (GPU0->:8010); beamsearch_LoRA x3 (GPU0->:8020)
#  Phase C: QA         - Qwen3.5-9B vLLM x3 (GPU0/1/2, :8001-8003); 3 arms x 1091 samples
#  Phase D: judge      - gpt-6-luna via evaluation/evaluate_responses.py (standing judge, user-directed)
#  Phase E: metrics + free GPUs (kill all vLLM)
set -u
cd /home/yzx/doct/mpdoc-lab
MODE=${1:-full}
MP=/home/yzx/doct/artifacts/envs/mpdoc/bin
DM=/home/yzx/doct/artifacts/envs/docmemo/bin
PYD=$DM/python
ART=/home/yzx/doct/artifacts
LOGD=research/results/T008/logs
QWEN35=$ART/models/Qwen3.5-9B
mkdir -p $LOGD research/results/T008/{retrieved,qa,eval}

run_vllm () { # gpu port model args...
  local gpu=$1 port=$2 model=$3; shift 3
  env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
    CUDA_VISIBLE_DEVICES=$gpu $MP/vllm serve "$model" --served-model-name docmemo-model \
    --gpu-memory-utilization 0.85 --trust-remote-code --port $port "$@" \
    > $LOGD/vllm_gpu${gpu}_port${port}.log 2>&1 &
  echo $!
}

wait_vllm () { # port name
  until curl -s http://127.0.0.1:$1/v1/models > /dev/null 2>&1; do sleep 5; done
  echo "[chain] vLLM $2 ready on :$1 $(date)" | tee -a $LOGD/chain.log
}

echo "[chain] === T008 $MODE start $(date) ===" | tee -a $LOGD/chain.log

########## Phase A: indexing ##########
if [ "$MODE" = smoke ]; then
  $PYD src/molorag/index_pages.py --device cuda:0 --doc_filter PH_2016.06.08_Economy-Final.pdf > $LOGD/index_smoke.log 2>&1
else
  $PYD src/molorag/index_pages.py --device cuda:0 > $LOGD/index_full.log 2>&1
fi
echo "[chain] indexing done $(date)" | tee -a $LOGD/chain.log

########## Phase B: retrieval ##########
P1=$(run_vllm 1 8010 $ART/models/Qwen2.5-VL-3B-Instruct --max-model-len 16384)
P2=$(run_vllm 2 8020 $ART/models/MoLoRAG-QwenVL-3B --max-model-len 16384)
wait_vllm 8010 scorer-QwenVL3B
wait_vllm 8020 scorer-MoLoRAG3B

if [ "$MODE" = smoke ]; then
  $PYD src/molorag/retrieve_base.py --device cuda:0 --limit 2 > $LOGD/retr_base_smoke.log 2>&1
  for s in 0; do
    $PYD src/molorag/retrieve_beam.py --device cuda:0 --method_name beamsearch --model_name QwenVL-3B \
      --scorer_base_url http://127.0.0.1:8010/v1 --threshold 0.3 --shard $s --n_shards 1 --limit 2 \
      > $LOGD/retr_beam_smoke.log 2>&1 &
  done
  for s in 0; do
    $PYD src/molorag/retrieve_beam.py --device cuda:0 --method_name beamsearch_LoRA --model_name QwenVL-3B-lora \
      --scorer_base_url http://127.0.0.1:8020/v1 --threshold 0.4 --shard $s --n_shards 1 --limit 2 \
      > $LOGD/retr_lora_smoke.log 2>&1 &
  done
  wait
  echo "[chain] smoke retrieval done $(date)" | tee -a $LOGD/chain.log
  exit 0
fi

$PYD src/molorag/retrieve_base.py --device cuda:0 > $LOGD/retr_base_full.log 2>&1
echo "[chain] base retrieval done $(date)" | tee -a $LOGD/chain.log

for s in 0 1 2; do
  $PYD src/molorag/retrieve_beam.py --device cuda:0 --method_name beamsearch --model_name QwenVL-3B \
    --scorer_base_url http://127.0.0.1:8010/v1 --threshold 0.3 --shard $s --n_shards 3 --threads 8 \
    > $LOGD/retr_beam_s$s.log 2>&1 &
done
for s in 0 1 2; do
  $PYD src/molorag/retrieve_beam.py --device cuda:0 --method_name beamsearch_LoRA --model_name QwenVL-3B-lora \
    --scorer_base_url http://127.0.0.1:8020/v1 --threshold 0.4 --shard $s --n_shards 3 --threads 8 \
    > $LOGD/retr_lora_s$s.log 2>&1 &
done
wait
echo "[chain] beamsearch retrievals done $(date)" | tee -a $LOGD/chain.log

########## Phase C: QA ##########
kill $P1 $P2 2>/dev/null
sleep 15
Q1=$(run_vllm 0 8001 $QWEN35 --max-model-len 32768 --gpu-memory-utilization 0.90)
Q2=$(run_vllm 1 8002 $QWEN35 --max-model-len 32768 --gpu-memory-utilization 0.90)
Q3=$(run_vllm 2 8003 $QWEN35 --max-model-len 32768 --gpu-memory-utilization 0.90)
wait_vllm 8001 qa-gpu0
wait_vllm 8002 qa-gpu1
wait_vllm 8003 qa-gpu2

BASEF=research/results/T008/retrieved/base_shard0.jsonl
BEAMF=$(ls research/results/T008/retrieved/beamsearch_shard*.jsonl | tr '\n' ',' | sed 's/,$//')
LORAF=$(ls research/results/T008/retrieved/beamsearch_LoRA_shard*.jsonl | tr '\n' ',' | sed 's/,$//')

qa_arm () { # arm files -- shards 0/1/2 -> QA servers :8001(gpu0)/:8002(gpu1)/:8003(gpu2)
  $PYD src/molorag/qa_worker.py --arm $1 --retrieved $2 --shard 0 --n_shards 3 --threads 20 --base_url http://127.0.0.1:8001/v1 > $LOGD/qa_${1}_s0.log 2>&1 &
  $PYD src/molorag/qa_worker.py --arm $1 --retrieved $2 --shard 1 --n_shards 3 --threads 20 --base_url http://127.0.0.1:8002/v1 > $LOGD/qa_${1}_s1.log 2>&1 &
  $PYD src/molorag/qa_worker.py --arm $1 --retrieved $2 --shard 2 --n_shards 3 --threads 20 --base_url http://127.0.0.1:8003/v1 > $LOGD/qa_${1}_s2.log 2>&1 &
  wait
  echo "[chain] QA $1 done $(date)" | tee -a $LOGD/chain.log
}

qa_arm base $BASEF
qa_arm beamsearch $BEAMF
qa_arm beamsearch_LoRA $LORAF

########## Phase D: merge + judge (gpt-6-luna) ##########
$PYD - <<'PYEOF'
import json, os
REPO="/home/yzx/doct/mpdoc-lab"
for arm in ["base","beamsearch","beamsearch_LoRA"]:
    seen, merged = set(), []
    d = f"{REPO}/research/results/T008/qa/{arm}"
    for i in range(3):
        p = f"{d}/shard{i}.jsonl"
        if not os.path.exists(p): continue
        for line in open(p):
            r = json.loads(line)
            k = (r["doc_id"], r["question"])
            if k in seen: continue
            seen.add(k)
            merged.append({"doc_id": r["doc_id"], "question": r["question"],
                           "final_answer": r["raw_response"], "error": r["error"],
                           "pages_used": r["pages_used"]})
    out = f"{REPO}/research/results/T008/eval/{arm}_results.json"
    json.dump(merged, open(out,"w"), ensure_ascii=False, indent=1)
    print(arm, len(merged))
PYEOF

for arm in base beamsearch beamsearch_LoRA; do
  env -u http_proxy -u https_proxy -u all_proxy \
    env PYTHONPATH=/home/yzx/doct/mpdoc-lab $MP/python evaluation/evaluate_responses.py \
    --results_file research/results/T008/eval/${arm}_results.json \
    --ground_truth_file data/MMLongBench/samples.json \
    --output_file research/results/T008/eval/${arm}_eval_gpt6luna.jsonl \
    --model gpt-6-luna --base_url https://llm-api.net/v1 \
    --api_key_file $ART/secrets/gpt41_key --max_tokens 512 \
    --add_notanswerable --n_jobs 64 \
    > $LOGD/judge_${arm}.log 2>&1
  echo "[chain] judged $arm $(date)" | tee -a $LOGD/chain.log
done

########## Phase E: metrics + free GPUs ##########
$MP/python src/molorag/t008_metrics.py > $LOGD/metrics.log 2>&1
pkill -f "vllm serve" 2>/dev/null
sleep 10
pkill -9 -f "vllm serve" 2>/dev/null
echo "[chain] === T008 $MODE done, GPUs freed $(date) ===" | tee -a $LOGD/chain.log
