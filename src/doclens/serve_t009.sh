#!/bin/bash
# T009 - launch 3 vLLM servers (Qwen3.5-9B) for the DocLens pipeline, GPUs 0-2.
# Logs: $ARTIFACT_ROOT/doclens/logs/vllm_gpu{i}.log
MP=/home/yzx/doct/artifacts/envs/mpdoc/bin
ART=/home/yzx/doct/artifacts
LOGDIR=$ART/doclens/logs
mkdir -p "$LOGDIR"
for i in 0 1 2; do
  port=$((8000 + i))
  if curl -s --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
    echo "port $port already serving; skipping"
    continue
  fi
  env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
    CUDA_VISIBLE_DEVICES=$i nohup "$MP/vllm" serve /home/yzx/doct/artifacts/models/Qwen3.5-9B \
      --served-model-name docmemo-model --max-model-len 131072 \
      --gpu-memory-utilization 0.92 --trust-remote-code --port "$port" \
      --limit-mm-per-prompt '{"image":128}' --enable-prefix-caching \
      > "$LOGDIR/vllm_gpu$i.log" 2>&1 &
  echo "launched gpu$i -> port $port (pid $!)"
done
for i in 0 1 2; do
  port=$((8000 + i))
  until curl -s --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; do
    sleep 10
  done
  echo "port $port READY"
done
