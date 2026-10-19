#!/bin/bash
# Persistent Qwen3.5-9B server for T002 runs
exec env -u http_proxy -u https_proxy -u all_proxy VLLM_USE_FLASHINFER_SAMPLER=0 \
  CUDA_VISIBLE_DEVICES=0 \
  /home/yzx/doct/artifacts/envs/mpdoc/bin/vllm serve \
  /home/yzx/doct/artifacts/models/Qwen3.5-9B \
  --served-model-name docmemo-model --max-model-len 65536 \
  --gpu-memory-utilization 0.90 --trust-remote-code --port 8000
