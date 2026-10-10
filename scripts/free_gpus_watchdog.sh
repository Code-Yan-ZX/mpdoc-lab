#!/bin/bash
# User directive 2026-10-11: after all runs + judging finish, stop every vLLM server to free GPUs.
cd /home/yzx/doct/mpdoc-lab
while true; do
  t005=$(grep -c "chain\] all done" research/results/T005/logs/chain.log 2>/dev/null || echo 0)
  t007=$(grep -c "t007\] judged" research/results/T007/logs/diag.log 2>/dev/null || echo 0)
  t006=$(grep -c "t006\] finalize done" research/results/T006/logs/pilot.log 2>/dev/null || echo 0)
  if [ "$t005" -ge 1 ] && [ "$t007" -ge 1 ] && [ "$t006" -ge 1 ]; then
    for s in vllm_t005 vllm_t007 vllm_t006; do tmux kill-session -t $s 2>/dev/null; done
    sleep 5
    pkill -f "vllm serve" 2>/dev/null
    echo "[watchdog] all tasks done, GPUs freed $(date)" >> research/STATUS_LOG.txt
    break
  fi
  sleep 120
done
