"""Own one T033 GPU0 service with a cumulative four-hour session ledger."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from src.t032.runner import append, rows, save, sha
from src.t032.runtime import identity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T033'
ART = Path('/home/yzx/doct/artifacts/T033')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
GPU_LIMIT_SECONDS = 14400


def owned(pid, expected):
    current = identity(pid)
    return bool(current and expected and all(current[k] == expected[k] for k in ('start_ticks', 'pgid')))


def session_totals(path=None):
    starts, ends = {}, {}
    for row in rows(path or OUT / 'service_sessions.jsonl'):
        target = starts if row['event'] == 'start' else ends if row['event'] == 'end' else None
        if target is None or row['session_id'] in target:
            raise ValueError('Invalid or duplicate GPU session event')
        target[row['session_id']] = row
    if ends.keys() - starts.keys():
        raise ValueError('GPU session completion has no start')
    for sid, row in ends.items():
        if row['occupied_seconds'] < 0 or row['plan_sha256'] != starts[sid]['plan_sha256']:
            raise ValueError('GPU session settlement differs')
    return sum(row['occupied_seconds'] for row in ends.values()), starts.keys() - ends.keys()


def serve(plan_path):
    from src.t033.runner import load_plan
    plan, ph = load_plan(plan_path, verify_images=False)
    if plan['config']['endpoint'].rstrip('/') != 'http://127.0.0.1:8033/v1':
        raise ValueError('Dedicated T033 endpoint must use port8033')
    limit = plan['config'].get('gpu_limit_seconds', GPU_LIMIT_SECONDS)
    if not isinstance(limit, (int, float)) or not 0 < limit <= GPU_LIMIT_SECONDS:
        raise ValueError('GPU occupancy limit cannot exceed four hours')
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    lock = (OUT / '.service.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    occupied, unknown = session_totals()
    if unknown:
        raise RuntimeError('Unsettled prior GPU session; inspect ownership and cost before any restart')
    old_path = OUT / 'server.json'
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    if (old.get('pid') and owned(old['pid'], old.get('child_identity'))) or (old.get('wrapper_pid') and owned(old['wrapper_pid'], old.get('wrapper_identity'))):
        raise RuntimeError('An owned T033 service is still alive')
    remaining = limit - occupied
    if remaining <= 60:
        raise RuntimeError('Cumulative four-hour GPU limit exhausted')
    complete = plan_path.parent / 'generation_complete.json'
    if complete.exists():
        raise RuntimeError('This plan already has a generation completion marker')
    before = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.free,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    gpu0 = next(line.split(',') for line in before.splitlines() if line.split(',')[0].strip() == '0')
    total_mib, free_mib = int(gpu0[1]), int(gpu0[2])
    utilization = plan['config'].get('gpu_memory_utilization', .55)
    if utilization not in (.55, .57):
        raise ValueError('Only .55 or .57 GPU memory utilization is authorized')
    if free_mib < total_mib * utilization + 2048:
        raise RuntimeError('Insufficient free GPU0 memory for the frozen utilization and2GB reserve')
    command = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server',
               '--model', '/home/yzx/doct/artifacts/models/Qwen3.5-9B',
               '--served-model-name', 'docmemo-model', '--max-model-len', '131072',
               '--gpu-memory-utilization', str(utilization), '--max-num-seqs', '2',
               '--max-num-batched-tokens', '2048', '--limit-mm-per-prompt', '{"image":128}',
               '--mm-processor-cache-gb', '.25', '--enforce-eager', '--trust-remote-code',
               '--host', '127.0.0.1', '--port', '8033']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', VLLM_USE_FLASHINFER_SAMPLER='0', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
    for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(name, None)
    session_id = 't033-service-' + uuid.uuid4().hex
    began = time.time()
    wrapper = identity(os.getpid())
    append(OUT / 'service_sessions.jsonl', dict(event='start', session_id=session_id, plan_sha256=ph,
                                               unix=began, wrapper_pid=os.getpid(), wrapper_identity=wrapper))
    log_path = ART / (session_id + '.log')
    child, log, record = None, None, None
    stopped = False
    def request_stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    reason = 'launch_failure'
    try:
        log = log_path.open('ab')
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record = dict(session_id=session_id, plan_sha256=ph, pid=child.pid, child_identity=identity(child.pid),
                      wrapper_pid=os.getpid(), wrapper_identity=wrapper, gpu=0, endpoint=plan['config']['endpoint'],
                      command=command, gpu_before=before, state='running', launched_unix=began,
                      maximum_seconds=remaining, cumulative_maximum_seconds=limit, prior_occupied_seconds=occupied,
                      log=str(log_path), completion_marker=str(complete))
        save(OUT / 'server.json', record)
        reason = 'service_exit'
        while child.poll() is None:
            if stopped or complete.exists():
                reason = 'requested_or_generation_completed'
                break
            # Reserve cleanup time inside the occupied-service hard cap.
            if time.time() - began >= remaining - 60:
                reason = 'occupancy_cap'
                break
            free = int(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
                                               '--format=csv,noheader,nounits'], text=True).strip())
            if free < 2048:
                reason = 'shared_gpu_free_memory_guard'
                break
            time.sleep(2)
    finally:
        if child is not None and child.poll() is None:
            # The owned child was launched in its own process group.
            if not owned(child.pid, record['child_identity']):
                raise RuntimeError('Owned child identity changed; refusing to signal another process')
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
        elapsed = time.time() - began
        settlement = dict(event='end', session_id=session_id, plan_sha256=ph, unix=time.time(),
                          occupied_seconds=elapsed, reason=reason, exit_code=child.returncode if child else None)
        append(OUT / 'service_sessions.jsonl', settlement)
        if record is not None:
            record.update(state='released', stopped_unix=settlement['unix'], occupied_seconds=elapsed,
                          cumulative_occupied_seconds=occupied + elapsed, reason=reason, exit_code=settlement['exit_code'])
            save(OUT / 'server.json', record)
        if log:
            log.close()
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'status', 'stop'))
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    args = parser.parse_args()
    if args.action == 'serve':
        serve(args.plan)
        return
    path = OUT / 'server.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    live = bool(record and owned(record.get('wrapper_pid', -1), record.get('wrapper_identity')))
    occupied, unknown = session_totals()
    if args.action == 'stop' and live:
        os.kill(record['wrapper_pid'], signal.SIGTERM)
    print(json.dumps(dict(record=record, live_wrapper=live, settled_occupied_seconds=occupied,
                          unsettled_sessions=sorted(unknown)), ensure_ascii=False))


if __name__ == '__main__':
    main()
