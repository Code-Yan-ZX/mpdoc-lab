"""Own one capped, shared-GPU T032 vLLM service; never signal foreign jobs."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T032'
ART = Path('/home/yzx/doct/artifacts/T032')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'


def identity(pid):
    try:
        p = Path('/proc') / str(pid)
        fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'start_ticks': int(fields[19]), 'pgid': os.getpgid(pid),
                'command': (p / 'cmdline').read_bytes().decode().split('\0')[:-1]}
    except (OSError, ProcessLookupError):
        return None


def save(value):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / 'server.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def serve():
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    old = json.loads((OUT / 'server.json').read_text()) if (OUT / 'server.json').exists() else {}
    if identity(old.get('pid', -1)) or identity(old.get('wrapper_pid', -1)):
        raise RuntimeError('Recorded service is still live')
    prior_file = OUT / 'prior_attempts.json'
    prior = json.loads(prior_file.read_text()) if prior_file.exists() else {'attempts': []}
    prior_seconds = sum(item['service']['occupied_seconds'] for item in prior['attempts'])
    remaining_seconds = 21600 - prior_seconds
    if remaining_seconds <= 0:
        raise RuntimeError('Cumulative six-hour service limit is exhausted')
    before = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    gpu0 = [line.split(',') for line in before.splitlines() if line.split(',')[0].strip() == '0'][0]
    if int(gpu0[2]) < 33000:
        raise RuntimeError('GPU0 has less than 33 GB free; defer shared launch')
    command = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server',
               '--model', '/home/yzx/doct/artifacts/models/Qwen3.5-9B',
               '--served-model-name', 'docmemo-model', '--max-model-len', '131072',
               '--gpu-memory-utilization', '.57', '--max-num-seqs', '2',
               '--max-num-batched-tokens', '2048', '--limit-mm-per-prompt', '{"image":128}',
               '--mm-processor-cache-gb', '.25', '--enforce-eager',
               '--trust-remote-code', '--host', '127.0.0.1', '--port', '8032']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', VLLM_USE_FLASHINFER_SAMPLER='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
    for k in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(k, None)
    plan = json.loads((OUT / 'plan.json').read_text()) if (OUT / 'plan.json').exists() else {}
    log_path = ART / (f"server_v{plan['version']}.log" if plan.get('version', 1) >= 3 else 'server.log')
    log = log_path.open('ab')
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    record = {'pid': child.pid, 'child_identity': identity(child.pid),
              'wrapper_pid': os.getpid(), 'wrapper_identity': identity(os.getpid()),
              'gpu': 0, 'endpoint': 'http://127.0.0.1:8032/v1', 'command': command,
              'gpu_before': before, 'state': 'running', 'launched_unix': time.time(),
              'maximum_seconds': remaining_seconds, 'cumulative_maximum_seconds': 21600,
              'prior_occupied_seconds': prior_seconds, 'log': str(log_path)}
    save(record)
    stopped = False
    def request_stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    reason = 'service_exit'
    try:
        while child.poll() is None:
            if stopped or (OUT / 'generation_complete.json').exists():
                reason = 'requested_or_generation_completed'
                break
            if time.time() - record['launched_unix'] > record['maximum_seconds']:
                reason = 'occupancy_cap'
                break
            free = int(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
                       '--format=csv,noheader,nounits'], text=True).strip())
            if free < 2000:
                reason = 'shared_gpu_free_memory_guard'
                break
            time.sleep(2)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
        record.update(state='released', reason=reason, exit_code=child.returncode,
                      stopped_unix=time.time(), occupied_seconds=time.time()-record['launched_unix'])
        save(record)
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['serve', 'status', 'stop'])
    args = parser.parse_args()
    if args.action == 'serve':
        serve()
        return
    p = OUT / 'server.json'
    record = json.loads(p.read_text()) if p.exists() else {}
    alive = bool(record and identity(record.get('wrapper_pid', -1)) == record.get('wrapper_identity'))
    if args.action == 'stop' and alive:
        os.kill(record['wrapper_pid'], signal.SIGTERM)
    print(json.dumps({'record': record, 'live_wrapper': alive}, ensure_ascii=False))


if __name__ == '__main__':
    main()
