"""Own the independent, shared-GPU T035 service within four cumulative hours.

Only ``serve`` can launch a process. ``status`` and ``stop`` identify recorded
processes by Linux start ticks and process group before signaling anything.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import uuid

from src.t032.runner import append, rows, save

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T035'
ART = Path('/home/yzx/doct/artifacts/T035')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'
ENDPOINT = 'http://127.0.0.1:8035/v1'
GPU_LIMIT_SECONDS = 14400
RESERVE_MIB = 4096


def identity(pid):
    if type(pid) is not int or pid <= 0:
        return None
    try:
        path = Path('/proc') / str(pid)
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(start_ticks=int(fields[19]), pgid=os.getpgid(pid),
                    command=(path / 'cmdline').read_bytes().decode().split('\0')[:-1])
    except (OSError, ProcessLookupError):
        return None


def owned(pid, expected):
    current = identity(pid)
    return bool(current and expected and all(current[k] == expected.get(k) for k in ('start_ticks', 'pgid')))


def session_totals(path=None):
    starts, ends = {}, {}
    for row in rows(path or OUT / 'service_sessions.jsonl'):
        event, sid = row.get('event'), row.get('session_id')
        target = starts if event == 'start' else ends if event == 'end' else None
        if target is None or not isinstance(sid, str) or not sid or sid in target:
            raise ValueError('Invalid or duplicate T035 GPU session event')
        target[sid] = row
    if ends.keys() - starts.keys():
        raise ValueError('T035 GPU session completion has no start')
    for sid, row in ends.items():
        elapsed = row.get('occupied_seconds')
        if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
                or row.get('plan_sha256') != starts[sid].get('plan_sha256')):
            raise ValueError('T035 GPU session settlement differs')
    return sum(row['occupied_seconds'] for row in ends.values()), starts.keys() - ends.keys()


def gpu_snapshot(gpu):
    value = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.total,memory.free,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True).strip()
    fields = [part.strip() for part in value.split(',')]
    return dict(total_mib=int(fields[0]), free_mib=int(fields[1]), used_mib=int(fields[2]),
                utilization_gpu=int(fields[3]))


def serve(plan_path):
    from src.t035.runner import load_plan
    plan_path = Path(plan_path).resolve()
    plan, ph = load_plan(plan_path, verify_images=False)
    config = plan['config']
    gpu = config.get('gpu_id', 0)
    if config['endpoint'].rstrip('/') != ENDPOINT or type(gpu) is not int or gpu < 0:
        raise ValueError('T035 requires its independent port8035 and a nonnegative GPU index')
    limit = config.get('gpu_limit_seconds', GPU_LIMIT_SECONDS)
    if type(limit) not in (int, float) or not math.isfinite(limit) or not 0 < limit <= GPU_LIMIT_SECONDS:
        raise ValueError('T035 GPU occupancy limit cannot exceed four hours')
    deadline = config['deadline_unix']
    if time.time() >= deadline:
        raise RuntimeError('The absolute one-day T035 deadline has passed')
    utilization = config.get('gpu_memory_utilization', .55)
    max_seqs = config.get('max_num_seqs', 1)
    if utilization != .55 or type(max_seqs) is not int or max_seqs not in (1, 2):
        raise ValueError('T035 requires memory utilization .55 and one or two sequences')
    reserve_mib = config.get('gpu_reserve_mib', RESERVE_MIB)
    if type(reserve_mib) is not int or reserve_mib < RESERVE_MIB:
        raise ValueError('T035 must retain at least 4096 MiB shared-GPU free memory')
    output = plan_path.parent
    output.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    with (output / '.service.lock').open('a') as service_lock:
        fcntl.flock(service_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        occupied, unknown = session_totals(output / 'service_sessions.jsonl')
        if unknown:
            raise RuntimeError('Unsettled T035 GPU session; inspect ownership and cost before restarting')
        record_path = output / 'server.json'
        old = json.loads(record_path.read_text()) if record_path.exists() else {}
        if (owned(old.get('pid'), old.get('child_identity'))
                or owned(old.get('wrapper_pid'), old.get('wrapper_identity'))):
            raise RuntimeError('An owned T035 service is still alive')
        remaining = min(limit - occupied, deadline - time.time())
        if remaining <= 60:
            raise RuntimeError('Cumulative T035 four-hour GPU limit exhausted')
        complete = plan_path.with_name('generation_complete.json')
        if complete.exists():
            raise RuntimeError('This T035 plan already has a generation completion marker')
        # Do not spend GPU startup time against a port owned by another process.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(('127.0.0.1', 8035))
        before = gpu_snapshot(gpu)
        if before['free_mib'] < math.ceil(before['total_mib'] * utilization) + reserve_mib:
            raise RuntimeError('Insufficient selected GPU free memory for utilization .55 and the 4 GiB reserve')
        command = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL,
                   '--served-model-name', 'docmemo-model', '--max-model-len', '131072',
                   '--gpu-memory-utilization', str(utilization), '--max-num-seqs', str(max_seqs),
                   '--max-num-batched-tokens', '2048', '--limit-mm-per-prompt', '{"image":128}',
                   '--mm-processor-cache-gb', '.25', '--enforce-eager', '--trust-remote-code',
                   '--host', '127.0.0.1', '--port', '8035']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER='0',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
        for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
            env.pop(name, None)
        session_id = 't035-service-' + uuid.uuid4().hex
        began, began_mono = time.time(), time.monotonic()
        wrapper = identity(os.getpid())
        append(output / 'service_sessions.jsonl', dict(event='start', session_id=session_id, plan_sha256=ph,
                                                   unix=began, wrapper_pid=os.getpid(), wrapper_identity=wrapper))
        log_path = ART / (session_id + '.log')
        child, log, record = None, None, None
        stopped = False

        def request_stop(*_):
            nonlocal stopped
            stopped = True

        previous_signals = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        reason = 'launch_failure'
        try:
            log = log_path.open('ab')
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            child_identity = identity(child.pid)
            if not child_identity:
                raise RuntimeError('T035 child exited before ownership could be established')
            record = dict(session_id=session_id, plan_sha256=ph, pid=child.pid, child_identity=child_identity,
                          wrapper_pid=os.getpid(), wrapper_identity=wrapper, gpu=gpu, endpoint=ENDPOINT,
                          command=command, gpu_before=before, state='running', launched_unix=began,
                          maximum_seconds=remaining, cumulative_maximum_seconds=limit,
                          deadline_unix=deadline,
                          prior_occupied_seconds=occupied, log=str(log_path), completion_marker=str(complete),
                          reserve_mib=reserve_mib)
            save(record_path, record)
            reason = 'service_exit'
            while child.poll() is None:
                if stopped or complete.exists():
                    reason = 'requested_or_generation_completed'
                    break
                if time.time() >= deadline - 60:
                    reason = 'absolute_one_day_deadline'
                    break
                # Keep termination and final settlement within the cumulative cap.
                if time.monotonic() - began_mono >= remaining - 60:
                    reason = 'occupancy_cap'
                    break
                if gpu_snapshot(gpu)['free_mib'] < reserve_mib:
                    reason = 'shared_gpu_free_memory_guard'
                    break
                time.sleep(2)
        finally:
            try:
                if child is not None and child.poll() is None:
                    expected = record['child_identity'] if record else child_identity
                    if not owned(child.pid, expected):
                        raise RuntimeError('T035 child ownership changed; refusing to signal another process')
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        if not owned(child.pid, expected):
                            raise RuntimeError('T035 child identity changed before forced termination')
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=15)
                elapsed = time.monotonic() - began_mono
                settlement = dict(event='end', session_id=session_id, plan_sha256=ph, unix=time.time(),
                                  occupied_seconds=elapsed, reason=reason,
                                  exit_code=child.returncode if child else None)
                append(output / 'service_sessions.jsonl', settlement)
                if record is not None:
                    record.update(state='released', stopped_unix=settlement['unix'], occupied_seconds=elapsed,
                                  cumulative_occupied_seconds=occupied + elapsed, reason=reason,
                                  exit_code=settlement['exit_code'])
                    save(record_path, record)
            finally:
                if log:
                    log.close()
                for sig, previous in previous_signals.items():
                    signal.signal(sig, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'status', 'stop'))
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    args = parser.parse_args()
    if args.action == 'serve':
        serve(args.plan)
        return
    output = args.plan.resolve().parent
    path = output / 'server.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    live = owned(record.get('wrapper_pid'), record.get('wrapper_identity'))
    occupied, unknown = session_totals(output / 'service_sessions.jsonl')
    if args.action == 'stop' and live:
        os.kill(record['wrapper_pid'], signal.SIGTERM)
    print(json.dumps(dict(record=record, live_wrapper=live, settled_occupied_seconds=occupied,
                          unsettled_sessions=sorted(unknown)), ensure_ascii=False))


if __name__ == '__main__':
    main()
