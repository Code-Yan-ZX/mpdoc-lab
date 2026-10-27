"""Own one bounded cache-disabled service for one or more frozen plans.

The process-identity and orphan-worker cleanup protocol follows T042_repair.
Generation finishes inside this scope; judging is a separate CPU/API phase.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from src.t043.runner import append, execute, load_plan, rows, save, sha

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'


def snapshot():
    body = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('index', 'total', 'used', 'free', 'utilization'), map(int, line.split(','))))
            for line in body.splitlines() if line.strip()]


def process_identity(pid):
    try:
        body = Path(f'/proc/{pid}/stat').read_text()
        fields = body[body.rindex(')') + 2:].split()
        return dict(pid=pid, start_ticks=fields[19], pgid=int(fields[2]), session_id=int(fields[3]), state=fields[0])
    except FileNotFoundError:
        return None


def group_members(pgid):
    members = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            member = process_identity(int(entry.name))
            if member and member['pgid'] == pgid and member['state'] not in ('Z', 'X'):
                members.append(member)
    return members


def stop_owned_group(process, identity, term_seconds=30, kill_seconds=15):
    """Authenticate our fresh session; never signal a reused or foreign PID."""
    pid = process.pid
    if identity is None:
        identity = process_identity(pid)
        if identity is None:
            if group_members(pid):
                raise RuntimeError('Cannot authenticate surviving startup workers')
            process.wait(timeout=1)
            return dict(returncode=process.returncode, remaining_group_members=[])
    if identity['pid'] != pid or identity['pgid'] != pid or identity['session_id'] != pid:
        raise RuntimeError('Not an owned new-session process group')

    def checked():
        current = process_identity(pid)
        if current and (current['start_ticks'] != identity['start_ticks'] or current['pgid'] != pid or current['session_id'] != pid):
            raise RuntimeError('Owned leader PID was reused; refusing to signal')
        members = group_members(pid)
        if any(member['session_id'] != pid or int(member['start_ticks']) < int(identity['start_ticks']) for member in members):
            raise RuntimeError('Process group ownership differs; refusing to signal')
        return members

    for sig, seconds in ((signal.SIGTERM, term_seconds), (signal.SIGKILL, kill_seconds)):
        if not checked():
            break
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + seconds
        while checked() and time.monotonic() < deadline:
            time.sleep(.1)
    if checked():
        raise RuntimeError('Owned process group still has live members after cleanup')
    process.wait(timeout=1)
    return dict(returncode=process.returncode, remaining_group_members=[])


def terminate_into_cleanup(signum, frame):
    raise SystemExit(128 + signum)


def command_for(plan):
    config = plan.get('runtime', {})
    if config.get('mm_processor_cache_gb', 0) != 0:
        raise ValueError('Multimodal processor cache must be disabled')
    utilization = config.get('gpu_memory_utilization', .55)
    if not 0 < utilization <= .8:
        raise ValueError('Unsafe GPU allocation fraction')
    return [PYTHON, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL,
            '--served-model-name', plan.get('model', 'docmemo-model'), '--max-model-len',
            str(config.get('max_model_len', 131072)), '--gpu-memory-utilization', str(utilization),
            '--max-num-seqs', '1', '--max-num-batched-tokens', str(config.get('max_num_batched_tokens', 2048)),
            '--limit-mm-per-prompt', json.dumps({'image': config.get('max_images', 30)}),
            '--mm-processor-cache-gb', '0', '--enforce-eager', '--trust-remote-code',
            '--host', '127.0.0.1', '--port', str(plan.get('port', 8043))]


def _sessions(output, ph):
    starts, ends = {}, {}
    for row in rows(Path(output) / 'gpu_sessions.jsonl'):
        target = starts if row.get('event') == 'start' else ends if row.get('event') == 'end' else None
        if target is None or row.get('plan_sha256') != ph or row['session_id'] in target:
            raise ValueError('Invalid or foreign GPU session record')
        target[row['session_id']] = row
    if starts.keys() != ends.keys():
        raise RuntimeError('Unclosed owned GPU session; inspect before resuming')
    if any(not row.get('process_released') or row.get('port_still_listening') or row.get('remaining_group_members') for row in ends.values()):
        raise RuntimeError('Previous owned service release is unverified')
    return starts, ends


def released(plan, ph):
    starts, ends = _sessions(plan['output_dir'], ph)
    if not starts:
        raise RuntimeError('No owned service release receipt')
    return dict(sessions=len(ends), seconds=sum(row['seconds'] for row in ends.values()), process_released=True)


def serve(plan_paths):
    if isinstance(plan_paths, (str, Path)):
        plan_paths = [plan_paths]
    loaded = [(Path(path), *load_plan(path)[:2]) for path in plan_paths]
    if not loaded or len({ph for _, _, ph in loaded}) != len(loaded):
        raise ValueError('Require distinct plans')
    primary = loaded[0][1]
    command = command_for(primary)
    if any(plan['gpu_id'] != primary['gpu_id'] or plan['endpoint'] != primary['endpoint'] or command_for(plan) != command
           for _, plan, _ in loaded):
        raise ValueError('One service requires matching frozen runtime settings')
    if len({plan['output_dir'] for _, plan, _ in loaded}) != len(loaded):
        raise ValueError('Plans require separate output directories')
    with ExitStack() as stack:
        for output in sorted(plan['output_dir'] for _, plan, _ in loaded):
            Path(output).mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((Path(output) / 'service.lock').open('a+'))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if all((Path(plan['output_dir']) / 'generation_complete.json').exists() for _, plan, _ in loaded):
            # Validate complete artifacts without reacquiring the GPU.
            return dict(status='already_complete_no_service', results=[execute(path) for path, _, _ in loaded])
        remaining = min(min(plan['gpu_limit_seconds'] - sum(end['seconds'] for end in _sessions(plan['output_dir'], ph)[1].values()),
                            plan['deadline_unix'] - time.time()) for _, plan, ph in loaded)
        if remaining <= 180:
            raise RuntimeError('Insufficient remaining service budget')
        gpu = next(item for item in snapshot() if item['index'] == primary['gpu_id'])
        utilization = primary.get('runtime', {}).get('gpu_memory_utilization', .55)
        if gpu['free'] < math.ceil(gpu['total'] * utilization) + 4096:
            raise RuntimeError('Frozen GPU lacks free memory and reserve')
        port = primary['port']
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
        env = os.environ.copy()
        for key in list(env):
            if key.lower().endswith('_proxy'):
                env.pop(key)
        env.update(CUDA_VISIBLE_DEVICES=str(primary['gpu_id']), VLLM_USE_FLASHINFER_SAMPLER='0',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
        session_id = f'{time.time_ns()}-{os.getpid()}'
        log = (Path(primary['output_dir']) / f'server_{session_id}.log').open('ab')
        began, started = time.monotonic(), time.time()
        process = identity = timer = None
        started_outputs, stopped = set(), []
        stop_lock = threading.Lock()
        error = None

        def stop_service():
            with stop_lock:
                if process is not None and not stopped:
                    stopped.append(stop_owned_group(process, identity))

        def record_start(plan, ph, recovered=False):
            append(Path(plan['output_dir']) / 'gpu_sessions.jsonl', dict(event='start', session_id=session_id,
                   plan_sha256=ph, unix=started, identity=identity, command=command, gpu_snapshot=gpu,
                   remaining_seconds=remaining, shared_plan_hashes=[item[2] for item in loaded],
                   startup_record_recovered=recovered))
            started_outputs.add(plan['output_dir'])

        old = signal.signal(signal.SIGTERM, terminate_into_cleanup)
        try:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = process_identity(process.pid)
            if not identity or identity['pgid'] != process.pid or identity['session_id'] != process.pid:
                raise RuntimeError('Cannot establish owned process group')
            for _, plan, ph in loaded:
                record_start(plan, ph)
            timer = threading.Timer(max(1, remaining - 60), stop_service)
            timer.daemon = True
            timer.start()
            import requests
            ready = False
            with requests.Session() as session:
                session.trust_env = False
                for _ in range(300):
                    if process.poll() is not None:
                        raise RuntimeError('Owned model service exited during startup')
                    try:
                        response = session.get(primary['endpoint'] + '/models', timeout=3)
                        if response.status_code == 200 and any(item['id'] == primary['model'] for item in response.json().get('data', [])):
                            ready = True
                            break
                    except (requests.RequestException, ValueError):
                        pass
                    time.sleep(2)
            if not ready:
                raise RuntimeError('Model service startup timeout')
            print(json.dumps(dict(event='service_ready', gpu_id=primary['gpu_id'], session_id=session_id)), flush=True)
            return dict(status='generation_finished', results=[execute(path) for path, _, _ in loaded])
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                if timer is not None:
                    timer.cancel()
                stop_service()
                if process is not None:
                    with socket.socket() as probe:
                        probe.settimeout(2)
                        listening = probe.connect_ex(('127.0.0.1', port)) == 0
                    for _, plan, ph in loaded:
                        if plan['output_dir'] not in started_outputs:
                            record_start(plan, ph, recovered=True)
                        receipt = dict(event='end', session_id=session_id, plan_sha256=ph, unix=time.time(),
                                       seconds=time.monotonic() - began, error_type=error, port_still_listening=listening,
                                       returncode=process.returncode, process_released=bool(stopped),
                                       remaining_group_members=stopped[0]['remaining_group_members'])
                        save(Path(plan['output_dir']) / f'runtime_release_{session_id}.json', receipt)
                        append(Path(plan['output_dir']) / 'gpu_sessions.jsonl', receipt)
                    if listening or not stopped:
                        raise RuntimeError('Owned model service release verification failed')
            finally:
                log.close()
                signal.signal(signal.SIGTERM, old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'status'))
    parser.add_argument('--plan', type=Path, action='append', required=True)
    args = parser.parse_args()
    if args.action == 'run':
        print(json.dumps(serve(args.plan)))
    else:
        result = []
        for path in args.plan:
            plan, ph, _ = load_plan(path, verify_images=False)
            result.append(dict(plan_sha256=ph, sessions=rows(Path(plan['output_dir']) / 'gpu_sessions.jsonl')))
        print(json.dumps(result))


if __name__ == '__main__':
    main()
