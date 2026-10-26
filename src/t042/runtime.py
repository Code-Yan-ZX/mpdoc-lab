"""Own one bounded local service; release it before external judging starts."""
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
import threading
import time

from src.t042.runner import OUT, append, execute, load_plan, rows, save

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'


def snapshot():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('index', 'total', 'used', 'free', 'utilization'),
                     map(int, line.split(',')))) for line in text.splitlines() if line.strip()]


def process_identity(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        fields = stat[stat.rindex(')') + 2:].split()
        return dict(pid=pid, start_ticks=fields[19], pgid=int(fields[2]),
                    session_id=int(fields[3]), state=fields[0])
    except FileNotFoundError:
        return None


def group_members(pgid):
    """Live members only; zombies hold no GPU and cannot be signalled usefully."""
    members = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            member = process_identity(int(entry.name))
            if member and member['pgid'] == pgid and member['state'] not in ('Z', 'X'):
                members.append(member)
    return members


def stop_owned_group(process, identity, term_seconds=30, kill_seconds=15):
    """Stop only our new session, including workers left after the leader exits."""
    pid = process.pid
    if identity is None:
        # This is only the immediate post-Popen failure path, before any poll or
        # wait can reap/recycle our direct child. Capture its identity again.
        identity = process_identity(pid)
        if identity is None:
            if group_members(pid):
                raise RuntimeError('Cannot authenticate surviving startup workers')
            process.wait(timeout=1)
            return dict(returncode=process.returncode, remaining_group_members=[])
    if identity['pid'] != pid or identity['pgid'] != pid or identity['session_id'] != pid:
        raise RuntimeError('Not an owned new-session process group')

    def checked_members():
        current = process_identity(pid)
        if current and (current['start_ticks'] != identity['start_ticks'] or
                        current['pgid'] != pid or current['session_id'] != pid):
            raise RuntimeError('Owned leader PID was reused; refusing to signal')
        members = group_members(pid)
        if any(m['session_id'] != pid or int(m['start_ticks']) < int(identity['start_ticks'])
               for m in members):
            raise RuntimeError('Process group ownership differs; refusing to signal')
        return members

    for sig, grace in ((signal.SIGTERM, term_seconds), (signal.SIGKILL, kill_seconds)):
        if not checked_members():
            break
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass
        until = time.monotonic() + grace
        while checked_members() and time.monotonic() < until:
            time.sleep(.1)
    remaining = checked_members()
    if remaining:
        raise RuntimeError('Owned process group still has live members after cleanup')
    process.wait(timeout=1)
    return dict(returncode=process.returncode, remaining_group_members=[])


def terminate_into_cleanup(signum, frame):
    raise SystemExit(128 + signum)


def serve(plan_path):
    plan, ph, cases = load_plan(plan_path)
    output = Path(plan['output_dir']); output.mkdir(parents=True, exist_ok=True)
    with (output / 'service.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'generation_complete.json').exists():
            return dict(status='already_complete_no_service')
        sessions = rows(output / 'gpu_sessions.jsonl')
        starts = [r for r in sessions if r['event'] == 'start']
        ends = [r for r in sessions if r['event'] == 'end']
        if len(starts) != len(ends):
            raise RuntimeError('Unclosed GPU session; inspect ownership before resuming')
        consumed = sum(r['seconds'] for r in ends)
        remaining = min(plan['gpu_limit_seconds'] - consumed, plan['deadline_unix'] - time.time())
        if remaining <= 180:
            raise RuntimeError('Insufficient remaining service budget')
        gpu = next(x for x in snapshot() if x['index'] == plan['gpu_id'])
        required = math.ceil(gpu['total'] * .55) + 4096
        if gpu['free'] < required:
            raise RuntimeError('Frozen GPU lacks the required free memory and reserve')
        port = plan['port']
        with socket.socket() as test:
            test.bind(('127.0.0.1', port))
        env = os.environ.copy()
        for key in list(env):
            if key.lower().endswith('_proxy'):
                env.pop(key)
        env.update(CUDA_VISIBLE_DEVICES=str(plan['gpu_id']), VLLM_USE_FLASHINFER_SAMPLER='0',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
        command = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL,
                   '--served-model-name', 'docmemo-model', '--max-model-len', '131072',
                   '--gpu-memory-utilization', '.55', '--max-num-seqs', '1',
                   '--max-num-batched-tokens', '2048', '--limit-mm-per-prompt',
                   json.dumps({'image': max(len(c['images']) for c in cases)}),
                   '--mm-processor-cache-gb', '.25', '--enforce-eager', '--trust-remote-code',
                   '--host', '127.0.0.1', '--port', str(port)]
        session_id = len(starts) + 1
        log = (output / f'server_{session_id}.log').open('ab')
        began = time.monotonic(); started = time.time()
        process = identity = timer = None
        recorded_start = False
        stop_lock = threading.Lock()
        stop_receipt = []

        def stop_service():
            with stop_lock:
                if process is not None and not stop_receipt:
                    receipt = stop_owned_group(process, identity)
                    receipt['seconds'] = time.monotonic() - began
                    stop_receipt.append(receipt)

        error = None
        old_sigterm = signal.signal(signal.SIGTERM, terminate_into_cleanup)
        try:
            # All post-launch operations, including identity and journal checks,
            # are inside the same cleanup scope.
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            identity = process_identity(process.pid)
            if not identity or identity['pgid'] != process.pid or identity['session_id'] != process.pid:
                raise RuntimeError('Cannot establish owned process group')
            append(output / 'gpu_sessions.jsonl', dict(event='start', session_id=session_id,
                   unix=started, plan_sha256=ph, identity=identity, command=command,
                   gpu_snapshot=gpu, remaining_seconds=remaining))
            recorded_start = True
            timer = threading.Timer(max(1, remaining - 60), stop_service)
            timer.daemon = True; timer.start()
            import requests
            ready = False
            with requests.Session() as session:
                session.trust_env = False
                for _ in range(300):
                    if process.poll() is not None:
                        raise RuntimeError('Owned model service exited during startup')
                    try:
                        response = session.get(plan['endpoint'] + '/models', timeout=3)
                        if response.status_code == 200 and any(x['id'] == 'docmemo-model' for x in response.json().get('data', [])):
                            ready = True; break
                    except (requests.RequestException, ValueError):
                        pass
                    time.sleep(2)
            if not ready:
                raise RuntimeError('Model service startup timeout')
            save(output / f'service_ready_{session_id}.json', dict(plan_sha256=ph, session_id=session_id,
                 pid=process.pid, unix=time.time(), startup_seconds=time.monotonic()-began))
            print(json.dumps(dict(event='service_ready', gpu_id=plan['gpu_id'], session_id=session_id)), flush=True)
            result = execute(plan_path)
            return result
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            # A repeated TERM must not interrupt release halfway through.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                if timer is not None:
                    timer.cancel()
                stop_service()
                if process is not None:
                    with socket.socket() as probe:
                        probe.settimeout(2)
                        listening = probe.connect_ex(('127.0.0.1', port)) == 0
                    if not recorded_start:
                        append(output / 'gpu_sessions.jsonl', dict(event='start', session_id=session_id,
                               unix=started, plan_sha256=ph, identity=identity, command=command,
                               gpu_snapshot=gpu, remaining_seconds=remaining, startup_record_recovered=True))
                    append(output / 'gpu_sessions.jsonl', dict(event='end', session_id=session_id,
                           plan_sha256=ph, unix=time.time(), seconds=time.monotonic()-began,
                           error_type=error, port_still_listening=listening,
                           returncode=process.returncode, process_released=bool(stop_receipt),
                           remaining_group_members=stop_receipt[0]['remaining_group_members']))
                    if listening or not stop_receipt:
                        raise RuntimeError('Owned model service release verification failed')
            finally:
                log.close()
                signal.signal(signal.SIGTERM, old_sigterm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'status'])
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    args = parser.parse_args()
    if args.action == 'run':
        print(json.dumps(serve(args.plan)), flush=True)
    else:
        print(json.dumps(dict(gpus=snapshot(), sessions=rows(args.plan.parent / 'gpu_sessions.jsonl'))))


if __name__ == '__main__':
    main()
