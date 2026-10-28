"""Own one recovery service with the original settings and finite deadline.

No generation requests, model substitutions, global environment changes, or
signals to pre-existing processes. SIGTERM cleanup uses only this Popen group.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
ART = Path('/home/yzx/doct/artifacts/T048')
OUT = ROOT / 'research/results/T048'
DEADLINE = 1793310344
ORIGINAL_RELEASE_SHA256 = '6f6eb6188c779c24c0ddd6c794bf4d06ce01608a8d4c8fa2e14edfe7205f439b'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def snapshot():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)


def serve():
    ART.mkdir(parents=True, exist_ok=True)
    if (ART / 'server.json').exists() or (ART / 'STOP_SERVER').exists():
        raise RuntimeError('Recovery service already attempted or stopped; do not silently restart')
    old_path = ART / 'original_server_released.json'
    if hashlib.sha256(old_path.read_bytes()).hexdigest() != ORIGINAL_RELEASE_SHA256:
        raise ValueError('Original release differs from independent incident snapshot')
    old = json.loads(old_path.read_text())
    if old['pid'] != 595227 or old['quantization'] is not None or old['gpus'] != [2]:
        raise ValueError('Original service identity/configuration differs')
    for pid in (595219, 595227, 595646):
        if Path(f'/proc/{pid}').exists():
            raise RuntimeError('Original owned process still exists')
    weights_path = OUT / 'model_manifest_verification.json'
    weights = json.loads(weights_path.read_text())
    if weights['status'] != 'PASS' or len(weights['checks']) != 17:
        raise RuntimeError('Exact historical model-download manifest verification required')
    # Do not trust a stale verification after a local change.
    for check in weights['checks']:
        item = Path(check['path'])
        if not check['match'] or item.stat().st_size != check['bytes'] or item.stat().st_mtime > weights['started_unix']:
            raise RuntimeError('Verified model asset changed')
    before = snapshot()
    values = {int(row.split(',')[0]): [int(v.strip()) for v in row.split(',')[1:]] for row in before.splitlines()}
    if values[2][0] - values[2][1] < 37000:
        raise RuntimeError('Need37000MiB free GPU2; no process displaced')
    command = old['command']
    if command[-2:] != ['--dtype', 'bfloat16'] or command[command.index('--port')+1] != '8045':
        raise ValueError('Unexpected original command')
    start = time.time()
    if start >= DEADLINE - 600:
        raise RuntimeError('Original scientific deadline too near')
    mono_start = time.monotonic()
    mono_deadline = mono_start + DEADLINE - start
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               CUDA_HOME='/usr/local/cuda', CUDA_PATH='/usr/local/cuda', VLLM_USE_FLASHINFER_SAMPLER='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    log_path = ART / 'logs/server.log'; log_path.parent.mkdir(parents=True, exist_ok=True)
    child = None
    record = dict(command=command, gpus=[2], started_unix=start, deadline_unix=DEADLINE,
                  before=before, log=str(log_path), quantization=None, same_weights=True,
                  original_server_pid=595227, original_release_path=str(old_path),
                  original_release_sha256=ORIGINAL_RELEASE_SHA256,
                  model_verification_sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest(),
                  restart_after_operator_incident=True)
    stop_requested = False
    stop_started = None
    reason = None

    def request_stop(signum=None, frame=None):
        nonlocal stop_requested, reason
        stop_requested = True
        reason = reason or ('signal_' + str(signum) if signum else 'owner_cleanup')

    def stop():
        nonlocal stop_started
        if child is not None and stop_started is None and child.poll() is None:
            stop_started = time.monotonic()
            os.killpg(child.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    with log_path.open('ab', buffering=0) as stream:
        try:
            child = subprocess.Popen(command, env=env, cwd=ROOT, stdout=stream, stderr=stream, start_new_session=True)
            record.update(pid=child.pid, pgid=child.pid, supervisor_pid=os.getpid())
            save(ART / 'server.json', record)
            while child.poll() is None:
                if time.time() >= DEADLINE or time.monotonic() >= mono_deadline:
                    reason = reason or 'original_scientific_deadline'; stop()
                if (ART / 'STOP_SERVER').exists():
                    reason = reason or 'explicit_owned_stop_marker'; stop()
                if stop_requested:
                    stop()
                if stop_started is not None and time.monotonic() - stop_started > 40 and child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                time.sleep(1)
        finally:
            if child is not None:
                stop()
                try:
                    child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
                save(ART / 'server_released.json', dict(record, ended_unix=time.time(),
                     elapsed_seconds=time.monotonic()-mono_start, returncode=child.returncode,
                     release_reason=reason, after=snapshot()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Explicitly launch the finite owned recovery service')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Starting this service requires --execute; --help never starts it')
    serve()


if __name__ == '__main__':
    main()
