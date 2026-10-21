"""Own the additional T021 GPU 2 service, independently of the original service.

Run ``python scripts/t021_replica_runtime.py serve`` in a persistent process.
The replica copies the frozen original command, changing only its port to 8045.
No cumulative time limit from older experiments applies to this service.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t018.runtime import owned, proc

OUT = ROOT / 'research/results/T021/scaling'
ORIGINAL = ROOT / 'research/results/T021/server.json'
RECORD = OUT / 'gpu2_server.json'
SESSIONS = OUT / 'gpu2_server_sessions.jsonl'
COMPLETION = OUT / 'gpu2_runtime_completion.json'
OCCUPANCY = OUT / 'gpu2_occupancy.jsonl'
GPU = 2
PORT = 8045


def save(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def gpu_state():
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True, timeout=15)
    rows = [[int(value.strip()) for value in line.split(',')]
            for line in output.splitlines() if line.strip()]
    selected = next((row for row in rows if row[0] == GPU), None)
    if selected is None:
        raise RuntimeError(f'GPU {GPU} is unavailable')
    return dict(unix=time.time(), gpu=GPU, memory_used_mib=selected[1],
                utilization_percent=selected[2], all_gpus=output)


def replica_command():
    original = json.loads(ORIGINAL.read_text())
    command = list(original['command'])
    required = {'--served-model-name': 'docmemo-model', '--max-model-len': '131072',
                '--gpu-memory-utilization': '.80', '--max-num-seqs': '8',
                '--max-num-batched-tokens': '8192',
                '--limit-mm-per-prompt': '{"image":512}', '--host': '127.0.0.1',
                '--port': '8044'}
    for flag, expected in required.items():
        if command.count(flag) != 1 or command[command.index(flag) + 1] != expected:
            raise RuntimeError(f'Original T021 command changed: {flag}')
    if (original.get('native_thinking') is not False
            or original.get('max_tokens') != 16384
            or original.get('context') != 131072
            or original.get('reasoning_parser') is not None):
        raise RuntimeError('Original T021 generation settings changed')
    if '/home/yzx/doct/artifacts/models/Qwen3.5-9B' not in command:
        raise RuntimeError('Original T021 model changed')
    command[command.index('--port') + 1] = str(PORT)
    return command


def live(record):
    if not record or record.get('state') == 'released':
        return False
    if record.get('gpu') != GPU or record.get('port') != PORT:
        raise RuntimeError('Ownership record is for a different service')
    return bool(owned(record))


def terminate_owned(record, timeout=25):
    """Signal only the process group whose complete leader identity we own."""
    if not live(record):
        return
    try:
        os.killpg(record['pgid'], signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and live(record):
        time.sleep(.25)
    if live(record):
        try:
            os.killpg(record['pgid'], signal.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and live(record):
            time.sleep(.1)
    if live(record):
        raise RuntimeError('Owned replica did not stop')


def status():
    record = json.loads(RECORD.read_text()) if RECORD.exists() else None
    total = sum(json.loads(line)['occupied_seconds']
                for line in SESSIONS.read_text().splitlines()) if SESSIONS.exists() else 0.
    return dict(record=record, live=live(record), completed_seconds=total)


def stop():
    record = json.loads(RECORD.read_text()) if RECORD.exists() else None
    if record:
        terminate_owned(record)
    # The serving wrapper owns accounting and marks its record released.
    return dict(record=record, live=live(record))


def serve():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'gpu2_server.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Replica wrapper is already running') from exc
        return serve_locked()


def serve_locked():
    if RECORD.exists() and live(json.loads(RECORD.read_text())):
        raise RuntimeError('Owned GPU 2 replica is already running')
    # Binding checks listeners and other binders without disturbing either.
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', PORT))
    before = gpu_state()
    if before['memory_used_mib'] >= 1000 or before['utilization_percent'] >= 5:
        raise RuntimeError('GPU 2 must use less than 1000 MiB and less than 5% utilization')
    command = replica_command()
    env = os.environ.copy()
    for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=str(GPU), VLLM_USE_FLASHINFER_SAMPLER='0')
    requested = []

    def request_stop(signum, frame):
        requested.append(signal.Signals(signum).name)

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    child = None
    record = None
    reason = 'normal_exit'
    started = time.time()
    monotonic_started = time.monotonic()
    try:
        append(OCCUPANCY, dict(before, event='before_launch'))
        with (OUT / 'gpu2_server.log').open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        identity = proc(child.pid)
        if identity is None:
            raise RuntimeError('Replica exited before its process identity could be recorded')
        if identity['command'] != command or identity['pgid'] != child.pid:
            raise RuntimeError('Replica process identity does not match its launch')
        record = dict(pid=child.pid, **identity, gpu=GPU, port=PORT, state='running',
                      launched_unix=started, gpu_before=before['all_gpus'],
                      context=131072, max_tokens=16384, native_thinking=False,
                      reasoning_parser=None, CUDA_VISIBLE_DEVICES=str(GPU),
                      wrapper_pid=os.getpid(), wrapper_identity=proc(os.getpid()),
                      source_record=str(ORIGINAL), log=str(OUT / 'gpu2_server.log'))
        save(RECORD, record)
        print(json.dumps(record), flush=True)
        while child.poll() is None:
            if requested:
                reason = 'wrapper_' + requested[0]
                break
            time.sleep(.25)
    except BaseException:
        reason = 'wrapper_error'
        raise
    finally:
        try:
            if child is not None:
                if record is not None:
                    terminate_owned(record)
                elif child.poll() is None:
                    # Only the unreaped direct child can be used if launch
                    # recording failed; still verify its exact identity first.
                    identity = proc(child.pid)
                    if identity and identity['command'] == command and identity['pgid'] == child.pid:
                        terminate_owned(dict(pid=child.pid, **identity, gpu=GPU, port=PORT))
                child.wait(timeout=30)
                ended = time.time()
                session = dict(record or {}, stopped_unix=ended,
                               occupied_seconds=time.monotonic() - monotonic_started,
                               exit_code=child.returncode, reason=reason, state='released')
                try:
                    after = gpu_state()
                except Exception as exc:
                    after = dict(unix=ended, gpu=GPU, error=str(exc))
                append(OCCUPANCY, dict(after, event='after_release'))
                append(SESSIONS, session)
                save(COMPLETION, dict(live=False, state='released', session=session))
                save(RECORD, session)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'status', 'stop'))
    args = parser.parse_args()
    if args.action == 'serve':
        serve()
    else:
        print(json.dumps(status() if args.action == 'status' else stop()), flush=True)
