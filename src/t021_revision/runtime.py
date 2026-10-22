"""Own the single GPU2/8046 service for the bounded revision pilot."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from src.t018.runtime import proc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T021/revision_v2/pilot'
RECORD = OUT / 'server.json'


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def stop():
    if not RECORD.exists():
        return
    record = json.loads(RECORD.read_text())
    identity = proc(record['wrapper_pid'])
    if identity is None:
        return
    if identity != record['wrapper_identity']:
        raise RuntimeError('Wrapper identity changed; refuse signal')
    os.kill(record['wrapper_pid'], signal.SIGTERM)


def serve():
    OUT.mkdir(parents=True, exist_ok=True)
    if RECORD.exists():
        prior = json.loads(RECORD.read_text())
        if proc(prior['wrapper_pid']) is not None:
            raise RuntimeError('Prior pilot runtime wrapper is still alive')
    state = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    selected = next([int(part.strip()) for part in line.split(',')]
                    for line in state.splitlines() if int(line.split(',')[0]) == 2)
    if selected[1] >= 1000 or selected[2] >= 5:
        raise RuntimeError('GPU2 is occupied')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 8046))
    old = json.loads((ROOT / 'research/results/T021/server.json').read_text())
    command = list(old['command'])
    assert command[command.index('--port') + 1] == '8044'
    command[command.index('--port') + 1] = '8046'
    environment = os.environ.copy()
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):
        environment.pop(key, None)
    environment.update(CUDA_VISIBLE_DEVICES='2', VLLM_USE_FLASHINFER_SAMPLER='0')
    requested = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: requested.append(signum))
    started = time.time()
    with (OUT / 'server.log').open('a') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    identity = proc(child.pid)
    assert identity and identity['command'] == command and identity['pgid'] == child.pid
    record = dict(pid=child.pid, **identity, wrapper_pid=os.getpid(), wrapper_identity=proc(os.getpid()),
                  gpu=2, port=8046, launched_unix=started, gpu_before=state, state='running')
    save(RECORD, record)
    try:
        while child.poll() is None and not requested:
            time.sleep(.25)
    finally:
        # This unreaped direct child owns its isolated group. Do not repeatedly
        # compare cmdline during exit, when /proc fields can disappear in turn.
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
        record.update(state='released', stopped_unix=time.time(), occupied_seconds=time.time()-started,
                      exit_code=child.returncode)
        save(RECORD, record)
        save(OUT / 'runtime_completion.json', dict(live=False, session=record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'stop'))
    args = parser.parse_args()
    serve() if args.action == 'serve' else stop()
