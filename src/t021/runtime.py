"""Own only T021's one empty GPU service, released by its experiment driver."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from src.t018.runtime import proc, owned
from src.t021.transport import append

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T021'
RECORD = OUT / 'server.json'


def stop():
    if not RECORD.exists():
        return
    record = json.loads(RECORD.read_text())
    if owned(record):
        os.killpg(record['pgid'], signal.SIGTERM)
        deadline = time.time() + 25
        while time.time() < deadline and owned(record):
            time.sleep(.25)
        if owned(record):
            os.killpg(record['pgid'], signal.SIGKILL)


def serve(gpu=1):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    if RECORD.exists() and owned(json.loads(RECORD.read_text())):
        raise RuntimeError('T021 service already live')
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1', 8044)) == 0:
            raise RuntimeError('Port8044 already occupied')
    state = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    selected = next([int(x.strip()) for x in line.split(',')] for line in state.splitlines()
                    if int(line.split(',')[0]) == gpu)
    assert selected[1] < 1000 and selected[2] < 5, 'Use an empty GPU'
    command = ['/home/yzx/doct/artifacts/envs/mpdoc/bin/vllm', 'serve',
               '/home/yzx/doct/artifacts/models/Qwen3.5-9B', '--served-model-name', 'docmemo-model',
               '--max-model-len', '131072', '--gpu-memory-utilization', '.80',
               '--max-num-seqs', '8', '--max-num-batched-tokens', '8192',
               '--limit-mm-per-prompt', '{"image":512}', '--trust-remote-code',
               '--host', '127.0.0.1', '--port', '8044']
    env = os.environ.copy()
    for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER='0')
    start = time.time()
    with (OUT / 'logs/server.log').open('a') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(.5)
    record = dict(pid=child.pid, **proc(child.pid), gpu=gpu, port=8044,
                  launched_unix=start, gpu_before=state, context=131072, max_tokens=16384,
                  native_thinking=False, reasoning_parser=None)
    RECORD.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)
    try:
        while child.poll() is None:
            time.sleep(1)
    finally:
        if child.poll() is None:
            stop()
        child.wait(timeout=30)
        session = dict(record, stopped_unix=time.time(), occupied_seconds=time.time()-start,
                       exit_code=child.returncode)
        append(OUT / 'server_sessions.jsonl', session)
        (OUT / 'runtime_completion.json').write_text(json.dumps(dict(live=bool(owned(record)),
                                                                    session=session), indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['serve', 'stop', 'status'])
    p.add_argument('--gpu', type=int, default=1)
    a = p.parse_args()
    if a.action == 'serve':
        serve(a.gpu)
    elif a.action == 'stop':
        stop()
    else:
        r = json.loads(RECORD.read_text()) if RECORD.exists() else None
        print(json.dumps(dict(record=r, live=bool(r and owned(r)))))
