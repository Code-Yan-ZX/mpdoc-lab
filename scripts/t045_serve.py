"""Own and release a small tensor-parallel server in unoccupied GPU memory."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t045.common import ART, save

def snapshot():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)

def main():
    ART.mkdir(parents=True, exist_ok=True)
    command = ['/home/yzx/doct/artifacts/envs/mpdoc/bin/python', '-m', 'vllm.entrypoints.openai.api_server',
        '--model', '/home/yzx/doct/artifacts/models/Qwen3.5-9B', '--served-model-name', 'docmemo-model',
        '--host', '127.0.0.1', '--port', '8045', '--tensor-parallel-size', '1',
        '--max-model-len', '131072', '--gpu-memory-utilization', '0.70',
        '--max-num-seqs', '8',
        '--max-num-batched-tokens', '2048', '--enforce-eager', '--trust-remote-code',
        '--mm-processor-cache-gb', '0', '--limit-mm-per-prompt', '{"image":256}',
        '--dtype', 'bfloat16']
    before = snapshot()
    values = {int(row.split(',')[0]): [int(v.strip()) for v in row.split(',')[1:]] for row in before.splitlines()}
    if any(values[gpu][0] - values[gpu][1] < 37000 for gpu in (2,)):
        print(before, flush=True)
        raise RuntimeError('Need at least37000MiB unoccupied on selected GPU; no process displaced')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               CUDA_HOME='/usr/local/cuda',CUDA_PATH='/usr/local/cuda',VLLM_USE_FLASHINFER_SAMPLER='0',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    logpath = ART / 'logs/server.log'; logpath.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with logpath.open('ab', buffering=0) as log:
        child = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
        identity = {'pid':child.pid, 'pgid':child.pid, 'command':command, 'gpus':[2], 'started_unix':started,
                    'before':before, 'log':str(logpath), 'same_weights':True, 'quantization':None,
                    'note':'idleGPU2; same unquantized weights; CUDA_HOME normalized after failed startup before any scientific request'}
        save(ART / 'server.json', identity)
        stopped = False
        stopped_at = None
        def stop(signum=None, frame=None):
            nonlocal stopped, stopped_at
            if not stopped and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                stopped = True
                stopped_at = time.time()
        signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
        try:
            while child.poll() is None:
                if time.time() - started > 12 * 3600 or (ART / 'STOP_SERVER').exists():
                    stop()
                if stopped_at is not None and time.time()-stopped_at>40 and child.poll() is None:
                    os.killpg(child.pid,signal.SIGKILL)
                time.sleep(2)
        finally:
            stop()
            try: child.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
            save(ART / 'server_released.json', dict(identity, ended_unix=time.time(),
                 elapsed_seconds=time.time()-started, returncode=child.returncode, after=snapshot()))

if __name__ == '__main__':
    main()
