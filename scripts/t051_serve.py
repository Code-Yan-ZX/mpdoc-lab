"""Finite owned T051 vLLM service; no model generation, no foreign process signals."""
import argparse
import hashlib
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ART = Path('/home/yzx/doct/artifacts/T051')
OUT = ROOT / 'research/results/T051'
START_IDLE_SECONDS = 2700
MANIFEST = Path('/home/yzx/doct/artifacts/files_qwen35_9b.sha256')
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
PREVIOUS = Path('/home/yzx/doct/artifacts/T048/original_server_released.json')
PREVIOUS_SHA = '6f6eb6188c779c24c0ddd6c794bf4d06ce01608a8d4c8fa2e14edfe7205f439b'
PRIOR_FAILURE_FILES = {
    '/home/yzx/doct/artifacts/T050/server.json': 'b3694eece703cfb43aba0cc11edc3a3f4e02d2a146c1a55e18e45e80303b6f33',
    '/home/yzx/doct/artifacts/T050/server_released.json': '9c47e480dcc9eb70231e38f9b877c6b60f58cde4ef449a97729f9c3c5c2ddd56',
    '/home/yzx/doct/artifacts/T050/logs/server.log': '55488a2ee256a9b52205822e4ec5e240ea56874d73820cb8a21d0a476a7a97ae',
    '/home/yzx/doct/artifacts/T050/model_verification.json': 'a676ed749de4c220986a63383f57045aa91ddf45daa0e205d8adaae0ee22e1d8',
    str(ROOT / 'research/results/T050/server_launch.json'): '38fe4eaa7f20c6a474021440f60571881096988e8073a845a36168093c3024f9',
    str(ROOT / 'research/results/T050/independent_server_failure_review.json'): 'f2d9880ff812314a097a97e48bcefb3f65ee276745f3975341bc3723db4aa152',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def verify_weights():
    checks = []
    for line in MANIFEST.read_text().splitlines():
        name, size, expected = line.rsplit(' ', 2)
        item = (MODEL / name).resolve(strict=True)
        if MODEL.resolve() not in item.parents or item.stat().st_size != int(size):
            raise RuntimeError('Model file path/size differs from historical manifest')
        actual = sha(item)
        if actual != expected: raise RuntimeError('Model file hash differs: ' + name)
        checks.append(dict(path=str(item), bytes=int(size), sha256=actual))
    if len(checks) != 17: raise RuntimeError('Expected exactly 17 model files')
    return checks


def verify_prior_failure():
    for path, expected in PRIOR_FAILURE_FILES.items():
        if sha(path) != expected: raise RuntimeError('Prior T050 failure evidence changed: '+path)
    old_out=ROOT/'research/results/T050'
    for name in ('plan.json','freeze.json','public_freeze.json','workflow_started.json',
                 'generation_requests.jsonl','judge_requests.jsonl','judgments.jsonl'):
        if (old_out/name).exists(): raise RuntimeError('T050 unexpectedly froze or made requests: '+name)
    if list((old_out/'arms').glob('*/results.jsonl')): raise RuntimeError('T050 unexpectedly has arm results')
    report=json.loads((old_out/'independent_server_failure_review.json').read_text())
    release=json.loads(Path('/home/yzx/doct/artifacts/T050/server_released.json').read_text())
    if (report['status']!='PASS_FAILED_START_REVIEW' or report['model_api_calls']!=0 or report['judge_api_calls']!=0
            or report['required_kv_gib']!=4.11 or report['available_kv_gib']!=3.98
            or release['returncode']!=1 or release['gpu_memory_utilization']!=.50):
        raise RuntimeError('Prior failed-start report differs')
    return dict(PRIOR_FAILURE_FILES)


def command():
    if sha(PREVIOUS) != PREVIOUS_SHA: raise RuntimeError('Original service receipt changed')
    previous = json.loads(PREVIOUS.read_text())
    cmd = list(previous['command'])
    i = cmd.index('--gpu-memory-utilization') + 1
    if cmd[i] != '0.70' or cmd[-2:] != ['--dtype', 'bfloat16'] or cmd[cmd.index('--port')+1] != '8045':
        raise RuntimeError('Original server command differs')
    cmd[i] = '0.54'
    return cmd


def available(snapshot):
    rows = {int(p[0]): [int(x.strip()) for x in p[1:]] for p in (s.split(',') for s in snapshot.splitlines())}
    total, used, _utilization = rows[2]
    return total - used >= total * .54 + 4096


def server_socket_owned(pid):
    inodes = set()
    for row in Path('/proc/net/tcp').read_text().splitlines()[1:]:
        f = row.split()
        if f[1] == '0100007F:1F6D' and f[3] == '0A': inodes.add(f[9])
    if not inodes: return False
    for fd in (Path('/proc') / str(pid) / 'fd').iterdir():
        try:
            if os.readlink(fd) in {'socket:[' + i + ']' for i in inodes}: return True
        except FileNotFoundError: pass
    return False


def descendants(pid):
    result, frontier = [], [pid]
    while frontier:
        parent = frontier.pop()
        try: children = (Path('/proc') / str(parent) / 'task' / str(parent) / 'children').read_text().split()
        except FileNotFoundError: continue
        for child in map(int, children): result.append(child); frontier.append(child)
    return result


def engine_pid(pid):
    found = []
    for child in descendants(pid):
        try:
            name = (Path('/proc') / str(child) / 'comm').read_text()
            cmd = (Path('/proc') / str(child) / 'cmdline').read_bytes().decode(errors='replace')
            if 'EngineCor' in name or 'EngineCore' in cmd: found.append(child)
        except FileNotFoundError: continue
    if len(found) != 1: raise RuntimeError('Expected one identifiable owned vLLM EngineCore')
    return found[0]


def workflow_state(out, ready_path, server_pid, ready_unix):
    """Accept only a start/terminal marker bound to this owner's frozen plan."""
    try:
        out = Path(out)
        ready_hash = sha(ready_path)
        plan_path = out / 'plan.json'
        plan_hash = sha(plan_path)
        plan = json.loads(plan_path.read_text())
        manifest = json.loads((out / 'public_freeze.json').read_text())
        start = json.loads((out / 'workflow_started.json').read_text())
        server = plan['shared_server_identity']
        if (manifest['plan_sha256'] != plan_hash or start['plan_sha256'] != plan_hash
                or server['service_ready_sha256'] != ready_hash
                or server['processes'][0]['pid'] != server_pid
                or start['unix'] < ready_unix):
            return 'unstarted'
        for name, value in [('workflow_complete.json','complete'), ('workflow_abort.json','abort')]:
            path = out / name
            if not path.exists(): continue
            terminal = json.loads(path.read_text())
            if terminal.get('plan_sha256') == plan_hash and terminal.get('unix',0) >= start['unix']:
                return value
        return 'running'
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return 'unstarted'


def workflow_stop_reason(state, ready_elapsed):
    if state in ('complete', 'abort'): return 'workflow_' + state
    if state == 'unstarted' and ready_elapsed >= START_IDLE_SECONDS: return 'workflow_start_idle_timeout'
    return None


def snapshot():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)


def serve(deadline):
    now = time.time()
    if not now + 600 < deadline <= now + 12*3600:
        raise ValueError('Set a finite deadline between 10 minutes and 12 hours from launch')
    ART.mkdir(parents=True, exist_ok=True)
    if any((ART / name).exists() for name in ('server.json', 'server_ready.json', 'STOP_SERVER', 'server_released.json')):
        raise RuntimeError('T051 server already attempted or stopped')
    prior_failure = verify_prior_failure()
    checks, cmd = verify_weights(), command()
    before = snapshot()
    if not available(before): raise RuntimeError('Insufficient GPU2 free memory including 4096 MiB margin; no other process displaced')
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(('127.0.0.1', 8045)) == 0: raise RuntimeError('Port 8045 already in use')
    weights = ART / 'model_verification.json'
    save(weights, dict(manifest=str(MANIFEST), manifest_sha256=sha(MANIFEST), checks=checks, status='PASS', unix=time.time()))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               CUDA_HOME='/usr/local/cuda', CUDA_PATH='/usr/local/cuda', VLLM_USE_FLASHINFER_SAMPLER='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    log = ART / 'logs/server.log'; log.parent.mkdir(parents=True, exist_ok=True)
    child, stop, stopped_at, reason = None, False, None, None
    started_mono = time.monotonic(); mono_deadline = started_mono + deadline - time.time()
    def request_stop(signum, frame):
        nonlocal stop, reason
        stop, reason = True, 'signal_' + str(signum)
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    with log.open('ab', buffering=0) as stream:
        try:
            child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=stream, start_new_session=True)
            record = dict(pid=child.pid, pgid=child.pid, supervisor_pid=os.getpid(), command=cmd, gpus=[2], quantization=None,
                          gpu_memory_utilization=.54, original_gpu_memory_utilization=.70, original_release_sha256=PREVIOUS_SHA,
                          model_verification_sha256=sha(weights), prior_t050_failure_sha256=prior_failure, started_unix=time.time(), deadline_unix=deadline, before=before)
            save(ART/'server.json', record)
            ready = False
            ready_mono = None
            ready_unix = None
            while child.poll() is None:
                if not ready and not stop:
                    try:
                        if not server_socket_owned(child.pid): raise RuntimeError('Not owned listener')
                        with urllib.request.urlopen('http://127.0.0.1:8045/health', timeout=2) as res:
                            if res.status != 200: raise RuntimeError('Health failed')
                        with urllib.request.urlopen('http://127.0.0.1:8045/v1/models', timeout=2) as res:
                            models = json.load(res)
                        matching = [m for m in models['data'] if m['id']=='docmemo-model' and m['root']==str(MODEL) and m['max_model_len']==131072]
                        if len(matching)!=1: raise RuntimeError('Model identity differs')
                        engine = engine_pid(child.pid)
                        ready_unix = time.time()
                        save(ART/'server_ready.json', dict(record, engine_pid=engine, health_status=200, models_response=models, ready_checked_unix=ready_unix))
                        ready_mono = time.monotonic()
                        ready = True
                    except (OSError, ValueError, RuntimeError, KeyError): pass
                if ready and not stop:
                    state = workflow_state(OUT, ART/'server_ready.json', child.pid, ready_unix)
                    workflow_reason = workflow_stop_reason(state, time.monotonic() - ready_mono)
                    if workflow_reason:
                        stop, reason = True, workflow_reason
                if not ready and time.monotonic() - started_mono >= 1200:
                    stop, reason = True, reason or 'readiness_timeout'
                if time.time() >= deadline or time.monotonic() >= mono_deadline:
                    stop, reason = True, reason or 'deadline'
                if (ART/'STOP_SERVER').exists(): stop, reason = True, reason or 'owned_stop_marker'
                if stop and stopped_at is None:
                    os.killpg(child.pid, signal.SIGTERM); stopped_at = time.monotonic()
                if stopped_at is not None and time.monotonic()-stopped_at > 40:
                    os.killpg(child.pid, signal.SIGKILL)
                time.sleep(1)
        finally:
            if child is not None:
                if child.poll() is None: os.killpg(child.pid, signal.SIGTERM)
                try: child.wait(timeout=40)
                except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
                save(ART/'server_released.json', dict(record, ended_unix=time.time(), returncode=child.returncode, release_reason=reason, after=snapshot()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--deadline-unix', type=float)
    args = parser.parse_args(argv)
    if not args.execute or args.deadline_unix is None: parser.error('Requires --execute and --deadline-unix')
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / '.server.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        serve(args.deadline_unix)


if __name__ == '__main__': main()
