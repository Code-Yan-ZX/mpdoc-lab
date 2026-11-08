"""Finite, independently owned T053 model service. Importing never starts it."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T053')
OUT = ROOT / 'research/results/T053'
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
MANIFEST = Path('/home/yzx/doct/artifacts/files_qwen35_9b.sha256')
PYTHON = Path('/home/yzx/doct/artifacts/envs/mpdoc/bin/python')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


@dataclass(frozen=True)
class ServiceConfig:
    gpu: int = 2
    port: int = 8053
    memory: float = .47
    max_model_len: int = 65536
    max_num_seqs: int = 2
    max_num_batched_tokens: int = 4096
    reserve_mib: int = 3072
    idle_seconds: int = 2700
    startup_seconds: int = 1200
    deadline_unix: float = 0


def snapshot():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)


def memory_feasible(gpu_snapshot, gpu=2, fraction=.47, reserve_mib=3072):
    rows = {int(p[0]): [int(v.strip()) for v in p[1:]]
            for p in (line.split(',') for line in gpu_snapshot.splitlines() if line.strip())}
    if gpu not in rows or not 0 < fraction < 1 or reserve_mib < 3072:
        raise ValueError('Invalid GPU, memory fraction, or less than 3 GiB reserve')
    total, used, utilization = rows[gpu]
    required = total * fraction + reserve_mib
    return dict(gpu=gpu, total_mib=total, used_mib=used, free_mib=total-used,
                utilization_percent=utilization, model_budget_mib=total*fraction,
                reserve_mib=reserve_mib, required_free_mib=required,
                feasible=total-used >= required)


def verify_weights(model=MODEL, manifest=MANIFEST):
    model, manifest = Path(model).resolve(strict=True), Path(manifest)
    checks = []
    for line in manifest.read_text().splitlines():
        name, size, expected = line.rsplit(' ', 2)
        path = (model / name).resolve(strict=True)
        if model not in path.parents or path.stat().st_size != int(size) or sha(path) != expected:
            raise RuntimeError('Model file identity differs: ' + name)
        checks.append(dict(path=str(path), bytes=int(size), sha256=expected))
    if len(checks) != 17 or len({c['path'] for c in checks}) != 17:
        raise RuntimeError('Expected exactly 17 unique historical model files')
    return dict(status='PASS', manifest=str(manifest), manifest_sha256=sha(manifest), checks=checks)


def command(config):
    return [str(PYTHON), '-m', 'vllm.entrypoints.openai.api_server', '--model', str(MODEL),
            '--served-model-name', 'docmemo-model', '--host', '127.0.0.1', '--port', str(config.port),
            '--tensor-parallel-size', '1', '--max-model-len', str(config.max_model_len),
            '--gpu-memory-utilization', str(config.memory), '--max-num-seqs', str(config.max_num_seqs),
            '--max-num-batched-tokens', str(config.max_num_batched_tokens), '--enforce-eager',
            '--trust-remote-code', '--mm-processor-cache-gb', '0', '--limit-mm-per-prompt', '{"image":32}',
            '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_xml', '--dtype', 'bfloat16']


def descendants(pid):
    found, frontier = [], [pid]
    while frontier:
        parent = frontier.pop()
        try:
            children = (Path('/proc') / str(parent) / 'task' / str(parent) / 'children').read_text().split()
        except FileNotFoundError:
            continue
        for child in map(int, children):
            found.append(child); frontier.append(child)
    return found


def process_start_ticks(pid):
    # comm may contain spaces or ')' characters, so split after its final ')'.
    stat_tail = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    return int(stat_tail[19])


def listener_owned(pid, port):
    inodes = set()
    for line in Path('/proc/net/tcp').read_text().splitlines()[1:]:
        fields = line.split()
        if fields[1] == '0100007F:' + format(port, '04X') and fields[3] == '0A':
            inodes.add(fields[9])
    if not inodes:
        return False
    for process in [pid] + descendants(pid):
        try:
            descriptors = list((Path('/proc') / str(process) / 'fd').iterdir())
        except FileNotFoundError:
            continue
        for fd in descriptors:
            try:
                if os.readlink(fd) in {'socket:[' + inode + ']' for inode in inodes}:
                    return True
            except FileNotFoundError:
                pass
    return False


def workflow_state(out, ready_path, pid, ready_unix):
    """Only markers tied to this actual owner and immutable plan release it."""
    out = Path(out)
    try:
        plan_path = out / 'plan.json'
        ph = sha(plan_path)
        plan = json.loads(plan_path.read_text())
        start = json.loads((out / 'workflow_started.json').read_text())
        if start.get('plan_sha256') != ph or start.get('unix', 0) < ready_unix:
            return 'unstarted'
        # The root runner binds ready identity either in its start or its plan.
        identity = start.get('service_identity', plan.get('service_identity', plan.get('shared_server_identity', {})))
        bound_pid = identity.get('pid')
        if bound_pid is None and identity.get('processes'):
            bound_pid = identity['processes'][0].get('pid')
        ready_sha = identity.get('service_ready_sha256', start.get('service_ready_sha256'))
        if bound_pid != pid or ready_sha != sha(ready_path):
            return 'unstarted'
        for name in ('generation_complete.json', 'workflow_complete.json', 'workflow_abort.json'):
            marker = out / name
            if marker.exists():
                terminal = json.loads(marker.read_text())
                if terminal.get('plan_sha256') == ph and terminal.get('unix', 0) >= start['unix']:
                    return name.removesuffix('.json')
        return 'running'
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return 'unstarted'


def _stop_owned(child, sig):
    # Only the fresh session created below is ever signalled.
    if child.poll() is None:
        if os.getpgid(child.pid) != child.pid:
            raise RuntimeError('Owned server process group unexpectedly changed')
        os.killpg(child.pid, sig)


def serve(config, *, art=ART, out=OUT):
    """Start once; caller must explicitly invoke this after CPU review."""
    art, out = Path(art), Path(out)
    now = time.time()
    if not now + 600 < config.deadline_unix <= now + 48 * 3600:
        raise ValueError('Require a finite deadline from 10 minutes to 48 hours')
    if config.gpu < 0 or not 1024 <= config.port <= 65535 or config.idle_seconds <= 0:
        raise ValueError('Invalid GPU, port, or idle timeout')
    if config.max_model_len != 65536 or config.max_num_seqs != 2 or config.max_num_batched_tokens != 4096:
        raise ValueError('T053 requires the preregistered 64k/2-sequence/4096-token service')
    art.mkdir(parents=True, exist_ok=True)
    with (art / '.server.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = art / 'server_attempt.json'
        if attempt.exists() or any((art / name).exists() for name in
                                  ('server.json', 'server_ready.json', 'STOP_SERVER', 'server_released.json')):
            raise RuntimeError('T053 service already attempted or stopped; no implicit relaunch')
        save(attempt, dict(config=asdict(config), started_unix=now))
        record, child, reason = dict(config=asdict(config), started_unix=now), None, None
        started_mono = time.monotonic()
        mono_deadline = started_mono + config.deadline_unix - time.time()
        stop_requested = False
        def request_stop(signum, frame):
            nonlocal stop_requested, reason
            stop_requested, reason = True, 'owner_signal_' + str(signum)
        old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            before = snapshot()
            capacity = memory_feasible(before, config.gpu, config.memory, config.reserve_mib)
            record.update(before=before, memory_check=capacity, command=command(config), gpus=[config.gpu],
                          quantization=None, gpu_memory_utilization=config.memory, deadline_unix=config.deadline_unix)
            save(art / 'server_preflight.json', record)
            if not capacity['feasible']:
                raise RuntimeError('Insufficient free GPU memory including exact 3 GiB reserve')
            with socket.socket() as probe:
                probe.settimeout(1)
                if probe.connect_ex(('127.0.0.1', config.port)) == 0:
                    raise RuntimeError('Requested localhost port is already occupied')
            weight_check = verify_weights()
            save(art / 'model_verification.json', dict(weight_check, unix=time.time()))
            # Recheck after hashing; another user's allocation may have changed.
            capacity = memory_feasible(snapshot(), config.gpu, config.memory, config.reserve_mib)
            if not capacity['feasible']:
                raise RuntimeError('GPU capacity changed during weight verification')
            if (stop_requested or (art / 'STOP_SERVER').exists() or time.time() >= config.deadline_unix
                    or time.monotonic() >= mono_deadline):
                raise RuntimeError('Owner stopped or deadline passed before launch')
            record.update(memory_check_at_launch=capacity, model_verification_sha256=sha(art / 'model_verification.json'))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(config.gpu), TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', CUDA_HOME='/usr/local/cuda', CUDA_PATH='/usr/local/cuda',
                       VLLM_USE_FLASHINFER_SAMPLER='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
                env.pop(key, None)
            log_path = art / 'logs/server.log'; log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('ab', buffering=0) as log:
                child = subprocess.Popen(record['command'], cwd=ROOT, env=env, stdout=log, stderr=log,
                                         start_new_session=True)
                record.update(pid=child.pid, pgid=child.pid, proc_start_ticks=process_start_ticks(child.pid),
                              supervisor_pid=os.getpid(), log=str(log_path))
                save(art / 'server.json', record)
                ready_mono = ready_unix = None
                stopping_mono = None
                while child.poll() is None:
                    if ready_mono is None and not stop_requested:
                        try:
                            if not listener_owned(child.pid, config.port):
                                raise RuntimeError('Listener not owned by this launch')
                            with urllib.request.urlopen(f'http://127.0.0.1:{config.port}/health', timeout=2) as response:
                                if response.status != 200: raise RuntimeError('Health not ready')
                            with urllib.request.urlopen(f'http://127.0.0.1:{config.port}/v1/models', timeout=2) as response:
                                models = json.load(response)
                            matches = [m for m in models['data'] if m.get('id') == 'docmemo-model'
                                       and m.get('root') == str(MODEL) and m.get('max_model_len') == config.max_model_len]
                            if len(matches) != 1: raise RuntimeError('Live model identity differs')
                            ready_mono, ready_unix = time.monotonic(), time.time()
                            save(art / 'server_ready.json', dict(record, health_status=200, models_response=models,
                                 ready_checked_unix=ready_unix, descendants=descendants(child.pid)))
                        except (OSError, RuntimeError, ValueError, KeyError):
                            pass
                    if ready_mono is not None and not stop_requested:
                        state = workflow_state(out, art / 'server_ready.json', child.pid, ready_unix)
                        if state not in ('running', 'unstarted'):
                            stop_requested, reason = True, state
                        elif state == 'unstarted' and time.monotonic() - ready_mono >= config.idle_seconds:
                            stop_requested, reason = True, 'unbound_workflow_idle_timeout'
                    if ready_mono is None and time.monotonic() - started_mono >= config.startup_seconds:
                        stop_requested, reason = True, reason or 'readiness_timeout'
                    if time.time() >= config.deadline_unix or time.monotonic() >= mono_deadline:
                        stop_requested, reason = True, reason or 'deadline'
                    if (art / 'STOP_SERVER').exists():
                        stop_requested, reason = True, reason or 'owned_stop_marker'
                    if stop_requested and stopping_mono is None:
                        _stop_owned(child, signal.SIGTERM); stopping_mono = time.monotonic()
                    if stopping_mono is not None and time.monotonic() - stopping_mono >= 40:
                        _stop_owned(child, signal.SIGKILL)
                    time.sleep(1)
                reason = reason or 'server_exited'
        except BaseException as exc:
            reason = reason or 'launch_or_owner_error'
            record.update(error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            if child is not None:
                _stop_owned(child, signal.SIGTERM)
                try: child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    _stop_owned(child, signal.SIGKILL); child.wait(timeout=20)
            record.update(ended_unix=time.time(), elapsed_seconds=time.monotonic()-started_mono,
                          release_reason=reason, returncode=child.returncode if child is not None else None,
                          launched=child is not None)
            try: record['after'] = snapshot()
            except OSError: pass
            save(art / 'server_released.json', record)
            for sig, handler in old_handlers.items(): signal.signal(sig, handler)
