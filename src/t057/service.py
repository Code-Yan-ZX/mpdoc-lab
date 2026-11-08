"""One-attempt, finite owner for each explicitly configured T057 model service."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

from src.t053.runtime import descendants, listener_owned, process_start_ticks, snapshot, memory_feasible
from src.t057.common import ART, OUT, PLAN, ROOT, load_plan, save, sha


def command(cfg):
    cmd = [cfg['python'], '-m', 'vllm.entrypoints.openai.api_server',
           '--model', cfg['model_path'], '--served-model-name', cfg['model_alias'],
           '--host', '127.0.0.1', '--port', str(cfg['port']), '--tensor-parallel-size', '1',
           '--max-model-len', str(cfg['max_model_len']), '--gpu-memory-utilization', str(cfg['memory']),
           '--max-num-seqs', str(cfg['max_num_seqs']), '--max-num-batched-tokens', str(cfg['max_num_batched_tokens']),
           '--enforce-eager', '--trust-remote-code', '--mm-processor-cache-gb', '0',
           '--limit-mm-per-prompt', json.dumps({'image': cfg['max_images'], 'video': 0}, separators=(',', ':')),
           '--dtype', 'bfloat16', '--safetensors-load-strategy', 'prefetch']
    if cfg.get('logits_processor'):
        cmd.extend(['--logits-processors', cfg['logits_processor']])
    return cmd


def child_environment(cfg):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg['gpu']), OMP_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH'] = cfg.get('dependencies_path', '') + os.pathsep + str(ROOT)
    for k in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(k, None)
    if cfg.get('cuda_home'):
        value = cfg['cuda_home']
        if not Path(value).is_absolute() or os.pathsep in value:
            raise ValueError('CUDA_HOME must be one explicit absolute toolkit directory')
        cuda = Path(value).resolve(strict=True)
        if not all((cuda/p).exists() for p in ('bin/nvcc', 'include/cuda.h', 'lib64/libcudart.so')):
            raise ValueError('Incomplete explicit CUDA compiler toolkit')
        workspace = Path(cfg['flashinfer_workspace_base']).resolve()
        if not workspace.is_relative_to(ART):
            raise ValueError('T057 compiler workspace must be experiment-owned')
        workspace.mkdir(parents=True, exist_ok=True)
        env.update(CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), CUDACXX=str(cuda/'bin/nvcc'),
                   FLASHINFER_WORKSPACE_BASE=str(workspace), MAX_JOBS='2', FLASHINFER_JIT_DEBUG='0')
        env.pop('FLASHINFER_JIT_VERBOSE', None)
        env['PATH'] = str(cuda/'bin') + os.pathsep + env.get('PATH', '')
        env['LD_LIBRARY_PATH'] = str(cuda/'lib64') + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    return env


def verify_model(cfg):
    source = Path(cfg['verification_path'])
    check = json.loads(source.read_text())
    files = check.get('files', check.get('checks'))
    if not isinstance(files, list) or not files:
        raise ValueError('Missing acquired model file inventory')
    root = Path(cfg['model_path']).resolve(strict=True)
    for item in files:
        p = Path(item['path']).resolve(strict=True)
        if root not in p.parents or p.stat().st_size != item['bytes'] or sha(p) != item['sha256']:
            raise RuntimeError('Model file identity differs: ' + str(p))
    return dict(status='PASS', acquired_verification_sha256=sha(source), files=files)


def serve(role, plan_path=PLAN):
    plan, ph, _ = load_plan(plan_path)
    cfg = plan['services'][role]
    art = ART / 'services' / role
    out = OUT / 'services' / role
    art.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    with (art / '.owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (art / 'server_attempt.json').exists():
            raise RuntimeError('This role has already had a service attempt; no implicit relaunch')
        begun, mono = time.time(), time.monotonic()
        end = min(plan['deadline_unix'], begun + plan['service_seconds'], cfg.get('phase_deadline_unix', float('inf')))
        mono_end = mono + end - begun
        if end - begun < 600:
            raise RuntimeError('Insufficient finite time remains for service')
        record = dict(role=role, plan_sha256=ph, config=cfg, command=command(cfg),
                      started_unix=begun, deadline_unix=end, supervisor_pid=os.getpid())
        save(art / 'server_attempt.json', record)
        child, reason, stop = None, None, False
        owned_ticks = {}
        def signal_stop(signum, frame):
            nonlocal reason, stop
            reason, stop = 'owner_signal_' + str(signum), True
        handlers = {s: signal.signal(s, signal_stop) for s in (signal.SIGTERM, signal.SIGINT)}
        def stop_child(sig):
            if child is not None:
                # A vLLM API leader can exit before its engine. Retain observed
                # descendant identities and signal only this launch's processes.
                try:
                    leader_owned = process_start_ticks(child.pid) == record.get('proc_start_ticks')
                except FileNotFoundError:
                    leader_owned = False
                if leader_owned:
                    for pid in descendants(child.pid):
                        try: owned_ticks.setdefault(pid, process_start_ticks(pid))
                        except FileNotFoundError: pass
                group_sent = False
                for pid, ticks in list(owned_ticks.items()):
                    try:
                        if process_start_ticks(pid) != ticks: continue
                        if os.getpgid(pid) == child.pid:
                            if not group_sent: os.killpg(child.pid, sig); group_sent = True
                        else:
                            os.kill(pid, sig)
                    except (FileNotFoundError, ProcessLookupError):
                        pass
        try:
            capacity = memory_feasible(snapshot(), cfg['gpu'], cfg['memory'], 4096)
            record['preflight_capacity'] = capacity
            save(art / 'server_preflight.json', record)
            if not capacity['feasible']:
                raise RuntimeError('GPU free memory insufficient; other processes preserved')
            with socket.socket() as probe:
                if probe.connect_ex(('127.0.0.1', cfg['port'])) == 0:
                    raise RuntimeError('Service port is occupied')
            save(art / 'model_verification.json', verify_model(cfg))
            capacity = memory_feasible(snapshot(), cfg['gpu'], cfg['memory'], 4096)
            if not capacity['feasible']:
                raise RuntimeError('GPU capacity changed while verifying weights')
            if stop or (art / 'STOP_SERVER').exists() or time.time() >= end or time.monotonic() >= mono_end:
                raise RuntimeError('Owner stopped or deadline reached before Popen')
            env = child_environment(cfg)
            record['explicit_child_environment'] = {k:env[k] for k in
                ('CUDA_VISIBLE_DEVICES','CUDA_HOME','CUDA_PATH','CUDACXX','FLASHINFER_WORKSPACE_BASE','MAX_JOBS','FLASHINFER_JIT_DEBUG') if k in env}
            log_path = art / 'server.log'
            with log_path.open('ab', buffering=0) as log:
                child = subprocess.Popen(command(cfg), cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
            record.update(pid=child.pid, pgid=child.pid, proc_start_ticks=process_start_ticks(child.pid),
                          launch_capacity=capacity, log=str(log_path))
            owned_ticks[child.pid] = record['proc_start_ticks']
            save(art / 'server.json', record)
            ready_at, stopping = None, None
            while child.poll() is None:
                for pid in descendants(child.pid):
                    try: owned_ticks.setdefault(pid, process_start_ticks(pid))
                    except FileNotFoundError: pass
                now = time.time()
                if ready_at is None and not stop:
                    try:
                        if not listener_owned(child.pid, cfg['port']):
                            raise RuntimeError('Listener not owned')
                        with urllib.request.urlopen(f"http://127.0.0.1:{cfg['port']}/health", timeout=2) as response:
                            if response.status != 200:
                                raise RuntimeError('Health not ready')
                        with urllib.request.urlopen(f"http://127.0.0.1:{cfg['port']}/v1/models", timeout=2) as response:
                            models = json.load(response)
                        matches = [m for m in models['data'] if m.get('id') == cfg['model_alias']
                                   and m.get('root') == cfg['model_path'] and m.get('max_model_len') == cfg['max_model_len']]
                        if len(matches) != 1:
                            raise RuntimeError('Live model identity differs')
                        ready_at = now
                        save(art / 'server_ready.json', dict(record, ready_checked_unix=now, models_response=models,
                                                            descendants=descendants(child.pid)))
                    except (OSError, ValueError, RuntimeError, KeyError):
                        pass
                for marker in ('stage_complete.json', 'stage_abort.json'):
                    p = out / marker
                    if p.exists() and json.loads(p.read_text()).get('plan_sha256') == ph:
                        stop, reason = True, reason or marker.removesuffix('.json')
                if (art / 'STOP_SERVER').exists(): stop, reason = True, reason or 'owned_stop_marker'
                if now >= end or time.monotonic() >= mono_end: stop, reason = True, reason or 'deadline'
                if ready_at is None and time.monotonic() - mono > plan['startup_seconds']:
                    stop, reason = True, reason or 'startup_timeout'
                if ready_at is not None and not (out / 'bound.json').exists() and now - ready_at > 1800:
                    stop, reason = True, reason or 'unbound_idle_timeout'
                if stop and stopping is None:
                    stopping = time.monotonic(); stop_child(signal.SIGTERM)
                if stopping is not None and time.monotonic() - stopping > 40:
                    stop_child(signal.SIGKILL)
                time.sleep(1)
            reason = reason or 'server_exited'
        except BaseException as exc:
            record.update(error_type=type(exc).__name__, error=str(exc))
            reason = reason or 'owner_or_startup_error'
            raise
        finally:
            if child is not None:
                stop_child(signal.SIGTERM)
                try: child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    stop_child(signal.SIGKILL); child.wait(timeout=30)
                stop_child(signal.SIGKILL)
                until = time.monotonic() + 30
                while time.monotonic() < until:
                    live = []
                    for pid, ticks in owned_ticks.items():
                        try:
                            if process_start_ticks(pid) == ticks:
                                stat = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
                                if stat != 'Z': live.append(pid)
                        except FileNotFoundError: pass
                    if not live: break
                    time.sleep(1)
                if live:
                    record['cleanup_pending_pids'] = live
            record.update(ended_unix=time.time(), elapsed_seconds=time.monotonic()-mono,
                          release_reason=reason, launched=child is not None,
                          returncode=child.returncode if child is not None else None,
                          observed_owned_processes=owned_ticks,
                          released=not bool(record.get('cleanup_pending_pids')))
            save(art / 'server_released.json', record)
            for sig, old in handlers.items(): signal.signal(sig, old)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', required=True, choices=['extractor', 'mineru', 'reader'])
    p.add_argument('--plan', type=Path, default=PLAN); p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.execute: p.error('Service requires explicit --execute')
    serve(a.role, a.plan)
