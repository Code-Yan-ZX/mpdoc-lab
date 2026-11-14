"""Finite, ownership-checked T061 service for the migrated 24 GiB host."""
from __future__ import annotations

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

from .common import ART, OUT, PLAN, PYTHON, ROOT, load_plan, save


def ticks(pid):
    return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[19]


def same(pid, expected):
    try:
        return ticks(pid) == expected
    except (OSError, ValueError):
        return False


def descendants(pid):
    parents = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            rest = path.read_text().rsplit(')', 1)[1].split()
            parents[int(path.parent.name)] = int(rest[1])
        except (OSError, ValueError, IndexError):
            pass
    found, todo = [], [pid]
    while todo:
        parent = todo.pop()
        children = [p for p, pp in parents.items() if pp == parent]
        found.extend(children); todo.extend(children)
    return found


def capacity(cfg):
    raw = subprocess.check_output(['nvidia-smi', '--id='+str(cfg.get('gpu', 0)),
        '--query-gpu=memory.total,memory.free,memory.used', '--format=csv,noheader,nounits'], text=True)
    total, free, used = (int(x.strip()) for x in raw.strip().split(','))
    required = int(total * cfg.get('memory', .90)) + 1024
    return dict(total_mib=total, free_mib=free, used_mib=used, required_mib=required,
                feasible=free >= required)


def command(cfg):
    backend = cfg.get('backend', 'transformers')
    if backend == 'transformers':
        return [cfg.get('python', PYTHON), '-u', '-m', 'src.t061.server',
            '--model', cfg['model_path'], '--model-alias', cfg['model_alias'],
            '--port', str(cfg['port']), '--max-model-len', str(cfg.get('max_model_len', 16384))]
    if backend != 'vllm':
        raise ValueError('Unknown service backend')
    return [cfg.get('python', PYTHON), '-m', 'vllm.entrypoints.openai.api_server',
        '--model', cfg['model_path'], '--served-model-name', cfg['model_alias'],
        '--host', '127.0.0.1', '--port', str(cfg['port']), '--tensor-parallel-size', '1',
        '--max-model-len', str(cfg.get('max_model_len', 16384)),
        '--gpu-memory-utilization', str(cfg.get('memory', .90)),
        '--max-num-seqs', '1', '--max-num-batched-tokens', '2048',
        '--enforce-eager', '--trust-remote-code', '--dtype', 'bfloat16',
        '--limit-mm-per-prompt', json.dumps({'image': cfg.get('max_images', 5), 'video': 0})]


def serve():
    plan, ph = load_plan()
    cfg = plan['services']['reader']
    art, out = ART/'services/reader', OUT/'services/reader'
    art.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    with (art/'.owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (art/'server_attempt.json').exists():
            raise RuntimeError('Service attempt already recorded; use a new explicitly reviewed attempt')
        begun, mono = time.time(), time.monotonic()
        end = min(plan['deadline_unix'], begun + plan['service_seconds'])
        if end - begun < 300:
            raise RuntimeError('Insufficient finite service time')
        record = dict(plan_sha256=ph, command=command(cfg), config=cfg, started_unix=begun,
            deadline_unix=end, supervisor_pid=os.getpid(), supervisor_ticks=ticks(os.getpid()))
        save(art/'server_attempt.json', record)
        child, reason, stopping = None, None, None
        owned, stop = {}, False
        def receive(signum, frame):
            nonlocal stop, reason
            stop, reason = True, 'owner_signal_'+str(signum)
        handlers = {sig: signal.signal(sig, receive) for sig in (signal.SIGINT, signal.SIGTERM)}
        def remember():
            if child is not None and same(child.pid, record.get('proc_start_ticks')):
                for pid in descendants(child.pid):
                    try: owned.setdefault(pid, ticks(pid))
                    except OSError: pass
        def terminate(sig):
            remember()
            group_sent = False
            for pid, start in list(owned.items()):
                if not same(pid, start): continue
                try:
                    if child is not None and os.getpgid(pid) == child.pid:
                        if not group_sent: os.killpg(child.pid, sig); group_sent = True
                    else: os.kill(pid, sig)
                except (OSError, ProcessLookupError): pass
        try:
            if not Path(cfg['model_path']).is_dir(): raise FileNotFoundError(cfg['model_path'])
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1', cfg['port'])) == 0:
                    raise RuntimeError('Service port is occupied')
            record['capacity'] = capacity(cfg)
            save(art/'server_preflight.json', record)
            if not record['capacity']['feasible']:
                raise RuntimeError('Insufficient free GPU memory; foreign processes preserved')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg.get('gpu', 0)),
                OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', VLLM_USE_FLASHINFER_SAMPLER='0',
                PYTHONPATH=str(ROOT), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):
                env.pop(key, None)
            logpath = art/'server.log'
            with logpath.open('ab', buffering=0) as log:
                child = subprocess.Popen(command(cfg), cwd=ROOT, env=env, stdout=log,
                    stderr=log, start_new_session=True)
            record.update(pid=child.pid, pgid=child.pid, proc_start_ticks=ticks(child.pid), log=str(logpath))
            owned[child.pid] = record['proc_start_ticks']
            save(art/'server.json', record)
            ready = False
            while child.poll() is None:
                remember()
                now = time.time()
                if not ready and not stop:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{cfg['port']}/v1/models", timeout=1) as reply:
                            models = json.load(reply)
                        entries = models['data']
                        if len(entries) != 1 or entries[0]['id'] != cfg['model_alias']:
                            raise ValueError('Live model identity differs')
                        if entries[0].get('root') != cfg['model_path']:
                            raise ValueError('Live model root differs')
                        ready = True
                        save(art/'server_ready.json', dict(record, ready_checked_unix=now,
                            models_response=models, descendants=descendants(child.pid)))
                    except (OSError, ValueError, KeyError): pass
                for marker in ('stage_complete.json', 'stage_abort.json'):
                    target = out/marker
                    if target.exists() and json.loads(target.read_text()).get('plan_sha256') == ph:
                        stop, reason = True, marker
                if (art/'STOP_SERVER').exists(): stop, reason = True, reason or 'owned_stop_marker'
                if now >= end or time.monotonic()-mono >= end-begun:
                    stop, reason = True, reason or 'deadline'
                if not ready and time.monotonic()-mono > plan['startup_seconds']:
                    stop, reason = True, reason or 'startup_timeout'
                if stop and stopping is None:
                    stopping = time.monotonic(); terminate(signal.SIGTERM)
                if stopping is not None and time.monotonic()-stopping > 20:
                    terminate(signal.SIGKILL)
                time.sleep(1)
            reason = reason or 'server_exited'
        except BaseException as exc:
            record.update(error_type=type(exc).__name__, error=str(exc))
            reason = reason or 'owner_or_startup_error'
            raise
        finally:
            if child is not None:
                terminate(signal.SIGTERM)
                try: child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    terminate(signal.SIGKILL); child.wait(timeout=10)
                terminate(signal.SIGKILL)
            live = [pid for pid, start in owned.items() if same(pid, start)]
            record.update(ended_unix=time.time(), elapsed_seconds=time.monotonic()-mono,
                release_reason=reason, launched=child is not None,
                returncode=child.returncode if child is not None else None,
                observed_owned_processes=owned, cleanup_pending_pids=live, released=not live)
            save(art/'server_released.json', record)
            for sig, old in handlers.items(): signal.signal(sig, old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['serve','status','stop'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.action == 'serve':
        if not args.execute: parser.error('serve requires --execute')
        serve(); return
    target = ART/'services/reader/server_attempt.json'
    if not target.exists(): print(json.dumps({'status':'not_started'})); return
    record = json.loads(target.read_text())
    alive = same(record['supervisor_pid'], record['supervisor_ticks'])
    if args.action == 'stop' and alive:
        if not args.execute: parser.error('stop requires --execute')
        os.kill(record['supervisor_pid'], signal.SIGTERM)
    print(json.dumps({'owner_alive':alive, 'record':str(target), 'action':args.action}))


if __name__ == '__main__': main()
