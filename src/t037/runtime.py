"""Own the independent, shared-GPU T037 service within eight cumulative hours.

Only ``serve`` can launch a process. ``status`` and ``stop`` identify recorded
processes by Linux start ticks and process group before signaling anything.
"""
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
import time
import uuid

from src.t032.runner import append, rows, save

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T037'
ART = Path('/home/yzx/doct/artifacts/T037')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'
ENDPOINT = 'http://127.0.0.1:8037/v1'
GPU_LIMIT_SECONDS = 28800
RESERVE_MIB = 4096


def identity(pid):
    if type(pid) is not int or pid <= 0:
        return None
    try:
        path = Path('/proc') / str(pid)
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(start_ticks=int(fields[19]), pgid=os.getpgid(pid),
                    command=(path / 'cmdline').read_bytes().decode().split('\0')[:-1])
    except (OSError, ProcessLookupError):
        return None


def owned(pid, expected):
    current = identity(pid)
    return bool(current and expected and all(current[k] == expected.get(k) for k in ('start_ticks', 'pgid'))
                and ('command' not in expected or current.get('command') == expected['command']))


def session_totals(path=None):
    starts, ends = {}, {}
    for row in rows(path or OUT / 'service_sessions.jsonl'):
        event, sid = row.get('event'), row.get('session_id')
        target = starts if event == 'start' else ends if event == 'end' else None
        if target is None or not isinstance(sid, str) or not sid or sid in target:
            raise ValueError('Invalid or duplicate T037 GPU session event')
        target[sid] = row
    if ends.keys() - starts.keys():
        raise ValueError('T037 GPU session completion has no start')
    for sid, row in ends.items():
        elapsed = row.get('occupied_seconds')
        if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
                or row.get('plan_sha256') != starts[sid].get('plan_sha256')):
            raise ValueError('T037 GPU session settlement differs')
    return sum(row['occupied_seconds'] for row in ends.values()), starts.keys() - ends.keys()


def gpu_snapshot(gpu):
    value = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.total,memory.free,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True).strip()
    fields = [part.strip() for part in value.split(',')]
    return dict(total_mib=int(fields[0]), free_mib=int(fields[1]), used_mib=int(fields[2]),
                utilization_gpu=int(fields[3]))



def load_runtime_plan(path, *, require_frozen=True):
    """Validate a frozen final or preparation plan without touching the GPU.

    A preparation plan lives beside the final plan and shares the service and
    preparation GPU ledgers. Its freeze is ``preparation_freeze.json`` when the
    plan is named ``preparation_plan.json``. Preparation jobs/resources are
    supplied by the preparation code; their complete plan hash is frozen here.
    """
    from src.t037.runner import verify_freeze, load_plan
    path = Path(path)
    plan = json.loads(path.read_text())
    if plan.get('experiment') == 'T037':
        return load_plan(path, verify_images=False, require_frozen=require_frozen)
    if plan.get('experiment') != 'T037_PREP':
        raise ValueError('Foreign T037 service plan')
    verify_freeze(path, required=require_frozen)
    cfg = plan.get('config', {})
    if (cfg.get('endpoint', '').rstrip('/') != ENDPOINT or cfg.get('context_tokens', 131072) != 131072 or
            cfg.get('model', 'docmemo-model') != 'docmemo-model'):
        raise ValueError('Preparation service endpoint/model/context differs')
    deadline = cfg.get('deadline_unix')
    limit = cfg.get('gpu_limit_seconds')
    if (type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0 or
            type(limit) not in (int, float) or not math.isfinite(limit) or not 0 < limit <= GPU_LIMIT_SECONDS):
        raise ValueError('Missing preparation service time ceilings')
    marker = cfg.get('completion_marker', 'preparation_complete.json')
    if not isinstance(marker, str) or Path(marker).name != marker or marker in ('.', '..'):
        raise ValueError('Invalid T037 service completion marker')
    cfg['completion_marker'] = marker
    return plan, __import__('hashlib').sha256(path.read_bytes()).hexdigest()


def verify_prior_ledgers(output, config):
    """V2 appends to the exact v1 GPU history; no phase can reset its cost."""
    if config.get('scorer_phase') != 'v2_summary_only':
        return
    from src.t037.runner import sha
    output = Path(output).resolve()
    manifest_path = Path(config['prior_scorer_attempt_manifest'])
    if sha(manifest_path) != config.get('prior_scorer_attempt_manifest_sha256'):
        raise ValueError('Prior scorer archive manifest changed')
    manifest = json.loads(manifest_path.read_text())
    for filename in ('prep_gpu_sessions.jsonl', 'service_sessions.jsonl'):
        path = output / filename
        snapshot = manifest.get('receipts', {}).get(str(path))
        if not isinstance(snapshot, dict) or sha(snapshot['path']) != snapshot.get('sha256'):
            raise ValueError('Missing or changed archived GPU ledger')
        if not path.read_bytes().startswith(Path(snapshot['path']).read_bytes()):
            raise ValueError('Global GPU ledger was reset or rewritten across scorer phases')


def output_directory(plan_path, config=None):
    if config is None:
        config = json.loads(Path(plan_path).read_text()).get('config', {})
    return Path(config.get('study_output_dir', Path(plan_path).parent)).resolve()


def serve(plan_path):
    plan_path = Path(plan_path).resolve()
    plan, ph = load_runtime_plan(plan_path)
    config = plan['config']
    gpu = config.get('gpu_id', 0)
    if config['endpoint'].rstrip('/') != ENDPOINT or type(gpu) is not int or gpu < 0:
        raise ValueError('T037 requires its independent port8037 and a nonnegative GPU index')
    limit = config.get('gpu_limit_seconds', GPU_LIMIT_SECONDS)
    if type(limit) not in (int, float) or not math.isfinite(limit) or not 0 < limit <= GPU_LIMIT_SECONDS:
        raise ValueError('T037 GPU occupancy limit cannot exceed eight hours')
    deadline = config['deadline_unix']
    if time.time() >= deadline:
        raise RuntimeError('The absolute two-day T037 deadline has passed')
    utilization = config.get('gpu_memory_utilization', .55)
    max_seqs = config.get('max_num_seqs', 1)
    if utilization != .55 or type(max_seqs) is not int or max_seqs not in (1, 2):
        raise ValueError('T037 requires memory utilization .55 and one or two sequences')
    reserve_mib = config.get('gpu_reserve_mib', RESERVE_MIB)
    if type(reserve_mib) is not int or reserve_mib < RESERVE_MIB:
        raise ValueError('T037 must retain at least 4096 MiB shared-GPU free memory')
    output = output_directory(plan_path, config)
    output.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    with (output / '.service.lock').open('a') as service_lock:
        fcntl.flock(service_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_prior_ledgers(output, config)
        occupied, unknown = session_totals(output / 'service_sessions.jsonl')
        if unknown:
            raise RuntimeError('Unsettled T037 GPU session; inspect ownership and cost before restarting')
        record_path = output / 'server.json'
        old = json.loads(record_path.read_text()) if record_path.exists() else {}
        if (owned(old.get('pid'), old.get('child_identity'))
                or owned(old.get('wrapper_pid'), old.get('wrapper_identity'))):
            raise RuntimeError('An owned T037 service is still alive')
        prep_occupied, prep_unknown = session_totals(output / 'prep_gpu_sessions.jsonl')
        if prep_unknown:
            raise RuntimeError('Unsettled T037 preparation GPU session; inspect before launching')
        if occupied + prep_occupied >= GPU_LIMIT_SECONDS:
            raise RuntimeError('Combined preparation and inference eight-hour GPU cap exhausted')
        remaining = min(limit - occupied, GPU_LIMIT_SECONDS - prep_occupied - occupied, deadline - time.time())
        if remaining <= 60:
            raise RuntimeError('Cumulative T037 eight-hour GPU limit exhausted')
        complete = output / config.get('completion_marker', 'generation_complete.json')
        if complete.exists():
            raise RuntimeError('This T037 plan already has a generation completion marker')
        # Do not spend GPU startup time against a port owned by another process.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(('127.0.0.1', 8037))
        before = gpu_snapshot(gpu)
        if before['free_mib'] < math.ceil(before['total_mib'] * utilization) + reserve_mib:
            raise RuntimeError('Insufficient selected GPU free memory for utilization .55 and the 4 GiB reserve')
        command = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL,
                   '--served-model-name', 'docmemo-model', '--max-model-len', '131072',
                   '--gpu-memory-utilization', str(utilization), '--max-num-seqs', str(max_seqs),
                   '--max-num-batched-tokens', '2048', '--limit-mm-per-prompt', '{"image":8}',
                   '--mm-processor-cache-gb', '.25', '--enforce-eager', '--trust-remote-code',
                   '--host', '127.0.0.1', '--port', '8037']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER='0',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
        for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
            env.pop(name, None)
        session_id = 't037-service-' + uuid.uuid4().hex
        began, began_mono = time.time(), time.monotonic()
        wrapper = identity(os.getpid())
        append(output / 'service_sessions.jsonl', dict(event='start', session_id=session_id, plan_sha256=ph,
                                                   unix=began, wrapper_pid=os.getpid(), wrapper_identity=wrapper))
        log_path = ART / (session_id + '.log')
        child, log, record = None, None, None
        stopped = False

        def request_stop(*_):
            nonlocal stopped
            stopped = True

        previous_signals = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        reason = 'launch_failure'
        try:
            log = log_path.open('ab')
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            child_identity = identity(child.pid)
            if not child_identity:
                raise RuntimeError('T037 child exited before ownership could be established')
            record = dict(session_id=session_id, plan_sha256=ph, pid=child.pid, child_identity=child_identity,
                          wrapper_pid=os.getpid(), wrapper_identity=wrapper, gpu=gpu, endpoint=ENDPOINT,
                          command=command, gpu_before=before, state='running', launched_unix=began,
                          maximum_seconds=remaining, cumulative_maximum_seconds=limit,
                          deadline_unix=deadline,
                          prior_occupied_seconds=occupied, preparation_occupied_seconds=prep_occupied,
                          log=str(log_path), completion_marker=str(complete),
                          reserve_mib=reserve_mib)
            save(record_path, record)
            reason = 'service_exit'
            while child.poll() is None:
                if stopped or complete.exists():
                    reason = 'requested_or_generation_completed'
                    break
                if time.time() >= deadline - 60:
                    reason = 'absolute_two_day_deadline'
                    break
                # Keep termination and final settlement within the cumulative cap.
                if time.monotonic() - began_mono >= remaining - 60:
                    reason = 'occupancy_cap'
                    break
                if gpu_snapshot(gpu)['free_mib'] < reserve_mib:
                    reason = 'shared_gpu_free_memory_guard'
                    break
                time.sleep(2)
        finally:
            try:
                if child is not None and child.poll() is None:
                    expected = record['child_identity'] if record else child_identity
                    if not owned(child.pid, expected):
                        raise RuntimeError('T037 child ownership changed; refusing to signal another process')
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        if not owned(child.pid, expected):
                            raise RuntimeError('T037 child identity changed before forced termination')
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=15)
                elapsed = time.monotonic() - began_mono
                settlement = dict(event='end', session_id=session_id, plan_sha256=ph, unix=time.time(),
                                  occupied_seconds=elapsed, reason=reason,
                                  exit_code=child.returncode if child else None)
                append(output / 'service_sessions.jsonl', settlement)
                if record is not None:
                    record.update(state='released', stopped_unix=settlement['unix'], occupied_seconds=elapsed,
                                  cumulative_occupied_seconds=occupied + elapsed, reason=reason,
                                  exit_code=settlement['exit_code'])
                    save(record_path, record)
            finally:
                if log:
                    log.close()
                for sig, previous in previous_signals.items():
                    signal.signal(sig, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'serve', 'status', 'stop'))
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    args = parser.parse_args()
    if args.action == 'check':
        plan, plan_hash = load_runtime_plan(args.plan, require_frozen=False)
        occupied, unknown = session_totals(output_directory(args.plan, plan['config']) / 'service_sessions.jsonl')
        prep, prep_unknown = session_totals(output_directory(args.plan, plan['config']) / 'prep_gpu_sessions.jsonl')
        print(json.dumps(dict(plan_sha256=plan_hash, experiment=plan['experiment'], api_allowed=False,
                              gpu_launch_allowed=False, occupied_seconds=occupied, preparation_seconds=prep,
                              unsettled_sessions=sorted(unknown | prep_unknown))))
        return
    if args.action == 'serve':
        serve(args.plan)
        return
    output = output_directory(args.plan)
    path = output / 'server.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    live = owned(record.get('wrapper_pid'), record.get('wrapper_identity'))
    occupied, unknown = session_totals(output / 'service_sessions.jsonl')
    live_child = owned(record.get('pid'), record.get('child_identity'))
    if args.action == 'stop':
        if live:
            os.kill(record['wrapper_pid'], signal.SIGTERM)
        elif live_child:
            os.killpg(record['pid'], signal.SIGTERM)
    prep_occupied, prep_unknown = session_totals(output / 'prep_gpu_sessions.jsonl')
    print(json.dumps(dict(record=record, live_wrapper=live, live_child=live_child,
                          settled_occupied_seconds=occupied, preparation_occupied_seconds=prep_occupied,
                          unsettled_sessions=sorted(unknown | prep_unknown)), ensure_ascii=False))


if __name__ == '__main__':
    main()
