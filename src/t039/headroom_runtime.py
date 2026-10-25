"""Isolated ownership and resource limits for a future T039 headroom study.

This module is preparation, not stage authorization. Only ``encoder`` and
``serve`` launch a process, and both require an externally frozen plan, source
and resource hashes, a passing data gate and a separate next-stage protocol.
``check`` and ``status`` never query a GPU, connect to an API or launch a child.
Encoder loading and service loading share one append-only occupancy ledger.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = ROOT / 'research/results/T039/headroom'
ARTIFACT_DIR = Path('/home/yzx/doct/artifacts/T039/headroom')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'
ENCODER_MODEL = '/home/yzx/doct/artifacts/models/colqwen2.5-v0.2'
ENCODER_BASE = '/home/yzx/doct/artifacts/models/colqwen2.5-base'
MODEL_INVENTORY = ROOT / 'research/results/T039/headroom/model_inventory.json'
PRIOR_MODEL_INVENTORY = ROOT / 'research/results/T039/headroom_model_inventory.json'
ENDPOINT = 'http://127.0.0.1:8039/v1'
GPU_LIMIT_SECONDS = 14400
STUDY_LIMIT_SECONDS = 86400
RELEASE_RESERVE_SECONDS = 60
RESERVE_MIB = 4096
FIXED = dict(gpu_id=1, endpoint=ENDPOINT, python_path=PYTHON, model_path=MODEL,
             model='docmemo-model', context_tokens=131072,
             gpu_memory_utilization=.55, max_num_seqs=1,
             max_num_batched_tokens=2048, max_images=8,
             mm_processor_cache_gb=.25, enforce_eager=True,
             gpu_limit_seconds=GPU_LIMIT_SECONDS,
             release_reserve_seconds=RELEASE_RESERVE_SECONDS,
             gpu_reserve_mib=RESERVE_MIB)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in '0123456789abcdef' for c in value))


def _absolute(value):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError('Runtime paths must be absolute')
    return Path(value).resolve()


def _read(path):
    return json.loads(Path(path).read_text())


def _save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(encoded(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _append(path, value):
    with Path(path).open('ab') as stream:
        stream.write(encoded(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def freeze_path(plan_path):
    path = Path(plan_path)
    return path.with_name(path.stem + '_freeze.json')


def _basic_plan(path):
    plan = _read(path)
    if plan.get('schema_version') != 1 or plan.get('experiment') != 'T039_HEADROOM':
        raise ValueError('Foreign headroom plan or schema')
    config = plan.get('config')
    if not isinstance(config, dict):
        raise ValueError('Missing headroom runtime configuration')
    for key, value in FIXED.items():
        actual = config.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f'Frozen runtime configuration differs: {key}')
    if (_absolute(config.get('runtime_dir')) != RUNTIME_DIR.resolve() or
            _absolute(config.get('artifact_dir')) != ARTIFACT_DIR.resolve()):
        raise ValueError('The shared headroom ledger and artifact paths cannot move or reset')
    began, deadline = config.get('started_unix'), config.get('deadline_unix')
    if (not _finite(began) or not _finite(deadline) or began <= 0 or
            not 0 < deadline - began <= STUDY_LIMIT_SECONDS):
        raise ValueError('Require an absolute headroom interval of at most one day')
    marker = config.get('completion_marker')
    if (not isinstance(marker, str) or not marker.endswith('.json') or
            Path(marker).name != marker or marker in ('.json', '..json')):
        raise ValueError('Require a local JSON completion marker basename')
    return plan, sha(path)


def _verify_model_inventory(plan, frozen):
    """Require the bound reader/adapter/base inventory and actual file closure.

    Check metadata/index closure here, then hash every listed resource exactly
    once in load_plan. Include recursive model exports conservatively, even
    when a particular backend might not consume all of them.
    """
    resources = frozen.get('resources', {})
    inventory_path = str(MODEL_INVENTORY.resolve())
    binding = plan.get('model_inventory')
    if (not isinstance(binding, dict) or binding.get('path') != inventory_path or
            binding.get('sha256') != resources.get(inventory_path) or
            resources.get(inventory_path) != sha(MODEL_INVENTORY)):
        raise ValueError('The mandatory model inventory is not frozen')
    inventory = _read(MODEL_INVENTORY)
    previous = inventory.get('prior_inventory')
    prior_path = str(PRIOR_MODEL_INVENTORY.resolve())
    if (not isinstance(previous, dict) or previous.get('path') != prior_path or
            previous.get('sha256') != resources.get(prior_path) or
            resources.get(prior_path) != sha(PRIOR_MODEL_INVENTORY)):
        raise ValueError('The immutable prior model inventory is not bound')
    files = inventory.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('Empty mandatory model inventory')
    roots = [Path(name).resolve() for name in (MODEL, ENCODER_MODEL, ENCODER_BASE)]
    listed = {}
    for row in files:
        if not isinstance(row, dict):
            raise ValueError('Invalid model inventory entry')
        target = _absolute(row.get('path'))
        name = str(target)
        if (row.get('resolved') != name or not target.is_file() or
                not any(target.is_relative_to(root) for root in roots) or
                type(row.get('bytes')) is not int or row['bytes'] != target.stat().st_size or
                not _hash(row.get('sha256')) or name in listed or
                resources.get(name) != row['sha256']):
            raise ValueError('Missing, duplicate or mismatched model inventory resource')
        listed[name] = row['sha256']
    common = {'config.json', 'tokenizer.json', 'tokenizer_config.json',
              'preprocessor_config.json', 'vocab.json', 'merges.txt'}
    reader, adapter, base = roots
    required = {reader / name for name in common | {'chat_template.jinja', 'model.safetensors.index.json'}}
    required |= {base / name for name in common | {'chat_template.json', 'model.safetensors.index.json'}}
    required |= {adapter / name for name in (common - {'config.json'}) |
                 {'adapter_config.json', 'adapter_model.safetensors', 'chat_template.jinja'}}
    for root in roots:
        required |= {p.resolve() for p in root.rglob('*') if p.is_file() and
                     not {'.cache', '.git'}.intersection(p.relative_to(root).parts) and
                     p.suffix in ('.json', '.safetensors', '.txt', '.jinja', '.yaml', '.yml',
                                  '.bin', '.pt', '.pth')}
    for root in (reader, base):
        index = root / 'model.safetensors.index.json'
        if not index.is_file():
            raise ValueError('Reader/base model index is missing')
        weights = _read(index).get('weight_map')
        if (not isinstance(weights, dict) or not weights or
                any(not isinstance(v, str) or Path(v).name != v or
                    not v.endswith('.safetensors') for v in weights.values())):
            raise ValueError('Reader/base shard index is invalid')
        required |= {root / name for name in weights.values()}
    if any(str(path.resolve()) not in listed or not path.is_file() for path in required):
        raise ValueError('Model inventory omits a required config/tokenizer/index/shard file')
    for row in _read(PRIOR_MODEL_INVENTORY).get('files', []):
        if listed.get(row.get('resolved')) != row.get('sha256'):
            raise ValueError('Prior model inventory member was removed or changed')
    if _read(adapter / 'adapter_config.json').get('base_model_name_or_path') != str(base):
        raise ValueError('Frozen adapter points to another base model')


def load_plan(path):
    """Verify exact external freeze and data/protocol bindings using CPU only.

    A ``data_gate`` receipt may be a ROOT closeout combining the semantic gate,
    independent audit and render audit. This checks the externally supplied
    receipt, not the truth of source certification. Every source/resource
    named by the freeze is rehashed; no gate computation or model call occurs.
    """
    path = Path(path).resolve()
    plan, plan_hash = _basic_plan(path)
    freeze = _read(freeze_path(path))
    if (freeze.get('schema_version') != 1 or freeze.get('experiment') != 'T039_HEADROOM' or
            freeze.get('plan_sha256') != plan_hash):
        raise ValueError('Headroom plan differs from its external freeze')
    _verify_model_inventory(plan, freeze)
    bindings = {}
    for group in ('sources', 'resources'):
        values = freeze.get(group)
        if not isinstance(values, dict) or not values:
            raise ValueError(f'Missing frozen {group}')
        for name, expected in values.items():
            target = _absolute(name)
            if (not _hash(expected) or str(target) != name or
                    not target.is_file() or sha(target) != expected):
                raise ValueError(f'Frozen {group} file differs: {name}')
            if name in bindings and bindings[name] != expected:
                raise ValueError('Conflicting source/resource hash')
            bindings[name] = expected
    if freeze['sources'].get(str(Path(__file__).resolve())) != sha(__file__):
        raise ValueError('The headroom runtime source is not frozen')
    for field in ('protocol', 'data_gate'):
        record = plan.get(field)
        if not isinstance(record, dict):
            raise ValueError(f'Missing explicit next-stage {field}')
        name = str(_absolute(record.get('path')))
        if not _hash(record.get('sha256')) or bindings.get(name) != record['sha256']:
            raise ValueError(f'{field} must be bound by the plan and external freeze')
    if str(_absolute(plan['protocol']['path'])) not in freeze['sources']:
        raise ValueError('Next-stage protocol must be a frozen source')
    gate = _read(plan['data_gate']['path'])
    gates = gate.get('gates')
    if (gate.get('passed') is not True or not isinstance(gates, dict) or not gates or
            any(value is not True for value in gates.values())):
        raise ValueError('A passing data gate with every gate explicitly true is required')
    # Hash-only nested bindings are safe to inspect: never load raw QA/labels.
    for group in ('sources', 'resources', 'input_sha256'):
        for name, expected in gate.get(group, {}).items():
            target = _absolute(name)
            if not _hash(expected) or not target.is_file() or sha(target) != expected:
                raise ValueError('Data-gate nested provenance changed')
    return plan, plan_hash


def identity(pid):
    """Linux process identity, excluding zombies; PID alone is insufficient."""
    if type(pid) is not int or pid <= 0:
        return None
    try:
        proc = Path('/proc') / str(pid)
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(start_ticks=int(fields[19]), pgid=int(fields[2]), sid=int(fields[3]),
                    command=(proc / 'cmdline').read_bytes().decode().split('\0')[:-1])
    except (OSError, ValueError, IndexError):
        return None


def owned(pid, expected):
    current = identity(pid)
    return bool(current and isinstance(expected, dict) and
                all(current[key] == expected.get(key) for key in
                    ('start_ticks', 'pgid', 'sid', 'command')))


def group_members(pgid):
    members = {}
    for proc in Path('/proc').iterdir():
        if proc.name.isdecimal():
            item = identity(int(proc.name))
            if item and item['pgid'] == pgid:
                members[int(proc.name)] = item
    return members


def _owned_group(pid, expected, remembered):
    """Only signal a private session with a presently verified owned member."""
    members = group_members(pid)
    if not members:
        return members
    anchor = owned(pid, expected) or any(owned(p, item) for p, item in remembered.items())
    if (not anchor or expected.get('pgid') != pid or expected.get('sid') != pid or
            any(item['sid'] != pid or item['start_ticks'] < expected['start_ticks']
                for item in members.values())):
        raise RuntimeError('Child process-group ownership is unresolved; refusing to signal')
    return members


def session_totals(path):
    """Strict single shared ledger; an unknown start is never auto-settled."""
    path = Path(path)
    total, active, seen, events, last_unix = 0.0, None, set(), [], None
    if not path.exists():
        return dict(occupied_seconds=total, unresolved_sessions=[], events=events)
    content = path.read_bytes()
    if content and not content.endswith(b'\n'):
        raise ValueError('Truncated GPU occupancy ledger')
    for line in content.splitlines():
        row = json.loads(line)
        sid = row.get('session_id')
        if (not isinstance(sid, str) or not sid or row.get('experiment') != 'T039_HEADROOM' or
                not _hash(row.get('plan_sha256')) or row.get('kind') not in ('encoder', 'service') or
                type(row.get('gpu_id')) is not int or row['gpu_id'] != 1 or
                not _finite(row.get('unix')) or last_unix is not None and row['unix'] < last_unix):
            raise ValueError('Invalid shared GPU occupancy event')
        last_unix = row['unix']
        if row.get('event') == 'start':
            if active is not None or sid in seen:
                raise ValueError('Overlapping or duplicate GPU occupancy sessions')
            seen.add(sid)
            active = row
        elif row.get('event') == 'end':
            if (active is None or active['session_id'] != sid or
                    any(row.get(k) != active.get(k) for k in ('plan_sha256', 'kind', 'gpu_id')) or
                    not _finite(row.get('occupied_seconds')) or row['occupied_seconds'] < 0 or
                    row.get('process_group_released') is not True):
                raise ValueError('GPU occupancy settlement differs or is unverified')
            total += row['occupied_seconds']
            if not math.isfinite(total):
                raise ValueError('Nonfinite accumulated GPU occupancy')
            active = None
        else:
            raise ValueError('Unknown GPU occupancy event')
        events.append(row)
    return dict(occupied_seconds=total, unresolved_sessions=[active] if active else [], events=events)


def remaining_budget(config, occupied_seconds, now):
    if not _finite(occupied_seconds) or occupied_seconds < 0:
        raise ValueError('Invalid cumulative GPU occupancy')
    if now < config['started_unix']:
        raise RuntimeError('The frozen headroom start time has not arrived')
    remaining = min(config['gpu_limit_seconds'] - occupied_seconds,
                    config['deadline_unix'] - now)
    if remaining <= RELEASE_RESERVE_SECONDS + 1:
        raise RuntimeError('GPU or absolute headroom cap has no safe launch budget')
    return remaining


def _study_binding(plan):
    config = plan['config']
    return dict(experiment='T039_HEADROOM',
                started_unix=config['started_unix'], deadline_unix=config['deadline_unix'],
                gpu_limit_seconds=config['gpu_limit_seconds'],
                runtime_dir=config['runtime_dir'], artifact_dir=config['artifact_dir'],
                protocol=plan['protocol'], data_gate=plan['data_gate'])


def _verify_study_binding(directory, plan):
    path = Path(directory) / 'study_binding.json'
    if path.exists() and _read(path) != _study_binding(plan):
        raise ValueError('Shared study deadline, resource limits or provenance was reset')


def _verify_worker_ledger(record, ledger):
    if not record:
        return
    if (record.get('state') != 'released' or not Path(ledger).exists() or
            record.get('settled_ledger_sha256') != sha(ledger)):
        raise ValueError('Worker receipt and settled GPU ledger differ; inspect without restarting')


@contextmanager
def launch_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.gpu_owner.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another encoder/service wrapper owns the shared GPU lock') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def runtime_environment(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               VLLM_USE_FLASHINFER_SAMPLER='0', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
    for key in ('http_proxy', 'https_proxy', 'all_proxy',
                'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(key, None)
    env['NO_PROXY'] = env['no_proxy'] = '127.0.0.1,localhost'
    return env


def service_command(config):
    return [config['python_path'], '-m', 'vllm.entrypoints.openai.api_server',
            '--model', config['model_path'], '--served-model-name', config['model'],
            '--max-model-len', '131072', '--gpu-memory-utilization', '.55',
            '--max-num-seqs', '1', '--max-num-batched-tokens', '2048',
            '--limit-mm-per-prompt', '{"image":8}', '--mm-processor-cache-gb', '.25',
            '--enforce-eager', '--trust-remote-code', '--host', '127.0.0.1', '--port', '8039']


def encoder_command(plan, frozen):
    argv = plan.get('encoder', {}).get('argv')
    prefix = [plan['config']['python_path'], '-m', 'src.t039.headroom_retrieve']
    if (not isinstance(argv, list) or argv[:3] != prefix or
            any(not isinstance(arg, str) or not arg or '\0' in arg for arg in argv)):
        raise ValueError('Encoder argv must be the exact frozen headroom_retrieve module command')
    source = str((ROOT / 'src/t039/headroom_retrieve.py').resolve())
    if frozen['sources'].get(source) != sha(source):
        raise ValueError('Encoder module source is not frozen')
    return list(argv)


def gpu_snapshot(gpu):
    value = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}',
         '--query-gpu=memory.total,memory.free,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    fields = [int(part.strip()) for part in value.split(',')]
    if len(fields) != 4 or fields[0] <= 0 or min(fields[1:]) < 0:
        raise RuntimeError('Cannot establish selected GPU memory availability')
    return dict(total_mib=fields[0], free_mib=fields[1], used_mib=fields[2], utilization_gpu=fields[3])


def prelaunch_checks(config, kind):
    # Check the port even for encoder: an existing headroom reader must not be
    # silently overlapped merely because its wrapper/ledger is unavailable.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 8039))
    snapshot = gpu_snapshot(config['gpu_id'])
    needed = math.ceil(snapshot['total_mib'] * .55) + RESERVE_MIB
    if snapshot['free_mib'] < needed:
        raise RuntimeError('Selected GPU lacks the .55 allocation plus the 4 GiB reserve')
    return snapshot


def _verify_launch_metadata(plan_path, plan_hash, freeze_hash):
    """Fast final mutation check; large frozen resources were checked once.

    Resources (including all model weights) remain mandatory in load_plan.
    Re-reading them after a GPU snapshot would make that snapshot stale.
    """
    path = Path(plan_path)
    frozen_path = freeze_path(path)
    if sha(path) != plan_hash or sha(frozen_path) != freeze_hash:
        raise ValueError('Plan or freeze changed during launch preflight')
    for name, expected in _read(frozen_path)['sources'].items():
        if sha(name) != expected:
            raise ValueError('Frozen source changed during launch preflight')


def _completion(path, plan_hash):
    if not path.exists():
        return False
    record = _read(path)
    if record.get('experiment') != 'T039_HEADROOM' or record.get('plan_sha256') != plan_hash:
        raise ValueError('Completion marker differs from this frozen plan')
    return True


def _release(child, expected, remembered):
    """Drain a verified private group within the reserved 60 seconds."""
    for sig, timeout in ((signal.SIGTERM, 30), (signal.SIGKILL, 15)):
        members = _owned_group(child.pid, expected, remembered)
        if not members:
            child.poll()
            return
        remembered.update(members)
        os.killpg(child.pid, sig)
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            child.poll()  # Reap an exited leader, while separately checking workers.
            if not _owned_group(child.pid, expected, remembered):
                return
            time.sleep(.2)
    raise RuntimeError('Owned process group did not release; GPU session remains unresolved')


def run(plan_path, kind):
    """Run one frozen worker. No retries, stale-session repair or GPU sharing."""
    if kind not in ('encoder', 'service'):
        raise ValueError('Unknown headroom worker kind')
    plan_path = Path(plan_path).resolve()
    plan, plan_hash = _basic_plan(plan_path)
    config = plan['config']
    directory = Path(config['runtime_dir'])
    artifacts = Path(config['artifact_dir'])
    with launch_lock(directory):
        # All large resources are checked exactly once, under the common lock.
        frozen_hash = sha(freeze_path(plan_path))
        plan, plan_hash = load_plan(plan_path)
        config = plan['config']
        if sha(freeze_path(plan_path)) != frozen_hash:
            raise ValueError('Freeze changed during full resource verification')
        ledger = directory / 'gpu_sessions.jsonl'
        totals = session_totals(ledger)
        if totals['unresolved_sessions']:
            raise RuntimeError('Unresolved GPU session; inspect cost and ownership, never auto-retry')
        previous = _read(directory / 'worker.json') if (directory / 'worker.json').exists() else {}
        if (owned(previous.get('wrapper_pid'), previous.get('wrapper_identity')) or
                owned(previous.get('child_pid'), previous.get('child_identity'))):
            raise RuntimeError('An owned encoder/service worker is still alive')
        _verify_worker_ledger(previous, ledger)
        _verify_study_binding(directory, plan)
        remaining_budget(config, totals['occupied_seconds'], time.time())
        complete = directory / config['completion_marker']
        if kind == 'service' and _completion(complete, plan_hash):
            raise RuntimeError('This frozen service plan is already complete')
        command = (service_command(config) if kind == 'service' else
                   encoder_command(plan, _read(freeze_path(plan_path))))
        _verify_launch_metadata(plan_path, plan_hash, frozen_hash)
        if not (directory / 'study_binding.json').exists():
            _save(directory / 'study_binding.json', _study_binding(plan))
        artifacts.mkdir(parents=True, exist_ok=True)
        sid = 't039-headroom-' + kind + '-' + uuid.uuid4().hex
        # The GPU/port snapshot follows full model hashing. Only small frozen
        # metadata/source checks and the durable reservation follow it.
        before = prelaunch_checks(config, kind)
        _verify_launch_metadata(plan_path, plan_hash, frozen_hash)
        remaining = remaining_budget(config, totals['occupied_seconds'], time.time())
        began, began_mono = time.time(), time.monotonic()
        wrapper = identity(os.getpid())
        if not wrapper:
            raise RuntimeError('Cannot establish wrapper identity')
        start = dict(event='start', experiment='T039_HEADROOM', session_id=sid,
                     plan_sha256=plan_hash, kind=kind, gpu_id=config['gpu_id'], unix=began,
                     wrapper_pid=os.getpid(), wrapper_identity=wrapper)
        _append(ledger, start)
        record = dict(start, state='reserved', plan_path=str(plan_path), command=command,
                      freeze_sha256=frozen_hash,
                      prior_occupied_seconds=totals['occupied_seconds'],
                      remaining_seconds=remaining, deadline_unix=config['deadline_unix'],
                      gpu_before=before, log_path=str(artifacts / (sid + '.log')))
        child, expected, remembered, log = None, None, {}, None
        stop_requested = False

        def request_stop(*_):
            nonlocal stop_requested
            stop_requested = True

        previous_signals = {sig: signal.signal(sig, request_stop)
                            for sig in (signal.SIGTERM, signal.SIGINT)}
        reason = 'launch_failure'
        try:
            _save(directory / 'worker.json', record)
            log = Path(record['log_path']).open('ab')
            child = subprocess.Popen(command, cwd=ROOT, env=runtime_environment(config['gpu_id']),
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record.update(child_pid=child.pid)
            _save(directory / 'worker.json', record)
            expected = identity(child.pid)
            if not expected or expected['pgid'] != child.pid or expected['sid'] != child.pid:
                raise RuntimeError('Child exited or private process-group identity is unresolved')
            remembered[child.pid] = expected
            record.update(state='running', child_pid=child.pid, child_identity=expected)
            _save(directory / 'worker.json', record)
            reason = 'child_exit'
            while True:
                if owned(child.pid, expected):
                    remembered.update(_owned_group(child.pid, expected, remembered))
                if child.poll() is not None:
                    break
                if stop_requested:
                    reason = 'owned_stop_requested'
                    break
                if kind == 'service' and _completion(complete, plan_hash):
                    reason = 'generation_complete'
                    break
                if (time.monotonic() - began_mono >= remaining - RELEASE_RESERVE_SECONDS or
                        time.time() >= config['deadline_unix'] - RELEASE_RESERVE_SECONDS):
                    reason = 'occupancy_or_absolute_cap'
                    break
                if gpu_snapshot(config['gpu_id'])['free_mib'] < RESERVE_MIB:
                    reason = 'shared_gpu_free_memory_guard'
                    break
                time.sleep(1)
        except BaseException:
            reason = 'worker_or_monitor_error'
            raise
        finally:
            try:
                if child is not None:
                    if expected is None:
                        # No ownership proof => never signal or settle a possibly live worker.
                        if child.poll() is None or group_members(child.pid):
                            raise RuntimeError('Unresolved child ownership; session remains open')
                    else:
                        _release(child, expected, remembered)
                elapsed = time.monotonic() - began_mono
                end = dict(event='end', experiment='T039_HEADROOM', session_id=sid,
                           plan_sha256=plan_hash, kind=kind, gpu_id=config['gpu_id'],
                           unix=time.time(), occupied_seconds=elapsed, reason=reason,
                           exit_code=child.returncode if child else None, process_group_released=True)
                _append(ledger, end)
                record.update(state='released', stopped_unix=end['unix'],
                              occupied_seconds=elapsed, reason=reason, exit_code=end['exit_code'],
                              settled_ledger_sha256=sha(ledger),
                              success=(kind == 'encoder' and reason == 'child_exit' and
                                       end['exit_code'] == 0 or
                                       kind == 'service' and reason == 'generation_complete'))
                _save(directory / 'worker.json', record)
            except BaseException:
                record.update(state='unresolved', reason='ownership_or_release_failure')
                _save(directory / 'worker.json', record)
                raise
            finally:
                if log:
                    log.close()
                for sig, previous_handler in previous_signals.items():
                    signal.signal(sig, previous_handler)
        return record


def status(plan_path):
    """CPU/process identity inspection only; an invalid freeze cannot hide cost."""
    plan, plan_hash = _basic_plan(plan_path)
    directory = Path(plan['config']['runtime_dir'])
    totals = session_totals(directory / 'gpu_sessions.jsonl')
    _verify_study_binding(directory, plan)
    record = _read(directory / 'worker.json') if (directory / 'worker.json').exists() else {}
    same_plan = record.get('plan_sha256') == plan_hash
    return dict(experiment='T039_HEADROOM', plan_sha256=plan_hash,
                settled_occupied_seconds=totals['occupied_seconds'],
                unresolved_sessions=totals['unresolved_sessions'], record=record,
                record_matches_plan=same_plan,
                live_wrapper=bool(same_plan and owned(record.get('wrapper_pid'), record.get('wrapper_identity'))),
                live_child=bool(same_plan and owned(record.get('child_pid'), record.get('child_identity'))),
                api_calls=0, gpu_queries=0)


def stop(plan_path):
    """Request shutdown only from the exact recorded plan and live identities.

    A dead wrapper's child can receive SIGTERM when its identity is proven.
    Its ledger stays unresolved: stopping never invents occupancy settlement.
    """
    report = status(plan_path)
    record = report['record']
    if record and not report['record_matches_plan']:
        raise RuntimeError('Worker belongs to another frozen plan; refusing to signal')
    if report['live_wrapper']:
        os.kill(record['wrapper_pid'], signal.SIGTERM)
        report['signal_sent'] = 'owned_wrapper_sigterm'
    elif report['live_child']:
        _owned_group(record['child_pid'], record['child_identity'],
                     {record['child_pid']: record['child_identity']})
        os.killpg(record['child_pid'], signal.SIGTERM)
        report['signal_sent'] = 'owned_child_group_sigterm_unsettled'
    else:
        report['signal_sent'] = None
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'encoder', 'serve', 'status', 'stop'))
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == 'check':
        plan, plan_hash = load_plan(args.plan)
        report = status(args.plan)
        if report['unresolved_sessions']:
            raise RuntimeError('Unresolved shared GPU session blocks readiness')
        remaining = remaining_budget(plan['config'], report['settled_occupied_seconds'], time.time())
        report.update(plan_sha256=plan_hash, remaining_seconds=remaining,
                      launch_performed=False, prelaunch_gpu_and_port_recheck_required=True)
    elif args.action in ('encoder', 'serve'):
        report = run(args.plan, 'encoder' if args.action == 'encoder' else 'service')
    else:
        report = stop(args.plan) if args.action == 'stop' else status(args.plan)
    print(encoded(report).decode('utf8'))
    return 0 if args.action not in ('encoder', 'serve') or report['success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
