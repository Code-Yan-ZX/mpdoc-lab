"""Bounded durable four-phase controller, with owned GPU process sessions."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .common import ART, OUT, PLAN, PYTHON, ROOT, append, digest, load_plan, rows, save, sha
from src.t053.runtime import descendants, memory_feasible, process_start_ticks, snapshot


def process_alive(pid, ticks):
    try:
        state = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return process_start_ticks(pid) == ticks and state != 'Z'
    except (OSError, ValueError, ProcessLookupError):
        return False


def owned_session(pid, ticks):
    """Fresh session members, including new process groups and fast exits."""
    leader = Path('/proc') / str(pid)
    try:
        if leader.exists() and process_start_ticks(pid) != ticks:
            raise RuntimeError('Owner PID was reused; refuse to signal a different group')
    except FileNotFoundError:
        pass
    members = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if (int(fields[3]) == pid
                    and int(fields[19]) >= ticks and fields[0] != 'Z'):
                members[int(path.name)] = int(fields[19])
        except (OSError, ValueError, ProcessLookupError):
            pass
    return members


def stop_owned(pid, ticks):
    members = owned_session(pid, ticks)
    if members:
        for member, start_tick in members.items():
            if process_alive(member, start_tick):
                try:
                    os.kill(member, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for _ in range(30):
            if not owned_session(pid, ticks):
                break
            time.sleep(.1)
    # A fast-exiting leader does not exempt surviving group members from KILL.
    if owned_session(pid, ticks):
        for member, start_tick in owned_session(pid, ticks).items():
            if process_alive(member, start_tick):
                try:
                    os.kill(member, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for _ in range(30):
            if not owned_session(pid, ticks):
                break
            time.sleep(.1)
    return owned_session(pid, ticks)


def run_phase(plan, ph, arm, split):
    existing = [r for r in rows(OUT / 'phase_receipts.jsonl') if r['arm'] == arm and r['split'] == split]
    if existing:
        if len(existing) != 1 or existing[0]['plan_sha256'] != ph:
            raise ValueError('Duplicate or foreign phase receipt')
        return existing[0]
    previous_starts = [r for r in rows(OUT / 'phase_starts.jsonl') if r['arm'] == arm and r['split'] == split]
    if previous_starts:
        if len(previous_starts) != 1 or previous_starts[0]['plan_sha256'] != ph:
            raise ValueError('Foreign or repeated owner phase start')
        previous = previous_starts[0]
        left = stop_owned(previous['pid'], previous['start_ticks'])
        receipt = dict(plan_sha256=ph, arm=arm, split=split,
            started_unix=previous['started_unix'], finished_unix=time.time(),
            seconds=max(0, time.time()-previous['started_unix']), owner_pid=previous['pid'],
            start_ticks=previous['start_ticks'], exit_code=None, released=not left,
            remaining_owned_processes=sorted(left), termination_reason='interrupted_owner_no_replay',
            log_path=previous['log_path'], snapshot_after=snapshot())
        append(OUT / 'phase_receipts.jsonl', receipt)
        if left:
            raise RuntimeError('Interrupted owner release incomplete')
        return receipt
    used = sum(r['seconds'] for r in rows(OUT / 'phase_receipts.jsonl'))
    seconds = min(plan['phase_seconds'], plan['gpu_owner_seconds'] - used,
                  plan['deadline_unix'] - time.time())
    if seconds <= 0:
        raise RuntimeError('Frozen GPU owner/deadline budget exhausted')
    before = snapshot()
    feasible = memory_feasible(before, gpu=plan['engine']['gpu'],
                               fraction=plan['engine']['gpu_memory_utilization'])
    if not feasible['feasible'] or feasible['utilization_percent'] > 5:
        save(OUT / 'resource_unavailable.json', dict(plan_sha256=ph, unix=time.time(),
             snapshot=before, feasibility=feasible))
        raise RuntimeError('Frozen single GPU is occupied; no process stopped')
    env = dict(os.environ)
    cuda = '/usr/local/cuda-12.9'
    env.update(CUDA_VISIBLE_DEVICES=str(plan['engine']['gpu']), OMP_NUM_THREADS='4',
               CUDA_HOME=cuda, CUDA_PATH=cuda, CUDACXX=cuda + '/bin/nvcc',
               VLLM_WORKER_MULTIPROC_METHOD='spawn', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               FLASHINFER_WORKSPACE_BASE=str(ART / 'compiler'), MAX_JOBS='4', TOKENIZERS_PARALLELISM='false')
    env['PATH'] = cuda + '/bin:' + env.get('PATH', '')
    env['LD_LIBRARY_PATH'] = cuda + '/lib64:' + env.get('LD_LIBRARY_PATH', '')
    env['PYTHONPATH'] = ':'.join([str(ART / 'deps'), '/home/yzx/doct/artifacts/T057/extractor_deps',
                                   str(ROOT), env.get('PYTHONPATH', '')])
    command = [PYTHON, '-m', 'src.t063.study', '--arm', arm, '--split', split, '--execute']
    log = ART / 'logs' / f'{arm}_{split}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    started, begun = time.time(), time.monotonic()
    observed = {}
    with log.open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        ticks = process_start_ticks(child.pid)
        observed[child.pid] = ticks
        owner = dict(plan_sha256=ph, arm=arm, split=split, pid=child.pid, start_ticks=ticks,
                     command=command, started_unix=started, deadline_unix=started+seconds,
                     snapshot=before, feasibility=feasible, log_path=str(log))
        save(OUT / 'active_owner.json', owner)
        append(OUT / 'phase_starts.jsonl', owner)
        reason = 'exited'
        try:
            while child.poll() is None:
                for pid in descendants(child.pid):
                    try:
                        observed[pid] = process_start_ticks(pid)
                    except (OSError, ProcessLookupError):
                        pass
                if time.monotonic() - begun >= seconds:
                    reason = 'frozen_budget_timeout'
                    break
                time.sleep(1)
        finally:
            # Only this fresh session's members are signalled by saved identity. Known
            # descendants are identified by /proc start ticks for release audit.
            group_remaining = stop_owned(child.pid, ticks)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if process_alive(child.pid, ticks):
                    os.kill(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            for _ in range(30):
                alive = [pid for pid, tick in observed.items() if process_alive(pid, tick)]
                if not alive:
                    break
                time.sleep(.1)
            if alive:
                for pid in alive:
                    if process_alive(pid, observed[pid]) and os.getpgid(pid) == child.pid:
                        os.kill(pid, signal.SIGKILL)
                time.sleep(.5)
            remaining = sorted(set(owned_session(child.pid, ticks)) |
                               {pid for pid, tick in observed.items() if process_alive(pid, tick)})
            receipt = dict(plan_sha256=ph, arm=arm, split=split, started_unix=started,
                           finished_unix=time.time(), seconds=time.monotonic()-begun,
                           owner_pid=child.pid, start_ticks=ticks, exit_code=child.returncode,
                           termination_reason=reason, observed_processes=observed,
                           remaining_owned_processes=remaining, released=not remaining,
                           release_checked_full_session=True,
                           log_path=str(log), snapshot_after=snapshot())
            append(OUT / 'phase_receipts.jsonl', receipt)
            save(OUT / 'active_owner.json', dict(**owner, state='released' if not remaining else 'release_failed'))
    if remaining:
        raise RuntimeError('Owned GPU process release incomplete')
    return receipt


def interface_gate(plan, ph):
    cases = [c for c in rows(plan['public_cases_path']) if c['split'] == 'smoke']
    generated = {(r['sample_id'], r['arm']): r for r in rows(OUT / 'results.jsonl')}
    expected = [(c, a) for c in cases for a in plan['arms']]
    checks = []
    successful = {a: 0 for a in plan['arms']}
    crops = 0
    for case, arm in expected:
        r = generated.get((case['sample_id'], arm))
        errors = []
        if r is None:
            errors.append('missing_result')
        else:
            if r['plan_sha256'] != ph or r['case_sha256'] != digest(case):
                errors.append('identity_mismatch')
            if not r['outcome_known']:
                errors.append('unknown_generation')
            if r.get('error_type'):
                errors.append('wrapper_program_failure')
            if r.get('execution_status') == 'success':
                successful[arm] += 1
            refs = r.get('presented_image_refs', [])
            initial = [x for x in refs if x['kind'] == 'initial']
            if [x['source_original_img_idx'] for x in initial] != list(range(case['n_pages'])):
                errors.append('full_page_binding_missing')
            for ref in refs:
                idx = ref.get('source_original_img_idx')
                box = ref.get('bbox_on_original')
                if (type(idx) is not int or not 0 <= idx < case['n_pages']
                        or not isinstance(box, list) or len(box) != 4):
                    errors.append('invalid_crop_source_mapping')
                    continue
                page = case['pages'][idx]
                if not (0 <= box[0] < box[2] <= page['width']
                        and 0 <= box[1] < box[3] <= page['height']):
                    errors.append('crop_outside_source')
                crops += ref['kind'] != 'initial'
            if any(e.get('kind') in ('agent_runtime', 'initial_prompt_fit', 'prompt_length_preflight')
                   for e in r.get('export_failure_events', [])):
                errors.append('author_runtime_or_context_failure')
        checks.append(dict(sample_id=case['sample_id'], arm=arm, errors=errors))
    phases = [r for r in rows(OUT / 'phase_receipts.jsonl') if r['split'] == 'smoke']
    passed = (all(not c['errors'] for c in checks) and all(v >= 1 for v in successful.values())
              and len(phases) == 2 and all(r['exit_code'] == 0 and r['released'] for r in phases))
    gate = dict(plan_sha256=ph, passed=passed, checks=checks, successful_answers=successful,
                successful_crops=crops, tool_coverage_observed=bool(crops), unix=time.time(),
                formal_status='AUTHORIZED_BY_FROZEN_GATE' if passed else 'NOT_EVALUATED')
    save(OUT / 'interface_gate.json', gate)
    return gate


def workflow():
    plan, ph = load_plan()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = OUT / 'workflow_started.json'
        if not start.exists():
            save(start, dict(plan_sha256=ph, unix=time.time(), command='scripts/t063_launch.sh --execute'))
        for arm in plan['arms']:
            run_phase(plan, ph, arm, 'smoke')
        gate = interface_gate(plan, ph)
        if gate['passed']:
            for arm in plan['arms']:
                run_phase(plan, ph, arm, 'formal')
        from .judge import grade
        judged = grade()
        save(OUT / 'judge_status.json', judged)
        from .analyze import analyze
        analyze()
        save(OUT / 'workflow_complete.json', dict(plan_sha256=ph, unix=time.time(),
             formal_evaluated=gate['passed'], judge_status=judged,
             owner_released=all(r['released'] for r in rows(OUT / 'phase_receipts.jsonl'))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not args.execute:
        raise SystemExit('Bounded workflow requires --execute')
    try:
        workflow()
    except Exception as exc:
        save(OUT / 'workflow_abort.json', dict(unix=time.time(), error_type=type(exc).__name__,
             error_message=str(exc), plan_sha256=sha(PLAN) if PLAN.exists() else None))
        raise


if __name__ == '__main__':
    main()
