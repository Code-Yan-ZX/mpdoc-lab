"""Durable full-cohort dispatch with a finite resource queue and owned sessions."""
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
from src.t053.runtime import memory_feasible, process_start_ticks, snapshot
from src.t063.workflow import owned_session, stop_owned


def state(ph, status, **fields):
    save(OUT / 'controller_state.json', dict(plan_sha256=ph, status=status,
         unix=time.time(), pid=os.getpid(), **fields))


def terminal_map(plan, ph):
    cases = {c['sample_id']: c for c in rows(plan['public_cases_path'])}
    result = {}
    for r in rows(OUT / 'results.jsonl'):
        key = (r['sample_id'], r['arm'])
        if (key in result or r['sample_id'] not in cases or r['arm'] not in plan['arms']
                or r['plan_sha256'] != ph or r['case_sha256'] != digest(cases[r['sample_id']])):
            raise ValueError('Duplicate or foreign terminal generation')
        result[key] = r
    return result


def recover_owner(ph):
    """A previous controller's orphan session is ours only by recorded identity."""
    path = OUT / 'active_owner.json'
    if not path.exists():
        return
    owner = json.loads(path.read_text())
    if owner['plan_sha256'] != ph:
        raise ValueError('Foreign active GPU owner')
    if owner.get('state') == 'released':
        return
    remaining = stop_owned(owner['pid'], owner['start_ticks'])
    if remaining:
        raise RuntimeError('Orphaned owned session could not be released')
    old = {r['owner_id'] for r in rows(OUT / 'owner_receipts.jsonl')}
    if owner['owner_id'] not in old:
        append(OUT / 'owner_receipts.jsonl', dict(owner_id=owner['owner_id'],
            plan_sha256=ph, arm=owner['arm'], phase=owner['phase'], physical_gpu=owner['physical_gpu'],
            started_unix=owner['started_unix'], finished_unix=time.time(),
            seconds=max(0, time.time()-owner['started_unix']), owner_pid=owner['pid'],
            start_ticks=owner['start_ticks'], exit_code=None, released=True,
            remaining_owned_processes=[], termination_reason='controller_interrupted_recovered',
            conservative_owner_time_upper_bound=True, log_path=owner['log_path']))
    save(path, dict(owner, state='released', recovered_unix=time.time()))


def recover_records(plan, ph):
    """Repair mirrors only after the previous GPU session has been released."""
    from .journal import RunStore, generation_lock
    with generation_lock(OUT):
        store = RunStore(plan, ph, 'controller_recovery')
        store.recover_cases(rows(plan['public_cases_path']), plan['arms'])


def queue_gpu(plan, ph, arm, phase):
    policy = plan['resource_policy']
    existing = rows(OUT / 'owner_starts.jsonl')
    limit = plan['deadline_unix'] if existing else min(
        plan['deadline_unix'], plan['created_unix']+policy['initial_queue_seconds'])
    stable = {}
    begun, last_event = time.time(), 0
    while time.time() < limit:
        now = time.time()
        snap = snapshot()
        feasible = {}
        for gpu in policy['eligible_gpus']:
            check = memory_feasible(snap, gpu=gpu,
                fraction=plan['engine']['gpu_memory_utilization'], reserve_mib=policy['reserve_mib'])
            feasible[gpu] = check
            if check['feasible'] and check['utilization_percent'] <= policy['max_utilization_percent']:
                stable.setdefault(gpu, now)
            else:
                stable.pop(gpu, None)
            if gpu in stable and now-stable[gpu] >= policy['stable_idle_seconds']:
                append(OUT / 'resource_events.jsonl', dict(plan_sha256=ph, event='gpu_acquired',
                    unix=now, arm=arm, phase=phase, physical_gpu=gpu, seconds=now-begun,
                    snapshot=snap, feasibility=check))
                return gpu
        state(ph, 'WAITING_FOR_GPU', arm=arm, phase=phase, queue_started_unix=begun,
              queue_deadline_unix=limit, snapshot=snap, feasibility=feasible)
        if now-last_event >= 300:
            append(OUT / 'resource_events.jsonl', dict(plan_sha256=ph, event='waiting',
                unix=now, arm=arm, phase=phase, snapshot=snap, seconds=now-begun))
            last_event = now
        time.sleep(min(policy['poll_seconds'], max(.1, limit-time.time())))
    raise TimeoutError('Frozen resource queue window elapsed; no other process was stopped')


def run_owner(plan, ph, arm, phase):
    receipts = rows(OUT / 'owner_receipts.jsonl')
    starts = rows(OUT / 'owner_starts.jsonl')
    if len(starts) >= plan['max_owner_epochs']:
        raise RuntimeError('Frozen owner epoch cap exhausted')
    seconds_left = plan['gpu_owner_seconds']-sum(r['seconds'] for r in receipts)
    if seconds_left <= 0 or time.time() >= plan['deadline_unix']:
        raise TimeoutError('Frozen generation/owner time exhausted')
    gpu = queue_gpu(plan, ph, arm, phase)
    before = snapshot()
    check = memory_feasible(before, gpu=gpu, fraction=plan['engine']['gpu_memory_utilization'],
                            reserve_mib=plan['resource_policy']['reserve_mib'])
    if not check['feasible'] or check['utilization_percent'] > plan['resource_policy']['max_utilization_percent']:
        # Another user claimed the resource between observation and launch. Requeue.
        return dict(exit_code=75, released=True, seconds=0, termination_reason='resource_changed_before_launch')
    seconds = min(plan['phase_seconds'], seconds_left, plan['deadline_unix']-time.time())
    if seconds <= 0:
        raise TimeoutError('Generation deadline reached in queue')
    owner_id = f'{len(starts)+1:03d}_{arm}_{phase}'
    env = dict(os.environ)
    cuda = '/usr/local/cuda-12.9'
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', CUDA_HOME=cuda, CUDA_PATH=cuda,
        CUDACXX=cuda+'/bin/nvcc', VLLM_WORKER_MULTIPROC_METHOD='spawn', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', FLASHINFER_WORKSPACE_BASE=str(ART / 'compiler'), MAX_JOBS='4',
        TOKENIZERS_PARALLELISM='false')
    env['PATH'] = cuda+'/bin:'+env.get('PATH', '')
    env['LD_LIBRARY_PATH'] = cuda+'/lib64:'+env.get('LD_LIBRARY_PATH', '')
    env['PYTHONPATH'] = ':'.join(['/home/yzx/doct/artifacts/T063/deps',
        '/home/yzx/doct/artifacts/T057/extractor_deps', str(ROOT), env.get('PYTHONPATH', '')])
    command = [PYTHON, '-m', 'src.t064.worker', '--arm', arm, '--phase', phase,
               '--owner-id', owner_id, '--gpu', str(gpu), '--execute']
    log = ART / 'logs' / (owner_id+'.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    started, begun = time.time(), time.monotonic()
    with log.open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ticks = process_start_ticks(child.pid)
        except BaseException:
            # This fresh child cannot load a model before a matching active
            # owner is published and authenticated. Reap it even when /proc
            # identity lookup fails before that publication.
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
            raise
        owner = dict(plan_sha256=ph, owner_id=owner_id, arm=arm, phase=phase, pid=child.pid,
            start_ticks=ticks, physical_gpu=gpu, command=command, started_unix=started,
            deadline_unix=started+seconds, snapshot=before, feasibility=check,
            log_path=str(log), state='running')
        reason = 'exited'
        watchdog = None
        try:
            append(OUT / 'owner_starts.jsonl', owner)
            save(OUT / 'active_owner.json', owner)
            watchdog = subprocess.Popen([PYTHON, '-m', 'src.t064.watchdog',
                '--pid', str(child.pid), '--ticks', str(ticks), '--parent', str(os.getpid()),
                '--parent-ticks', str(process_start_ticks(os.getpid())), '--deadline', str(started+seconds),
                '--owner-id', owner_id, '--plan-sha', ph], cwd=ROOT, env=env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state(ph, 'GPU_RUNNING', arm=arm, phase=phase, owner_id=owner_id, physical_gpu=gpu,
                  log_path=str(log))
            while child.poll() is None:
                now = time.time()
                if time.monotonic()-begun >= seconds:
                    reason = 'frozen_owner_timeout'
                    break
                progress_path = OUT / 'owner_progress.json'
                progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
                if progress.get('owner_id') == owner_id and progress.get('plan_sha256') == ph:
                    if (progress.get('status') == 'case_running'
                            and now-progress['case_started_unix'] > plan['case_seconds']):
                        reason = 'frozen_case_timeout'
                        break
                    if progress.get('status') in ('loading_model', 'verifying') and now-started > plan['startup_seconds']:
                        reason = 'frozen_startup_timeout'
                        break
                elif now-started > plan['startup_seconds']:
                    reason = 'frozen_startup_timeout'
                    break
                time.sleep(1)
        finally:
            remaining = stop_owned(child.pid, ticks)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                raise RuntimeError('Owned leader did not terminate')
            if watchdog is not None:
                watchdog.wait(timeout=15)
                guard_path = OUT / 'watchdog_receipts' / (owner_id+'.json')
                if guard_path.exists() and json.loads(guard_path.read_text()).get('reason') == 'frozen_owner_deadline':
                    reason = 'frozen_owner_timeout'
            remaining = owned_session(child.pid, ticks)
            receipt = dict(plan_sha256=ph, owner_id=owner_id, arm=arm, phase=phase,
                physical_gpu=gpu, owner_pid=child.pid, start_ticks=ticks, started_unix=started,
                finished_unix=time.time(), seconds=time.monotonic()-begun, exit_code=child.returncode,
                released=not remaining, remaining_owned_processes=sorted(remaining),
                termination_reason=reason, log_path=str(log), snapshot_after=snapshot(),
                release_checked_full_session=True)
            append(OUT / 'owner_receipts.jsonl', receipt)
            save(OUT / 'active_owner.json', dict(owner, state='released' if not remaining else 'release_failed'))
    if remaining:
        raise RuntimeError('Owned GPU session release failed')
    return receipt


def phase(plan, ph, arm, mode):
    cases = rows(plan['public_cases_path'])
    ids = {c['sample_id'] for c in cases if mode == 'full' or c['sample_id'] in plan['interface_ids']}
    no_progress = 0
    while True:
        before = terminal_map(plan, ph)
        if all((sid, arm) in before for sid in ids):
            return
        receipt = run_owner(plan, ph, arm, mode)
        if receipt.get('exit_code') not in (0, 76) or receipt.get('termination_reason') != 'exited':
            recover_records(plan, ph)
        after = terminal_map(plan, ph)
        advanced = len(after)-len(before)
        no_progress = 0 if advanced else no_progress+1
        if receipt['exit_code'] == 76:
            raise RuntimeError('Native/identity contract failed; full run stopped')
        interrupted = receipt['termination_reason'] in (
            'frozen_owner_timeout', 'frozen_case_timeout', 'frozen_startup_timeout')
        if receipt['exit_code'] not in (0, 75) and not interrupted:
            raise RuntimeError('Unexpected worker failure; preserve artifacts without automatic replay')
        if no_progress >= 3:
            raise RuntimeError('Three consecutive owners made no terminal progress')
        if receipt['exit_code'] == 0 and any((sid, arm) not in after for sid in ids):
            raise RuntimeError('Worker returned success without completing its frozen phase')


def interface_gate(plan, ph):
    public = {c['sample_id']: c for c in rows(plan['public_cases_path'])}
    generated = terminal_map(plan, ph)
    checks, successful, crops = [], {a: 0 for a in plan['arms']}, 0
    for sid in plan['interface_ids']:
        case = public[sid]
        for arm in plan['arms']:
            r = generated.get((sid, arm))
            errors = []
            if r is None:
                errors.append('missing_result')
            else:
                if not r['outcome_known']:
                    errors.append('unknown_generation')
                if r.get('error_type'):
                    errors.append('wrapper_program_failure')
                if r['execution_status'] == 'success':
                    successful[arm] += 1
                refs = r.get('presented_image_refs', [])
                if [x['source_original_img_idx'] for x in refs if x['kind'] == 'initial'] != list(range(case['n_pages'])):
                    errors.append('full_page_binding_missing')
                for ref in refs:
                    idx, box = ref.get('source_original_img_idx'), ref.get('bbox_on_original')
                    if (type(idx) is not int or not 0 <= idx < case['n_pages']
                            or not isinstance(box, list) or len(box) != 4):
                        errors.append('invalid_crop_source')
                        continue
                    page = case['pages'][idx]
                    if not (0 <= box[0] < box[2] <= page['width'] and 0 <= box[1] < box[3] <= page['height']):
                        errors.append('crop_outside_original')
                    crops += ref['kind'] != 'initial'
                if any(e.get('kind') in ('agent_runtime', 'initial_prompt_fit', 'prompt_length_preflight')
                       for e in r.get('export_failure_events', [])):
                    errors.append('author_runtime_or_context_failure')
            checks.append(dict(sample_id=sid, arm=arm, errors=errors))
    gate = dict(plan_sha256=ph, unix=time.time(), checks=checks, successful_answers=successful,
        successful_crops=crops, tool_coverage_observed=bool(crops),
        longest_pages=max(public[sid]['n_pages'] for sid in plan['interface_ids']),
        passed=all(not c['errors'] for c in checks) and all(successful.values()))
    save(OUT / 'interface_gate.json', gate)
    return gate


def finish(plan, ph, generation_error=None):
    state(ph, 'JUDGING', generation_error=generation_error)
    from .judge import grade
    from .analyze import analyze
    judged = grade()
    save(OUT / 'judge_status.json', judged)
    analysis = analyze()
    count = len(terminal_map(plan, ph))
    owners = rows(OUT / 'owner_receipts.jsonl')
    settled = count == 2182 and judged.get('status') == 'COMPLETE' and not generation_error
    save(OUT / 'workflow_complete.json', dict(plan_sha256=ph, unix=time.time(),
        generation_error=generation_error, generated=count, expected=2182, judge_status=judged,
        owner_released=all(r['released'] for r in owners), results_complete=count == 2182,
        all_labels_settled=settled))
    state(ph, 'COMPLETE' if settled else 'STOPPED_WITH_PARTIAL_RESULTS',
          generated=count, expected=2182, generation_error=generation_error,
          analysis_path=str(OUT / 'summary.json'))
    try:
        from .closeout import closeout
        closeout(plan, ph, analysis, judged, generation_error)
    except Exception as exc:
        # Outputs and their completion state remain valid even if a later
        # documentation/export/checkpoint operation needs attention.
        save(OUT / 'closeout_error.json', dict(plan_sha256=ph, unix=time.time(),
            error_type=type(exc).__name__, error_message=str(exc)))


def workflow():
    plan, ph = load_plan()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'workflow_complete.json').exists():
            raise RuntimeError('Workflow already finished; review terminal state before any new dispatch')
        recover_owner(ph)
        recover_records(plan, ph)
        if not (OUT / 'workflow_started.json').exists():
            save(OUT / 'workflow_started.json', dict(plan_sha256=ph, unix=time.time(),
                pid=os.getpid(), command='scripts/t064_launch.sh --execute'))
        error = None
        try:
            for arm in plan['arms']:
                phase(plan, ph, arm, 'interface')
            gate = interface_gate(plan, ph)
            if not gate['passed']:
                raise RuntimeError('Frozen interface gate failed; full cohort not started')
            for arm in plan['arms']:
                phase(plan, ph, arm, 'full')
        except Exception as exc:
            error = dict(type=type(exc).__name__, message=str(exc), unix=time.time())
            save(OUT / 'generation_stop.json', dict(plan_sha256=ph, **error))
            recover_owner(ph)
        finish(plan, ph, error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit('Durable full workflow requires --execute')
    try:
        workflow()
    except Exception as exc:
        ph = sha(PLAN) if PLAN.exists() else None
        save(OUT / 'workflow_abort.json', dict(unix=time.time(), error_type=type(exc).__name__,
            error_message=str(exc), plan_sha256=ph))
        state(ph, 'ABORTED', error_type=type(exc).__name__, error_message=str(exc))
        raise


if __name__ == '__main__':
    main()
