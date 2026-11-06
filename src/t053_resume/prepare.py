"""Freeze an explicit recovery without editing prior plans or unknown outcomes."""
from dataclasses import asdict
from pathlib import Path
import time

from src.t053.common import ART, OUT, ROOT, rows, save, sha
from src.t053 import runner as original
from src.t053_continue import runner as previous
from src.t053.runtime import ServiceConfig, command, listener_owned, process_start_ticks
from .state import (CONTROL, SERVICE_ART, PERMITTED, prefix_spec, read, require,
                    validate_events)


def source_manifest():
    sources=list((ROOT/'src/t053_resume').glob('*.py'))+[
        ROOT/'scripts/t053_resume_service.py',ROOT/'scripts/t053_resume_20261106.py',
        ROOT/'research/protocols/T053_user_resume_20261106.md']
    return {str(p):sha(p) for p in sorted(sources)}


def prepare():
    require(not (CONTROL/'recovery.json').exists(), 'Recovery already frozen; do not replace it')
    plan, ph = original.load_plan()
    old_context = previous.load_continuation(plan,ph)
    require(time.time()+600 < plan['deadline_unix'], 'Original deadline leaves no service window')
    events = rows(OUT/'generation_requests.jsonl')
    starts = {r['request_id']:r for r in events if r['event']=='start'}
    ends = {r['request_id']:r for r in events if r['event']=='end'}
    require(len(starts)==110 and len(ends)==108 and set(starts)-set(ends)==PERMITTED,
            'Observed shutdown state changed')
    for rid in PERMITTED:
        response = Path(starts[rid]['request']['path'].replace('.request.json.gz','.response.json.gz'))
        require(not response.exists(), 'Original raw response exists; inspect rather than reissue')
    for name in ('pid','service_owner_pid','generation_pid','grading_pid','docatlas_pid'):
        pid = read(OUT/'continuation/full_launch.json').get(name)
        require(pid is None or not Path(f'/proc/{pid}').exists(), 'Old owned process remains alive')
    prior_server = read(ART/'continuation/server_ready.json')
    require(not Path(f'/proc/{prior_server["pid"]}').exists(), 'Prior model service is still alive')
    launch = read(CONTROL/'service_launch.json')
    ready_path = SERVICE_ART/'server_ready.json'; ready = read(ready_path)
    config = ServiceConfig(gpu=1,deadline_unix=plan['deadline_unix'])
    require(ready['supervisor_pid']==launch['pid'] and ready['config']==asdict(config) and
            ready['command']==command(config) and ready['gpus']==[1] and
            ready['health_status']==200 and ready.get('quantization') is None,
            'New deployment differs from original same-configuration service')
    require(process_start_ticks(ready['pid'])==ready['proc_start_ticks'] and
            listener_owned(ready['pid'],8053), 'New service is not actually alive/owned')
    weights_path=SERVICE_ART/'model_verification.json'
    require(sha(weights_path)==ready['model_verification_sha256'], 'New model receipt changed')
    weights=read(weights_path); old_weights=read(ART/'model_verification.json')
    require(weights['status']=='PASS' and len(weights['checks'])==17 and
            weights['checks']==old_weights['checks'] and
            weights['manifest_sha256']==old_weights['manifest_sha256']==sha(weights['manifest']),
            'Original seventeen model files differ')
    identity=dict(pid=ready['pid'],proc_start_ticks=ready['proc_start_ticks'],
                  service_ready_sha256=sha(ready_path))
    binding=dict(experiment='T053_user_resume',parent_plan_sha256=ph,
                 deadline_unix=plan['deadline_unix'],service_identity=identity)
    save(CONTROL/'plan.json',binding)
    mutable=[OUT/'generation_requests.jsonl']+[OUT/'arms'/arm/'results.jsonl' for arm in plan['arms']]
    immutable=[OUT/'plan.json',OUT/'smoke_gate.json',OUT/'workflow_started.json',
               OUT/'continuation/continuation.json',OUT/'continuation/user_stop.json',
               OUT/'continuation/stopped.json',ART/'continuation/server_released.json']
    private=[OUT/'judge_requests.jsonl',OUT/'judgments.jsonl']
    manifest=source_manifest()
    cpu=read(CONTROL/'cpu_checks.json')
    require(cpu.get('passed') is True and cpu.get('source_sha256')==manifest and
            cpu.get('actual_model_calls')==cpu.get('actual_judge_calls')==0,
            'CPU checks do not match current recovery sources')
    receipt=dict(created_unix=time.time(),parent_plan_sha256=ph,
        original_continuation_sha256=old_context['continuation_sha256'],
        deadline_unix=plan['deadline_unix'],max_generation_requests=plan['max_generation_requests'],
        max_judge_requests=plan['max_judge_requests'],old_unknown_starts={rid:starts[rid] for rid in sorted(PERMITTED)},
        old_start_ids=sorted(starts),initial_physical_calls=110,initial_logical_results=108,
        initial_judge_requests=90,service_ready_path=str(ready_path),service_identity=identity,
        service_owner_pid=launch['pid'],deployment_plan_sha256=sha(CONTROL/'plan.json'),manifest=manifest,
        cpu_checks_sha256=sha(CONTROL/'cpu_checks.json'),
        protected_prefixes={str(p):prefix_spec(p) for p in mutable+immutable},
        immutable_files=[str(p) for p in immutable],
        private_protected_prefixes={str(p):prefix_spec(p) for p in private},
        known_failures_reused=True,max_exact_replacements_per_old_unknown=1,
        original_unknown_usage_retained=True,independent_confirmation=False,
        prior_smoke_gate_passed=False,source_review='single-agent CPU checks; prior independent scientific-source reviews remain bound')
    validate_events(events,receipt,ph,'not-yet-dispatched',require_replacements=False)
    cases=rows(plan['public_cases_path'])
    rankings={r['sample_id']:r for r in rows(plan['retrieval_path'])}
    done=previous._restore_results(plan,ph,cases,rankings,ends)
    require(len(done)==108,'All old results must replay against actual received wire')
    save(CONTROL/'recovery.json',receipt)
    print('Frozen recovery: 108 preserved results, 110 prior calls, two registered unknown replacements.')


if __name__=='__main__':
    prepare()
