"""Explicit post-smoke development continuation; original frozen files stay intact."""
import argparse
import csv
from dataclasses import asdict
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053.common import ART, OUT, rows, save, sha
from src.t053.runner import load_plan, physical_events
from src.t053.runtime import (MODEL, ServiceConfig, command, listener_owned,
                             process_start_ticks, serve)
from scripts.t053_resource_queue import EXPECTED_GPU
from scripts.t053_workflow import approved_docatlas_review, install_shutdown_handlers, terminate_owned

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
DOC_PYTHON = '/home/yzx/doct/artifacts/T054/venv/bin/python'
CAT = ART / 'continuation'
COUT = OUT / 'continuation'


def snapshot():
    raw = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True,timeout=30)
    result=[]
    for fields in csv.reader(io.StringIO(raw)):
        index,name,total,used,util=[field.strip() for field in fields]
        total,used=int(total),int(used)
        result.append(dict(gpu=int(index),name=name,total_mib=total,used_mib=used,
            utilization=int(util),free_mib=total-used,
            feasible=name==EXPECTED_GPU and total-used>=total*.47+3072))
    return result


def gpu_wait_bounds(deadline, *, wall=None, mono=None):
    wall=time.time() if wall is None else wall
    mono=time.monotonic() if mono is None else mono
    wait_wall=min(wall+12*3600,deadline-12*3600)
    return wait_wall,mono+max(0,wait_wall-wall)


def spawn(arguments, name, *, env=None):
    path = CAT / 'logs' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab', buffering=0) as stream:
        return subprocess.Popen(arguments, cwd=ROOT, stdout=stream, stderr=stream,
                                env=env, start_new_session=True)


def checked(arguments, name, deadline, *, env=None):
    if time.time() >= deadline:
        raise RuntimeError('Original deadline passed before continuation stage')
    child = spawn(arguments, name, env=env)
    try:
        code = child.wait(timeout=max(1, deadline-time.time()))
    finally:
        # The outer DocAtlas wrapper receives 45s grace.  Its independently
        # grouped stage must settle before the wrapper itself can be killed.
        terminate_owned(child, grace_seconds=15, kill_seconds=5)
    if code:
        raise RuntimeError('Continuation stage stopped: ' + name)


def parent_state():
    plan, ph = load_plan()
    gate = json.loads((OUT / 'smoke_gate.json').read_text())
    if gate.get('passed') is not False or gate.get('plan_sha256') != ph or gate.get('n') != 12:
        raise RuntimeError('Requires the complete, genuinely failed original smoke gate')
    starts, ends = physical_events(ph)
    if len(starts) != 12 or any(e['status_code'] != 200 or not isinstance(e.get('usage'), dict)
                         for e in ends.values()):
        raise RuntimeError('All original calls must be settled HTTP200 with usage')
    records = [r for arm in plan['arms'] for r in rows(OUT/'arms'/arm/'results.jsonl')]
    expected = {(sid, arm) for sid in plan['smoke_ids'] for arm in plan['arms']}
    if len(records) != 12 or {(r['sample_id'], r['arm']) for r in records} != expected:
        raise RuntimeError('Only the original complete smoke may precede continuation')
    for r in records:
        if (r['plan_sha256'] != ph or r['outcome_known'] is not True or
                r['status_code'] != 200 or r['final_finish_reason'] != 'stop' or
                not isinstance(r.get('usage'), dict)):
            raise RuntimeError('Original smoke outcome is not completely known')
        if r['execution_status'] != 'success' and r['final_extraction'].get('reason') != 'navigation_only':
            raise RuntimeError('Only observed navigation-only failures are eligible')
    released = json.loads((ART / 'server_released.json').read_text())
    stopped = json.loads((OUT / 'supervisor_stopped.json').read_text())
    if released.get('returncode') != 0 or 'smoke.log' not in stopped.get('error', ''):
        raise RuntimeError('Old workflow/service did not stop at the documented gate')
    prior = [released.get('pid'), released.get('supervisor_pid'),
             json.loads((OUT/'supervisor_launch.json').read_text())['pid'],
             json.loads((OUT/'resource_queue.json').read_text())['pid']]
    if any(pid is not None and Path(f'/proc/{pid}').exists() for pid in prior):
        raise RuntimeError('Old controllers or service are still alive')
    smoke_path = COUT/'smoke_review.json'
    smoke = json.loads(smoke_path.read_text())
    if (smoke.get('technical_wire_integrity_passed') is not True or
            smoke.get('original_smoke_gate_passed') is not False or
            smoke.get('original_plan_sha256') != ph or
            smoke.get('original_gate_sha256') != sha(OUT/'smoke_gate.json') or
            smoke.get('original_plan_and_manifest_bytes_unchanged') is not True or
            smoke.get('physical_requests') != 12 or smoke.get('physical_responses') != 12 or
            smoke.get('logical_results') != 12 or smoke.get('unknown_generation_outcomes') != 0 or
            smoke.get('HTTP200_stop') != 12 or
            smoke.get('valid_finals_by_arm') != {'fixed10':4,'visar10':4} or
            len(smoke.get('known_failed_finals', [])) != 4):
        raise RuntimeError('Independent original smoke review is absent or does not match')
    evidence = smoke.get('sources', {})
    if (evidence.get('generation_ledger', {}).get('sha256') != sha(OUT/'generation_requests.jsonl') or
            evidence.get('fixed10_results_sha256') != sha(OUT/'arms/fixed10/results.jsonl') or
            evidence.get('visar10_results_sha256') != sha(OUT/'arms/visar10/results.jsonl') or
            evidence.get('ready_sha256') != sha(ART/'server_ready.json') or
            evidence.get('release_sha256') != sha(ART/'server_released.json') or
            sha(ART/'server_ready.json') != plan['service_identity']['service_ready_sha256']):
        raise RuntimeError('Original smoke data changed after independent review')
    if rows(OUT/'judge_requests.jsonl'):
        raise RuntimeError('Prelaunch continuation must precede standing judging')
    return plan, ph, records, len(starts)


def source_manifest():
    sources = [Path(__file__).resolve(), ROOT/'research/protocols/T053_continuation_full.md']
    sources += list((ROOT/'src/t053_continue').rglob('*.py'))
    test_path = ROOT/'scripts/test_t053_continue_supervisor.py'
    if test_path.exists():
        sources.append(test_path)
    if not (ROOT/'src/t053_continue/runner.py').exists():
        raise RuntimeError('Continuation reader is not ready for freezing')
    return {str(p): sha(p) for p in sorted(sources)}


def check_prelaunch_review(manifest, parent_ph):
    path = COUT/'prelaunch_cpu_review.json'
    review = json.loads(path.read_text())
    if (review.get('passed') is not True or
            review.get('parent_plan_sha256') != parent_ph or
            review.get('parent_smoke_gate_sha256') != sha(OUT/'smoke_gate.json') or
            review.get('smoke_review_sha256') != sha(COUT/'smoke_review.json') or
            review.get('source_sha256') != manifest or
            review.get('approved_dynamic_service_binding') is not True or
            any(sha(p) != expected for p,expected in manifest.items())):
        raise RuntimeError('Prelaunch independent CPU review does not match complete frozen sources')
    return path, sha(path)


def protected_prefixes(paths):
    result = {}
    for path in paths:
        path = Path(path).resolve()
        value = path.read_bytes()
        result[str(path)] = dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest())
    return result


def ensure_service_window(service, deadline):
    if service.poll() is not None or time.time() >= deadline:
        raise RuntimeError('Continuation service exited or original deadline reached before dispatch')


def runtime_binding_check(ready_path, service, selected, deadline, manifest,
                          parent_ph, prelaunch_sha, launched_unix):
    """No API: bind the new ready receipt to the actual owner/socket/weights."""
    ensure_service_window(service, deadline)
    ready = json.loads(ready_path.read_text())
    config = ServiceConfig(gpu=selected,port=8053,memory=.47,max_model_len=65536,
                           deadline_unix=deadline)
    if (ready.get('supervisor_pid') != service.pid or ready.get('gpus') != [selected] or
            ready.get('config') != asdict(config) or ready.get('command') != command(config) or
            ready.get('quantization') is not None or ready.get('health_status') != 200 or
            ready.get('ready_checked_unix', 0) < launched_unix or
            ready.get('deadline_unix') != deadline):
        raise RuntimeError('Dynamic service configuration/owner differs from the original deployment')
    pid = ready['pid']
    if process_start_ticks(pid) != ready['proc_start_ticks'] or not listener_owned(pid,8053):
        raise RuntimeError('New model PID/start/listener identity no longer matches ready')
    verification = CAT/'model_verification.json'
    old_verification = ART/'model_verification.json'
    old_ready = json.loads((ART/'server_ready.json').read_text())
    if (sha(verification) != ready['model_verification_sha256'] or
            sha(old_verification) != old_ready['model_verification_sha256']):
        raise RuntimeError('New service model-verification receipt changed')
    new = json.loads(verification.read_text())
    old = json.loads(old_verification.read_text())
    if (new.get('status') != 'PASS' or new.get('checks') != old.get('checks') or
            new.get('manifest') != old.get('manifest') or
            new.get('manifest_sha256') != old.get('manifest_sha256') or
            new.get('manifest_sha256') != sha(new['manifest']) or len(new.get('checks',[])) != 17):
        raise RuntimeError('New service canonical model files differ from original verified weights')
    models = ready.get('models_response', {}).get('data', [])
    if len(models) != 1 or any(models[0].get(k) != v for k,v in
            dict(root=str(MODEL),id='docmemo-model',max_model_len=65536).items()):
        raise RuntimeError('New live model metadata root differs')
    identity = dict(pid=pid,proc_start_ticks=ready['proc_start_ticks'],service_ready_sha256=sha(ready_path))
    record = dict(passed=True,parent_plan_sha256=parent_ph,
        service_binding_plan_sha256=sha(COUT/'plan.json'),
        prelaunch_cpu_review_sha256=prelaunch_sha,service_ready_path=str(ready_path),
        service_ready_sha256=sha(ready_path),service_identity=identity,
        source_sha256=manifest,model_verification_sha256=sha(verification),
        original_model_verification_sha256=sha(old_verification),checked_unix=time.time(),
        model_files_same=True,owner_and_listener_checked=True,new_model_api_calls=0,new_judge_api_calls=0)
    save(COUT/'runtime_binding_check.json',record)
    return ready, identity


def docatlas():
    install_shutdown_handlers()
    if not approved_docatlas_review():
        raise RuntimeError('T054 independent review does not match current frozen sources')
    out = ROOT/'research/results/T054'
    plan = json.loads((out/'plan.json').read_text())
    parent, _ = load_plan()
    deadline = min(parent['deadline_unix'], time.time()+plan['wall_seconds'])
    env = dict(os.environ, T054_SHARED_READY=str(CAT/'server_ready.json'))
    base = [DOC_PYTHON, '-m', 'src.t054.runner', 'run', '--endpoint', 'http://127.0.0.1:8053/v1']
    try:
        checked(base+['--split','interface','--limit','2'], 'docatlas_interface.log', deadline, env=env)
        if not json.loads((out/'interface_gate.json').read_text())['pass']:
            raise RuntimeError('T054 real interface gate failed')
        checked(base+['--split','formal','--limit','8'], 'docatlas_first8.log', deadline, env=env)
        checked(base+['--split','formal'], 'docatlas_formal.log', deadline, env=env)
        save(out/'generation_terminal.json', dict(status='complete', unix=time.time(), plan_sha256=sha(out/'plan.json')))
    except BaseException as exc:
        save(out/'generation_terminal.json', dict(status='stopped', unix=time.time(),
             error_type=type(exc).__name__, error=str(exc), plan_sha256=sha(out/'plan.json')))
        raise


def workflow():
    COUT.mkdir(parents=True, exist_ok=True)
    CAT.mkdir(parents=True, exist_ok=True)
    with (COUT/'.supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (COUT/'launch.json').exists():
            raise RuntimeError('Continuation already attempted; no implicit retry')
        plan, ph, records, prior_calls = parent_state()
        manifest = source_manifest()
        prelaunch_path, prelaunch_sha = check_prelaunch_review(manifest,ph)
        deadline = plan['deadline_unix']
        save(COUT/'launch.json', dict(pid=os.getpid(), unix=time.time(), parent_plan_sha256=ph,
             original_deadline_unix=deadline, previous_physical_calls=prior_calls,
             previous_logical_results=len(records), manifest=manifest,
             prelaunch_cpu_review_sha256=prelaunch_sha))
        service = generation = grading = doc = doc_grading = None
        try:
            stable = {}
            wait_wall,wait_deadline = gpu_wait_bounds(deadline)
            selected = None
            while time.monotonic() < wait_deadline:
                devices = snapshot()
                eligible = []
                for item in devices:
                    gpu = item['gpu']
                    if item['feasible']:
                        stable.setdefault(gpu, time.monotonic())
                        if time.monotonic()-stable[gpu] >= 60:
                            eligible.append(gpu)
                    else:
                        stable.pop(gpu, None)
                save(COUT/'resource_state.json', dict(status='waiting_for_safe_memory', unix=time.time(),
                     devices=devices,wait_deadline_unix=wait_wall,max_wait_seconds=12*3600,
                     reserved_followup_seconds=12*3600))
                if eligible:
                    selected = sorted(eligible, key=lambda g: (g != 2, g))[0]
                    break
                time.sleep(10)
            if selected is None:
                raise RuntimeError('Continuation finite GPU wait ended')
            check_prelaunch_review(manifest,ph)
            # Waiting may outlast other workspace activity. Recheck the exact
            # independently reviewed old journals before acquiring a GPU.
            _, refreshed_ph, _, refreshed_calls = parent_state()
            if refreshed_ph != ph or refreshed_calls != prior_calls:
                raise RuntimeError('Parent scientific state changed while waiting')
            launched_unix = time.time()
            service = spawn([PYTHON, str(Path(__file__).resolve()), '--serve', '--gpu', str(selected),
                             '--deadline-unix', str(deadline)], 'service_owner.log')
            ready_path = CAT/'server_ready.json'
            ready_deadline = min(time.monotonic()+1250,time.monotonic()+deadline-time.time())
            while not ready_path.exists():
                if service.poll() is not None or time.monotonic() >= ready_deadline:
                    raise RuntimeError('Continuation service failed to become ready')
                time.sleep(2)
            ready = json.loads(ready_path.read_text())
            if ready['supervisor_pid'] != service.pid or service.poll() is not None:
                raise RuntimeError('Continuation ready belongs to another owner')
            identity = dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'],
                            service_ready_sha256=sha(ready_path))
            binding = dict(parent_plan_sha256=ph, deadline_unix=deadline, service_identity=identity)
            save(COUT/'plan.json', binding)
            check_prelaunch_review(manifest,ph)
            ready,identity = runtime_binding_check(ready_path,service,selected,deadline,manifest,
                                                  ph,prelaunch_sha,launched_unix)
            # Prefixes below must describe the reviewed original twelve calls,
            # rather than accepting any bytes appended during model startup.
            _, refreshed_ph, _, refreshed_calls = parent_state()
            if refreshed_ph != ph or refreshed_calls != prior_calls:
                raise RuntimeError('Parent scientific state changed during service startup')
            immutable_prior = [OUT/'smoke_gate.json',OUT/'generation_requests.jsonl',
                               OUT/'supervisor_stopped.json',ART/'server_released.json',
                               OUT/'plan.json',COUT/'smoke_review.json']
            immutable_prior += [OUT/'arms'/arm/'results.jsonl' for arm in plan['arms']]
            receipt = dict(parent_plan_sha256=ph, parent_smoke_gate_sha256=sha(OUT/'smoke_gate.json'),
                 scientific_deadline_unix=deadline, max_generation_requests=plan['max_generation_requests'],
                 max_judge_requests=plan['max_judge_requests'], allow_known_navigation_only=True,
                 reuse_all_prior_results=True, service_ready_path=str(ready_path), service_identity=identity,
                 service_binding_plan_sha256=sha(COUT/'plan.json'), manifest=manifest,
                 prelaunch_cpu_review_path=str(prelaunch_path),prelaunch_cpu_review_sha256=prelaunch_sha,
                 smoke_review_sha256=sha(COUT/'smoke_review.json'),
                 runtime_binding_check_path=str(COUT/'runtime_binding_check.json'),
                 runtime_binding_check_sha256=sha(COUT/'runtime_binding_check.json'),
                 protected_prefixes=protected_prefixes([OUT/'generation_requests.jsonl',
                     OUT/'workflow_started.json',OUT/'plan.json',OUT/'smoke_gate.json',
                     OUT/'supervisor_stopped.json',ART/'server_released.json']+
                     [OUT/'arms'/arm/'results.jsonl' for arm in plan['arms']]),
                 prior_files_sha256={str(p):sha(p) for p in immutable_prior},
                 previous_physical_calls=prior_calls, previous_logical_results=len(records),
                 created_unix=time.time(), protocol_revision='post_smoke_pre_full_development',
                 standing_correctness_scores_consulted=False, original_gate_passed=False)
            save(COUT/'continuation.json', receipt)
            save(COUT/'resource_state.json', dict(status='prelaunch_review_and_dynamic_binding_passed', unix=time.time(),
                 selected_gpu=selected, service_pid=ready['pid'], continuation_sha256=sha(COUT/'continuation.json')))
            ensure_service_window(service,deadline)
            save(COUT/'workflow_started.json', dict(plan_sha256=sha(COUT/'plan.json'),
                 parent_plan_sha256=ph, unix=time.time(), service_identity=identity))
            generation = spawn([PYTHON,'-m','src.t053_continue.runner'], 'full_generation.log')
            grading = spawn([PYTHON,'-m','src.t053_continue.finish','--watch'], 'full_grading.log')
            if approved_docatlas_review():
                doc = spawn([PYTHON,str(Path(__file__).resolve()),'--docatlas-only'], 'docatlas_workflow.log')
            else:
                save(ROOT/'research/results/T054/generation_terminal.json', dict(status='not_started',
                     reason='current_independent_review_not_available', unix=time.time()))
            save(COUT/'full_launch.json', dict(parent_plan_sha256=ph, unix=time.time(),
                 continuation_sha256=sha(COUT/'continuation.json'), generation_pid=generation.pid,
                 grading_pid=grading.pid, docatlas_pid=doc.pid if doc else None, service_owner_pid=service.pid,
                 service_identity=identity, expected_logical_results=2182, deadline_unix=deadline))
            while generation.poll() is None or (doc is not None and doc.poll() is None):
                if service.poll() is not None or time.time() >= deadline:
                    raise RuntimeError('Continuation service exited or original deadline reached')
                if generation.poll() is not None and generation.returncode:
                    raise RuntimeError('Continuation full reader stopped')
                time.sleep(5)
            if generation.returncode:
                raise RuntimeError('Continuation full reader exited with failure')
            save(COUT/'generation_complete.json', dict(plan_sha256=sha(COUT/'plan.json'), unix=time.time(),
                 parent_plan_sha256=ph, shared_docatlas_exit=doc.returncode if doc else None))
            service.wait(timeout=75)
            if doc is not None and doc.returncode == 0:
                if time.time() >= deadline:
                    raise RuntimeError('Original deadline reached before shared DocAtlas scoring')
                doc_grading = spawn([PYTHON,'scripts/t053_docatlas_grade.py'], 'docatlas_grading.log')
            if grading.wait(timeout=max(1,deadline-time.time())):
                raise RuntimeError('Standing scoring/report stage stopped')
            if doc_grading is not None and doc_grading.wait(timeout=max(1,deadline-time.time())):
                raise RuntimeError('Shared DocAtlas scoring/report stage stopped')
            save(COUT/'complete.json', dict(parent_plan_sha256=ph, unix=time.time(),
                 all_T053_results_and_labels_complete=True, shared_docatlas_exit=doc.returncode if doc else None,
                 shared_docatlas_grade_exit=doc_grading.returncode if doc_grading else None))
        except BaseException as exc:
            save(COUT/'stopped.json', dict(parent_plan_sha256=ph, unix=time.time(),
                 error_type=type(exc).__name__, error=str(exc)))
            raise
        finally:
            for child in (generation, doc):
                terminate_owned(child)
            # This old scorer has its own 12h window; never let that extend the
            # shared parent's absolute deadline when its wrapper is stopping.
            terminate_owned(doc_grading)
            if service is not None and service.poll() is None:
                (CAT/'STOP_SERVER').write_text('Explicit continuation controller cleanup\n')
                try:
                    service.wait(timeout=85)
                except subprocess.TimeoutExpired:
                    terminate_owned(service)
            # The scorer may retain already received labels during a generation
            # stop; it has the same original finite deadline and call cap.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--docatlas-only', action='store_true')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--deadline-unix', type=float)
    args = parser.parse_args()
    if sum([args.execute,args.serve,args.docatlas_only]) != 1:
        parser.error('Choose exactly one explicit action')
    if args.serve:
        if args.gpu is None or args.deadline_unix is None:
            parser.error('--serve needs --gpu and --deadline-unix')
        serve(ServiceConfig(gpu=args.gpu,port=8053,memory=.47,max_model_len=65536,
                            deadline_unix=args.deadline_unix), art=CAT, out=COUT)
    else:
        install_shutdown_handlers()
        docatlas() if args.docatlas_only else workflow()


if __name__ == '__main__':
    main()
