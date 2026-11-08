"""Finite staged handoff: trained extractor+OCR, then original9B, then judge."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from src.t053.runtime import memory_feasible, process_start_ticks, snapshot
from src.t057.common import ART, OUT, PLAN, ROOT, load_plan, save, sha
from src.t057.transport import Abort


def run(plan_path=PLAN):
    plan, ph, _ = load_plan(plan_path)
    marker = OUT / 'controller_started.json'
    if marker.exists(): raise Abort('Controller already attempted; no implicit restart')
    owners, worker = {}, None
    stop = False
    def ask_stop(signum, frame):
        nonlocal stop
        stop = True
    handlers = {s: signal.signal(s, ask_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    save(marker, dict(plan_sha256=ph, pid=os.getpid(), proc_start_ticks=process_start_ticks(os.getpid()), unix=time.time()))

    def guard():
        if stop: raise Abort('Controller stopped by operator')
        if time.time() >= plan['deadline_unix']: raise Abort('Absolute research deadline reached')
        if sha(plan_path) != ph: raise Abort('Frozen plan changed')

    def launch_role(role):
        guard()
        cfg = plan['services'][role]
        log_path = OUT / 'logs' / ('owner_'+role+'.log'); log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [plan['worker_python'], '-u', '-m', 'src.t057.service', '--role', role,
               '--plan', str(plan_path), '--execute']
        with log_path.open('ab', buffering=0) as log:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
        owners[role] = child
        save(OUT / ('service_'+role+'_launch.json'), dict(command=cmd, pid=child.pid,
             proc_start_ticks=process_start_ticks(child.pid), plan_sha256=ph, unix=time.time()))

    def wait_ready(roles):
        pending = set(roles)
        while pending:
            guard()
            for role, owner in owners.items():
                if (ART/'services'/role/'server_released.json').exists() or owner.poll() is not None:
                    raise Abort('Service exited before staged handoff: '+role)
            for role in list(pending):
                d = ART/'services'/role
                if (d/'server_released.json').exists() or owners[role].poll() is not None:
                    raise Abort('Service exited before readiness: '+role)
                if (d/'server_ready.json').exists():
                    pending.remove(role)
                    print(json.dumps(dict(service_ready=role)), flush=True)
            if pending: time.sleep(1)

    def finish_roles(roles):
        for role in roles:
            save(OUT/'services'/role/'stage_complete.json', dict(plan_sha256=ph, unix=time.time()))
        until = time.monotonic()+180
        while any(not (ART/'services'/r/'server_released.json').exists() for r in roles):
            guard()
            if time.monotonic() >= until: raise Abort('Owned service cleanup has not settled')
            time.sleep(1)
        for role in roles:
            release = json.loads((ART/'services'/role/'server_released.json').read_text())
            if release.get('released') is not True or release.get('cleanup_pending_pids'):
                raise Abort('Owned service still has pending cleanup: '+role)
            owners[role].wait(timeout=10)
            owners.pop(role)

    def work(mode, split='interface', arms=None, python=None):
        nonlocal worker
        guard()
        cmd = [python or plan['worker_python'], '-u', '-m', 'src.t057.study', mode,
               '--split', split, '--execute']
        if arms: cmd.extend(['--arms', *arms])
        p = OUT/'logs'/f'{mode}_{split}_{"_".join(arms or [])}.log';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('ab',buffering=0) as log:
            worker = subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
        save(OUT/'worker_latest.json',dict(plan_sha256=ph,command=cmd,pid=worker.pid,
             proc_start_ticks=process_start_ticks(worker.pid),log=str(p),unix=time.time()))
        while worker.poll() is None:
            guard();time.sleep(1)
        if worker.returncode: raise Abort('Stage worker failed: '+str(cmd))
        worker = None

    try:
        cfg = plan['services']['extractor']
        combined = sum(plan['services'][r]['memory'] for r in ('extractor','mineru'))
        capacity = memory_feasible(snapshot(),cfg['gpu'],combined,4096)
        save(OUT/'combined_service_preflight.json',dict(plan_sha256=ph,capacity=capacity,unix=time.time()))
        if not capacity['feasible']: raise Abort('Insufficient combined extractor/OCR GPU capacity')
        # vLLM profiles whole-device free-memory changes. Keep each model's
        # initial load/profile separate so its peer remains a stable resident.
        launch_role('mineru');wait_ready(['mineru'])
        launch_role('extractor');wait_ready(['extractor'])
        work('extract','interface');work('extract','formal')
        save(OUT/'extraction_complete.json',dict(plan_sha256=ph,unix=time.time()))
        finish_roles(['extractor','mineru'])
        launch_role('reader');wait_ready(['reader'])
        work('read','interface',['A','B'])
        work('read','interface',['L'],python=plan['doclens_python'])
        work('reader-gate')
        work('read','formal',['A','B'])
        work('read','formal',['L'],python=plan['doclens_python'])
        save(OUT/'generation_complete.json',dict(plan_sha256=ph,logical_results=78,unix=time.time()))
        finish_roles(['reader'])
        work('grade')
        save(OUT/'controller_complete.json',dict(plan_sha256=ph,unix=time.time()))
    except BaseException as exc:
        save(OUT/'workflow_abort.json',dict(plan_sha256=ph,error_type=type(exc).__name__,error=str(exc),unix=time.time()))
        raise
    finally:
        cleanup_errors = []
        if worker is not None and worker.poll() is None:
            try:
                os.killpg(worker.pid,signal.SIGTERM)
                try:worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid,signal.SIGKILL);worker.wait(timeout=20)
            except ProcessLookupError: pass
            except BaseException as exc:
                cleanup_errors.append(dict(target='stage_worker', pid=worker.pid,
                                           error_type=type(exc).__name__, error=str(exc)))
        for role,owner in owners.items():
            if owner.poll() is None:
                try:
                    save(OUT/'services'/role/'stage_abort.json',dict(plan_sha256=ph,unix=time.time()))
                    owner.send_signal(signal.SIGTERM)
                except ProcessLookupError: pass
                except BaseException as exc:
                    cleanup_errors.append(dict(target=role, pid=owner.pid,
                                               error_type=type(exc).__name__, error=str(exc)))
        for owner in owners.values():
            try:owner.wait(timeout=120)
            except subprocess.TimeoutExpired:pass  # finite owner continues its own verified cleanup
        if cleanup_errors:
            save(OUT/'controller_cleanup_errors.json',dict(plan_sha256=ph, errors=cleanup_errors, unix=time.time()))
        for sig,old in handlers.items():signal.signal(sig,old)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=PLAN);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:p.error('Controller requires explicit --execute')
    with (OUT/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.plan)
