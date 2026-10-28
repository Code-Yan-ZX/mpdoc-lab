"""Explicit finite technical recovery; never enters the old T045 workflow."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t048.common import ART, OUT, ARMS, load_frozen, save, require_deadline
from src.t048.namespace import build_command, verify_host_unchanged

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
LENS = '/home/yzx/doct/artifacts/envs/doclens/bin/python'


def run_step(plan, arguments, label):
    require_deadline(plan)
    log = ART / 'logs' / (label + '.log'); log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('ab', buffering=0) as stream:
        subprocess.run([PYTHON, '-u', *arguments], cwd=ROOT, stdout=stream, stderr=stream,
                       check=True, timeout=max(1, plan['deadline_unix']-time.time()))


def run_workers(plan, split):
    require_deadline(plan)
    spec = json.loads(Path(plan['namespace_spec']['path']).read_text())
    verify_host_unchanged(spec)
    active, logs = {}, []
    try:
        for arm in ARMS:
            args = ['-u', '-m', 'src.t048.runner', '--arm', arm, '--split', split]
            if arm == 'D_docpilot':
                args += ['--namespace-child', '--namespace-spec', plan['namespace_spec']['path']]
                command = build_command(spec, PYTHON, args)
            else:
                command = [LENS, *args]
            log = (ART / 'logs' / (split + '_' + arm + '.log')).open('ab', buffering=0)
            logs.append(log)
            active[arm] = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
        # After a client failure, let already-dispatched requests settle. The
        # shared journal rejects new reservations after any unknown outcome.
        while any(child.poll() is None for child in active.values()):
            require_deadline(plan)
            time.sleep(1)
        if any(child.returncode for child in active.values()):
            raise RuntimeError('Recovery worker failed; all original/new receipts retained')
    finally:
        for child in active.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in active.values():
            try:
                child.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
        for log in logs:
            log.close()
        verify_host_unchanged(spec)


def execute():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'workflow_started.json').exists():
            raise RuntimeError('Recovery already started; no implicit second workflow')
        plan, ph, _ = load_frozen(public_only=True)
        require_deadline(plan)
        (ART / 'logs').mkdir(parents=True, exist_ok=True)
        save(OUT / 'workflow_started.json', dict(plan_sha256=ph, unix=time.time(),
             deadline_unix=plan['deadline_unix'], service_owner=False,
             original_physical_calls=plan['original_generation_physical_calls']))
        try:
            run_workers(plan, 'interface')
            run_step(plan, ['-m', 'src.t048.grade', '--split', 'interface'], 'grade_interface')
            gate = json.loads((OUT / 'interface_gate.json').read_text())
            if gate.get('settled') is not True or gate.get('count') != 12 or gate.get('plan_sha256') != ph:
                raise RuntimeError('Twelve bound settled interface results required')
            run_step(plan, ['scripts/t048_generation_audit.py', '--split', 'interface'], 'audit_interface')
            audit = json.loads((OUT / 'generation_audit_interface.json').read_text())
            if audit.get('passed') is not True or audit.get('errors') or audit.get('plan_sha256') != ph:
                raise RuntimeError('Interface raw generation audit failed')
            run_workers(plan, 'formal')
            run_step(plan, ['scripts/t048_generation_audit.py', '--split', 'all'], 'audit_final')
            audit = json.loads((OUT / 'generation_audit.json').read_text())
            if audit.get('passed') is not True or audit.get('errors') or audit.get('plan_sha256') != ph:
                raise RuntimeError('Final raw generation audit failed')
            run_step(plan, ['-m', 'src.t048.grade', '--split', 'formal'], 'grade_formal')
            run_step(plan, ['-m', 'src.t048.analysis', '--split', 'all'], 'analysis_final')
            summary = json.loads((OUT / 'summary.json').read_text())
            if summary.get('status') != 'complete' or summary.get('validation_errors'):
                raise RuntimeError('Full-cohort recovery analysis failed')
            save(OUT / 'workflow_complete.json', dict(plan_sha256=ph, unix=time.time(),
                 logical_results=332, service_owner=False, original_run_continuous=False))
        except BaseException as exc:
            save(OUT / 'workflow_abort.json', dict(plan_sha256=ph, unix=time.time(),
                 error_type=type(exc).__name__, error=str(exc), zero_fill=False,
                 model_service_action=None, automatic_retry=False))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Recovery requires --execute; --help never starts it')
    execute()


if __name__ == '__main__':
    main()
