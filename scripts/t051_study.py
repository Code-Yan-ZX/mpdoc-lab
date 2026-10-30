"""Finite T051 workflow; explicit execution, no model-service management."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t051.common import ART, OUT, load_frozen, save, require_deadline

PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'


def run_step(plan, module, split):
    require_deadline(plan)
    log = ART / 'logs' / (module.rsplit('.', 1)[-1] + '_' + split + '.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('ab', buffering=0) as stream:
        subprocess.run([PYTHON, '-u', '-m', module, '--split', split], cwd=ROOT,
                       stdout=stream, stderr=stream, check=True,
                       timeout=max(1, plan['deadline_unix']-time.time()))


def execute():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Reject duplicate entry before touching any status or launching a client.
        if (OUT / 'workflow_started.json').exists():
            raise RuntimeError('T051 already started; no implicit duplicate workflow or retry')
        plan, ph, _ = load_frozen(public_only=True)
        require_deadline(plan)
        save(OUT / 'workflow_started.json', dict(plan_sha256=ph, unix=time.time(),
             deadline_unix=plan['deadline_unix'], service_owner=False))
        try:
            run_step(plan, 'src.t051.runner', 'interface')
            run_step(plan, 'src.t051.grade', 'interface')
            gate = json.loads((OUT / 'interface_gate.json').read_text())
            if gate.get('count') != 12 or gate.get('settled') is not True or gate.get('plan_sha256') != ph:
                raise RuntimeError('Twelve bound settled interface results required before formal')
            run_step(plan, 'src.t051.analysis', 'interface')
            interface = json.loads((OUT / 'summary_interface.json').read_text())
            if (interface.get('status') != 'interface_complete_no_effects' or interface.get('validation_errors')
                    or interface.get('new_request_accounting', {}).get('complete') is not True):
                raise RuntimeError('Interface raw-record audit failed')
            run_step(plan, 'src.t051.runner', 'formal')
            run_step(plan, 'src.t051.grade', 'formal')
            run_step(plan, 'src.t051.analysis', 'all')
            summary = json.loads((OUT / 'summary.json').read_text())
            if summary.get('status') != 'complete' or summary.get('validation_errors'):
                raise RuntimeError('Complete-cohort analysis/raw-record audit failed')
            save(OUT / 'workflow_complete.json', dict(plan_sha256=ph, unix=time.time(),
                 logical_results=332, service_owner=False))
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
        parser.error('Workflow requires --execute; --help never starts it')
    execute()


if __name__ == '__main__':
    main()
