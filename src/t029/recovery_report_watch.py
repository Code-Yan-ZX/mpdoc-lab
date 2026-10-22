"""Prepare descriptive costs and a draft after independent recovery audits.

This CPU-only watcher never calls a model, changes a label, publishes git, or
marks research complete. The primary agent must review the causal findings and
correct/complete the generic report formatter's draft before publication.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.t029.runner import save

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029_r2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(run_enabled=False, no_API_calls=True)))
        return
    with (OUT / '.report_watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(pid=os.getpid(), started_unix=time.time(),
                     plan_sha256=sha(OUT / 'plan.json'), no_API_calls=True,
                     automatic_retry=False, research_completion_claim=False)
        helpers = {str(ROOT / 'src/t029' / name): sha(ROOT / 'src/t029' / name)
                   for name in ('arm_usage.py', 'report.py')}
        state['helper_sha256'] = helpers

        def status(stage, **fields):
            state.update(stage=stage, updated_unix=time.time(), **fields)
            save(OUT / 'report_watch_state.json', state)

        def run(stage, command):
            for path, expected in helpers.items():
                if sha(path) != expected:
                    raise ValueError('Descriptive/report helper changed: ' + path)
            status(stage, command=command)
            with (OUT / 'logs' / (stage + '.log')).open('ab', buffering=0) as log:
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                status(stage, child_pid=child.pid)
                code = child.wait()
            if code:
                raise RuntimeError(stage + ' failed; explicit inspection required, no retry')

        try:
            while True:
                finish = read(OUT / 'finish_watch_state.json')
                if (OUT / 'generation_abort.json').exists() or finish.get('stage') == 'stopped_requires_inspection':
                    raise RuntimeError('Upstream recovery requires inspection')
                if finish.get('stage') == 'CPU_audits_and_packaging_complete':
                    break
                status('waiting_for_independent_final_audits')
                time.sleep(60)
            audit = read(OUT / 'final_audit.json')
            if audit.get('passed') is not True or audit.get('plan_sha256') != state['plan_sha256']:
                raise ValueError('Independent complete recovery audit required')
            run('descriptive_arm_usage', [sys.executable, '-m', 'src.t029.arm_usage'])
            plan = read(OUT / 'plan.json')
            draft = Path(plan['config']['artifact_dir']) / 'report_draft.md'
            run('render_report_draft', [sys.executable, '-m', 'src.t029.report',
                '--metrics', str(OUT / 'metrics.json'), '--output', str(draft)])
            status('draft_and_descriptive_usage_ready', draft_path=str(draft),
                   draft_sha256=sha(draft), arm_usage_sha256=sha(OUT / 'arm_usage.json'),
                   requires_primary_review='Correct draft links to R2; add interrupted-segment costs, all module findings, fact review, limitations; finish final report and publication.')
        except BaseException as exc:
            status('stopped_requires_inspection', error_type=type(exc).__name__, error=str(exc))
            raise


if __name__ == '__main__':
    main()
