"""Finite read-only watcher: audit a fully completed T049, never call an API."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/results/T049'
ART = Path('/home/yzx/doct/artifacts/T049')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    if not args.execute:
        parser.error('Requires --execute')
    plan = json.loads((OUT / 'plan.json').read_text())
    if sha(OUT / 'plan.json') != args.plan_sha256:
        raise ValueError('Plan identity differs')
    launch = json.loads((OUT / 'workflow_launch.json').read_text())
    pid = launch['pid']
    proc = Path('/proc') / str(pid)
    start_stat = (proc / 'stat').read_text()
    start_ticks = start_stat[start_stat.rfind(')') + 2:].split()[19]
    audit = ROOT / 'scripts/t049_final_audit.py'
    audit_sha = sha(audit)
    log = ART / 'logs/final_audit.log'
    while time.time() < plan['deadline_unix']:
        if (OUT / 'grading_complete.json').exists():
            if sha(OUT / 'plan.json') != args.plan_sha256 or sha(audit) != audit_sha:
                raise ValueError('Frozen plan or auditor changed')
            with log.open('ab', buffering=0) as stream:
                subprocess.run([PYTHON, '-u', str(audit), '--plan-sha256', args.plan_sha256],
                               cwd=ROOT, stdout=stream, stderr=stream, check=True,
                               timeout=max(1, plan['deadline_unix'] - time.time()))
            return
        try:
            stat = (proc / 'stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            if fields[19] != start_ticks or fields[0] == 'Z':
                raise RuntimeError('Grading process exited without complete receipt')
        except FileNotFoundError:
            raise RuntimeError('Grading process exited without complete receipt')
        time.sleep(min(30, max(0, plan['deadline_unix'] - time.time())))
    raise TimeoutError('Grading deadline passed without complete receipt')


if __name__ == '__main__':
    main()
