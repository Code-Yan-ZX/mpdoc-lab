"""Wait for the owned T051 workflow, then run a read-only posthoc comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/results/T051'
ART = Path('/home/yzx/doct/artifacts/T051')
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--plan-sha256', required=True)
    args = p.parse_args()
    if not args.execute: p.error('Requires --execute')
    plan = json.loads((OUT / 'plan.json').read_text())
    if sha(OUT / 'plan.json') != args.plan_sha256: raise ValueError('Plan changed')
    launch = json.loads((OUT / 'workflow_launch.json').read_text())
    proc = Path('/proc') / str(launch['pid'])
    text = (proc / 'stat').read_text(); ticks = text[text.rfind(')')+2:].split()[19]
    comparer = ROOT / 'scripts/t051_compare_doclens.py'; comparer_sha = sha(comparer)
    while time.time() < plan['deadline_unix']:
        if (OUT / 'workflow_complete.json').exists():
            if sha(OUT / 'plan.json') != args.plan_sha256 or sha(comparer) != comparer_sha:
                raise ValueError('Plan or comparison source changed')
            with (ART / 'logs/posthoc_doclens.log').open('ab', buffering=0) as log:
                subprocess.run([PYTHON, '-u', str(comparer), '--plan-sha256', args.plan_sha256],
                    cwd=ROOT, stdout=log, stderr=log, check=True, timeout=3600)
            return
        if (OUT / 'workflow_abort.json').exists():
            raise RuntimeError('Workflow aborted; no partial comparison')
        try:
            text = (proc / 'stat').read_text(); fields = text[text.rfind(')')+2:].split()
            if fields[19] != ticks or fields[0] == 'Z': raise RuntimeError('Workflow ended without completion')
        except FileNotFoundError:
            raise RuntimeError('Workflow ended without completion')
        time.sleep(min(30, max(0, plan['deadline_unix'] - time.time())))
    raise TimeoutError('T051 deadline elapsed; no partial comparison')


if __name__ == '__main__': main()
