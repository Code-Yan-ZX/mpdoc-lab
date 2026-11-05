"""Watch fixed generation, incrementally judge, and write the complete report."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.t053.common import OUT, rows, save, sha
from src.t053.judge import grade_available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    plan = json.loads((OUT / 'plan.json').read_text())
    ph = sha(OUT / 'plan.json')
    while True:
        if time.time() >= plan['deadline_unix']:
            save(OUT / 'finish_unresolved.json', dict(plan_sha256=ph, reason='deadline', unix=time.time()))
            raise RuntimeError('Deadline passed before all labels settled')
        # Each pass holds the exclusive judge lock; received replies replay on restart.
        try:
            totals = sum(len(rows(OUT / 'arms' / arm / 'results.jsonl')) for arm in plan['arms'])
            if totals:
                grade_available('formal', min_interval=2)
        except ValueError as exc:
            if str(exc).startswith('Incomplete JSONL:'):
                time.sleep(1)
                continue
            raise
        if (OUT / 'generation_finished.json').exists():
            marker = json.loads((OUT / 'generation_finished.json').read_text())
            if marker['plan_sha256'] != ph:
                raise RuntimeError('Foreign generation-completion marker')
            from src.t053.analysis import analyze
            analyze()
            print(json.dumps(dict(status='complete', n=1091)), flush=True)
            break
        if not args.watch:
            break
        if (OUT / 'supervisor_stopped.json').exists():
            save(OUT / 'finish_unresolved.json', dict(plan_sha256=ph, reason='generation_supervisor_stopped',
                 settled_labels=len(rows(OUT / 'judgments.jsonl')), unix=time.time()))
            raise RuntimeError('Generation supervisor stopped; full cohort remains incomplete')
        time.sleep(30)


if __name__ == '__main__':
    main()
