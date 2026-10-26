"""Run the independently frozen repair pilot without consuming original outputs."""
import json
import subprocess
import sys
import time

from src.t042_repair.runner import OUT, append


def main():
    stages = [('generation', 'src.t042_repair.runtime', 'run'),
              ('judge_check', 'src.t042_repair.grade', 'check'),
              ('judging', 'src.t042_repair.grade', 'run'),
              ('analysis', 'src.t042_repair.analysis')]
    for name, *args in stages:
        append(OUT / 'workflow_events.jsonl', dict(event='start', stage=name, unix=time.time()))
        result = subprocess.run([sys.executable, '-u', '-m', *args], check=False)
        append(OUT / 'workflow_events.jsonl', dict(event='end', stage=name,
                                                  unix=time.time(), returncode=result.returncode))
        if result.returncode:
            raise SystemExit(result.returncode)
    print(json.dumps(dict(status='generation_judging_analysis_complete')), flush=True)


if __name__ == '__main__':
    main()
