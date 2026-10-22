"""Run the unchanged full cohort afresh after the interrupted parent segment.

Only output paths and the owned-runtime entry point differ from drive.py.
Both independent real-input smoke gates must pass before the full continuation.
"""
import argparse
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


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true'); args = parser.parse_args()
    plan = json.loads((OUT/'plan.json').read_text()); ph = digest(OUT/'plan.json'); fh = digest(OUT/'freeze.json')
    if not args.run:
        print(json.dumps(dict(plan_sha256=ph,expected_jobs=plan['expected_jobs'],smoke_ids=plan['smoke_ids']))); return
    gate = json.loads((OUT/'preflight_runner_audit.json').read_text())
    if not (gate.get('passed') is True and gate.get('plan_sha256')==ph and gate.get('freeze_sha256')==fh):
        raise RuntimeError('Independent recovery preflight must bind the current plan and freeze')
    logs = OUT/'logs'; logs.mkdir(exist_ok=True)
    state = dict(plan_sha256=ph,freeze_sha256=fh,driver_pid=os.getpid(),started_unix=time.time(),
                 recovery_parent=str(ROOT/'research/results/T029'),parent_generation_reuse=False)
    def status(stage,**extra):
        state.update(stage=stage,updated_unix=time.time(),**extra); save(OUT/'driver_state.json',state)
    def invoke(stage,options):
        command = [sys.executable,'-m','src.t029.runner','--output',str(OUT),'--run','--workers','4',*options]
        status(stage,command=command)
        with (logs/(stage+'.log')).open('ab') as output:
            child = subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            status(stage,child_pid=child.pid); code = child.wait()
        if code: raise RuntimeError(f'{stage} exited{code}; inspect the durable ledger before resuming')
    try:
        invoke('smoke',['--sample-ids',*plan['smoke_ids'],'--replica','1'])
        status('waiting_for_smoke_audits',smoke_completed_unix=time.time())
        deadline = time.monotonic()+1800
        while True:
            passed = True
            for name in ('smoke_wire_audit.json','smoke_actual_audit.json'):
                path = OUT/name
                if not path.exists(): passed=False; break
                proof = json.loads(path.read_text())
                if proof.get('passed') is not True: raise RuntimeError('Smoke audit failed: '+name)
                if proof.get('plan_sha256')!=ph or proof.get('freeze_sha256')!=fh:
                    raise RuntimeError('Smoke audit identity differs: '+name)
            if passed: break
            if time.monotonic()>deadline: raise RuntimeError('Smoke audit deadline reached')
            time.sleep(3)
        invoke('main',[])
        sentinel = json.loads((OUT/'generation_complete.json').read_text())
        if sentinel.get('completed') is not True or sentinel.get('plan_sha256')!=ph:
            raise RuntimeError('Whole-plan completion sentinel missing')
        status('generation_complete',completed_unix=time.time())
        print(json.dumps(dict(generation_complete=True,expected_jobs=plan['expected_jobs'])),flush=True)
    except BaseException as exc:
        status('failed',error=repr(exc))
        subprocess.run([sys.executable,'-m','src.t029.recovery_runtime','stop'],cwd=ROOT,check=False)
        raise


if __name__ == '__main__': main()
