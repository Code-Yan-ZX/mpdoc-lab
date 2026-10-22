"""Run the frozen smoke, wait for independent input audits, then resume all jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from src.t029.runner import save

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T029'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');args=p.parse_args()
    plan=json.loads((OUT/'plan.json').read_text());ph=digest(OUT/'plan.json');fh=digest(OUT/'freeze.json')
    if not args.run:
        print(json.dumps(dict(plan_sha256=ph,expected_jobs=plan['expected_jobs'],smoke_ids=plan['smoke_ids'])));return
    preflight=json.loads((OUT/'preflight_runner_audit.json').read_text())
    if not preflight.get('passed') or preflight.get('plan_sha256')!=ph or preflight.get('freeze_sha256')!=fh:
        raise RuntimeError('Independent preflight must bind the current plan and freeze')
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    state={'plan_sha256':ph,'freeze_sha256':fh,'driver_pid':__import__('os').getpid(),'started_unix':time.time()}
    def status(stage,**extra):
        state.update(stage=stage,updated_unix=time.time(),**extra);save(OUT/'driver_state.json',state)
    def invoke(stage,options):
        command=[sys.executable,'-m','src.t029.runner','--run','--workers','4',*options]
        status(stage,command=command)
        with (logs/(stage+'.log')).open('ab') as handle:
            child=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
            status(stage,child_pid=child.pid)
            code=child.wait()
        if code:raise RuntimeError(f'{stage} exited{code}; inspect its durable ledger before any resume')
    try:
        invoke('smoke',['--sample-ids',*plan['smoke_ids'],'--replica','1'])
        status('waiting_for_smoke_audits',smoke_completed_unix=time.time())
        deadline=time.monotonic()+1800
        while True:
            names=['smoke_wire_audit.json','smoke_actual_audit.json'];passed=True
            for name in names:
                path=OUT/name
                if not path.exists():passed=False;break
                proof=json.loads(path.read_text())
                if proof.get('passed') is not True:raise RuntimeError('Smoke audit did not pass: '+name)
                if proof.get('plan_sha256')!=ph or proof.get('freeze_sha256')!=fh:
                    raise RuntimeError('Smoke audit identity differs: '+name)
            if passed:break
            if time.monotonic()>deadline:raise RuntimeError('Smoke audit deadline reached; release owned services')
            time.sleep(3)
        invoke('main',[])
        complete=json.loads((OUT/'generation_complete.json').read_text())
        if complete.get('completed') is not True or complete.get('plan_sha256')!=ph:
            raise RuntimeError('Whole-plan completion sentinel missing')
        status('generation_complete',completed_unix=time.time())
        print(json.dumps({'generation_complete':True,'expected_jobs':plan['expected_jobs']}),flush=True)
    except BaseException as exc:
        status('failed',error=repr(exc))
        subprocess.run([sys.executable,'-m','src.t029.runtime','stop'],cwd=ROOT,check=False)
        raise


if __name__=='__main__':main()
