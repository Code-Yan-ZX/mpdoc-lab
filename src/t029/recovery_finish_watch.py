"""Run final CPU statistics/audits and lossless packaging after T029_r2 finishes.

No generation, judging, git publication, or final research-completion claim is
performed here. Any failed stage stops for the primary agent's inspection.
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

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T029_r2'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    try:return json.loads(Path(path).read_text())
    except(FileNotFoundError,json.JSONDecodeError):return {}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print(json.dumps(dict(run_enabled=False,API_calls=False)));return
    with (OUT/'.finish_watch.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=dict(pid=os.getpid(),started_unix=time.time(),plan_sha256=sha(OUT/'plan.json'),no_API_calls=True,
                   research_completion='Final interpretation, fixed facts, final report and publication remain the primary agent responsibility.')
        files=['independent_statistics.py','recovery_final_audit.py','archive.py']
        helpers={str(ROOT/'src/t029'/name):sha(ROOT/'src/t029'/name)for name in files}
        state['helper_sha256']=helpers
        def status(stage,**extra):
            state.update(stage=stage,updated_unix=time.time(),**extra);save(OUT/'finish_watch_state.json',state)
        def run(stage,command):
            for source,expected in helpers.items():
                if sha(source)!=expected:raise ValueError('CPU helper changed before final execution: '+source)
            status(stage,command=command)
            with (OUT/'logs'/f'{stage}.log').open('ab',buffering=0)as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                status(stage,child_pid=child.pid);code=child.wait()
            if code:raise RuntimeError(f'{stage} exited{code}; no automatic retry')
        try:
            while True:
                if (OUT/'generation_abort.json').exists():raise RuntimeError('Recovery generation aborted')
                grading=read(OUT/'grading_driver_state.json');cache=read(OUT/'cache_watch_state.json')
                if grading.get('stage')=='stopped_requires_inspection' or cache.get('stage')=='stopped_requires_inspection':
                    raise RuntimeError('Upstream grading/cache stage requires inspection')
                metrics=read(OUT/'metrics.json')
                ready=(grading.get('stage')=='complete' and cache.get('stage')=='complete'
                       and all(metrics.get(k)==31831 for k in ('generated_jobs','scored_jobs','resolved_scores'))
                       and all(read(OUT/f'runtime_completion_gpu{g}.json').get('live')is False for g in(1,2)))
                if ready:break
                status('waiting_for_complete_inputs');time.sleep(60)
            run('independent_statistics',[sys.executable,'-m','src.t029.independent_statistics',
                '--plan',str(OUT/'plan.json'),'--metrics',str(OUT/'metrics.json'),
                '--scores',str(OUT/'judgments.jsonl'),'--output',str(OUT/'independent_statistics.json')])
            run('independent_final_audit',[sys.executable,'-m','src.t029.recovery_final_audit'])
            proof=read(OUT/'final_audit.json')
            if proof.get('passed')is not True or proof.get('plan_sha256')!=state['plan_sha256']:
                raise ValueError('Terminal audit did not bind complete recovery results')
            run('archive_final',[sys.executable,'-m','src.t029.archive','archive','--output',str(OUT)])
            status('CPU_audits_and_packaging_complete',completed_unix=time.time())
        except BaseException as exc:
            status('stopped_requires_inspection',error_type=type(exc).__name__,error=str(exc));raise


if __name__=='__main__':main()
