"""Finite T045 workflow: real interfaces, complete formal cohort, grading."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t045.common import ART,OUT,rows,save,sha
from src.t045.runner import load_plan

PYTHON='/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
LENS='/home/yzx/doct/artifacts/envs/doclens/bin/python'

def run_workers(arms,split):
    active={};logs=[]
    for arm in arms:
        logpath=ART/'logs'/(split+'_'+arm+'.log')
        log=logpath.open('ab',buffering=0);logs.append(log)
        cmd=[LENS if arm=='B_doclens' else PYTHON,'-u','-m','src.t045.runner','--arm',arm,'--split',split]
        active[arm]=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log)
    try:
        while any(child.poll() is None for child in active.values()):
            # Unknown physical requests and service failures halt the entire wave.
            failed=[arm for arm,child in active.items() if child.poll() not in (None,0)]
            if failed:
                for child in active.values():
                    if child.poll() is None:child.terminate()
                raise RuntimeError('Worker failure: '+','.join(failed)+'; preserve unsettled requests for inspection')
            time.sleep(2)
        if any(c.returncode for c in active.values()):raise RuntimeError('Generation worker failure')
    finally:
        for child in active.values():
            if child.poll() is None:
                child.terminate()
        for child in active.values():
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
        for log in logs:log.close()

def grade(split):
    cmd=[PYTHON,'-u','-m','src.t045.grade','--split',split,'--workers','8']
    with (ART/'logs'/('grade_'+split+'.log')).open('ab',buffering=0) as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=log,check=True)

def main():
    plan,ph,cases=load_plan()
    began=time.time()
    while True:
        try:
            with urllib.request.urlopen(plan['endpoint'].removesuffix('/v1')+'/health',timeout=2) as response:
                if response.status==200:break
        except Exception:pass
        if time.time()-began>1200:raise RuntimeError('Model did not become ready within20minutes')
        time.sleep(5)
    save(OUT/'workflow_started.json',dict(plan_sha256=ph,unix=time.time()))
    interface_ids={c['sample_id'] for c in cases if c['split']=='interface'}
    run_workers(plan['arms'],'interface')
    eligibility={};formal_arms=[]
    for arm in plan['arms']:
        outputs=[r for r in rows(OUT/'arms'/arm/'results.jsonl') if r['split']=='interface']
        if {r['sample_id'] for r in outputs}!=interface_ids:raise RuntimeError('Incomplete interface wave')
        complete=sum(r['execution_status']=='success' for r in outputs)
        # An interface is an execution check, never an accuracy gate.
        passed=complete>=1 and all(r.get('unknown_usage_calls',0)==0 for r in outputs)
        eligibility[arm]=dict(interface_complete_answers=complete,interface_cases=len(outputs),passed=passed)
        if passed:formal_arms.append(arm)
        elif arm!='D_docpilot':raise RuntimeError('Core method interface failed: '+arm)
    save(OUT/'eligibility.json',dict(plan_sha256=ph,formal_arms=formal_arms,
        interface_arms=plan['arms'],methods=eligibility,selection_based_on_accuracy=False))
    grade('interface')
    run_workers(formal_arms,'formal')
    # Release model memory before API-only judging.
    (ART/'STOP_SERVER').touch()
    grade('formal')
    subprocess.run([PYTHON,'-m','src.t045.analysis','--split','all'],cwd=ROOT,check=True)
    save(OUT/'workflow_complete.json',dict(plan_sha256=ph,unix=time.time(),formal_arms=formal_arms,
        results=sum(len(rows(OUT/'arms'/a/'results.jsonl')) for a in plan['arms'])))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save(OUT/'workflow_abort.json',dict(unix=time.time(),error_type=type(exc).__name__,error=str(exc),automatic_retry=False))
        (ART/'STOP_SERVER').touch()
        raise
