"""Finite owner, smoke before formal, standing evaluation and explicit release."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time

from .common import ART, OUT, PLAN, PYTHON, ROOT, load_plan, save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        raise SystemExit('--execute is required')
    plan,ph=load_plan()
    lock=(OUT/'.workflow.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(experiment='T062',plan_sha256=ph,pid=os.getpid(),started_unix=time.time(),status='running',stages=[])
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    def command(name,args):
        record=dict(name=name,command=args,started_unix=time.time())
        state['stages'].append(record);save(OUT/'workflow_state.json',state)
        with (logs/(name+'.log')).open('ab',buffering=0) as log:
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            record['pid']=child.pid;save(OUT/'workflow_state.json',state)
            remaining=(plan['judge_deadline_unix'] if name in ('judge','analysis') else plan['deadline_unix'])-time.time()
            try:
                code=child.wait(timeout=max(1,remaining))
            except subprocess.TimeoutExpired:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                raise RuntimeError('Finite stage deadline reached: '+name)
        record.update(exit_code=code,finished_unix=time.time());save(OUT/'workflow_state.json',state)
        if code:
            raise RuntimeError('Stage failed: '+name)
    owner=None
    try:
        with (logs/'owner.log').open('ab',buffering=0) as log:
            owner=subprocess.Popen([PYTHON,'-u','-m','src.t062.runtime','serve','--execute'],cwd=ROOT,env=env,
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        state['owner_pid']=owner.pid;save(OUT/'workflow_state.json',state)
        ready=ART/'services/reader/server_ready.json'
        begun=time.time()
        while not ready.exists():
            if owner.poll() is not None:
                raise RuntimeError('Model owner exited before readiness')
            if time.time()-begun>plan['startup_seconds'] or time.time()>=plan['deadline_unix']:
                raise RuntimeError('Model startup deadline reached')
            time.sleep(2)
        save(OUT/'services/reader/bound.json',dict(plan_sha256=ph,unix=time.time()))
        command('smoke',[PYTHON,'-u','-m','src.t062.study','--split','smoke','--execute'])
        command('formal',[PYTHON,'-u','-m','src.t062.study','--split','formal','--execute'])
        save(OUT/'services/reader/stage_complete.json',dict(plan_sha256=ph,unix=time.time()))
        owner.wait(timeout=90)
        release=json.loads((ART/'services/reader/server_released.json').read_text())
        if owner.returncode != 0 or release.get('plan_sha256') != ph or release.get('released') is not True:
            raise RuntimeError('Model owner release was not verified')
        command('judge',[PYTHON,'-u','-m','src.t062.judge','--execute'])
        command('analysis',[PYTHON,'-u','-m','src.t062.analyze'])
        summary=json.loads((OUT/'summary.json').read_text())
        state['status']='complete' if summary['status']=='COMPLETE' else 'needs_attention'
    except Exception as exc:
        state.update(status='needs_attention',error=dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if owner is not None and owner.poll() is None:
            save(OUT/'services/reader/stage_abort.json',dict(plan_sha256=ph,unix=time.time()))
            try:owner.wait(timeout=90)
            except subprocess.TimeoutExpired:
                # Owner's SIGTERM handler terminates only its verified descendants.
                owner.terminate();owner.wait(timeout=90)
        state.update(finished_unix=time.time(),owner_exit_code=owner.returncode if owner is not None else None)
        release_path=ART/'services/reader/server_released.json'
        release=json.loads(release_path.read_text()) if release_path.exists() else {}
        state['release_verified']=release.get('plan_sha256')==ph and release.get('released') is True
        if not state['release_verified'] and state['status']=='complete':state['status']='needs_attention'
        save(OUT/'workflow_state.json',state)
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
