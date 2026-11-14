"""Durable bounded controller; never invents scores or manages foreign jobs."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import time
import fcntl
from pathlib import Path
from .common import ART,OUT,ROOT,PYTHON,load_plan,save,sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true')
    if not parser.parse_args().execute: parser.error('Requires --execute')
    plan,ph=load_plan();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=dict(experiment='T061',plan_sha256=ph,pid=os.getpid(),started_unix=time.time(),status='starting',stages={})
        service=None
        def command(stage,args):
            state['status']=stage;save(OUT/'controller_state.json',state)
            logpath=OUT/'logs'/(stage+'.log');logpath.parent.mkdir(parents=True,exist_ok=True)
            with logpath.open('ab',buffering=0) as log:
                proc=subprocess.Popen([PYTHON,'-u','-m',*args],cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
                state['stages'][stage]=dict(status='running',pid=proc.pid,log=str(logpath),started_unix=time.time())
                save(OUT/'controller_state.json',state)
                try: code=proc.wait(timeout=max(1,plan['deadline_unix']-time.time()))
                except subprocess.TimeoutExpired:
                    proc.terminate();proc.wait(timeout=30);raise
                state['stages'][stage].update(status='complete' if code==0 else 'failed',returncode=code,ended_unix=time.time())
                save(OUT/'controller_state.json',state)
                if code: raise RuntimeError(stage+' exited '+str(code))
        try:
            ready=ART/'services/reader/server_ready.json'
            released=ART/'services/reader/server_released.json'
            attempt=ART/'services/reader/server_attempt.json'
            generated=OUT/'generation_complete.json'
            if not generated.exists():
                if attempt.exists():
                    if released.exists():raise RuntimeError('Prior service released before generation completion; explicit new attempt needed')
                    rec=json.loads(attempt.read_text())
                    from .runtime import same
                    if not same(rec['supervisor_pid'],rec['supervisor_ticks']): raise RuntimeError('Prior owner not alive; reconcile before restart')
                else:
                    logpath=OUT/'logs/service_owner.log';logpath.parent.mkdir(parents=True,exist_ok=True)
                    with logpath.open('ab',buffering=0) as log:
                        service=subprocess.Popen([PYTHON,'-u','-m','src.t061.runtime','serve','--execute'],cwd=ROOT,
                            stdout=log,stderr=log,start_new_session=True)
                state['status']='waiting_for_service';save(OUT/'controller_state.json',state)
                until=min(plan['deadline_unix'],time.time()+plan['startup_seconds'])
                while not ready.exists():
                    if service and service.poll() is not None:raise RuntimeError('Service failed during startup')
                    if time.time()>=until:raise RuntimeError('Service startup deadline')
                    time.sleep(2)
                command('smoke',['src.t061.study','--split','smoke'])
                command('formal',['src.t061.study','--split','formal'])
                save(generated,dict(plan_sha256=ph,unix=time.time()))
                save(OUT/'services/reader/stage_complete.json',dict(plan_sha256=ph,unix=time.time()))
                if service:service.wait(timeout=60)
            key=Path(os.environ.get('T061_JUDGE_KEY_FILE',str(ROOT.parent/'artifacts/secrets/gpt41_key')))
            if key.is_file():
                command('judging',['src.t061.judge','--execute'])
            else:
                state['stages']['judging']=dict(status='pending_credentials',expected_key_file=str(key))
            command('analysis',['src.t061.analyze'])
            summary=json.loads((OUT/'summary.json').read_text())
            state['status']='complete' if summary['complete'] else 'generation_complete_judging_pending'
        except BaseException as exc:
            state.update(status='needs_attention',error_type=type(exc).__name__,error=str(exc))
            save(OUT/'services/reader/stage_abort.json',dict(plan_sha256=ph,unix=time.time(),reason=str(exc)))
            try:
                from .analyze import analyze
                analyze()
            except Exception as close_exc:state['analysis_error']=str(close_exc)
            raise
        finally:
            if service is not None and service.poll() is None:
                service.terminate()
                try: service.wait(timeout=60)
                except subprocess.TimeoutExpired:state['service_cleanup']='owner_still_running_do_not_kill_unverified_children'
            state['finished_unix']=time.time();save(OUT/'controller_state.json',state)


if __name__=='__main__':main()
