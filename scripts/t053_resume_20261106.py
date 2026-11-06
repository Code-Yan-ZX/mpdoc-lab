"""Finite, explicit controller for the user's restarted full T053 comparison."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053 import runner as original
from src.t053.common import save,sha
from src.t053.runtime import process_start_ticks
from src.t053_resume.state import CONTROL,SERVICE_ART,load_recovery,read,verify_service
from scripts.t053_workflow import install_shutdown_handlers,terminate_owned

PYTHON='/home/yzx/doct/artifacts/envs/mpdoc/bin/python'


def alive(pid):
    path=Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().rsplit(')',1)[1].split()[0]!='Z'


def spawn(module,name):
    with (SERVICE_ART/'logs'/name).open('ab',buffering=0) as log:
        return subprocess.Popen([PYTHON,'-m',module],cwd=ROOT,stdout=log,stderr=log,start_new_session=True)


def stop_service(context):
    (SERVICE_ART/'STOP_SERVER').write_text('Finite user-restart controller cleanup\n')
    pid=context['receipt']['service_identity']['pid']
    owner=context['receipt']['service_owner_pid']
    until=time.monotonic()+85
    while (alive(pid) or alive(owner)) and time.monotonic()<until:
        time.sleep(1)
    if alive(pid):
        identity=context['receipt']['service_identity']
        if process_start_ticks(pid)!=identity['proc_start_ticks'] or os.getpgid(pid)!=pid:
            raise RuntimeError('Cannot signal changed model identity')
        os.killpg(pid,signal.SIGTERM)
        until=time.monotonic()+20
        while alive(pid) and time.monotonic()<until:time.sleep(1)
        if alive(pid):os.killpg(pid,signal.SIGKILL)


def workflow():
    with (CONTROL/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (CONTROL/'launch.json').exists():raise RuntimeError('Restart already attempted; no implicit reattempt')
        plan,ph=original.load_plan();context=load_recovery(plan,ph)
        verify_service(context)
        generation=grading=None
        save(CONTROL/'launch.json',dict(pid=os.getpid(),unix=time.time(),parent_plan_sha256=ph,
             recovery_sha256=context['recovery_sha256'],deadline_unix=plan['deadline_unix']))
        try:
            save(CONTROL/'workflow_started.json',dict(plan_sha256=context['deployment_plan_sha256'],
                 parent_plan_sha256=ph,unix=time.time(),service_identity=context['receipt']['service_identity']))
            generation=spawn('src.t053_resume.runner','full_generation.log')
            grading=spawn('src.t053_resume.finish','standing.log')
            save(CONTROL/'full_launch.json',dict(parent_plan_sha256=ph,recovery_sha256=context['recovery_sha256'],
                unix=time.time(),generation_pid=generation.pid,grading_pid=grading.pid,
                service_owner_pid=context['receipt']['service_owner_pid'],
                service_identity=context['receipt']['service_identity'],expected_logical_results=2182,
                deadline_unix=plan['deadline_unix']))
            while generation.poll() is None:
                if time.time()>=plan['deadline_unix']:raise RuntimeError('Original deadline reached')
                verify_service(context)
                time.sleep(5)
            if generation.returncode:raise RuntimeError('Restart reader stopped; preserve incomplete cohort')
            save(CONTROL/'generation_complete.json',dict(plan_sha256=context['deployment_plan_sha256'],
                 parent_plan_sha256=ph,unix=time.time()))
            stop_service(context)
            if grading.wait(timeout=max(1,plan['deadline_unix']-time.time())):
                raise RuntimeError('Standing scoring/report stage stopped')
            save(CONTROL/'complete.json',dict(parent_plan_sha256=ph,unix=time.time(),n=1091,
                 recovery_sha256=context['recovery_sha256'],all_results_and_labels_complete=True))
        except BaseException as exc:
            save(CONTROL/'stopped.json',dict(parent_plan_sha256=ph,unix=time.time(),
                 error_type=type(exc).__name__,error=str(exc)))
            raise
        finally:
            terminate_owned(generation)
            stop_service(context)
            # Every judge request is journaled; interruption never changes an
            # unknown label into a zero or an automatic free replay.
            terminate_owned(grading,grace_seconds=30,kill_seconds=5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:parser.error('Requires --execute; --help does not launch')
    install_shutdown_handlers();workflow()


if __name__=='__main__':main()
