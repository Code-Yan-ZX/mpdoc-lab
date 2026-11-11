#!/usr/bin/env python3
"""Bounded T059 owner: startup, gated interface, formal, release, grading, analysis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research/results/T059'
ART=Path('/home/yzx/doct/artifacts/T059')
PY='/home/yzx/doct/artifacts/T057/venv/bin/python'
PLAN=OUT/'plan.json'
STATE=OUT/'controller_state.json'
LOGS=OUT/'logs'


def save(d):
    tmp=STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    os.replace(tmp,STATE)


def run_command(name, cmd, deadline, state):
    remaining=deadline-time.time()
    if remaining <= 0: raise RuntimeError(name+' deadline reached before launch')
    state.update(stage=name,stage_started_unix=time.time(),command=cmd); save(state)
    with (LOGS/(name+'.log')).open('ab',buffering=0) as log:
        p=subprocess.run(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                         timeout=remaining,check=False)
    state.setdefault('completed_commands',[]).append(dict(stage=name,exit_code=p.returncode,finished_unix=time.time()))
    save(state)
    if p.returncode: raise RuntimeError(name+' exited '+str(p.returncode))


def main():
    if STATE.exists(): raise RuntimeError('Controller has already started; inspect before any restart')
    plan=json.loads(PLAN.read_text()); ph=hashlib.sha256(PLAN.read_bytes()).hexdigest()
    if plan['experiment']!='T059': raise ValueError('Foreign plan')
    for path, expected in plan['manifest'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected: raise ValueError('Frozen file changed '+path)
    LOGS.mkdir(parents=True,exist_ok=True); (ART/'services/reader').mkdir(parents=True,exist_ok=True)
    state=dict(experiment='T059',plan_sha256=ph,controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               started_unix=time.time(),controller_pid=os.getpid(),stage='starting',completed_commands=[])
    save(state)
    owner=None; error=None
    try:
        command=[PY,'-m','src.t059.runtime','--plan',str(PLAN),'serve','--execute']
        with (LOGS/'service_owner.log').open('ab',buffering=0) as log:
            owner=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=True)
        state.update(stage='service_starting',owner_pid=owner.pid,service_started_unix=time.time());save(state)
        ready=ART/'services/reader/server_ready.json'
        while not ready.exists():
            if owner.poll() is not None: raise RuntimeError('Model owner exited before ready: '+str(owner.returncode))
            if time.time()>=min(plan['deadline_unix'],state['service_started_unix']+plan['service']['startup_seconds']+600):
                raise RuntimeError('Model service startup deadline reached')
            time.sleep(5)
        receipt=json.loads(ready.read_text())
        if receipt['plan_sha256']!=ph: raise RuntimeError('Ready receipt has foreign plan')
        state.update(stage='service_ready',service_ready_unix=time.time());save(state)
        base=[PY,'scripts/t059_study.py','run','--plan',str(PLAN),'--out',str(OUT),'--art',str(ART)]
        run_command('interface',base+['--split','interface'],plan['deadline_unix'],state)
        run_command('interface_gate',[PY,'scripts/t059_gate.py','--execute'],plan['deadline_unix'],state)
        run_command('formal',base+['--split','formal'],plan['deadline_unix'],state)
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        state.update(stage='generation_stopped',error=error);save(state)
    finally:
        if owner is not None:
            stop=ART/'services/reader/STOP_SERVER';stop.touch(exist_ok=True)
            state.update(owner_stop_requested_unix=time.time());save(state)
            try: owner.wait(timeout=180)
            except subprocess.TimeoutExpired:
                state.update(owner_release_wait_timeout=True);save(state)
            state.update(owner_exit_code=owner.poll(),owner_stopped_unix=time.time());save(state)
    if error is not None: return 1
    released=ART/'services/reader/server_released.json'
    release = json.loads(released.read_text()) if released.is_file() else {}
    if (owner is None or owner.poll() is None or release.get('released') is not True
            or release.get('plan_sha256') != ph):
        state.update(stage='release_unconfirmed',error={'message':'Owned server release not confirmed'});save(state);return 1
    try:
        run_command('judge',[PY,'-m','src.t059.judge','--plan',str(PLAN),'--reference',
                             str(ROOT/'research/results/T057/judgments.jsonl'),'grade','--execute'],plan['judge_deadline_unix'],state)
        run_command('analyze',[PY,'-m','src.t059.analyze'],plan['judge_deadline_unix'],state)
        state.update(stage='complete',finished_unix=time.time());save(state);return 0
    except BaseException as exc:
        state.update(stage='closeout_stopped',error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));save(state);return 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute: raise SystemExit('Controller requires --execute')
    raise SystemExit(main())
