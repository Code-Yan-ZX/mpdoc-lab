#!/usr/bin/env python3
"""Test only freshly created CPU sessions, never existing GPU/model owners."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path('/home/yzx/doct/mpdoc-lab')
OUT=Path(__file__).resolve().parent

PROGRAM=r'''
import json, os, pathlib, signal, sys, time
ready=pathlib.Path(sys.argv[1]); separate=sys.argv[2]=='separate'
child=os.fork()
if child==0:
    if separate:
        os.setpgid(0,0)
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    fields=pathlib.Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    ready.write_text(json.dumps(dict(pid=os.getpid(),pgrp=os.getpgrp(),session=os.getsid(0),ticks=int(fields[19]))))
    while True:
        time.sleep(1)
else:
    stop=time.monotonic()+5
    while not ready.exists() and time.monotonic()<stop:
        time.sleep(.01)
    time.sleep(.2)
    os._exit(0)
'''


def main():
    sys.path.insert(0,str(ROOT))
    from src.t063 import workflow as w
    from src.t063.common import sha
    checks=[]
    def check(name,passed,**detail):
        checks.append(dict(name=name,passed=bool(passed),**detail))
        if not passed:
            raise AssertionError(name)
    # Adopt test grandchildren so the test reaps them, leaving no zombies.
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(36,1,0,0,0)!=0:  # Linux PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(),'Cannot enable test-local child subreaper')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    outsider=subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(60)'],
                              env=env,start_new_session=True)
    outsider_ticks=w.process_start_ticks(outsider.pid)
    executions=[]
    try:
        with tempfile.TemporaryDirectory(prefix='cpu_owner_',dir=OUT) as temp:
            for mode in ('same_group','separate'):
                ready=Path(temp)/(mode+'.json')
                leader=subprocess.Popen([sys.executable,'-B','-c',PROGRAM,str(ready),mode],
                                        env=env,start_new_session=True)
                ticks=w.process_start_ticks(leader.pid)
                child=None
                try:
                    deadline=time.monotonic()+5
                    while not ready.exists() and time.monotonic()<deadline:
                        time.sleep(.02)
                    if not ready.exists():
                        raise RuntimeError('Synthetic child did not become ready')
                    child=json.loads(ready.read_text())
                    leader.wait(timeout=5)
                    check(mode+'_leader_exited_before_release',leader.returncode==0)
                    members=w.owned_session(leader.pid,ticks)
                    check(mode+'_missed_child_found_after_leader_exit',
                          child['pid'] in members and child['session']==leader.pid,
                          leader_pid=leader.pid,child_pid=child['pid'],
                          child_pgrp=child['pgrp'],child_session=child['session'])
                    check(mode+'_process_group_identity',
                          child['pgrp']==(child['pid'] if mode=='separate' else leader.pid))
                    begun=time.monotonic()
                    remaining=w.stop_owned(leader.pid,ticks)
                    elapsed=time.monotonic()-begun
                    check(mode+'_term_ignoring_child_released',not remaining
                          and not w.process_alive(child['pid'],child['ticks']),
                          release_seconds=elapsed,remaining=remaining)
                    check(mode+'_unrelated_owned_test_session_untouched',
                          w.process_alive(outsider.pid,outsider_ticks))
                    waited,status=os.waitpid(child['pid'],0)
                    check(mode+'_child_killed_and_reaped',waited==child['pid']
                          and os.WIFSIGNALED(status) and os.WTERMSIG(status)==signal.SIGKILL,
                          termination_signal=os.WTERMSIG(status))
                    executions.append(dict(mode=mode,leader_pid=leader.pid,
                        leader_start_ticks=ticks,child=child,release_seconds=elapsed))
                finally:
                    if child and w.process_alive(child['pid'],child['ticks']):
                        os.kill(child['pid'],signal.SIGKILL)
                    if leader.poll() is None:
                        leader.kill(); leader.wait(timeout=5)
                    if child:
                        try:
                            os.waitpid(child['pid'],os.WNOHANG)
                        except ChildProcessError:
                            pass
    finally:
        if w.process_alive(outsider.pid,outsider_ticks):
            outsider.terminate()
        outsider.wait(timeout=5)
    result=dict(schema=1,experiment='T063',type='independent_owned_session_cpu_audit',
        passed=all(c['passed'] for c in checks),checks=checks,executions=executions,
        workflow_sha256=sha(ROOT/'src/t063/workflow.py'),script_sha256=sha(__file__),
        scope='Only newly spawned synthetic CPU processes under two fresh sessions and one unrelated synthetic session. Tested fast-exited leader, ignored TERM, separate same-session process group, KILL/reaping, unrelated session preservation.',
        model_requests=0,gpu_actions=0,api_requests=0,
        limitations=['Does not execute a real vLLM/GPU worker; deliberately detached descendants creating a different session need the separately observed PID-tree audit.'])
    path=OUT/'owner_cpu_audit.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'path':str(path),'checks':len(checks),'passed':result['passed'],
                      'model_requests':0,'gpu_actions':0}))


if __name__=='__main__':
    main()
