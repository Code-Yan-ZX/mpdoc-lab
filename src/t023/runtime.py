"""Own only T023 GPU2/8048, with a cumulative three-hour hard limit."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from src.t018.runtime import proc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T023'
RECORD = OUT/'server.json'
LIMIT = 3*60*60


def save(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def history():
    path = OUT/'server_sessions.jsonl'
    return [json.loads(v) for v in path.read_text().splitlines() if v.strip()] if path.exists() else []


def live(record):
    return bool(record and proc(record.get('wrapper_pid',-1)) == record.get('wrapper_identity')
                and proc(record.get('pid',-1)) is not None)


def stop():
    if not RECORD.exists():
        return {'state':'absent'}
    record = json.loads(RECORD.read_text())
    identity = proc(record['wrapper_pid'])
    if identity is None:
        # Refuse to kill an orphan directly: only the unreaped parent wrapper
        # owns its process group throughout graceful and forced cleanup.
        if proc(record['pid']) is not None:
            raise RuntimeError('Runtime wrapper absent but child alive; inspect ownership')
        return {'state':record.get('state'),'live':False}
    if identity != record['wrapper_identity']:
        raise RuntimeError('Wrapper PID identity changed; refuse signal')
    os.kill(record['wrapper_pid'],signal.SIGTERM)
    return {'state':'stop_requested','wrapper_pid':record['wrapper_pid']}


def completed_plan():
    path = OUT/'cohort.jsonl'
    if not path.exists():
        return False
    try:
        jobs = {json.loads(v)['sample_id'] for v in path.read_text().splitlines() if v.strip()}
        for arm in ['local','official']:
            results = OUT/'arms'/arm/'results.jsonl'
            if not results.exists():
                return False
            done = {json.loads(v)['sample_id'] for v in results.read_text().splitlines() if v.strip()}
            if not jobs <= done:
                return False
        return bool(jobs)
    except (ValueError,KeyError):
        return False


def serve():
    OUT.mkdir(parents=True,exist_ok=True)
    if RECORD.exists():
        prior = json.loads(RECORD.read_text())
        if live(prior):
            raise RuntimeError('Prior T023 runtime still alive')
        if proc(prior.get('pid',-1)) is not None and proc(prior.get('pid',-1)) == {
            key:prior[key] for key in ('start_ticks','pgid','command')}:
            raise RuntimeError('Prior owned child alive without wrapper; inspect before launch')
    used = sum(v['occupied_seconds'] for v in history())
    remaining = LIMIT-used
    if remaining<=0:
        raise RuntimeError('Cumulative three-hour GPU limit exhausted')
    state = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    gpu = next([int(v.strip()) for v in line.split(',')] for line in state.splitlines() if int(line.split(',')[0])==2)
    if gpu[1]>=1000 or gpu[2]>=5:
        raise RuntimeError('GPU2 is occupied; no other process will be touched')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',8048))
    original = json.loads((ROOT/'research/results/T021/server.json').read_text())
    command = list(original['command'])
    port_index = command.index('--port')+1
    if command[port_index] != '8044':
        raise ValueError('Unexpected T021 source server command')
    command[port_index] = '8048'
    if command[command.index('--max-model-len')+1] != '131072':
        raise ValueError('T021 server context changed')
    environment = os.environ.copy()
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):
        environment.pop(key,None)
    environment.update(CUDA_VISIBLE_DEVICES='2',VLLM_USE_FLASHINFER_SAMPLER='0')
    requested=[]
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda signum,frame:requested.append(signum))
    started=time.time()
    child=None
    reason='server_exit'
    with (OUT/'server.log').open('a') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    identity=proc(child.pid)
    if not identity or identity['command']!=command or identity['pgid']!=child.pid:
        # Direct child still belongs to this wrapper; clean it even if it failed
        # before its /proc identity could be recorded.
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=30)
        raise RuntimeError('Launched service identity unavailable')
    record=dict(pid=child.pid,**identity,wrapper_pid=os.getpid(),wrapper_identity=proc(os.getpid()),
                gpu=2,port=8048,launched_unix=started,gpu_before=state,state='running',
                remaining_seconds_at_launch=remaining,context=131072,max_tokens=16384,native_thinking=False,
                command_source='research/results/T021/server.json; only port argument changed')
    save(RECORD,record)
    print(json.dumps(record),flush=True)
    try:
        while child.poll() is None:
            if requested:
                reason='requested_stop';break
            if time.time()-started >= remaining:
                reason='three_hour_cumulative_limit';break
            if completed_plan():
                reason='all_frozen_jobs_completed';break
            time.sleep(.5)
    finally:
        # The unreaped direct child owns this isolated process group. Only this
        # wrapper signals it; it never searches or kills arbitrary GPU users.
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait(timeout=10)
        stopped=time.time()
        record.update(state='released',stopped_unix=stopped,occupied_seconds=stopped-started,
                      exit_code=child.returncode,reason=reason)
        save(RECORD,record)
        with (OUT/'server_sessions.jsonl').open('a') as handle:
            handle.write(json.dumps(record)+'\n')
        save(OUT/'runtime_completion.json',{'live':False,'session':record,
              'cumulative_seconds':used+record['occupied_seconds']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('serve','stop','status'))
    args=parser.parse_args()
    if args.action=='serve':
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'runtime.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            serve()
    elif args.action=='stop':
        print(json.dumps(stop()))
    else:
        record=json.loads(RECORD.read_text()) if RECORD.exists() else None
        print(json.dumps({'record':record,'live':live(record),
                          'completed_seconds':sum(v['occupied_seconds'] for v in history())}))


if __name__=='__main__':
    main()
