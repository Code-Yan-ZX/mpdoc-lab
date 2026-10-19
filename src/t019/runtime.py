"""Ownership-checked, single empty GPU service; four-hour cumulative watchdog."""
import argparse
import json
import os
import signal
import socket
import subprocess
import time
from src.t019.common import OUT,ROOT,MODEL,write,read,append
from src.t018.runtime import proc,owned
RECORD=OUT/'server.json'
def used():
    p=OUT/'server_sessions.jsonl'
    return sum(r['occupied_seconds'] for r in read(p)) if p.exists() else 0

def stop():
    if not RECORD.exists():return
    r=read(RECORD)
    if owned(r):
        os.killpg(r['pgid'],signal.SIGTERM)
        end=time.time()+25
        while time.time()<end and owned(r):time.sleep(.25)
        if owned(r):os.killpg(r['pgid'],signal.SIGKILL)

def serve(gpu):
    assert not RECORD.exists() or not owned(read(RECORD))
    with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8042))!=0
    state=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    selected=next([int(x.strip()) for x in l.split(',')] for l in state.splitlines() if int(l.split(',')[0])==gpu)
    assert selected[1]<1000 and selected[3]<5,'Must use an empty GPU'
    remain=14400-used();assert remain>0
    command=['/home/yzx/doct/artifacts/envs/mpdoc/bin/vllm','serve',str(MODEL),'--served-model-name','docmemo-model','--max-model-len','65536','--gpu-memory-utilization','.80','--max-num-seqs','4','--max-num-batched-tokens','8192','--limit-mm-per-prompt','{"image":13}','--trust-remote-code','--host','127.0.0.1','--port','8042']
    env=os.environ.copy()
    for k in ['http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY']:env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),VLLM_USE_FLASHINFER_SAMPLER='0')
    start=time.time()
    with (OUT/'logs/server.log').open('a') as f:child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    time.sleep(.5)
    r=dict(pid=child.pid,**proc(child.pid),gpu=gpu,port=8042,launched_unix=start,gpu_before=state,remaining_seconds_at_launch=remain,CUDA_VISIBLE_DEVICES=str(gpu),reasoning_parser=None,default_chat_template_kwargs={})
    write(RECORD,r);print(json.dumps(r),flush=True)
    reason='normal_exit'
    try:
        while child.poll() is None:
            if time.time()-start>=remain:reason='four_hour_cumulative_limit';stop();break
            time.sleep(1)
    finally:
        if child.poll() is None:stop()
        child.wait(timeout=30)
        append(OUT/'server_sessions.jsonl',dict(r,stopped_unix=time.time(),occupied_seconds=time.time()-start,reason=reason,exit_code=child.returncode))
        write(OUT/'runtime_completion.json',dict(live=bool(owned(r)),service_seconds=used()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','status','stop']);p.add_argument('--gpu',type=int,default=1);a=p.parse_args()
    if a.action=='serve':serve(a.gpu)
    elif a.action=='stop':stop()
    else:print(json.dumps(dict(record=read(RECORD) if RECORD.exists() else None,live=bool(owned(read(RECORD))) if RECORD.exists() else False,completed_seconds=used())))
