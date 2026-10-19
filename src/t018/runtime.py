"""Own one isolated vLLM process group and enforce cumulative six-hour occupancy."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T018'
RECORD=OUT/'server.json'


def proc(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        if stat[0]=='Z':return None
        return dict(start_ticks=int(stat[19]),pgid=os.getpgid(pid),
            command=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1])
    except (FileNotFoundError,ProcessLookupError):return None


def owned(record):
    now=proc(record['pid'])
    if now is None:return None
    assert all(now[k]==record[k] for k in ('start_ticks','pgid','command')),'Process identity changed; do not touch'
    assert now['pgid']==record['pid'],'Not an owned isolated process group'
    return now


def used_seconds():
    path=OUT/'server_sessions.jsonl'
    return sum(json.loads(l)['occupied_seconds'] for l in path.read_text().splitlines()) if path.exists() else 0.


def stop():
    record=json.loads(RECORD.read_text())
    if owned(record):
        os.killpg(record['pgid'],signal.SIGTERM)
        deadline=time.time()+25
        while time.time()<deadline and owned(record):time.sleep(.25)
        if owned(record):os.killpg(record['pgid'],signal.SIGKILL)
    print(json.dumps(dict(server_live=bool(owned(record)),record=record)))


def serve(shared_offload=False,gpu_id=0):
    if RECORD.exists() and owned(json.loads(RECORD.read_text())):raise RuntimeError('Own server already running')
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',8041))==0:raise RuntimeError('Port8041 already occupied')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
    selected=next([int(x.strip()) for x in line.split(',')] for line in gpu.splitlines()
        if int(line.split(',')[0])==gpu_id)
    if shared_offload:
        assert selected[2]-selected[1]>=13000,'Insufficient free memory even for shared offload'
    else:assert selected[1]<8000,'Selected GPU occupancy needs review'
    remaining=21600-used_seconds();assert remaining>0
    command=['/home/yzx/doct/artifacts/envs/mpdoc/bin/vllm','serve','/home/yzx/doct/artifacts/models/Qwen3.5-9B',
        '--served-model-name','docmemo-model','--max-model-len','65536','--gpu-memory-utilization','.23' if shared_offload else '.80',
        '--max-num-seqs','8' if shared_offload else '4','--max-num-batched-tokens','2048' if shared_offload else '8192','--limit-mm-per-prompt','{"image":13}',
        '--trust-remote-code','--host','127.0.0.1','--port','8041']
    if shared_offload:
        command+=['--offload-backend','prefetch','--offload-group-size','32',
            '--offload-num-in-group','31','--offload-prefetch-step','1','--enforce-eager']
    env=os.environ.copy()
    for k in ['http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY']:env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu_id),VLLM_USE_FLASHINFER_SAMPLER='0')
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    start=time.time()
    with (OUT/'logs/server.log').open('a') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    time.sleep(.5)
    record=dict(pid=child.pid,**proc(child.pid),gpu=gpu_id,port=8041,launched_unix=start,
        gpu_before=gpu,remaining_seconds_at_launch=remaining,CUDA_VISIBLE_DEVICES=str(gpu_id))
    record['shared_offload']=shared_offload
    RECORD.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
    reason='normal_exit'
    try:
        while child.poll() is None:
            if time.time()-start>=remaining:
                reason='six_hour_cumulative_limit';stop();break
            time.sleep(1)
    finally:
        if child.poll() is None:stop()
        child.wait(timeout=30)
        session=dict(record,stopped_unix=time.time(),occupied_seconds=time.time()-start,
            exit_code=child.returncode,reason=reason)
        with (OUT/'server_sessions.jsonl').open('a') as h:h.write(json.dumps(session)+'\n')
        (OUT/'runtime_completion.json').write_text(json.dumps(dict(server_live=bool(owned(record)),
            cumulative_seconds=used_seconds(),session=session),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','status','stop']);p.add_argument('--shared-offload',action='store_true');p.add_argument('--gpu',type=int,default=0);a=p.parse_args()
    if a.action=='serve':serve(a.shared_offload,a.gpu)
    elif a.action=='stop':stop()
    else:print(json.dumps(dict(record=json.loads(RECORD.read_text()) if RECORD.exists() else None,
        live=bool(owned(json.loads(RECORD.read_text()))) if RECORD.exists() else False,
        completed_seconds=used_seconds())))
