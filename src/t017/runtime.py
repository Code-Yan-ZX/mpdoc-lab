"""Start/status/stop only the isolated GPU service owned by T017."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'research/results/T017'


def proc(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        if text[0]=='Z': return None
        return dict(start_ticks=int(text[19]),pgid=os.getpgid(pid),
                    command=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1])
    except (FileNotFoundError,ProcessLookupError): return None


def owned(record):
    live=proc(record['pid'])
    if live is None: return None
    if any(live[k]!=record[k] for k in ['start_ticks','pgid','command']):
        raise RuntimeError('Process identity differs; refusing to manage it')
    if live['pgid']!=record['pid']: raise RuntimeError('Not an isolated process group')
    return live


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['start','status','stop']); args=p.parse_args()
    path=DEST/'server.json'; record=json.loads(path.read_text()) if path.exists() else None
    live=owned(record) if record else None
    if args.action=='start':
        if live: print(json.dumps(dict(event='already_live',**record))); return
        import socket
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',8040))==0: raise RuntimeError('Port8040 occupied')
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
        selected=[int(x.strip()) for x in gpu.splitlines()[0].split(',')]
        if selected[1]>8000: raise RuntimeError('GPU0 needs a new occupancy review')
        command=['/home/yzx/doct/artifacts/envs/mpdoc/bin/vllm','serve','/home/yzx/doct/artifacts/models/Qwen3.5-9B',
            '--served-model-name','docmemo-model','--max-model-len','131072','--gpu-memory-utilization','0.80',
            '--max-num-seqs','8','--max-num-batched-tokens','8192','--limit-mm-per-prompt','{"image":13}',
            '--trust-remote-code','--host','127.0.0.1','--port','8040']
        env=os.environ.copy()
        for key in ['http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY']: env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='0',VLLM_USE_FLASHINFER_SAMPLER='0')
        (DEST/'logs').mkdir(parents=True,exist_ok=True)
        log=DEST/'logs/server.log'
        with log.open('a') as handle:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        record=dict(pid=child.pid,**proc(child.pid),gpu=0,port=8040,launched_unix=time.time(),log_path=str(log),gpu_before=gpu)
        path.write_text(json.dumps(record,indent=2)+'\n'); print(json.dumps(record))
    elif args.action=='stop':
        if live:
            os.killpg(record['pgid'],signal.SIGTERM)
            for _ in range(40):
                if not owned(record): break
                time.sleep(.5)
            if owned(record): os.killpg(record['pgid'],signal.SIGKILL)
        result=dict(checked_unix=time.time(),server_live=bool(owned(record)) if record else False,record=record)
        (DEST/'runtime_completion.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    else: print(json.dumps(dict(live=bool(live),record=record)))


if __name__=='__main__': main()
