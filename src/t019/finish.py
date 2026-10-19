"""Resume-safe tail: after all320 raws, free own GPU before any formal scoring."""
import json
import os
from pathlib import Path
import subprocess
import time
from src.t019.common import *

def running_generator():
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:args=(p/'cmdline').read_bytes().decode().split('\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeDecodeError):continue
        if 'src.t019.experiment' in args and 'generate' in args:return int(p.name)
    return None

def run(args,label):
    print(json.dumps(dict(stage=label,event='start',unix=time.time())),flush=True)
    path=OUT/'logs'/f'{label}.log'
    with path.open('a') as f:subprocess.run([PY,'-m',*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(json.dumps(dict(stage=label,event='end',unix=time.time())),flush=True)

def main():
    generator=running_generator();write(OUT/'finish_supervisor.json',dict(pid=os.getpid(),generator_pid=generator,started_unix=time.time(),cleanup_before_judging=True))
    while True:
        p=OUT/'generated.jsonl';rows=read(p) if p.exists() else []
        if len(rows)==320:break
        if not running_generator():raise RuntimeError('Generation stopped before320. No formal scoring started.')
        time.sleep(5)
    run(['src.t019.runtime','stop'],'stop_before_judging')
    # Ensure all transport attempts ended and all identities/arms complete before grading.
    ev=read(OUT/'generation_requests.jsonl')
    assert sum(r['event']=='request_start' for r in ev)==sum(r['event']=='request_end' for r in ev)
    assert len({(r['sample_id'],r['arm']) for r in rows})==320
    run(['src.t019.judge','original','--model','gpt-6-luna','--add_notanswerable'],'judge_original')
    run(['src.t019.judge','corrected','--model','gpt-6-luna','--add_notanswerable'],'judge_corrected')
    run(['src.t019.analyze'],'analyze')
    run(['src.t019.scoring_audit'],'scoring_behavior_audit')
    run(['src.t019.cost_details'],'cost_details')
    run(['src.t019.verify'],'verify')
    write(OUT/'pipeline_completion.json',dict(completed=True,unix=time.time(),generation_requests=count('generation'),judge_requests=count('judge')))
if __name__=='__main__':main()
