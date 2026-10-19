import hashlib
import json
from pathlib import Path
import threading
import time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T019'
ART=Path('/home/yzx/doct/artifacts/T019')
MODEL=Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
PY='/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
LOCK=threading.RLock()
def read(p):
    p=Path(p)
    if p.suffix=='.jsonl':return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
    return json.loads(p.read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text((''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in v)) if p.suffix=='.jsonl' else json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def digest(v):return hashlib.sha256(canonical(v)).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def append(p,v):
    import os
    with LOCK,Path(p).open('a') as f:f.write(json.dumps(v,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def count(kind):
    p=OUT/f'{kind}_requests.jsonl'
    return sum(r['event']=='request_start' for r in read(p)) if p.exists() else 0
