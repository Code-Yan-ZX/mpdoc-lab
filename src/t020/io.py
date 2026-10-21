"""Fsync request ledger and exact wire payloads; no implicit HTTP retries."""
import gzip
import json
import subprocess
import time
import httpx
from src.t020.common import *
from src.t020.runtime import used
from src.t018.runtime import owned

def decode_payload(payload):
    import base64
    v=json.loads(json.dumps(payload))
    for m in v.get('messages',[]):
        if not isinstance(m['content'],list):continue
        for part in m['content']:
            if part.get('type')=='image_url':
                url=part['image_url']['url']
                if url.startswith('sha256:'):
                    p=ART/'images'/f'{url[7:]}.png';assert sha(p)==url[7:]
                    part['image_url']['url']='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
    return v

def call(label,payload,kind='generation',base_url=None,key=None):
    journal=OUT/f'{kind}_requests.jsonl'
    events=read(journal) if journal.exists() else []
    # A completed label is recovered byte-for-byte; a start without end is never silently retried.
    pending=[r for r in events if r['event']=='request_start' and r['label']==label and not any(e['event']=='request_end' and e['request_id']==r['request_id'] for e in events)]
    assert not pending,'Unresolved physical request: inspect journal before explicit retry label'
    prior=[r for r in events if r['event']=='request_end' and r['label']==label and r['success']]
    if prior:
        start=next(r for r in events if r['event']=='request_start' and r['request_id']==prior[0]['request_id'])
        assert start['payload_sha256']==digest(payload),'Recovered label has a different payload'
        return prior[0]
    with LOCK:
        n=count(kind);assert n<({'generation':900,'judge':500}[kind]),f'{kind} budget exhausted'
        if kind=='generation':
            record=read(OUT/'server.json');assert owned(record)
            assert used()+time.time()-record['launched_unix']<14400
        rid=n+1
        wire=decode_payload(payload) if kind=='generation' else payload
        body=canonical(wire)
        art=ART/'requests'/kind/f'{rid:04d}.json.gz';art.parent.mkdir(parents=True,exist_ok=True)
        art.write_bytes(gzip.compress(body,mtime=0))
        append(journal,dict(event='request_start',request_id=rid,label=label,unix=time.time(),payload=payload,payload_sha256=digest(payload),wire_sha256=__import__('hashlib').sha256(body).hexdigest(),wire_gzip=str(art),wire_gzip_sha256=sha(art),sdk_max_retries=0,code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    begin=time.monotonic()
    try:
        with httpx.Client(trust_env=False,follow_redirects=False,timeout=1800 if kind=='generation' else 120) as client:
            r=client.post((base_url or 'http://127.0.0.1:8043/v1')+'/chat/completions',content=body,headers={'Content-Type':'application/json',**({'Authorization':'Bearer '+key} if key else {})})
        # Only response body/selected safe headers. Never persist auth/client headers.
        try:decoded=r.json();parse_error=None
        except ValueError:decoded=None;parse_error='non_json_response'
        result=dict(event='request_end',request_id=rid,label=label,unix=time.time(),seconds=time.monotonic()-begin,success=r.is_success and decoded is not None,status_code=r.status_code,response=decoded,response_text=r.text,response_parse_error=parse_error,headers={k:r.headers[k] for k in ['content-type','x-request-id'] if k in r.headers})
    except Exception as e:
        result=dict(event='request_end',request_id=rid,label=label,unix=time.time(),seconds=time.monotonic()-begin,success=False,error_type=type(e).__name__)
    with LOCK:append(journal,result)
    return result

def tokenize(label,payload):
    p=decode_payload(payload);p={k:v for k,v in p.items() if k in ['model','messages','chat_template_kwargs']};p['add_generation_prompt']=True;p['return_token_strs']=True
    previous=OUT/'tokenize.jsonl'
    if previous.exists():
        cached=[r for r in read(previous) if r['label']==label and r['payload_sha256']==digest(p)]
        if cached:
            assert sha(cached[-1]['artifact'])==cached[-1]['sha256']
            return cached[-1]
    start=time.monotonic()
    with httpx.Client(trust_env=False,timeout=240) as client:r=client.post('http://127.0.0.1:8043/tokenize',json=p)
    assert r.is_success,(label,r.status_code,r.text[:300])
    raw=r.json();tokens=raw.pop('tokens',None);strings=raw.pop('token_strs',None)
    # All token ids preserved outside git; repo keeps exact count, sequence digest and suffix.
    path=ART/'tokenize'/f'{label}.json.gz';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(gzip.compress(canonical(dict(raw,tokens=tokens,token_strs=strings)),mtime=0))
    out=dict(label=label,payload_sha256=digest(p),count=raw.get('count'),max_model_len=raw.get('max_model_len'),last_token_ids=tokens[-30:] if tokens else None,last_token_strs=strings[-30:] if strings else None,artifact=str(path),sha256=sha(path),seconds=time.monotonic()-start)
    append(OUT/'tokenize.jsonl',out)
    return out
