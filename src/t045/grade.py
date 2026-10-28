"""Standing evaluator with exact sample/answer binding and durable judge calls."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import uuid

from src.t045.common import ART,OUT,ROOT,append,digest,rows,save,sha,wire
from src.t045.runner import load_plan
from src.t021.judge import valid_judgment

EVALUATOR_SHA='f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'
MODEL='gpt-6-luna'

class Journal:
    def __init__(self,ph):
        self.ph=ph;self.lock=threading.RLock()
        events=rows(OUT/'judge_requests.jsonl')
        starts={r['request_id'] for r in events if r['event']=='start'}
        ends={r['request_id'] for r in events if r['event']=='end'}
        if starts!=ends:raise RuntimeError('Unsettled judge request; inspect before restart')
        self.count=len(starts)

    def request(self,client,label,payload):
        if payload.get('model')!=MODEL or payload.get('max_tokens')!=512 or payload.get('temperature')!=0:
            raise ValueError('Judge configuration drift')
        for attempt in (1,2):
            rid=uuid.uuid4().hex
            start=dict(event='start',request_id=rid,label=label,attempt=attempt,plan_sha256=self.ph,
                payload_sha256=digest(payload),request=wire(ART/'judge_wire'/(rid+'.request.json.gz'),payload),
                unix=time.time(),sdk_max_retries=0)
            with self.lock:
                if self.count>=2200:raise RuntimeError('Judge physical request bound reached')
                self.count+=1
                append(OUT/'judge_requests.jsonl',start)
            began=time.monotonic()
            try:
                response=client.chat.completions.create(**payload)
                body=response.model_dump(mode='json')
                end=dict(start,event='end',unix=time.time(),seconds=time.monotonic()-began,success=True,
                    response=wire(ART/'judge_wire'/(rid+'.response.json.gz'),body),usage=body.get('usage'),
                    finish_reason=response.choices[0].finish_reason)
                with self.lock:append(OUT/'judge_requests.jsonl',end)
                return response
            except Exception as exc:
                kind=type(exc).__name__
                with self.lock:append(OUT/'judge_requests.jsonl',dict(start,event='end',unix=time.time(),
                    seconds=time.monotonic()-began,success=False,error_type=kind,usage=None,unknown_usage=True))
                if attempt==1 and kind in ('APIConnectionError','APITimeoutError'):continue
                raise

class Wrapper:
    def __init__(self,client,journal,label):
        self.client,self.journal,self.label=client,journal,label;self.truncated=False
    def create(self,**kwargs):
        response=self.journal.request(self.client,self.label,kwargs)
        self.truncated=response.choices[0].finish_reason=='length'
        return response

def fingerprint(result,case):
    return digest(dict(result=result,input=case['input'],pdf_sha256=case['pdf_sha256']))

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['interface','formal'],required=True)
    p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    plan,ph,cases=load_plan()
    if sha(ROOT/'evaluation/evaluate_responses.py')!=EVALUATOR_SHA:raise ValueError('Standing evaluator changed')
    from openai import OpenAI
    import httpx
    from evaluation.evaluate_responses import normalize_pages,process_item,evaluate_response
    journal=Journal(ph)
    cases={c['sample_id']:c for c in cases if c['split']==a.split}
    exact={(c['input']['doc_id'],c['input']['question'],normalize_pages(c['input']['evidence_pages'])):c['input'] for c in cases.values()}
    byq={}
    for c in cases.values():byq.setdefault((c['input']['doc_id'],c['input']['question']),[]).append(c['input'])
    client=OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),
        base_url='https://llm-api.net/v1',max_retries=0,timeout=600,
        http_client=httpx.Client(trust_env=False,timeout=600))
    # Two boundary probes complement the already verified standing evaluator contract.
    probe_path=OUT/'judge_connectivity.json'
    if not probe_path.exists():
        probes=[]
        for index,(prediction,expected) in enumerate([('5',1),('17',0)]):
            wrapper=Wrapper(client,journal,f'probe:{index}')
            raw=evaluate_response(wrapper,MODEL,prediction,'5','What is 2 plus 3?',512,0)
            probes.append(dict(expected=expected,valid=valid_judgment(raw) and not wrapper.truncated,**raw))
        save(probe_path,dict(plan_sha256=ph,probes=probes,passed=all(r['valid'] and r['score']==r['expected'] for r in probes)))
    if not json.loads(probe_path.read_text())['passed']:raise RuntimeError('Judge probes failed')
    results=[]
    for arm in plan['arms']:
        results.extend(r for r in rows(OUT/'arms'/arm/'results.jsonl') if r['split']==a.split)
    prior={(r['sample_id'],r['arm']):r for r in rows(OUT/'judgments.jsonl')}
    lock=threading.RLock();cache={};key_locks={}
    def work(result):
        sid,arm=result['sample_id'],result['arm'];case=cases[sid];fp=fingerprint(result,case)
        old=prior.get((sid,arm))
        if old:
            if old['generation_fingerprint']!=fp:raise ValueError('Prior graded generation changed')
            if old['unresolved_judge']:raise RuntimeError('Prior invalid judge requires inspection')
            return
        record=dict(sample_id=sid,arm=arm,split=a.split,group=case['group'],pdf_sha256=case['pdf_sha256'],
            predicted_answer=result['predicted_answer'],generation_fingerprint=fp,plan_sha256=ph,
            evaluator_sha256=EVALUATOR_SHA,execution_failure=result['execution_status']!='success',
            judge_model=MODEL,judge_max_tokens=512,judge_temperature=0,add_notanswerable=True)
        if record['execution_failure']:
            record.update(score=0,raw_result=None,unresolved_judge=False,judgment_source='execution_failure_zero')
        else:
            key=digest([case['input'],result['predicted_answer']])
            # Serialise identical identity+answer judgments; never reuse across different GT.
            with lock:
                key_lock=key_locks.setdefault(key,threading.RLock())
            with key_lock:
                cached=cache.get(key)
                if cached is None:
                    wrapper=Wrapper(client,journal,f'grade:{arm}:{sid}')
                    raw=process_item(dict(input=case['input'],final_answer=result['predicted_answer'],
                        processed_response=result['predicted_answer']),wrapper,MODEL,exact,byq,512,0,True)
                    valid=valid_judgment(raw) and not wrapper.truncated
                    cached=(raw,valid);cache[key]=cached
                else: raw,valid=cached
            if raw.get('ground_truth')!=case['input']['answer'] or raw.get('predicted_answer')!=result['predicted_answer']:
                raise ValueError('Evaluator exact identity/prediction drift')
            spec=wire(ART/'judge_results'/arm/(sid+'.json.gz'),raw)
            record.update(score=raw['score'] if valid else None,raw_result_path=spec['path'],raw_result_sha256=spec['sha256'],
                          unresolved_judge=not valid,judgment_source='standing_evaluator')
        append(OUT/'judgments.jsonl',record)
        print(json.dumps(dict(sample_id=sid,arm=arm,split=a.split,settled=not record['unresolved_judge'])),flush=True)
        if record['unresolved_judge']:raise RuntimeError('Invalid judge response; no partial effect reporting')
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(work,results))
    finally:client.close()

if __name__=='__main__':main()
