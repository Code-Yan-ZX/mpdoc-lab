"""Budgeted transport around unchanged evaluation functions; SDK retries disabled."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time

import httpx
from openai import OpenAI

from src.t018.study import ROOT, OUT, SOURCES, LEGACY_EVAL, read, write, sha, fp, pred, valid
from evaluation.evaluate_responses import load_ground_truth, process_item, evaluate_response

MODEL='gpt-6-luna'
CAP=2600
LOCK=threading.Lock()
STARTED_AT='2026-10-18T15:24:12+00:00'


def utc():
    return datetime.now(timezone.utc).isoformat()


class Journal:
    def __init__(self):
        self.path=OUT/'requests.jsonl'
        self.events=read(self.path) if self.path.exists() else []
        self.count=sum(e['event']=='request_start' for e in self.events)
        self.handle=self.path.open('a')

    def append(self,event):
        self.handle.write(json.dumps(event,ensure_ascii=False)+'\n')
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def request(self,client,label,kwargs):
        with LOCK:
            if self.count>=CAP:
                raise RuntimeError('T018 client request budget exhausted')
            elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(STARTED_AT)).total_seconds()
            if elapsed>=12*3600:
                raise RuntimeError('T018 conservative wall-time limit exhausted')
            self.count+=1
            request_id=self.count
            self.append(dict(event='request_start',request_id=request_id,utc=utc(),
                label=label,payload=kwargs,payload_sha256=hashlib.sha256(
                    json.dumps(kwargs,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                sdk_max_retries=0))
        start=time.monotonic()
        try:
            response=client.chat.completions.create(**kwargs)
            data=dict(event='request_end',request_id=request_id,utc=utc(),label=label,
                seconds=time.monotonic()-start,success=True,response=response.model_dump(mode='json'))
            with LOCK:
                self.append(data)
            return response
        except Exception as exc:
            with LOCK:
                self.append(dict(event='request_end',request_id=request_id,utc=utc(),label=label,
                    seconds=time.monotonic()-start,success=False,error_type=type(exc).__name__,
                    status_code=getattr(exc,'status_code',None)))
            raise RuntimeError('T018 transport failed: '+type(exc).__name__) from None


def make_client():
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('openai').setLevel(logging.WARNING)
    return OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key').read_text().strip(),
        base_url='https://llm-api.net/v1',timeout=120,max_retries=0,
        http_client=httpx.Client(trust_env=False,follow_redirects=False))


def wrapper(client,journal,label):
    class Wrapper:
        def create(self,**kwargs):
            return journal.request(client,label,kwargs)
    return Wrapper()


def snapshot(journal,stage,planned=0):
    events=read(journal.path) if journal.path.exists() else []
    starts=[e for e in events if e['event']=='request_start']
    ends=[e for e in events if e['event']=='request_end']
    gen_path=OUT/'generation_requests.jsonl'
    gen_events=read(gen_path) if gen_path.exists() else []
    gen=sum(e['event']=='request_start' for e in gen_events)
    from src.t018.runtime import used_seconds,owned
    gpu_seconds=used_seconds()
    server_path=OUT/'server.json'
    if server_path.exists():
        server=read(server_path)
        if owned(server):gpu_seconds+=time.time()-server['launched_unix']
    wait_path=OUT/'resource_wait.jsonl'
    wait_events=read(wait_path) if wait_path.exists() else []
    blocked=[e['unix'] for e in wait_events if e['event']=='resource_unavailable_observed']
    sessions=read(OUT/'server_sessions.jsonl') if (OUT/'server_sessions.jsonl').exists() else []
    launches=[s['launched_unix'] for s in sessions]
    if server_path.exists():launches.append(read(server_path)['launched_unix'])
    external_wait=max(0,(min(launches) if launches else time.time())-min(blocked)) if blocked else 0
    result=dict(stage=stage,utc=utc(),goal_started_utc=STARTED_AT,
        judge_requests_started=len(starts),judge_request_cap=CAP,
        judge_requests_remaining=CAP-len(starts),planned_minimum_requests=planned,
        judge_transport_failures=sum(not e['success'] for e in ends),
        judge_requests_without_end=len(starts)-len(ends),
        generation_requests=gen,generation_request_cap=400,
        generation_completed_requests=sum(e['event']=='request_end' and e['success'] for e in gen_events),
        generation_cancelled_requests=sum(bool(e.get('client_terminated_by_executor')) for e in gen_events),
        generation_model_outputs_unknown_after_cancellation=sum(bool(e.get('actual_model_output_unknown')) for e in gen_events),
        own_gpu_service_seconds=gpu_seconds,gpu_service_limit_seconds=21600,
        external_resource_wait_seconds=external_wait,
        resource_wait_note='Observed queue interval before first owned service launch; concurrent CPU work continues. Warmups charged separately to GPU service. No time subtracted from conservative active upper bound; raw availability timeline retained.',
        elapsed_wall_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(STARTED_AT)).total_seconds(),
        active_time_upper_bound='All wall time charged as active, including API latency; no resource wait subtracted.',
        active_time_limit_seconds=43200,
        server_internal_retries='Unknown; not exposed by relay. Client HTTP attempts strictly logged, SDK retries=0.',
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(OUT/'budget.json',result)
    with (OUT/'stage_budget.jsonl').open('a') as h:
        h.write(json.dumps(result,ensure_ascii=False)+'\n')
    print(json.dumps(dict(event='budget',**result)),flush=True)
    if planned>CAP-len(starts):
        raise RuntimeError('Insufficient remaining judge budget for this stage')
    return result


def probes(client,journal):
    path=OUT/'probes.json'
    if path.exists():
        assert read(path)['passed']==9
        return
    snapshot(journal,'before_probes',9)
    examples=[('Which city is the capital of France?','Paris','London'),
              ('What is 2 plus 3?','5','17'),
              ('What color is explicitly stated in the phrase red apple?','red','blue')]
    jobs=[dict(question=q,ground_truth=g,predicted_answer=p,expected=e,kind=k)
          for q,g,w in examples for p,e,k in [(g,1,'correct'),('',0,'empty'),(w,0,'wrong')]]
    results=[]
    for i,job in enumerate(jobs):
        result=evaluate_response(wrapper(client,journal,f'probe-{i}'),MODEL,
            job['predicted_answer'],job['ground_truth'],job['question'],512,0.0)
        results.append(dict(job,**result))
    passed=sum(valid(r) and r['score']==r['expected'] for r in results)
    write(path,dict(model=MODEL,passed=passed,total=9,results=results,
        evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py'),max_tokens=512,
        temperature=0,cache=False,sdk_max_retries=0))
    snapshot(journal,'after_probes')
    if passed!=9:
        raise RuntimeError('Judge probes failed; full scoring prohibited')


def full(client,journal,workers):
    assert read(OUT/'probes.json')['passed']==9
    audit=read(OUT/'source_audit.json')
    assert sha(ROOT/'evaluation/evaluate_responses.py')==audit['evaluator_sha256']
    cache={fp(r):(LEGACY_EVAL,i,r) for i,r in enumerate(read(ROOT/LEGACY_EVAL)) if valid(r)}
    exact_gt,dq_gt=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
    for name in SOURCES:
        path=OUT/f'scores/{name}.jsonl'
        path.parent.mkdir(parents=True,exist_ok=True)
        inp=read(OUT/f'inputs/{name}.jsonl')
        assert sha(OUT/f'inputs/{name}.jsonl')==audit['systems'][name]['input_sha256']
        raw=read(path) if path.exists() else []
        done={r['sample_id']:r for r in raw}
        assert len(done)==len(raw)
        for r in inp:
            if r['sample_id'] in done:
                assert fp(done[r['sample_id']])==fp(r)
        pending=[r for r in inp if r['sample_id'] not in done]
        estimate=sum(fp(r) not in cache and not isinstance(r.get('error'),str) for r in pending)
        snapshot(journal,'before_'+name,estimate)

        def work(item):
            target=fp(item)
            metadata=dict(sample_id=item['sample_id'],original_index=item['original_index'],
                source_index=item['source_index'],system=name,doc_id=item['input']['doc_id'],
                question=item['input']['question'],evidence_pages=item['input']['evidence_pages'],
                ground_truth=item['input']['answer'],predicted_answer=pred(item),judge_model=MODEL,
                is_notanswerable_gt=item['input']['answer']=='Not answerable')
            source_failure=isinstance(item.get('error'),str)
            if target in cache and not source_failure:
                source,index,prior=cache[target]
                return dict(prior,**{**metadata,'reused_from':dict(path=source,row_index=index,
                    sha256=sha(ROOT/source)),'new_judge_requests':0})
            last=None
            for attempt in range(1,4):
                result=process_item(item,wrapper(client,journal,f'{name}:{item["sample_id"]}:attempt{attempt}'),
                    MODEL,exact_gt,dq_gt,512,0.0,True)
                assert result is not None
                last=dict(result,**metadata,judge_max_tokens=512,judge_temperature=0,
                    source_generation_failure=source_failure,judge_attempts=0 if source_failure else attempt)
                with LOCK:
                    with (OUT/'score_attempts.jsonl').open('a') as h:
                        h.write(json.dumps(last,ensure_ascii=False)+'\n')
                if source_failure or valid(last):
                    break
            return last

        with path.open('a') as handle,ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(work,item) for item in pending]
            for future in as_completed(futures):
                row=future.result()
                handle.write(json.dumps(row,ensure_ascii=False)+'\n')
                handle.flush()
                done[row['sample_id']]=row
                if len(done)%50==0 or len(done)==1091:
                    print(json.dumps(dict(event='progress',system=name,completed=len(done),
                        requests=journal.count)),flush=True)
        assert len(done)==1091
        # Reuse only a fully completed arm, never concurrent race or best-of-conflicts.
        for index,row in enumerate(read(path)):
            if valid(row):
                cache.setdefault(fp(row),(str(path.relative_to(ROOT)),index,row))
        snapshot(journal,'after_'+name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['probes','full'],required=True)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--model',choices=[MODEL],required=True)
    p.add_argument('--add_notanswerable',action='store_true',required=True)
    args=p.parse_args()
    journal=Journal()
    with make_client() as client:
        if args.mode=='probes':
            probes(client,journal)
        else:
            full(client,journal,args.workers)
