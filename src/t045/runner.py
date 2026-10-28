"""Durable, fixed-backbone generation; one isolated worker per method."""
from __future__ import annotations
import argparse
import asyncio
import base64
from copy import deepcopy
import fcntl
import gzip
import json
from pathlib import Path
import time
import traceback
import uuid

from src.t045.common import ROOT, ART, OUT, append, digest, encoded, immutable, rows, save, sha, wire
from src.t021_revision.response import extract_final

class OutcomeUnknown(BaseException):
    pass

class PhysicalRequestFailure(BaseException):
    pass

class BudgetExceeded(BaseException):
    pass

class StudyBudgetExceeded(BaseException):
    pass

class ServiceFailure(BaseException):
    pass

def public_case(case):
    return {**{k:deepcopy(case[k]) for k in ('sample_id','dataset_index','pdf_path','pdf_sha256','seed')},
            'input':{k:case['input'][k] for k in ('doc_id','question')},
            'candidate_pages':list(case['candidate_pages']), 'summary_path':case['summary_path']}

def load_plan():
    plan = json.loads((OUT/'plan.json').read_text()); ph = sha(OUT/'plan.json')
    frozen = json.loads((OUT/'freeze.json').read_text())
    if frozen['plan_sha256'] != ph:
        raise ValueError('Changed frozen plan')
    for path, expected in frozen['sources'].items():
        if sha(path) != expected:
            raise ValueError(f'Changed frozen source: {path}')
    # All read resources are bound; large source assets are verified per sample.
    for path, expected in frozen.get('prepared_resources',{}).items():
        if sha(path)!=expected:raise ValueError(f'Changed prepared source input: {path}')
    if sha(plan['cases_path']) != plan['cases_sha256']:
        raise ValueError('Changed frozen cohort')
    for path in frozen.get('absent_paths',[]):
        if Path(path).exists():raise ValueError(f'Previously absent source appeared: {path}')
    plan['_case_resources']=frozen.get('case_resources',{})
    return plan, ph, rows(plan['cases_path'])

def inspect_images(payload):
    found = []
    for message in payload['messages']:
        if not isinstance(message.get('content'), list):
            continue
        for part in message['content']:
            if part.get('type') == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:'):
                    raise ValueError('Remote model images forbidden')
                data = base64.b64decode(url.split(',',1)[1],validate=True)
                import hashlib
                found.append(dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
    return found

class Recorder:
    def __init__(self, plan, ph, case, arm):
        self.plan,self.ph,self.case,self.arm = plan,ph,case,arm
        self.directory=OUT/'arms'/arm
        self.directory.mkdir(parents=True,exist_ok=True)
        self.records=[]
        self.step=0

    async def complete(self,payload,stage='generation',attempt=1):
        import httpx
        payload=deepcopy(payload)
        extra=payload.pop('extra_body',{}) or {}
        payload.update(extra)
        payload.update(model='docmemo-model',max_tokens=16384,seed=self.case['seed'],stream=False)
        payload.pop('max_completion_tokens',None)
        payload['chat_template_kwargs']={**payload.get('chat_template_kwargs',{}),'enable_thinking':False}
        if not 1 <= payload.get('n',1) <= 8:
            raise ValueError('Completion multiplicity outside frozen8 bound')
        self.step+=1
        if time.time()>self.plan['deadline_unix']:
            raise StudyBudgetExceeded('T045 global deadline reached; remaining samples are unrun')
        if self.step>self.plan['max_calls_per_sample']:
            raise BudgetExceeded('T045 per-sample method call limit reached')
        images=inspect_images(payload)
        rid=uuid.uuid4().hex
        location=ART/'wire'/self.arm/self.case['sample_id']/rid
        request=wire(location.with_suffix('.request.json.gz'),payload)
        start=dict(event='start',request_id=rid,sample_id=self.case['sample_id'],arm=self.arm,
            split=self.case['split'],stage=str(stage),attempt=attempt,step=self.step,
            plan_sha256=self.ph,payload_sha256=digest(payload),request=request,unix=time.time(),
            n=payload.get('n',1),image_count=len(images),images=images,
            temperature=payload.get('temperature'),top_p=payload.get('top_p'),
            max_tokens=16384,enable_thinking=False,seed=self.case['seed'])
        with (OUT/'.request.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            budgetpath=OUT/'request_budget.json'
            budget=json.loads(budgetpath.read_text()) if budgetpath.exists() else {'reserved':0,'plan_sha256':self.ph}
            if budget['plan_sha256']!=self.ph or budget['reserved']>=self.plan['max_generation_requests']:
                raise StudyBudgetExceeded('T045 total physical request bound reached; remaining samples are unrun')
            budget['reserved']+=1;save(budgetpath,budget)
            append(OUT/'generation_requests.jsonl',start)
        begun=time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(1800,connect=30),trust_env=False) as client:
                response=await client.post(self.plan['endpoint']+'/chat/completions',json=payload)
            try: body=response.json()
            except ValueError: body={'non_json_body':response.text}
            spec=wire(location.with_suffix('.response.json.gz'),body)
            end=dict(start,event='end',unix=time.time(),seconds=time.monotonic()-begun,
                     status_code=response.status_code,response=spec,usage=body.get('usage'),
                     finish_reasons=[c.get('finish_reason') for c in body.get('choices',[])],
                     choices_count=len(body.get('choices',[])),outcome='received')
            append(OUT/'generation_requests.jsonl',end); self.records.append(end)
            if response.status_code>=500:
                raise ServiceFailure(f'Common generation service HTTP{response.status_code}: {str(body)[:500]}')
            if response.status_code!=200:
                raise PhysicalRequestFailure(f'HTTP{response.status_code}: {str(body)[:500]}')
            if len(body.get('choices',[]))!=payload.get('n',1):
                raise PhysicalRequestFailure('Wrong completion count')
            return body
        except (PhysicalRequestFailure,BudgetExceeded,StudyBudgetExceeded,ServiceFailure):
            raise
        except BaseException as exc:
            append(OUT/'generation_requests.jsonl',dict(start,event='end',unix=time.time(),
                seconds=time.monotonic()-begun,outcome='unknown',error_type=type(exc).__name__,usage=None))
            raise OutcomeUnknown(f'Generation outcome unknown for {rid}') from exc

    def summary(self):
        known=[r['usage'] for r in self.records if isinstance(r.get('usage'),dict)]
        return dict(calls=len(self.records),prompt_tokens=sum(u.get('prompt_tokens',0) for u in known),
            completion_tokens=sum(u.get('completion_tokens',0) for u in known),
            unknown_usage_calls=sum(not isinstance(r.get('usage'),dict) for r in self.records),
            image_exposures=sum(r['image_count']*r['n'] for r in self.records),
            model_http_seconds=sum(r['seconds'] for r in self.records),
            length_choices=sum(f=='length' for r in self.records for f in r['finish_reasons']),
            request_ids=[r['request_id'] for r in self.records])

async def simple(case,arm,plan,rec):
    from src.t029.bridge import build_qa,parse_navigation
    source=case['input'];question=source['question']
    if arm=='C_hybrid':
        ranking=json.loads((ART/'rankings'/(case['sample_id']+'.json')).read_text())
        selected=ranking['selected_reader_pages'];overview=''
        trace={'candidate_source':'full_text_BM25_plus_full_page_ColQwen_RRF60','ranking':ranking}
    else:
        if arm=='A_sd':
            pages=json.loads(Path(case['summary_path']).read_text())['pages']
            candidates=case['candidate_pages']
            cards={str(p):pages[str(p)]['summary'] for p in candidates if str(p) in pages}
        else:
            data=json.loads((ART/'cards'/arm/(case['sample_id']+'.json')).read_text())
            cards=data['cards'];candidates=data['candidate_pages']
        formatted=''.join(f'Page {p}: {cards[str(p)]}\n\n' for p in sorted(candidates) if str(p) in cards and cards[str(p)])
        prompt=(ROOT/'prompts/page_retrieval_prompt.txt').read_text().format(PAGE_SUMMARIES=formatted,USER_QUERY=question)
        response=await rec.complete(dict(messages=[dict(role='user',content=prompt)],temperature=.6,top_p=.95,
                                         top_k=20,min_p=0),'navigation')
        choice=response['choices'][0];raw=choice['message'].get('content') or ''
        selected,overview=parse_navigation(raw,0,choice.get('finish_reason'))
        trace={'candidate_pages':candidates,'navigation_raw':raw,'navigation_finish_reason':choice.get('finish_reason'),
               'document_summary':overview,'raw_selected_pages':selected}
    qa=build_qa(source,selected,overview,'c0n0o0q0',{})
    # Same original-page reader and label/image alignment as T029. No new fallback pages.
    response=await rec.complete(dict(messages=[dict(role='user',content=qa['content'])],
        temperature=.1,top_p=.001,repetition_penalty=1.05),'qa')
    choice=response['choices'][0];raw=choice['message'].get('content') or ''
    final=extract_final(raw,finish_reason=choice.get('finish_reason'))
    return dict(predicted_answer=final['answer'],execution_status='success' if final['status']=='success' else 'failed',
        final_extraction=final,raw_final_response=raw,final_finish_reason=choice.get('finish_reason'),
        pages_for_qa=qa['pages'],image_sha256=qa['image_sha256'],trace=trace)

async def worker(arm,split,limit=None):
    plan,ph,cases=load_plan()
    if arm not in plan['arms']:
        raise ValueError('Arm not frozen')
    directory=OUT/'arms'/arm; directory.mkdir(parents=True,exist_ok=True)
    existing=rows(directory/'results.jsonl')
    done={r['sample_id'] for r in existing}
    if len(done)!=len(existing) or any(r['plan_sha256']!=ph for r in existing):
        raise ValueError('Duplicate or foreign results')
    journal=[r for r in rows(OUT/'generation_requests.jsonl') if r['arm']==arm]
    starts={r['request_id']:r for r in journal if r['event']=='start'}
    ends={r['request_id']:r for r in journal if r['event']=='end'}
    if starts.keys()!=ends.keys() or any(r['outcome']=='unknown' for r in ends.values()):
        raise OutcomeUnknown('Unsettled prior physical request; inspect before resume')
    completed_events={r['sample_id'] for r in rows(directory/'samples.jsonl') if r['event']=='end'}
    began={r['sample_id'] for r in rows(directory/'samples.jsonl') if r['event']=='start'}
    if began-completed_events or completed_events!=done:
        raise OutcomeUnknown('Unsettled prior sample; inspect before resume')
    selected=[c for c in cases if c['split']==split]
    if limit: selected=selected[:limit]
    for case in selected:
        if case['sample_id'] in done: continue
        for path,expected in plan['_case_resources'].get(case['sample_id'],{}).items():
            if sha(path)!=expected:raise ValueError(f'Changed per-case source resource: {path}')
        for path,expected in [(case['pdf_path'],case['pdf_sha256']),(case['summary_path'],case['summary_sha256'])]:
            if sha(path)!=expected: raise ValueError('Input asset changed')
        begin=time.monotonic(); rec=Recorder(plan,ph,case,arm)
        append(directory/'samples.jsonl',dict(event='start',sample_id=case['sample_id'],plan_sha256=ph,unix=time.time()))
        error=None
        try:
            if arm=='B_doclens':
                from src.t045.doclens_adapter import run
                result=await run(public_case(case),dict(plan,seed=case['seed']),rec)
            elif arm=='D_docpilot':
                from src.t045.docpilot_adapter import run
                result=await run(public_case(case),dict(plan,seed=case['seed'],artifact_dir=str(ART),
                    workspace_dir=str(ART/'docpilot_workspaces'/case['sample_id'])),rec)
            else:
                result=await simple(public_case(case),arm,plan,rec)
        except (OutcomeUnknown,StudyBudgetExceeded,ServiceFailure):
            raise
        except BaseException as exc:
            if isinstance(exc,(KeyboardInterrupt,SystemExit)): raise
            error=traceback.format_exc()
            result=dict(predicted_answer='',execution_status='failed',pages_for_qa=[],
                        error_type=type(exc).__name__,error=str(exc))
        fullpath=ART/'traces'/arm/(case['sample_id']+'.json')
        save(fullpath,dict(result,error_traceback=error))
        compact={k:v for k,v in result.items() if k in ('predicted_answer','execution_status','final_extraction',
            'final_finish_reason','pages_for_qa','error_type','error')}
        row=dict(compact,sample_id=case['sample_id'],arm=arm,split=case['split'],group=case['group'],
            pdf_sha256=case['pdf_sha256'],input_sha256=digest(case['input']),plan_sha256=ph,
            trace_path=str(fullpath),trace_sha256=sha(fullpath),elapsed_seconds=time.monotonic()-begin,**rec.summary())
        append(directory/'results.jsonl',row)
        append(directory/'samples.jsonl',dict(event='end',sample_id=case['sample_id'],plan_sha256=ph,unix=time.time()))
        print(json.dumps({k:row[k] for k in ('sample_id','arm','split','execution_status','calls','elapsed_seconds')}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--split',choices=['interface','formal'],required=True)
    p.add_argument('--limit',type=int);a=p.parse_args()
    asyncio.run(worker(a.arm,a.split,a.limit))

if __name__=='__main__': main()
