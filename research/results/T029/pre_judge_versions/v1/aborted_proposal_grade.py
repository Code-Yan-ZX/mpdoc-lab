"""Locked, incremental, resumable standing-judge grading for T029.

Default check never calls an API. Only exact same-case/GT/final-text judgments
are shared. Unknown or failed physical judge requests are never retried.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import threading
import time

from src.t021.judge import Journal, Wrapper
from src.t024.grade import (ROOT, EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper,
                           digest, save, sha, valid_raw as _legacy_valid_raw, verified_probe)
from src.t028.grade import analysis_case
OUT = ROOT / 'research/results/T029'


def valid_raw(source, case, prediction):
    """Match evidence identity using the unchanged evaluator's canonical rule.

    Original annotations, case fingerprints and legacy modules stay untouched.
    The evaluator itself emits sorted, unique evidence pages, even when the
    frozen annotation lists duplicate pages or lists pages in another order.
    """
    from evaluation.evaluate_responses import normalize_pages
    sample = case['input']
    canonical_case = {**case, 'input': {**sample, 'evidence_pages': list(normalize_pages(sample.get('evidence_pages', [])))}}
    return _legacy_valid_raw(source, canonical_case, prediction)


def read_rows(path):
    path = Path(path)
    if not path.exists(): return []
    with path.open('rb') as f:
        fcntl.flock(f, fcntl.LOCK_SH); data = f.read()
    if data and not data.endswith(b'\n'): raise RuntimeError(f'Incomplete JSONL: {path}')
    return [json.loads(s) for s in data.decode().splitlines() if s.strip()]


def atomic_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.replace(temporary,path)


def append(path, value, lock=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())


class Tail:
    """Read each appended byte once, under the producer's shared file lock."""
    def __init__(self): self.offsets={}
    def read(self,path):
        path=Path(path)
        if not path.exists():return []
        old=self.offsets.get(str(path),0)
        with path.open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_SH)
            if os.fstat(f.fileno()).st_size<old:raise RuntimeError(f'Append log truncated: {path}')
            f.seek(old);data=f.read()
        if data and not data.endswith(b'\n'):raise RuntimeError(f'Incomplete locked JSONL: {path}')
        rows=[json.loads(s) for s in data.decode().splitlines() if s.strip()]
        self.offsets[str(path)]=old+len(data);return rows


def load_plan(args):
    path=Path(args.plan); plan=json.loads(path.read_text()); ph=sha(path)
    freeze=json.loads((path.parent/'freeze.json').read_text())
    if freeze['plan_sha256']!=ph or sha(EVALUATOR)!=EVALUATOR_SHA256:raise ValueError('Plan/evaluator freeze differs')
    for group in ('sources','resources'):
        bindings=freeze.get(group,{})
        entries=bindings.items() if isinstance(bindings,dict) else ((r['path'],r['sha256']) for r in bindings)
        for source,expected in entries:
            source=Path(source);source=source if source.is_absolute() else ROOT/source
            expected=expected.get('sha256') if isinstance(expected,dict) else expected
            if sha(source)!=expected:raise ValueError(f'Frozen generation source/resource changed: {source}')
    cohort=read_rows(path.parent/'cohort.jsonl')
    if cohort!=plan['cases'] or sha(path.parent/'cohort.jsonl')!=plan['cohort_sha256']:raise ValueError('Cohort changed')
    cases={r['sample_id']:r for r in cohort}
    if len(cases)!=len(cohort):raise ValueError('Duplicate cases')
    arms=plan['arms']
    if len(set(arms))!=len(arms):raise ValueError('Duplicate arms')
    for case in cases.values():
        private=analysis_case(case)['input']
        if any(case['input'][k]!=private[k] for k in ('doc_id','question')):raise ValueError('GT/public identity mismatch')
        if not all(k in private for k in ('answer','evidence_pages')):raise ValueError('Missing private GT')
        for rep,values in case['replica_arms'].items():
            if int(rep) not in (1,2,3) or not values or len(set(values))!=len(values) or set(values)-set(arms):raise ValueError('Invalid planned replica arms')
    if len(planned_keys(cases))!=plan['expected_jobs']:raise ValueError('Planned job count mismatch')
    if sum(len(c['replica_arms']['1']) for c in cases.values())!=plan['expected_primary_jobs']:raise ValueError('Primary job count mismatch')
    if any(c['replica_arms']['1']!=arms for c in cases.values()):raise ValueError('Main cohort missing an arm')
    if plan['config']['judge']!=JUDGE or plan['config']['evaluator_sha256']!=EVALUATOR_SHA256:raise ValueError('Standing judge contract changed')
    gf=path.parent/'grading_freeze.json'
    if gf.exists():
        bound=json.loads(gf.read_text())
        if bound['plan_sha256']!=ph:raise ValueError('Grading freeze plan differs')
        for source,expected in bound['sources'].items():
            q=Path(source);q=q if q.is_absolute() else ROOT/q
            if sha(q)!=expected:raise ValueError(f'Grading/stat source changed: {source}')
    return plan,ph,cases


def planned_keys(cases):
    return {(sid,int(rep),arm) for sid,c in cases.items() for rep,arms in c['replica_arms'].items() for arm in arms}


def result_paths(args,cases):
    if getattr(args,'results',None):return [Path(args.results)]
    entries=sorted({(int(rep),arm) for c in cases.values() for rep,arms in c['replica_arms'].items() for arm in arms})
    return [Path(args.plan).parent/'arms'/f'r{rep}'/arm/'results.jsonl' for rep,arm in entries]


def result_key(row):return row['sample_id'],int(row['replica']),row['arm']


def validate_result(row,cases,expected,ph,trace=True):
    key=result_key(row)
    if key not in expected or row.get('plan_sha256')!=ph or row.get('input')!=cases[key[0]]['input']:raise ValueError(f'Generation binding differs: {key}')
    if row.get('execution_status') not in ('success','failed') or not isinstance(row.get('predicted_answer'),str):raise ValueError(f'Invalid result: {key}')
    if row['execution_status']=='success' and not row['predicted_answer'].strip():raise ValueError('Empty successful answer')
    expected_gpu=3-cases[key[0]]['gpu_assignment'] if key[1]==2 else cases[key[0]]['gpu_assignment']
    if row.get('gpu_id')!=expected_gpu:raise ValueError(f'Unexpected GPU assignment: {key}')
    if trace and sha(row['trace_path'])!=row['trace_sha256']:raise ValueError(f'Trace changed: {key}')
    return key


def indexed_results(args,cases,ph):
    expected=planned_keys(cases); found={}
    for path in result_paths(args,cases):
        for row in read_rows(path):
            key=validate_result(row,cases,expected,ph)
            if key in found:raise ValueError(f'Duplicate generation: {key}')
            found[key]=row
    return found


def fingerprint(row,case):
    return digest(dict(sample_id=row['sample_id'],replica=row['replica'],arm=row['arm'],input=case['input'],
                       analysis_input=analysis_case(case)['input'],predicted_answer=row['predicted_answer'],
                       execution_status=row['execution_status'],plan_sha256=row['plan_sha256'],
                       seed=row.get('seed'),gpu_id=row.get('gpu_id'),endpoint=row.get('endpoint'),trace_sha256=row.get('trace_sha256'),
                       logical_physical_bindings=row.get('logical_physical_bindings')))


def validate_score(row,cases,results,ph):
    key=result_key(row)
    if key not in results or row.get('plan_sha256')!=ph or row.get('evaluator_sha256')!=EVALUATOR_SHA256 or row.get('generation_fingerprint')!=fingerprint(results[key],cases[key[0]]):raise ValueError(f'Judgment binding differs: {key}')
    if row.get('execution_failure'):
        if results[key]['execution_status']!='failed' or row.get('score')!=0 or row.get('unresolved_judge') is not False or row.get('raw_result') is not None:raise ValueError('Invalid failure-zero overlay')
    elif row.get('unresolved_judge'):
        if row.get('score') is not None:raise ValueError('Unknown judge assigned binary score')
    elif not valid_raw(row,analysis_case(cases[key[0]]),results[key]['predicted_answer']):raise ValueError(f'Invalid raw judgment: {key}')
    return key


def indexed_scores(args,cases,results,ph):
    found={}
    for row in read_rows(args.scores):
        key=validate_score(row,cases,results,ph)
        if key in found:raise ValueError('Duplicate judgment')
        found[key]=row
    return found


def prior_judgments(cases):
    from src.t028.grade import prior_judgments as previous, fingerprint as oldfp
    found=previous(cases)
    directory=ROOT/'research/results/T028'
    oldcases={r['sample_id']:r for r in read_rows(directory/'cohort.jsonl')}
    originals={}; paths={}; hashes={}
    for rep in (1,2):
        for arm in json.loads((directory/'plan.json').read_text())['arms']:
            p=directory/'arms'/f'r{rep}'/arm/'results.jsonl'
            for r in read_rows(p):originals[result_key(r)]=r;paths[result_key(r)]=p
    scorepath=directory/'judgments.jsonl'
    for line,r in enumerate(read_rows(scorepath),1):
        key=result_key(r);sid=key[0];old=oldcases.get(sid);original=originals.get(key);prediction=r.get('predicted_answer')
        if sid not in cases or not old or not original or analysis_case(old)['input']!=analysis_case(cases[sid])['input']:continue
        if r.get('generation_fingerprint')!=oldfp(original,old) or original['predicted_answer']!=prediction or not valid_raw(r,analysis_case(cases[sid]),prediction):continue
        for p in (scorepath,paths[key]):
            if str(p) not in hashes:hashes[str(p)]=sha(p)
        found.setdefault((sid,prediction),(r,dict(kind='T028_exact_same_case_answer',path=str(scorepath),line=line,
                    file_sha256=hashes[str(scorepath)],results_path=str(paths[key]),results_sha256=hashes[str(paths[key])],
                    generation_fingerprint=r['generation_fingerprint'],raw_result_sha256=digest(r['raw_result']))))
    return found


class BudgetJournal(Journal):
    """Standing Journal semantics with locked I/O and one startup ledger scan."""
    def __init__(self,path,limit):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.lock=threading.RLock()
        self.events=read_rows(path);self.limit=limit
        self.starts={};self.ends={};labels=set()
        for r in self.events:
            if r['event']=='request_start':
                if r['request_id'] in self.starts or r['label'] in labels:raise ValueError('Duplicate physical judge identity')
                self.starts[r['request_id']]=r;labels.add(r['label'])
            elif r['event']=='request_end':
                if r['request_id'] in self.ends:raise ValueError('Duplicate judge completion')
                self.ends[r['request_id']]=r
        if self.starts.keys()!=self.ends.keys():raise RuntimeError('Unknown physical judge requests; inspect before resumption, no retry')
        self.count=max(self.starts,default=0)
        if self.count>limit:raise ValueError('Judge budget already exceeded')
    def request(self,client,label,kwargs):
        with self.lock:
            if self.count>=self.limit:raise RuntimeError('Physical judge budget exhausted')
            self.count+=1;rid=self.count
            start=dict(event='request_start',request_id=rid,label=label,unix=time.time(),payload=kwargs,payload_sha256=digest(kwargs),sdk_max_retries=0)
            append(self.path,start);self.starts[rid]=start
        began=time.monotonic()
        try:
            response=client.chat.completions.create(**kwargs)
            body=dict(success=True,response=response.model_dump(mode='json'))
        except Exception as exc:body=dict(success=False,error_type=type(exc).__name__,status_code=getattr(exc,'status_code',None))
        end=dict(event='request_end',request_id=rid,label=label,unix=time.time(),seconds=time.monotonic()-began,**body)
        append(self.path,end)
        with self.lock:self.ends[rid]=end
        if not body['success']:raise RuntimeError('Judge transport failed; no automatic retry')
        return response


class Engine:
    def __init__(self,args):
        self.args=args;self.plan,self.ph,self.cases=load_plan(args);self.expected=planned_keys(self.cases)
        self.results={};self.scores={};self.tail=Tail();self.lock=threading.RLock();self.client=None
        self.paths=result_paths(args,self.cases);self.journal=BudgetJournal(args.judge_requests,self.plan['config']['new_judge_limit'])
        self.old=prior_judgments(self.cases)
        self.labels={r['label']:r for r in self.journal.starts.values()}
        self.refresh()
        from evaluation.evaluate_responses import normalize_pages
        self.exact={};self.by_question=defaultdict(list)
        for c in self.cases.values():
            s=analysis_case(c)['input'];key=(s['doc_id'],s['question'],normalize_pages(s['evidence_pages']))
            if key in self.exact and self.exact[key]!=s:raise ValueError('Ambiguous exact GT')
            self.exact[key]=s;self.by_question[s['doc_id'],s['question']].append(s)
    def refresh(self):
        for p in self.paths:
            for row in self.tail.read(p):
                key=validate_result(row,self.cases,self.expected,self.ph)
                if key in self.results:raise ValueError('Duplicate generation')
                self.results[key]=row
        for row in self.tail.read(self.args.scores):
            key=validate_score(row,self.cases,self.results,self.ph)
            if key in self.scores:raise ValueError('Duplicate judgment')
            self.scores[key]=row
            if valid_raw(row,analysis_case(self.cases[key[0]]),row['predicted_answer']):
                self.old.setdefault((key[0],row['predicted_answer']),(row,dict(kind='T029_existing_same_case_answer',path=str(self.args.scores.resolve()),raw_result_sha256=digest(row['raw_result']),generation_fingerprint=row['generation_fingerprint'])))
    def selected(self):
        ids=set(self.args.sample_ids or self.cases);reps=set(self.args.replicas or (1,2,3))
        if ids-self.cases.keys():raise ValueError('Unknown case requested')
        return {k for k in self.expected if k[0] in ids and k[1] in reps}
    def ready(self):
        selected=self.selected();out=set()
        for sid,c in self.cases.items():
            for rep,arms in c['replica_arms'].items():
                keys={(sid,int(rep),a) for a in arms}&selected
                if keys and keys<=self.results.keys():out.update(keys-self.scores.keys())
        return out
    def run_batch(self,keys):
        from evaluation.evaluate_responses import process_item
        groups=defaultdict(list)
        for k in sorted(keys):
            r=self.results[k];groups[k[0],r['predicted_answer'],r['execution_status']].append(k)
        def work(group):
            sid,pred,status=group;raw=None;truncated=False;failure=status=='failed';valid=True
            if failure:source=dict(kind='execution_failure_zero',physical_request=False)
            elif (sid,pred) in self.old:
                previous,source=self.old[sid,pred];raw=previous['raw_result']
            else:
                label=f'T029:{self.ph}:{sid}:{digest(dict(prediction=pred))}'
                if label in self.labels:
                    start=self.labels[label];wrapper=ReplayWrapper(start,self.journal.ends[start['request_id']])
                    source=dict(kind='completed_journal_replay',request_id=start['request_id'],path=str(self.args.judge_requests.resolve()))
                else:
                    wrapper=Wrapper(self.client,self.journal,label);source=dict(kind='new_judge',label=label,path=str(self.args.judge_requests.resolve()))
                s=analysis_case(self.cases[sid])['input']
                raw=process_item(dict(input=s,final_answer=pred,processed_response=pred),wrapper,JUDGE['model'],self.exact,self.by_question,512,0.,True)
                truncated=wrapper.truncated
                candidate=dict(raw_result=raw,execution_status='success',execution_failure=False,unresolved_judge=False,judge_truncated=truncated,judge_model=JUDGE['model'],judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,evaluator_sha256=EVALUATOR_SHA256,sample_id=sid,predicted_answer=pred,score=raw.get('score') if raw else None,raw_judge_score=raw.get('score') if raw else None)
                valid=valid_raw(candidate,analysis_case(self.cases[sid]),pred)
            for k in groups[group]:
                result=self.results[k];c=self.cases[sid]
                row=dict(sample_id=sid,replica=k[1],arm=k[2],predicted_answer=pred,execution_status=status,
                    generation_fingerprint=fingerprint(result,c),input_sha256=digest(analysis_case(c)['input']),plan_sha256=self.ph,
                    evaluator_sha256=EVALUATOR_SHA256,score=0 if failure else raw['score'] if valid else None,
                    raw_judge_score=raw.get('score') if raw else None,raw_result=raw,execution_failure=failure,unresolved_judge=not valid,
                    judge_truncated=truncated,judge_model=JUDGE['model'],judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,
                    judgment_source=source,automatic_retry=False,utc=datetime.now(timezone.utc).isoformat())
                append(self.args.scores,row)
            return dict(sample_id=sid,aliases=len(groups[group]),source=source['kind'],unresolved=not valid)
        with ThreadPoolExecutor(max_workers=self.args.workers) as pool:
            for future in as_completed([pool.submit(work,g) for g in groups]):print(json.dumps(future.result()),flush=True)
        self.refresh()
        if any(r.get('unresolved_judge') for r in self.scores.values()):raise RuntimeError('Unresolved judge result; no automatic retry')
    def execute(self):
        if self.args.mode=='check':
            return dict(plan_sha256=self.ph,expected=len(self.selected()),available=len(self.results),scored=len(self.scores),ready=len(self.ready()),physical_judge_requests=self.journal.count,api_allowed=False,probe=verified_probe())
        if any(r.get('unresolved_judge') for r in self.scores.values()):raise RuntimeError('Existing unresolved judge outcome; inspect, no retry')
        gf=self.args.plan.parent/'grading_freeze.json'
        if not gf.exists():raise ValueError('Grading/stat source freeze required before real judge')
        manifest=dict(version='T029_standing_judge_v1',plan_sha256=self.ph,grading_freeze_sha256=sha(gf),judge=JUDGE,evaluator_sha256=EVALUATOR_SHA256,new_physical_limit=self.journal.limit,automatic_retries=0,probe=verified_probe(),io_policy='single persistent engine; locked incremental tail; one startup journal scan')
        mp=self.args.plan.parent/'grading_manifest.json'
        if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError('Grading manifest differs')
        save(mp,manifest)
        import httpx
        from openai import OpenAI
        self.client=OpenAI(api_key=self.args.api_key_file.read_text().strip(),base_url=self.args.base_url,max_retries=0,timeout=120,http_client=httpx.Client(trust_env=False,follow_redirects=False))
        try:
            while True:
                self.refresh();ready=self.ready()
                if ready:self.run_batch(ready)
                progress=dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),expected=len(self.selected()),generated=len(self.results),scored=len(self.scores),physical_judge_requests=self.journal.count,unresolved=sum(bool(s.get('unresolved_judge')) for s in self.scores.values()),state='complete' if self.selected()<=self.scores.keys() else 'watching')
                atomic_save(self.args.plan.parent/'grading_progress.json',progress);print(json.dumps(progress),flush=True)
                if self.selected()<=self.scores.keys():return progress
                if not self.args.watch:raise RuntimeError('Requested generations incomplete; use --watch to wait without rerunning')
                time.sleep(self.args.poll_seconds)
        finally:self.client.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',nargs='?',choices=('check','grade'),default='check')
    p.add_argument('--plan',type=Path,default=OUT/'plan.json');p.add_argument('--results',type=Path)
    p.add_argument('--scores',type=Path,default=OUT/'judgments.jsonl');p.add_argument('--judge-requests',type=Path,default=OUT/'judge_requests.jsonl')
    p.add_argument('--sample-ids',nargs='*');p.add_argument('--replicas',nargs='+',type=int)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--watch',action='store_true');p.add_argument('--poll-seconds',type=float,default=10.)
    p.add_argument('--base-url',default='https://llm-api.net/v1');p.add_argument('--api-key-file',type=Path,default=Path('/home/yzx/doct/artifacts/secrets/gpt6luna_key'))
    return p


def main():
    a=parser().parse_args()
    if a.workers<1 or a.poll_seconds<=0:raise ValueError('Invalid worker/poll limits')
    a.scores.parent.mkdir(parents=True,exist_ok=True)
    with a.scores.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(Engine(a).execute(),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
