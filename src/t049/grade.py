"""Frozen, separately journaled continuation of T048 judge evaluation.

No model generation. Prepare performs only local reads; execute is explicit.
"""
from __future__ import annotations
import argparse
import fcntl
import gzip
import json
import time
from pathlib import Path
from collections import Counter
from src.t048 import grade as old
from src.t048.common import ROOT, rows, sha, digest, save, append, wire

OUT = ROOT / 'research/results/T049'
ART = Path('/home/yzx/doct/artifacts/T049')
OLD = ROOT / 'research/results/T048'
TARGET = ('B_doclens', 'mmlb-0992')
EVAL = ROOT / 'evaluation/evaluate_responses.py'
SELF = Path(__file__).resolve()


def assert_(condition, message):
    if not condition:
        raise ValueError(message)


def check_old_journal():
    events = rows(OLD / 'judge_requests.jsonl')
    starts = {e['request_id']: e for e in events if e['event'] == 'start'}
    ends = {e['request_id']: e for e in events if e['event'] == 'end'}
    assert_(len(events) == 4 and set(starts) == set(ends) == {1, 2}, 'Unexpected prior judge events')
    anchor = json.loads((OLD/'judge_budget.json').read_text())
    assert_(anchor['journal_sha256'] == sha(OLD/'judge_requests.jsonl') and anchor['reserved'] == 2, 'Old budget drift')
    for rid in starts:
        s,e=starts[rid],ends[rid]
        assert_(s['label']==e['label'] and s['attempt']==e['attempt']==1 and s['sdk_max_retries']==0, 'Old request identity drift')
        assert_(sha(s['request']['path']) == s['request']['sha256'], 'Old request bytes drift')
        with gzip.open(s['request']['path'], 'rb') as f: payload=old.strict_json(f.read())
        assert_(digest(payload)==s['payload_sha256'], 'Old request payload drift')
        assert_(sha(e['response']['path'])==e['response']['sha256'], 'Old response bytes drift')
    assert_(ends[1]['status_code']==200 and old.inspect_response(Path(ends[1]['response']['path']).read_bytes(),200)['valid'], 'Prior valid response drift')
    assert_(ends[2]['status_code']==429 and ends[2]['outcome']=='received' and ends[2]['valid_response'] is False and ends[2]['usage'] is None, '429 evidence drift')
    assert_(starts[2]['label'].startswith('grade:B_doclens:mmlb-0992:'), '429 wrong case')
    class PriorJournal:
        @staticmethod
        def _read_response(end):
            return old.inspect_response(Path(end['response']['path']).read_bytes(), end['status_code'])
    journal=PriorJournal()
    journal.labels={starts[1]['label']:[starts[1]]}
    journal.ends={1:ends[1]}
    return starts,ends,journal


def get_payload(truth, result):
    class Capture:
        value=None
        def create(self, **kwargs):
            assert_(self.value is None, 'Evaluator made multiple requests')
            self.value=kwargs
            raise RuntimeError('offline capture')
    cap=Capture()
    old.evaluate(truth, result['predicted_answer'], cap)
    assert_(cap.value is not None, 'Evaluator made no request')
    return cap.value


def inspect_inputs():
    # Scoring does not read or re-hash pages, model weights, or generation inputs.
    # Their previously completed generation audit and original frozen manifests
    # are bound separately; all data used by this evaluator is checked directly.
    plan=json.loads((OLD/'plan.json').read_text()); ph=sha(OLD/'plan.json')
    private_freeze=json.loads((OLD/'freeze.json').read_text())
    public_freeze=json.loads((OLD/'public_freeze.json').read_text())
    assert_(private_freeze['plan_sha256']==public_freeze['plan_sha256']==ph,'T048 frozen plan identity drift')
    reviewed=json.loads((OLD/'independent_frozen_input_review.json').read_text())
    assert_(reviewed['passed'] is True and reviewed['plan_sha256']==ph
            and reviewed['freeze_sha256']==sha(OLD/'freeze.json')
            and reviewed['public_freeze_sha256']==sha(OLD/'public_freeze.json'),'Prior full input review binding differs')
    private_spec=private_freeze['private_artifacts_manifest']
    assert_(sha(private_spec['path'])==private_spec['sha256'],'Private artifact manifest drift')
    private=json.loads(Path(private_spec['path']).read_text())
    assert_(not (set(plan['artifacts']) & set(private['artifacts'])),'Public/private artifact collision')
    plan['artifacts'].update(private['artifacts'])
    for name in ('public_cases','truth_cases','reference_cases','original_judge_requests'):
        spec=plan['artifacts'][name]
        assert_(sha(spec['path'])==spec['sha256'],'Actual scoring input changed: '+name)
    public_rows=rows(plan['artifacts']['public_cases']['path'])
    original_events=rows(plan['artifacts']['original_judge_requests']['path'])
    orig_starts=[e['request_id'] for e in original_events if e['event']=='start']
    orig_ends=[e['request_id'] for e in original_events if e['event']=='end']
    assert_(plan['original_judge_physical_calls']==627 and len(orig_starts)==627 and len(set(orig_starts))==627 and set(orig_starts)==set(orig_ends) and len(orig_ends)==627,'Original judge count drift')
    assert_(ph=='69344f6f50a4a55b1badb58fb778ce8cdd278d9da6b2fb4fd8d06a0ce827fdd2','T048 plan drift')
    assert_(sha(EVAL)==old.EVALUATOR_SHA,'Evaluator drift')
    audit=json.loads((OLD/'generation_audit.json').read_text())
    assert_(audit['passed'] is True and audit['split']=='all' and audit['checked_results']=={'B_doclens':166,'D_docpilot':166} and audit['errors']==[], 'Generation audit invalid')
    assert_(sha(ROOT/'scripts/t048_generation_audit.py')==audit['auditor_sha256'],'Generation auditor source changed')
    for path, expected in audit['bound_output_sha256'].items(): assert_(sha(path)==expected,'Audited generation drift')
    starts,ends,journal=check_old_journal()
    assert_(all(e['plan_sha256']==ph for e in [*starts.values(),*ends.values()]),'Old journal plan drift')
    truth=old.index_cases(rows(plan['artifacts']['truth_cases']['path']),'truth')
    refs=old.index_cases(rows(plan['artifacts']['reference_cases']['path']),'reference')
    public=old.index_cases(public_rows,'public')
    assert_(list(public)==list(truth)==list(refs),'Cohort order drift')
    results=old.index_arms([r for a in old.ARMS for r in rows(OLD/'arms'/a/'results.jsonl')],'result')
    labels=old.index_arms(rows(OLD/'judgments.jsonl'),'judgment')
    assert_(len(results)==332 and len(labels)==101 and set(labels)<=set(results),'Input counts differ')
    settled=[]; pending=[]; reused=[]; failures=[]; target=None
    for sid in public:
      for arm in old.ARMS:
        key=arm,sid; r=results[key]; t=truth[sid]
        old.validate_result(r,public[sid],t,ph)
        ref=old.reference_entry(t,refs[sid],arm)
        cached=old.reusable_reference(r,t,ref)
        rec=labels.get(key)
        if rec is not None and rec.get('unresolved_judge') is False:
            old.validate_prior(rec,r,t,ph,reference=ref,journal=journal); settled.append(key)
        elif rec is not None:
            assert_(key==TARGET and rec['score'] is None and rec['unresolved_judge'] is True and rec['judge_request_ids']==[2], 'Unexpected unresolved label')
            base=old.base_record(r,t,ph)
            assert_(all(rec.get(k)==v for k,v in base.items()),'429 label binding drift')
            assert_(digest(get_payload(t,r))==starts[2]['payload_sha256'],'429 exact payload mismatch')
            assert_(starts[2]['label']==f'grade:{arm}:{sid}:{base["generation_fingerprint"]}', '429 label mismatch')
            target=key
        elif cached is not None: reused.append(key)
        elif r['execution_status']=='failed': failures.append(key)
        else: pending.append(key)
    assert_(target==TARGET and len(settled)==100 and len(pending)==195 and len(reused)==10 and len(failures)==26,'Unexpected routing totals')
    old_label_names={s['label'] for s in starts.values()}
    for arm,sid in pending:
        label=f'grade:{arm}:{sid}:{old.fingerprint(results[arm,sid],truth[sid])}'
        assert_(label not in old_label_names,'Previously requested label cannot be reissued')
    return plan,ph,public,truth,refs,results,labels,starts,ends,settled,reused,failures,pending


def bindings(plan, starts, ends):
    paths=[OLD/'plan.json',OLD/'freeze.json',OLD/'public_freeze.json',OLD/'independent_frozen_input_review.json',OLD/'generation_audit.json', OLD/'generation_requests.jsonl', OLD/'judge_requests.jsonl', OLD/'judge_budget.json', OLD/'judgments.jsonl', OLD/'arms/B_doclens/results.jsonl',OLD/'arms/D_docpilot/results.jsonl',EVAL,SELF,ROOT/'src/t048/grade.py',ROOT/'src/t048/common.py',ROOT/'scripts/t048_generation_audit.py']
    paths += [path for path in (ROOT/'src/__init__.py', ROOT/'src/t048/__init__.py', ROOT/'src/t049/__init__.py') if path.exists()]
    paths += [Path(json.loads((OLD/'freeze.json').read_text())['private_artifacts_manifest']['path'])]
    paths += [Path(e[k]['path']) for e in starts.values() for k in ('request',)]
    paths += [Path(e['response']['path']) for e in ends.values()]
    paths += [Path(spec['path']) for spec in plan['artifacts'].values()]
    return {str(p):sha(p) for p in sorted(set(paths))}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    assert_(not (OUT/'plan.json').exists(),'Plan already frozen')
    data=inspect_inputs(); plan,ph,*_=data; starts,ends=data[7:9]
    now=time.time()
    frozen={'version':1,'experiment':'T049','purpose':'T048 standing judge technical continuation after HTTP 429',
        't048_plan_sha256':ph,'bindings':bindings(plan,starts,ends),'created_unix':now,'deadline_unix':now+12*3600,
        'original_judge_requests':627,'t048_judge_requests':2,'new_judge_cap':398,'aggregate_judge_cap':2200,
        'replacement':{'arm':TARGET[0],'sample_id':TARGET[1],'original_request_id':2,'payload_sha256':starts[2]['payload_sha256']},
        'judge':{'model':old.MODEL,'temperature':0,'max_tokens':512,'add_notanswerable':True},
        'minimum_spacing_seconds':10,
        'counts':{'case_count':166,'results':332,'old_settled':100,'old_unresolved_429':1,'reference_reuse':10,'failure_overlay':26,'never_requested':195},
        'error_policy':'No automatic retry; stop on non-200, invalid response or unknown transport; preserve old 429 and all costs',
        'technical_amendment':'New scoring deadline after original T048 deadline; no new generation',
        'verification_scope':'Existing T048 generation audit and full freeze manifests SHA-bound; scoring inputs, results, old labels, judge wires and evaluator directly checked. Pages and model weights are not re-hashed by T049.'}
    save(OUT/'plan.json',frozen)
    print(json.dumps({'prepared':True,'plan_sha256':sha(OUT/'plan.json'),'counts':frozen['counts'],'deadline_unix':frozen['deadline_unix']}),flush=True)


def verify():
    p=json.loads((OUT/'plan.json').read_text())
    assert_(p['version']==1 and p['experiment']=='T049','Plan invalid')
    assert_(p['original_judge_requests']==627 and p['t048_judge_requests']==2 and p['new_judge_cap']==398 and p['aggregate_judge_cap']==2200,'Budget contract changed')
    assert_(p['minimum_spacing_seconds']==10,'Request spacing contract changed')
    for path, value in p['bindings'].items(): assert_(sha(path)==value,'Frozen input changed: '+path)
    data=inspect_inputs(); assert_(bindings(data[0],data[7],data[8])==p['bindings'],'Frozen input set changed')
    assert_(p['replacement']['payload_sha256']==data[7][2]['payload_sha256'],'Replacement binding changed')
    return p, data


class Journal:
    """Own append-only requests; no retry for any outcome."""
    def __init__(self, plan, ph, *, allowed_labels=None, out=OUT, art=ART):
        self.plan,self.ph,self.out,self.art=plan,ph,Path(out),Path(art)
        self.allowed_labels=allowed_labels
        self.path=self.out/'judge_requests.jsonl'; self.anchor=self.out/'judge_budget.json'
        self.starts={}; self.ends={}; self.labels={}
        events=rows(self.path) if self.path.exists() else []
        if events:
            a=json.loads(self.anchor.read_text())
            assert_(a['journal_sha256']==sha(self.path) and a['plan_sha256']==ph and a['reserved']==sum(e.get('event')=='start' for e in events),'Journal anchor changed')
        for e in events:
            assert_(e['plan_sha256']==ph,'Foreign event')
            d=self.starts if e['event']=='start' else self.ends if e['event']=='end' else None
            assert_(d is not None and e['request_id'] not in d,'Duplicate journal event')
            d[e['request_id']]=e
        assert_(set(self.starts)==set(self.ends)==set(range(1,len(self.starts)+1)),'Unknown pending request')
        for rid,s in self.starts.items():
            e=self.ends[rid]
            assert_(e['outcome']=='received' and e['status_code']==200 and e['valid_response'] is True,'Prior invalid request, stop')
            assert_(s['sdk_max_retries']==0 and s.get('old_request_id')==(2 if rid==1 else None),'Retry or replacement identity drift')
            assert_(s.get('minimum_spacing_seconds')==self.plan['minimum_spacing_seconds'],'Spacing metadata drift')
            if rid>1: assert_(s['unix']-self.ends[rid-1]['unix']>=self.plan['minimum_spacing_seconds'],'Request spacing violated')
            assert_(allowed_labels is None or s['label'] in allowed_labels,'Request was not in frozen eligible set')
            assert_(sha(s['request']['path'])==s['request']['sha256'] and sha(e['response']['path'])==e['response']['sha256'],'Wire changed')
            with gzip.open(s['request']['path'],'rb') as f: payload=old.strict_json(f.read())
            assert_(digest(payload)==s['payload_sha256'] and old.inspect_response(Path(e['response']['path']).read_bytes(),200)['valid'],'Wire invalid')
            self.validate_payload(payload)
            assert_(s['label'] not in self.labels and e['label']==s['label'],'Duplicate/mismatched label')
            self.labels[s['label']]=[s]
        assert_(len(self.starts)<=plan['new_judge_cap'] and 2+len(self.starts)<=400 and 627+2+len(self.starts)<=plan['aggregate_judge_cap'],'Aggregate cap exceeded')
        if self.starts:
            assert_(self.starts[1]['label'].startswith('grade:B_doclens:mmlb-0992:') and self.starts[1]['payload_sha256']==plan['replacement']['payload_sha256'] and self.starts[1]['old_request_id']==2,'First replacement mismatch')
    @staticmethod
    def validate_payload(payload):
        assert_(set(payload)=={'model','messages','max_tokens','temperature'} and payload['model']==old.MODEL and payload['max_tokens']==512 and payload['temperature']==0,'Judge config drift')
    def _read_response(self,end):
        return old.inspect_response(Path(end['response']['path']).read_bytes(),end['status_code'])
    def event(self,e):
        append(self.path,e); save(self.anchor,{'plan_sha256':self.ph,'reserved':len(self.starts),'journal_sha256':sha(self.path)})
    def request(self,client,label,payload):
        self.validate_payload(payload)
        assert_(self.allowed_labels is None or label in self.allowed_labels,'Request not in eligible frozen set')
        if label in self.labels:
            s=self.labels[label][0]; assert_(s['payload_sha256']==digest(payload),'Replay payload drift')
            return old.objectify(self._read_response(self.ends[s['request_id']])['body'])
        rid=len(self.starts)+1
        assert_(time.time()<self.plan['deadline_unix'],'New grading deadline passed')
        assert_(rid<=self.plan['new_judge_cap'] and 2+rid<=400 and 627+2+rid<=self.plan['aggregate_judge_cap'],'Physical request budget reached')
        if rid==1:
            assert_(label.startswith('grade:B_doclens:mmlb-0992:') and digest(payload)==self.plan['replacement']['payload_sha256'],'First request is not exact 429 replacement')
        else:
            assert_(not label.startswith('grade:B_doclens:mmlb-0992:'),'Replacement already used')
            remaining_wait=self.ends[rid-1]['unix']+self.plan['minimum_spacing_seconds']-time.time()
            if remaining_wait>0:
                assert_(time.time()+remaining_wait<self.plan['deadline_unix'],'Deadline reached during request spacing')
                time.sleep(remaining_wait)
            assert_(time.time()>=self.ends[rid-1]['unix']+self.plan['minimum_spacing_seconds'],'Request spacing violated')
        assert_(time.time()<self.plan['deadline_unix'],'New grading deadline passed')
        self.art.mkdir(parents=True,exist_ok=True)
        base=self.art/'judge_wire'/f'{rid:04d}'
        s={'event':'start','request_id':rid,'label':label,'payload_sha256':digest(payload),'plan_sha256':self.ph,
           'request':wire(base.with_suffix('.request.json.gz'),payload),'old_request_id':2 if rid==1 else None,'sdk_max_retries':0,
           'minimum_spacing_seconds':self.plan['minimum_spacing_seconds'],'unix':time.time()}
        self.starts[rid]=s; self.labels[label]=[s]; self.event(s); began=time.monotonic()
        try:
            response=client.with_options(max_retries=0,timeout=min(600.,self.plan['deadline_unix']-time.time())).chat.completions.with_raw_response.create(**payload)
            data,status=response.http_response.content,response.status_code
        except Exception as exc:
            resp=getattr(exc,'response',None); data=getattr(resp,'content',None); status=getattr(resp,'status_code',None)
            e={'event':'end','request_id':rid,'label':label,'plan_sha256':self.ph,'unix':time.time(),'seconds':time.monotonic()-began,
               'outcome':'received' if isinstance(data,bytes) and type(status)==int else 'transport_unknown','status_code':status,
               'error_type':type(exc).__name__,'usage':None,'unknown_usage':True,'valid_response':False}
            if e['outcome']=='received': e['response']=old._write_bytes(base.with_suffix('.response.bin'),data)
            self.ends[rid]=e; self.event(e); raise RuntimeError('Judge error: stop without retry or label') from exc
        spec=old._write_bytes(base.with_suffix('.response.bin'),data); parsed=old.inspect_response(data,status)
        e={'event':'end','request_id':rid,'label':label,'plan_sha256':self.ph,'unix':time.time(),'seconds':time.monotonic()-began,
           'outcome':'received','status_code':status,'valid_response':parsed['valid'],'response':spec,'usage':parsed.get('usage'),
           'unknown_usage':parsed.get('usage') is None}
        self.ends[rid]=e; self.event(e)
        if not parsed['valid']: raise RuntimeError('Invalid judge response: stop')
        return old.objectify(parsed['body'])


def execute(expected_plan_sha):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert_(sha(OUT/'plan.json')==expected_plan_sha,'External plan anchor differs')
        p,data=verify(); plan,ph,public,truth,refs,results,labels,starts,ends,settled,reused,failures,pending=data
        assert_(time.time()<p['deadline_unix'],'New deadline passed')
        allowed={f'grade:{arm}:{sid}:{old.fingerprint(results[arm,sid],truth[sid])}' for arm,sid in [TARGET,*pending]}
        journal=Journal(p,expected_plan_sha,allowed_labels=allowed)
        path=OUT/'judgments.jsonl'; existing=old.index_arms(rows(path) if path.exists() else [],'T049 labels')
        assert_(set(existing)<=set(results),'Foreign T049 label')
        for key,rec in existing.items():
            arm,sid=key; ref=old.reference_entry(truth[sid],refs[sid],arm)
            if key in labels and key!=TARGET:
                assert_(digest(rec)==digest(labels[key]),'Old label overwritten')
            else: old.validate_prior(rec,results[key],truth[sid],ph,reference=ref,journal=journal)
        import httpx
        from openai import OpenAI
        client=None
        def factory():
            nonlocal client
            if client is None:
                client=OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),base_url='https://llm-api.net/v1',max_retries=0,timeout=600,http_client=httpx.Client(trust_env=False,timeout=600))
            return client
        order=[TARGET]+[k for k in results if k!=TARGET]
        try:
            for arm,sid in order:
                key=arm,sid
                if key in existing: continue
                r,t=results[key],truth[sid]; ref=old.reference_entry(t,refs[sid],arm)
                if key in labels and key!=TARGET: rec=labels[key]
                else: rec=old.grade_result(r,t,ref,ph,journal,factory)
                if rec['unresolved_judge'] or rec['score'] is None:
                    raise RuntimeError('Unresolved label, stop without filling zero')
                append(path,rec); existing[key]=rec
                print(json.dumps({'arm':arm,'sample_id':sid,'settled':True,'source':rec['judgment_source']}),flush=True)
        finally:
            if client is not None: client.close()
        assert_(len(existing)==332,'Incomplete cohort')
        save(OUT/'grading_complete.json',{'plan_sha256':sha(OUT/'plan.json'),'judgments_sha256':sha(path),'journal_sha256':sha(journal.path),
             'judge_requests':len(journal.starts),'old_429_retained':True,'completed_unix':time.time(),'cases_per_arm':166})


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true'); g.add_argument('--verify',action='store_true'); g.add_argument('--execute',action='store_true')
    p.add_argument('--plan-sha256',help='Externally recorded plan SHA; required for verification and execution')
    args=p.parse_args()
    if args.prepare: prepare()
    elif args.verify:
        assert_(args.plan_sha256 and sha(OUT/'plan.json')==args.plan_sha256,'External plan anchor differs')
        plan,_=verify(); print(json.dumps({'passed':True,'plan_sha256':sha(OUT/'plan.json'),'deadline_unix':plan['deadline_unix']}))
    else:
        assert_(args.plan_sha256,'External plan anchor required')
        execute(args.plan_sha256)
if __name__=='__main__': main()
