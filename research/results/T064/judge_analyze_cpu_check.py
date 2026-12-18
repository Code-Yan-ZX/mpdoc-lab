"""Isolated CPU fixtures. No inference, network client, private-real-data, or GPU."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
import tempfile
import time
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.t064 import analyze as a, judge as j
from src.t064.common import digest, encoded, save, sha, rows

checks = []
def check(name, condition):
    if not condition:
        raise AssertionError(name)
    checks.append(name)

def forbidden_client():
    raise AssertionError('A network client must never be constructed by CPU fixtures')

with tempfile.TemporaryDirectory(prefix='t064_judge_analyze_cpu_') as tmp:
    root = Path(tmp); out=root/'out'; art=root/'art'; out.mkdir(); art.mkdir()
    public=[]; truth=[]
    for i in range(1091):
        sid=f'cpu-{i:04d}'; group=('single','multi','NA','unannotated')[i%4]
        case=dict(sample_id=sid, split='formal', doc_id=f'doc-{i%135}', question=f'question {i}',
                  pdf_sha256=f'{i%133:064x}', n_pages=1, pages=[dict(width=100,height=200)],
                  t063_exposure='formal' if i<14 else None, source_correction={'cpu':True} if i<9 else None)
        public.append(case)
        truth.append(dict(sample_id=sid, split='formal', pdf_sha256=case['pdf_sha256'],
                          total_pages=1, group=group, input=dict(doc_id=case['doc_id'],question=case['question'],
                          answer='synthetic private', evidence_pages=[])))
    public_path=root/'public.jsonl'; truth_path=root/'truth.jsonl'
    public_path.write_bytes(b''.join(encoded(c)+b'\n' for c in public))
    truth_path.write_bytes(b''.join(encoded(c)+b'\n' for c in truth))
    plan=dict(experiment='T064', questions=1091, arms=['base','insight'],
              public_cases_path=str(public_path), truth_path=str(truth_path),
              manifest={str(public_path):sha(public_path)}, private_manifest={str(truth_path):sha(truth_path)},
              max_judge_requests=2182, judge_deadline_unix=time.time()+3600,
              limits={'workers':2},judge_contract=j.standing.CONTRACT,physical_pdfs=133)
    plan_path=root/'plan.json'; save(plan_path,plan); ph=sha(plan_path)
    save(out/'interface_gate.json',dict(plan_sha256=ph,passed=False))
    def result(case,arm,known=True,requests=None):
        return dict(sample_id=case['sample_id'],arm=arm,split='formal',doc_id=case['doc_id'],
                    pdf_sha256=case['pdf_sha256'],case_sha256=digest(case),plan_sha256=ph,
                    predicted_answer='',execution_status='failed',outcome_known=known,
                    known_execution_failure=known,physical_request_ids=requests or [],
                    seconds=0,metrics={},extra_fields={})
    def publish(results):
        for r in results:
            env=dict(schema=1,identity={k:r[k] for k in ('plan_sha256','sample_id','arm','case_sha256')},
                     result=dict(r),author_result=None)
            path=art/f"{r['sample_id']}-{r['arm']}.json.gz"
            path.write_bytes(gzip.compress(encoded(env),mtime=0))
            r['author_artifact']=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)
        (out/'results.jsonl').write_bytes(b''.join(encoded(r)+b'\n' for r in results))
    partial=[result(public[0],'base'),result(public[1],'insight',False)]
    publish(partial)
    graded=j.grade(plan_path,out=out,art=art,client_factory=forbidden_client)
    check('gate-failed grade expected2182 and incomplete',graded['expected_results']==2182 and graded['status']=='INCOMPLETE')
    labels=rows(out/'judgments.jsonl')
    check('known failure int0; unknown null',type(labels[0]['score']) is int and labels[0]['score']==0 and labels[1]['score'] is None)
    before=(out/'judgments.jsonl').read_bytes()
    j.grade(plan_path,out=out,art=art,client_factory=forbidden_client)
    check('rerun preserves unknown without dispatch or duplicate labels',before==(out/'judgments.jsonl').read_bytes() and not (out/'judge_requests.jsonl').exists())
    original_read_bytes=Path.read_bytes
    def guarded_read_bytes(self):
        if self.resolve()==truth_path.resolve():
            raise AssertionError('analyze must not read private truth')
        return original_read_bytes(self)
    Path.read_bytes=guarded_read_bytes
    try:
        s=a.analyze(plan_path,out=out,art=art,report_path=root/'partial-report.md')
    finally:
        Path.read_bytes=original_read_bytes
    check('analysis does not open private truth',True)
    check('missing and unknown retain full1091 denominator without point',s['expected_results']==2182 and not s['formal_effects_reported'] and s['formal']['arms']['base']['planned_cases']==1091 and s['formal']['arms']['base']['accuracy'] is None and s['formal']['arms']['base']['accuracy_bounds']==[0,1090/1091])
    check('historical14/remainder1077 and corrected9 diagnostics',s['diagnostics']['t063_exposed']['planned_cases']==14 and s['diagnostics']['historical_remainder']['planned_cases']==1077 and s['diagnostics']['source_corrected']['planned_cases']==9)
    bad=[dict(l) for l in labels]; bad[0]['score']=False
    (out/'judgments.jsonl').write_bytes(b''.join(encoded(l)+b'\n' for l in bad))
    try:
        a.analyze(plan_path,out=out,art=art,report_path=root/'bad-report.md')
        raise AssertionError('Boolean failure score accepted')
    except ValueError as exc:
        check('boolean false rejected as settled int score','overlay' in str(exc))
    (out/'judgments.jsonl').unlink()
    # All2182 settled failure overlays exercise complete denominator and report branch.
    complete=[result(c,arm,requests=[1] if c is public[0] and arm=='base' else []) for c in public for arm in ('base','insight')]
    publish(complete)
    payload=dict(prompt_token_ids=[1,2],source_prompt_ids=[1,3,2],images=[],sampling_params={},messages=[],tools=[])
    request=art/'native.request.json.gz'; request.write_bytes(gzip.compress(encoded(payload),mtime=0))
    spec=lambda p:dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
    start=dict(event='start',plan_sha256=ph,sample_id=public[0]['sample_id'],arm='base',split='formal',
               case_sha256=digest(public[0]),request_id=1,payload_sha256=digest(payload),request=spec(request),
               prompt_tokens=2,images=0,owner_id='cpu-owner')
    identity={k:start[k] for k in ('plan_sha256','sample_id','arm','case_sha256','request_id','payload_sha256')}
    wire=dict(identity=identity,request_id=1,backend_request_id='cpu-backend',prompt_token_ids=[1,3,2],finished=True,
              usage=dict(prompt_tokens=3,completion_tokens=2),output=dict(token_ids=[4,5],text=''))
    response=art/'native.response.json.gz'; response.write_bytes(gzip.compress(encoded(wire),mtime=0))
    end={**{k:v for k,v in start.items() if k not in ('request','prompt_tokens','images')},'event':'end',
         'outcome':'received','usage':wire['usage'],'response':spec(response),
         'backend_expanded_prompt_matches_source':True,'seconds':.25}
    (out/'generation_events.jsonl').write_bytes(encoded(start)+b'\n'+encoded(end)+b'\n')
    records=art/'event_records';records.mkdir()
    for event in (start,end):save(records/f"000001.{event['event']}.json",event)
    save(out/'interface_gate.json',dict(plan_sha256=ph,passed=True))
    save(out/'active_owner.json',dict(state='released'))
    (out/'owner_receipts.jsonl').write_bytes(encoded(dict(plan_sha256=ph,owner_id='cpu-owner',released=True,seconds=1.5))+b'\n')
    save(out/'workflow_started.json',dict(unix=1000)); save(out/'workflow_complete.json',dict(unix=1004))
    graded=j.grade(plan_path,out=out,art=art,client_factory=forbidden_client)
    check('all2182 zero overlays settle with0 judge requests',graded['status']=='COMPLETE' and graded['judgments']==2182 and graded['physical_judge_requests']==0)
    s=a.analyze(plan_path,out=out,art=art,report_path=root/'complete-report.md')
    check('complete1091 paired statistics and133 PDF clusters',s['complete'] and s['formal_effects_reported'] and s['formal']['arms']['base']['accuracy']==0 and s['formal']['insight_minus_base']['ties']==1091 and s['formal']['insight_minus_base']['bootstrap']['clusters']==133 and s['formal']['insight_minus_base']['pdf_paired_bootstrap_95ci_pp']==[0,0])
    check('T064 native identity envelope and real expanded token cost',s['physical_generation']['prompt_tokens']['total']==3 and s['physical_generation']['completion_tokens']['total']==2 and s['physical_generation']['submitted_prompt_token_ids']['total']==2)
    check('owner and final workflow wall separate from native seconds',s['runtime']['owned_phase_wall_seconds']['total']==1.5 and s['runtime']['workflow_wall_seconds']==4 and s['physical_generation']['request_seconds_sum']['total']==.25)
    report=(root/'complete-report.md').read_text()
    check('all required report sections present',all('## '+h in report for h in ('SUMMARY','RESULTS','DEVIATIONS','ANOMALIES','OWN ANALYSIS','QUESTIONS')))
    # Unequal question counts in same PDF remain one physical cluster.
    tiny={'a':{'pdf_sha256':'pdf1'},'b':{'pdf_sha256':'pdf1'},'c':{'pdf_sha256':'pdf2'}}
    tl={(sid,arm):{'score':int(arm=='insight')} for sid in tiny for arm in ('base','insight')}
    b=a.bootstrap(list(tiny),tiny,tl)
    check('PDF aliases cluster together and paired constant effect invariant',b['bootstrap']['clusters']==2 and b['pdf_paired_bootstrap_95ci_pp']==[100,100])

receipt=dict(status='PASS',checks=checks,count=len(checks),script_sha256=sha(__file__),
             judge_sha256=sha(ROOT/'src/t064/judge.py'),analyze_sha256=sha(ROOT/'src/t064/analyze.py'),
             no_network_client_constructed=True,no_model_or_gpu=True,synthetic_only=True,
             limitations='Fixtures verify bookkeeping/contracts, not real checkpoint behavior or real standing labels.')
save(ROOT/'research/results/T064/judge_analyze_cpu_check.json',receipt)
print(json.dumps(receipt,ensure_ascii=False))
