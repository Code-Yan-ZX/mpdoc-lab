"""Offline complete-cohort, two-ledger audit and T048 fixed-cohort analysis.

Requires a complete T049 receipt and an externally anchored T049 plan SHA.
No model/judge client is created, no score is emitted on missing/invalid data.
"""
import argparse
import collections
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path
sys.path.insert(0, '/home/yzx/doct/mpdoc-lab')
from src.t048.common import ROOT, rows, sha, save
from src.t048 import grade as old, analysis
from src.t049 import grade as continuation

OUT=ROOT/'research/results/T049'
T048=ROOT/'research/results/T048'


def require(value,message):
    if not value:raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-sha256',required=True)
    args=parser.parse_args()
    ph=args.plan_sha256
    require(sha(OUT/'plan.json')==ph,'External T049 plan anchor differs')
    complete=json.loads((OUT/'grading_complete.json').read_text())
    require(complete['plan_sha256']==ph and complete['cases_per_arm']==166,'Completion receipt mismatch')
    require(sha(OUT/'judgments.jsonl')==complete['judgments_sha256'] and sha(OUT/'judge_requests.jsonl')==complete['journal_sha256'],'Completion snapshot differs')
    watched=[OUT/'plan.json',OUT/'grading_complete.json',OUT/'judgments.jsonl',OUT/'judge_requests.jsonl',OUT/'judge_budget.json',
             T048/'judgments.jsonl',T048/'judge_requests.jsonl',T048/'generation_audit.json',T048/'generation_requests.jsonl',
             *(T048/'arms'/arm/'results.jsonl' for arm in old.ARMS)]
    before={str(p):sha(p) for p in watched}
    p,data=continuation.verify()
    plan,old_ph,public,truth,refs,results,old_labels,starts,ends,settled,reused,failures,pending=data
    require(len(settled)==100 and len(pending)==195,'T048 preserved cohort or routing differs')
    allowed={f'grade:{a}:{sid}:{old.fingerprint(results[a,sid],truth[sid])}' for a,sid in [continuation.TARGET,*pending]}
    journal=continuation.Journal(p,ph,allowed_labels=allowed)
    require(len(journal.starts)==complete['judge_requests']==196,'Unexpected total fresh judge requests')
    require(len(starts)==2 and ends[2]['status_code']==429 and old_labels[continuation.TARGET]['score'] is None
            and old_labels[continuation.TARGET]['unresolved_judge'] is True,'Old 429/unknown not preserved')
    require(journal.starts[1]['old_request_id']==2 and journal.starts[1]['payload_sha256']==starts[2]['payload_sha256'],
            'Technical replacement is not the exact old payload')
    labels=old.index_arms(rows(OUT/'judgments.jsonl'),'final T049 judgments')
    require(len(labels)==332 and set(labels)==set(results),'Fixed cohort not complete')
    _,_,prior_journal=continuation.check_old_journal()
    used=set();sources=collections.Counter()
    for key,rec in labels.items():
        arm,sid=key;t=truth[sid];result=results[key]
        ref=old.reference_entry(t,refs[sid],arm)
        with contextlib.redirect_stdout(io.StringIO()):
            if key in old_labels and key!=continuation.TARGET:
                require(old_labels[key]['unresolved_judge'] is False and rec==old_labels[key],'Old settled label not preserved')
                old.validate_prior(rec,result,t,old_ph,reference=ref,journal=prior_journal)
                sources['preserved_T048']+=1
            else:
                old.validate_prior(rec,result,t,old_ph,reference=ref,journal=journal)
                sources[rec['judgment_source']]+=1
                if rec['judgment_source']=='standing_evaluator':
                    ids=rec['judge_request_ids']
                    require(len(ids)==1 and ids[0] not in used,'Fresh physical judge attribution invalid')
                    used.add(ids[0])
                    if key==continuation.TARGET:require(ids==[1],'429 replacement assigned to wrong label')
    require(used==set(journal.starts),'Unattributed or missing fresh judge request')
    require(sources=={'preserved_T048':100,'standing_evaluator':196,'reference_judgment_reuse':10,'execution_failure_zero':26},
            'Final routing totals differ')
    audit=json.loads((T048/'generation_audit.json').read_text())
    require(audit['passed'] is True and not audit['errors'] and audit['original_T045_D_prelaunch_input_coverage_complete'] is False,
            'Generation audit invalid or prior provenance gap concealed')
    for path,value in audit['bound_output_sha256'].items():require(sha(path)==value,'Generation audit snapshot changed')
    require(627+2+len(journal.starts)<=2200 and 2+len(journal.starts)<=400,'Judge physical budget exceeded')
    prior=json.loads((OUT/'independent_prior_audit.json').read_text())
    require(prior['status']=='PASS' and prior['t048_judgments_sha256']==before[str(T048/'judgments.jsonl')]
            and prior['t048_judge_journal_sha256']==before[str(T048/'judge_requests.jsonl')]
            and prior['evaluator_sha256']==old.EVALUATOR_SHA
            and prior['independent_auditor_sha256']==sha(ROOT/'scripts/t049_independent_prior_audit.py'),
            'Independent prior replay absent or stale')
    judge_ends=list(journal.ends.values());usage=analysis.aggregate_judge_usage(judge_ends)
    recorded_usage=analysis.aggregate_judge_usage(list(ends.values()))
    with contextlib.redirect_stdout(io.StringIO()):
        summary=analysis.analyze_data(plan,list(public.values()),list(truth.values()),list(refs.values()),
            list(results.values()),list(labels.values()),plan_sha256=old_ph)
    require(summary['status']=='complete' and not summary['validation_errors'],'Full-cohort analysis refused effects')
    formal=[c for c in public.values() if c['split']=='formal']
    for arm in old.ARMS:
        total=sum(labels[arm,c['sample_id']]['score'] for c in formal)
        require(summary['effects']['formal']['arms'][arm]['correct']==total,'Independent score count disagrees')
    require(before=={str(path):sha(path) for path in watched},'Inputs changed during audit')
    summary['experiment']='T049'
    summary['technical_amendment']='T048 fixed generations; judge continued separately after a preserved HTTP 429 and expired T048 deadline.'
    summary['judge_accounting']={'original_T045_physical_calls':627,'T048_physical_calls':2,
        'T049_physical_calls':len(journal.starts),'aggregate_physical_calls':629+len(journal.starts),
        'T048_recorded_usage':recorded_usage,'T049_recorded_usage':usage,'old_429_usage_unknown':True}
    summary['generation_audit']=audit
    summary['decision']=analysis.decision(summary)
    analysis.write_report(OUT,summary)
    receipt={'status':'PASS','experiment':'T049','t049_plan_sha256':ph,'t048_plan_sha256':old_ph,
        'auditor_sha256':sha(__file__),'input_snapshot_sha256':before,'counts':dict(sources),
        'new_standing_labels_replayed':len(used),'original_429_preserved':True,'replacement_request_id':1,
        'original_plus_recovery_judge_http_calls':629+len(journal.starts),'old_429_usage_unknown':True,
        'generation_api_calls':0,'judge_api_calls':0,'summary_sha256':sha(OUT/'summary.json'),
        'limitations':['Audits source records and replays the unchanged evaluator; it does not prove judge correctness.',
            'T049 grading was a separate amendment after the T048 deadline; it was not an uninterrupted original T045 study.',
            'The original T045 DocPilot content JSON prelaunch binding gap and its unknown generation costs remain.',
            'The fixed cohort is exposed internal development data; no independent external SOTA is established.']}
    save(OUT/'independent_final_audit.json',receipt)
    print(json.dumps({'status':'PASS','records':len(labels),'new_judge_requests_replayed':len(used)}))


if __name__=='__main__':main()
