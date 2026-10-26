"""Metadata-only T041 fixed32 analysis; no generation or correctness judging.

All96 logical outcomes are validated against the existing durable reader and
standing-judge records. Numerical success alone remains pending a separately
bound ROOT dual-source repair receipt. Checking that receipt's provenance is
an explicit trust boundary, not an automated source-semantic certification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.t041 import grade

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T041'
ARMS=('A','B','C')
IDENTITY=('sample_id','pdf_sha256','question_sha256')
REPAIR_KIND='dual_independent_source_bound_execution_repair_certification'
REPAIR_MECHANISMS={'operand_copy','verified_unit_conversion','deterministic_execution'}


def need(ok,message):
    if not ok:raise ValueError(message)


def identities(cases):
    need(isinstance(cases,list)and len(cases)==32,'Fixed32 denominator required')
    projected=[]
    for row in cases:
        need(isinstance(row.get('sample_id'),str)and row['sample_id']and
             all(grade._hash(row.get(k))for k in IDENTITY[1:])and
             type(row.get('source_binding_eligible'))is bool,'Missing fixed physical/question/eligibility identity')
        projected.append({k:row[k]for k in (*IDENTITY,'source_binding_eligible')})
    need(len({r['sample_id']for r in projected})==len({r['pdf_sha256']for r in projected})==32,
         'Require32 distinct samples and physicalPDFs')
    need(sum(r['source_binding_eligible']for r in projected)==22,'Frozen formal cohort must retain22 eligible and10 neutral cases')
    return projected


def pair_counts(scores,left,right):
    wins=[sid for sid,row in scores.items()if row[left]==1 and row[right]==0]
    losses=[sid for sid,row in scores.items()if row[left]==0 and row[right]==1]
    return dict(wins=len(wins),losses=len(losses),net_gain=len(wins)-len(losses),
                win_sample_ids=wins,loss_sample_ids=losses)


def check_repair_receipt(receipt,candidate_ids,cases,expected_bindings):
    """Consume ROOT's source audit result; do not independently infer labels."""
    need(receipt.get('schema_version')==1 and receipt.get('kind')==REPAIR_KIND and
         receipt.get('reviewer_ids')==['external_data','runtime_runner']and
         type(receipt.get('complete'))is bool,'Wrong bound dual-independent source repair receipt')
    required={'reader_plan_sha256','prepared_manifest_sha256','reader_formal_complete_sha256',
              'formal_grading_complete_sha256','formal_judgments_sha256','selection_sha256','cases_metadata_sha256'}
    need(isinstance(expected_bindings,dict)and set(expected_bindings)==required and
         all(grade._hash(value)for value in expected_bindings.values())and
         receipt.get('bindings')==expected_bindings,'Source repair receipt binds different frozen results')
    reviews=receipt.get('review_inputs')
    need(isinstance(reviews,dict)and set(reviews)=={'external_data','runtime_runner'}and
         all(isinstance(v,dict)and isinstance(v.get('path'),str)and Path(v['path']).is_absolute()and
             grade._hash(v.get('sha256'))for v in reviews.values())and
         len({str(Path(v['path']).resolve())for v in reviews.values()})==2,
         'Both independent source-review paths and hashes are required')
    rows=receipt.get('certifications');by_id={r['sample_id']:r for r in cases}
    need(isinstance(rows,list),'Missing certified source repair records')
    seen=set()
    for row in rows:
        sid=row.get('sample_id')
        need(sid in candidate_ids and sid not in seen and
             all(row.get(k)==by_id[sid][k]for k in IDENTITY)and
             row.get('mechanism')in REPAIR_MECHANISMS and
             row.get('reviewer_confirmations')=={'external_data':'yes','runtime_runner':'yes'},
             'A certified repair must be unique, eligible, target-bound, and dual-confirmed')
        seen.add(sid)
    ordered=[r['sample_id']for r in cases if r['sample_id']in seen]
    return dict(status='assessed_complete'if receipt['complete']else'assessed_partial',
                complete=receipt['complete'],certified_cases=len(ordered),certified_sample_ids=ordered)


def summarize(cases,judgments,*,repair_receipt=None,expected_repair_bindings=None):
    cases=identities(cases);case_by_id={r['sample_id']:r for r in cases}
    need(isinstance(judgments,list)and len(judgments)==96,'All96 validated logical judgments required; no dropped cases')
    expected={(r['sample_id'],arm)for r in cases for arm in ARMS};seen={}
    for row in judgments:
        key=row.get('sample_id'),row.get('arm')
        need(key in expected and key not in seen,'Unknown/duplicate fixed32 logical judgment')
        need(all(row.get(k)==case_by_id[key[0]][k]for k in ('pdf_sha256','question_sha256'))and
             row.get('source_binding_eligible')is case_by_id[key[0]]['source_binding_eligible'],
             'Formal judgment physicalPDF/question/eligibility differs from fixed32')
        need(row.get('unresolved_judge')is False and type(row.get('normal_completion'))is bool and
             type(row.get('technical_valid'))is bool and type(row.get('wire_valid'))is bool and type(row.get('score'))in(int,float)and
             row['score']in(0,1),'Missing/invalid judge is incomplete,never score0')
        need(row['wire_valid'],'Infrastructure/HTTP/finish failure is incomplete,not an execution zero overlay')
        if row['normal_completion']:
            need(row.get('judge_valid')is True and row.get('execution_failure')is False and row['technical_valid']and row['wire_valid']and
                 grade._hash(row.get('judge_key'))and type(row.get('judge_request_id'))is int and row['judge_request_id']>0,
                 'Normal completion lacks valid standing judge')
        else:
            need(row.get('execution_failure')is True and type(row['score'])is int and row['score']==0 and
                 row.get('judge_valid')is False and row.get('judge_key')is None and row.get('judge_request_id')is None,
                 'Execution failure needs explicit zero overlay without a judge')
        need(grade._hash(row.get('physical_request_id'))and grade._hash(row.get('response_sha256')),
             'Every retained execution requires durable physical raw identity')
        seen[key]=row
    need(set(seen)==expected,'All96/32 logical outcomes required')
    neutral=[r['sample_id']for r in cases if not r['source_binding_eligible']]
    for sid in neutral:
        b,c=seen[sid,'B'],seen[sid,'C']
        need(all(b.get(k)==c.get(k)for k in ('physical_request_id','response_sha256','judge_key',
              'judge_request_id','score','normal_completion','technical_valid','wire_valid','execution_failure')),
             'Neutral C/B must share exact physical response and judge outcome')
    scores={r['sample_id']:{a:int(seen[r['sample_id'],a]['score'])for a in ARMS}for r in cases}
    normal={r['sample_id']:{a:seen[r['sample_id'],a]['normal_completion']for a in ARMS}for r in cases}
    counts={a:sum(row[a]for row in scores.values())for a in ARMS}
    paired={f'C_minus_{arm}':pair_counts(scores,'C',arm)for arm in ('A','B')}
    numeric=all(row['net_gain']>=3 and row['losses']<=1 for row in paired.values())
    candidates=[r['sample_id']for r in cases if r['source_binding_eligible']and all(normal[r['sample_id']].values())and
                scores[r['sample_id']]['B']==0 and scores[r['sample_id']]['C']==1]
    result=dict(schema_version=1,experiment='T041',status='PENDING_SOURCE_REPAIR_AUDIT'if numeric else'PILOT_GATE_FAIL_STOPPED',
        formal_denominator=32,logical_judgments=96,source_binding_eligible_cases=22,neutral_C_equals_B_cases=10,
        valid_effects_estimate_available=True,correct_counts=counts,accuracies={a:counts[a]/32 for a in ARMS},
        paired_comparisons=paired,numerical_gate_passed=numeric,repair_candidate_sample_ids=candidates,
        repair_certification=dict(status='not_assessed',certified_cases=None,certified_sample_ids=None),
        execution_failures={a:sum(not normal[r['sample_id']][a]for r in cases)for a in ARMS},
        normal_completion_counts={a:sum(normal[r['sample_id']][a]for r in cases)for a in ARMS},
        technical_valid_counts={a:sum(seen[r['sample_id'],a]['technical_valid']for r in cases)for a in ARMS},
        wire_valid_counts={a:sum(seen[r['sample_id'],a]['wire_valid']for r in cases)for a in ARMS},
        per_case=[dict(r,scores=scores[r['sample_id']],normal_completion=normal[r['sample_id']],
                       repair_candidate=r['sample_id']in candidates)for r in cases],
        interpretation='Internal diagnostic on previously developed natural questions; no independent confirmation or SOTA claim.')
    if numeric and repair_receipt is not None:
        repair=check_repair_receipt(repair_receipt,candidates,cases,expected_repair_bindings)
        result['repair_certification']=repair
        if repair['complete']:
            result['status']='READER_EXECUTION_PILOT_PASS'if repair['certified_cases']>=3 else'PILOT_GATE_FAIL_STOPPED'
    return result


def fixed_metadata(selection_path=OUT/'selection.json',receipt_path=OUT/'selection_receipt.json',
                   metadata_path=OUT/'cases_metadata.jsonl',preparation_path=OUT/'preparation_receipt.json'):
    receipt=json.loads(Path(receipt_path).read_text());selection=json.loads(Path(selection_path).read_text())
    preparation=json.loads(Path(preparation_path).read_text())
    need(receipt.get('public_selection_sha256')==grade.sha(selection_path)and
         preparation.get('selection_receipt_sha256')==grade.sha(receipt_path)and
         preparation.get('cases_metadata_sha256')==grade.sha(metadata_path),'Fixed selection/preparation identity changed')
    metadata=grade.rows(metadata_path);by_id={r['sample_id']:r for r in metadata}
    need(len(metadata)==len(by_id)==38 and len(selection.get('cases',[]))==38,'Require complete38 source identities')
    result=[]
    for row in selection['cases']:
        source=by_id[row['sample_id']]
        need(all(row.get(k)==source.get(k)for k in (*IDENTITY,'split')),'Source metadata/selection mismatch')
        if row['split']=='formal':
            need(type(source.get('numeric_token_count'))is int and source['numeric_token_count']>=0,'Unknown native numerical source availability')
            result.append({k:row[k]for k in IDENTITY}|dict(source_binding_eligible=source['numeric_token_count']>0))
    return identities(result)


def load_validated_formal(reader_plan):
    """CPU replay of strict reader/evaluator identities, raw wire and journals."""
    from src.t041 import runner
    plan,ph,directory=grade.load_phase(reader_plan,'formal')
    journal=grade.BudgetJournal(directory,plan['deadline_unix'])
    score_path=directory/'formal_judgments.jsonl';scores=grade.validate_scores(score_path,plan,ph,journal)
    expected={r['job_id']:r for r in plan['logical_items']}
    need(len(expected)==len(scores)==96 and set(scores)==set(expected),'Formal grading is incomplete')
    completion_path=directory/'formal_complete.json';completion=json.loads(completion_path.read_text())
    stable=dict(status='COMPLETE',split='formal',logical_items=96,complete_judgments=96,pending_logical_items=0,
        phase_plan_sha256=ph,reader_plan_sha256=plan['reader_plan_sha256'],prepared_manifest_sha256=plan['prepared_manifest_sha256'],
        score_path=str(score_path),score_sha256=grade.sha(score_path),journal_sha256=grade.sha(journal.path)if journal.path.exists()else None,
        cumulative_physical_judge_requests=len(journal.starts),valid_judge_outputs=sum(j['normal_completion']for j in expected.values()),
        normal_execution_count=sum(j['normal_completion']for j in expected.values()),technical_valid_items=sum(j['technical_valid']for j in expected.values()),
        wire_valid_items=sum(j['wire_valid']for j in expected.values()),
        execution_failure_zero_overlays=sum(not j['normal_completion']for j in expected.values()))
    need(all(completion.get(k)==v for k,v in stable.items()),'Formal complete durable receipt/hash/count differs')
    reader_config,rph,manifest=runner.load_plan(reader_plan)
    need(rph==plan['reader_plan_sha256'],'Measured reader plan differs from grading plan')
    jobs={j['job_id']:j for j in manifest['jobs']if j['split']=='formal'}
    need(set(jobs)==set(expected),'Prepared formal job set differs from grading set')
    projected=[]
    for jid,j in expected.items():
        source=jobs[jid];score=scores[jid]
        need(all(source.get(k)==j.get(k)for k in (*IDENTITY,'arm','physical_request_id')),
             'Reader/grader full physical/question target differs')
        projected.append(dict(**{k:j[k]for k in (*IDENTITY,'arm','physical_request_id')},
            source_binding_eligible=source['source_binding_eligible'],response_sha256=j['response_sha256'],
            score=score['score'],normal_completion=j['normal_completion'],technical_valid=j['technical_valid'],
            wire_valid=j['wire_valid'],
            execution_failure=not j['normal_completion'],unresolved_judge=False,judge_valid=j['normal_completion'],
            judge_key=score['judge_key'],judge_request_id=score['judge_request_id']))
    reader_marker=Path(reader_config['reader']['output_dir'])/'formal_complete.json'
    bindings=dict(reader_plan_sha256=rph,prepared_manifest_sha256=plan['prepared_manifest_sha256'],
        reader_formal_complete_sha256=grade.sha(reader_marker),formal_grading_complete_sha256=grade.sha(completion_path),
        formal_judgments_sha256=grade.sha(score_path))
    resources={str(path):grade.sha(path)for path in (reader_marker,completion_path,score_path,
               directory/'formal_plan.json',directory/'formal_freeze.json')}
    return projected,bindings,resources


def analyze(reader_plan,*,repair_receipt_path=None,selection_path=OUT/'selection.json',
            receipt_path=OUT/'selection_receipt.json',metadata_path=OUT/'cases_metadata.jsonl',
            preparation_path=OUT/'preparation_receipt.json'):
    cases=fixed_metadata(selection_path,receipt_path,metadata_path,preparation_path)
    judgments,repair_bindings,resources=load_validated_formal(reader_plan)
    resources.update({str(Path(p).resolve()):grade.sha(p)for p in (selection_path,receipt_path,metadata_path,preparation_path)})
    repair_bindings.update(selection_sha256=grade.sha(selection_path),cases_metadata_sha256=grade.sha(metadata_path))
    result=summarize(cases,judgments)
    # An unused/stale source receipt must not prevent an already conclusive
    # numerical failure. No source-review fields are read before this branch.
    if result['numerical_gate_passed']and repair_receipt_path is not None:
        receipt=json.loads(Path(repair_receipt_path).read_text())
        resources[str(Path(repair_receipt_path).resolve())]=grade.sha(repair_receipt_path)
        check_repair_receipt(receipt,result['repair_candidate_sample_ids'],cases,repair_bindings)
        for item in receipt['review_inputs'].values():
            need(grade.sha(item['path'])==item['sha256'],'Independent source review bytes changed')
            resources[str(Path(item['path']).resolve())]=item['sha256']
        result=summarize(cases,judgments,repair_receipt=receipt,expected_repair_bindings=repair_bindings)
    result.update(input_sha256=resources,source_sha256={str(Path(__file__).resolve()):grade.sha(__file__),
                  str(Path(grade.__file__).resolve()):grade.sha(grade.__file__)},new_model_calls=0,new_judge_calls=0)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reader-plan',type=Path,required=True)
    parser.add_argument('--repair-receipt',type=Path)
    parser.add_argument('--output',type=Path,default=OUT/'result_summary.json')
    args=parser.parse_args(argv)
    try:result=analyze(args.reader_plan,repair_receipt_path=args.repair_receipt)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError)as exc:
        result=dict(schema_version=1,experiment='T041',status='RESOURCE_OR_EVALUATION_INCOMPLETE',formal_denominator=32,
            valid_effects_estimate_available=False,correct_counts=None,paired_comparisons=None,
            repair_certification=dict(status='not_assessed',certified_cases=None,certified_sample_ids=None),
            reason_type=type(exc).__name__,reason=str(exc),new_model_calls=0,new_judge_calls=0)
    grade.save_once(args.output,result)
    print(json.dumps(dict(status=result['status'],output_path=str(args.output),output_sha256=grade.sha(args.output))))
    return 2 if result['status']=='RESOURCE_OR_EVALUATION_INCOMPLETE'else 0


if __name__=='__main__':raise SystemExit(main())
