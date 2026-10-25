"""Metadata-only T039 fixed48 headroom summary; never a QA/source judge.

P<4 is an opportunity stop, with no measured QA effects. Otherwise all144
logical outcomes must be durably validated by headroom_grade. Numerical
failure needs no repair audit. Numerical success remains pending until ROOT
supplies a separately bound dual-independent source-repair receipt. Receipt
shape/hash checks are an explicit trust boundary, not source certification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.t039 import headroom_grade as grade

ROOT=Path(__file__).resolve().parents[2]
ART=Path('/home/yzx/doct/artifacts/T039/headroom')
OUT=ROOT/'research/results/T039/headroom'
ARMS=('B','R','O')
IDENTITY=('sample_id','pdf_sha256','question_sha256')
REPAIR_KIND='dual_independent_added_evidence_repair_certification'


def need(ok,message):
    if not ok:raise ValueError(message)


def identities(cases):
    need(isinstance(cases,list) and len(cases)==48,'Fixed48 denominator required')
    result=[]
    for case in cases:
        need(isinstance(case.get('sample_id'),str) and case['sample_id'] and
             all(grade._hash(case.get(k))for k in IDENTITY[1:]),'Invalid fixed48 physical/question identity')
        result.append({k:case[k]for k in IDENTITY})
    need(len({r['sample_id']for r in result})==len({r['pdf_sha256']for r in result})==48,
         'Require48 distinct samples and physicalPDFs')
    return result


def check_opportunity(cases,opportunity):
    cases=identities(cases); details=opportunity.get('cases')
    need(opportunity.get('formal_cases')==48 and isinstance(details,list) and len(details)==48,
         'Opportunity report must retain fixed48')
    need([{k:r.get(k)for k in IDENTITY}for r in details]==cases,'Opportunity case identity/order differs')
    for row in details:
        need(row.get('status')in('SOURCE_CERTIFIED','UNRESOLVED_NEUTRAL_CONTROL') and
             type(row.get('source_swap_opportunity'))is bool,'Unknown source/opportunity status')
        for name in ('B_pages','R_pages','O_pages'):
            pages=row.get(name)
            need(isinstance(pages,list)and 1<=len(pages)<=8 and
                 all(type(x)is int and x>0 for x in pages)and pages==sorted(set(pages)),
                 'Opportunity pages must be distinct ascending original physical IDs')
        need(row['B_pages']==row['R_pages']and len(row['O_pages'])==len(row['R_pages'])==row.get('baseline_k'),
             'Opportunity changes the common baseline/re-read page budget')
        changed=row.get('O_pages')!=row.get('R_pages')
        need(isinstance(row.get('R_pages'),list) and isinstance(row.get('O_pages'),list) and
             row['source_swap_opportunity']==(row['status']=='SOURCE_CERTIFIED'and changed),
             'Source-swap opportunity differs from actual page-set change')
        need(row['status']=='SOURCE_CERTIFIED'or not changed,'Unresolved neutral control cannot swap source pages')
    c=sum(r['status']=='SOURCE_CERTIFIED'for r in details);p=sum(r['source_swap_opportunity']for r in details)
    need(opportunity.get('source_certified_cases')==c and opportunity.get('source_swap_opportunities')==p and
         opportunity.get('unresolved_neutral_cases')==48-c and
         opportunity.get('reader_necessary_conditions_passed')is(c>=4 and p>=4),
         'Opportunity C/P counts or necessary bound differ')
    return cases,{r['sample_id']:r for r in details},c,p


def pair_counts(scores,left,right):
    wins=[sid for sid,r in scores.items()if r[left]==1 and r[right]==0]
    losses=[sid for sid,r in scores.items()if r[left]==0 and r[right]==1]
    return dict(wins=len(wins),losses=len(losses),net_gain=len(wins)-len(losses),
                win_sample_ids=wins,loss_sample_ids=losses)


def check_repair_receipt(receipt,candidate_ids,cases,expected_bindings):
    """Bind an external human/agent dual-source audit; never infer its labels."""
    need(receipt.get('kind')==REPAIR_KIND and receipt.get('schema_version')==1 and
         receipt.get('reviewer_ids')==['external_data','runtime_runner'] and
         type(receipt.get('complete'))is bool,'Wrong external dual-source repair receipt')
    required={'reader_plan_sha256','prepared_manifest_sha256','formal_complete_sha256',
              'formal_judgments_sha256','opportunity_sha256'}
    need(isinstance(expected_bindings,dict)and set(expected_bindings)==required and
         all(grade._hash(v)for v in expected_bindings.values())and
         receipt.get('bindings')==expected_bindings,'Source-repair receipt does not bind exact frozen outcomes')
    sources=receipt.get('review_inputs')
    need(isinstance(sources,dict) and set(sources)=={'external_data','runtime_runner'} and
         all(isinstance(v,dict) and isinstance(v.get('path'),str) and Path(v['path']).is_absolute()and
             grade._hash(v.get('sha256'))for v in sources.values())and
         len({str(Path(v['path']).resolve())for v in sources.values()})==2,
         'Require both independent frozen source-review inputs')
    certified=receipt.get('certified_sample_ids')
    need(isinstance(certified,list) and len(certified)==len(set(certified)) and
         set(certified)<=set(candidate_ids),'Repair receipt certifies a noncandidate/duplicate sample')
    order={r['sample_id']:i for i,r in enumerate(cases)}
    certified=sorted(certified,key=order.get)
    return dict(status='assessed_complete'if receipt['complete']else'assessed_partial',
                certified_cases=len(certified),certified_sample_ids=certified,complete=receipt['complete'])


def summarize(cases,opportunity,judgments=None,*,repair_receipt=None,expected_repair_bindings=None):
    cases,details,c,p=check_opportunity(cases,opportunity)
    base=dict(schema_version=1,experiment='T039_HEADROOM',formal_denominator=48,
        source_certified_cases=c,source_swap_opportunities=p,
        repair_certification=dict(status='not_assessed',certified_cases=None,certified_sample_ids=None),
        interpretation='Development necessary-condition diagnostic only; no automatic-selection efficacy,training orSOTA claim.')
    if c<4 or p<4:
        return dict(base,status='SOURCE_COVERAGE_INSUFFICIENT'if c<4 else'SOURCE_SWAP_OPPORTUNITY_INSUFFICIENT',
            qa_effects_measured=False,valid_effects_estimate_available=False,correct_counts=None,
            paired_comparisons=None,numerical_gate_passed=None,repair_candidate_sample_ids=None,per_case=None)
    need(isinstance(judgments,list)and len(judgments)==144,'All144 validated logical judgments required; no selective grading')
    expected={(r['sample_id'],arm)for r in cases for arm in ARMS};seen={};normal={}
    case_by_id={r['sample_id']:r for r in cases}
    for row in judgments:
        key=row.get('sample_id'),row.get('arm')
        need(key in expected and key not in seen,'Unknown/duplicate fixed48 judgment')
        need(all(row.get(k)==case_by_id[key[0]][k]for k in ('pdf_sha256','question_sha256')),
             'Formal judgment physicalPDF/question identity differs from fixed48')
        need(row.get('unresolved_judge')is False and type(row.get('normal_completion'))is bool and
             type(row.get('score'))in(int,float)and row['score']in(0,1),'Missing/invalid judge is incomplete,not score0')
        if row['normal_completion']:
            need(row.get('judge_valid')is True and row.get('execution_failure')is False,'Normal response lacks valid standing judgment')
        else:
            need(row.get('execution_failure')is True and type(row['score'])is int and row['score']==0,
                 'Non-normal formal outcome requires explicit execution-failure0 overlay')
        seen[key]=int(row['score']);normal[key]=row['normal_completion']
    need(set(seen)==expected,'All144/48 logical outcomes required')
    scores={r['sample_id']:{a:seen[r['sample_id'],a]for a in ARMS}for r in cases}
    counts={a:sum(v[a]for v in scores.values())for a in ARMS}
    paired={f'O_minus_{a}':pair_counts(scores,'O',a)for a in ('B','R')}
    numeric=all(v['net_gain']>=4 and v['losses']<=1 for v in paired.values())
    candidates=[r['sample_id']for r in cases if all(normal[r['sample_id'],a]for a in ARMS)and
        scores[r['sample_id']]==dict(B=0,R=0,O=1)and details[r['sample_id']]['source_swap_opportunity']]
    result=dict(base,status='PENDING_SOURCE_REPAIR_AUDIT'if numeric else'HEADROOM_GATE_FAIL_STOPPED',
        qa_effects_measured=True,valid_effects_estimate_available=True,logical_judgments=144,
        correct_counts=counts,accuracies={a:counts[a]/48 for a in ARMS},paired_comparisons=paired,
        numerical_gate_passed=numeric,repair_candidate_sample_ids=candidates,
        execution_failures={a:sum(not normal[r['sample_id'],a]for r in cases)for a in ARMS},
        per_case=[dict(r,scores=scores[r['sample_id']],normal_completion={a:normal[r['sample_id'],a]for a in ARMS},
            source_certified=details[r['sample_id']]['status']=='SOURCE_CERTIFIED',
            source_swap_opportunity=details[r['sample_id']]['source_swap_opportunity'],
            repair_candidate=r['sample_id']in candidates)for r in cases])
    if numeric and repair_receipt is not None:
        repair=check_repair_receipt(repair_receipt,candidates,cases,expected_repair_bindings)
        result['repair_certification']=repair
        if repair['complete']:
            result['status']='READER_NECESSARY_CONDITION_PASS'if repair['certified_cases']>=4 else'HEADROOM_GATE_FAIL_STOPPED'
    return result


def fixed_metadata(selection_path,manifest_path):
    selection=json.loads(Path(selection_path).read_text());manifest_path=Path(manifest_path).resolve()
    need(selection.get('artifacts',{}).get(str(manifest_path))==grade.sha(manifest_path),'Fixed48 source identity manifest changed')
    rows=grade.rows(manifest_path);cases=identities([{k:r[k]for k in IDENTITY}for r in rows])
    need([r['sample_id']for r in cases]==selection['selected_sample_ids']and
         selection.get('selected_questions')==selection.get('selected_physical_pdfs')==48,'Fixed selection identity/order changed')
    return cases


def load_validated_formal(reader_plan):
    """Mechanical validation only; no native document,QA or source semantics."""
    plan,ph,directory=grade.load_phase(reader_plan,'formal')
    journal=grade.BudgetJournal(directory,plan['deadline_unix'])
    path=directory/'formal_judgments.jsonl';scores=grade.validate_scores(path,plan,ph,journal)
    expected={r['job_id']:r for r in plan['logical_items']}
    need(len(expected)==len(scores)==144 and set(scores)==set(expected),'Formal grading is incomplete')
    completion_path=directory/'formal_complete.json';completion=json.loads(completion_path.read_text())
    stable=dict(status='COMPLETE',split='formal',logical_items=144,complete_judgments=144,pending_logical_items=0,
        phase_plan_sha256=ph,reader_plan_sha256=plan['reader_plan_sha256'],
        prepared_manifest_sha256=plan['prepared_manifest_sha256'],score_path=str(path),score_sha256=grade.sha(path),
        journal_sha256=grade.sha(journal.path)if journal.path.exists()else None,
        cumulative_physical_judge_requests=len(journal.starts),
        valid_judge_outputs=sum(j['normal_completion']for j in expected.values()),
        execution_failure_zero_overlays=sum(not j['normal_completion']for j in expected.values()))
    need(all(completion.get(k)==v for k,v in stable.items()),'Formal complete receipt/source/hash/count differs')
    projected=[dict(sample_id=j['sample_id'],pdf_sha256=j['pdf_sha256'],question_sha256=j['question_sha256'],
        arm=j['arm'],score=scores[jid]['score'],
        normal_completion=j['normal_completion'],execution_failure=not j['normal_completion'],
        unresolved_judge=False,judge_valid=j['normal_completion'])for jid,j in expected.items()]
    return projected,dict(reader_plan_sha256=plan['reader_plan_sha256'],
        prepared_manifest_sha256=plan['prepared_manifest_sha256'],
        formal_complete_sha256=grade.sha(completion_path),formal_judgments_sha256=grade.sha(path)),{
            str(completion_path):grade.sha(completion_path),str(path):grade.sha(path),
            str(directory/'formal_plan.json'):grade.sha(directory/'formal_plan.json'),
            str(directory/'formal_freeze.json'):grade.sha(directory/'formal_freeze.json')}


def analyze(*,selection_path,manifest_path,opportunity_path,reader_plan=None,repair_receipt_path=None):
    bindings={str(Path(p).resolve()):grade.sha(p)for p in (selection_path,manifest_path,opportunity_path)}
    cases=fixed_metadata(selection_path,manifest_path);opportunity=json.loads(Path(opportunity_path).read_text())
    _,_,c,p=check_opportunity(cases,opportunity)
    if c<4 or p<4:result=summarize(cases,opportunity)
    else:
        need(reader_plan is not None,'Reader plan required for a complete measured QA effect')
        judgments,repair_binding,more=load_validated_formal(reader_plan);bindings.update(more)
        # The measured reader plan must be prepared from THIS exact opportunity report.
        from src.t039 import headroom_reader as reader
        _,_,prepared=reader.load_plan(reader_plan)
        need(prepared.get('opportunity_sha256')==grade.sha(opportunity_path), 'QA and opportunity reports differ')
        repair_binding['opportunity_sha256']=grade.sha(opportunity_path)
        result=summarize(cases,opportunity,judgments)
        if result['numerical_gate_passed'] and repair_receipt_path is not None:
            receipt=json.loads(Path(repair_receipt_path).read_text());bindings[str(Path(repair_receipt_path).resolve())]=grade.sha(repair_receipt_path)
            for item in receipt.get('review_inputs',{}).values():
                need(grade.sha(item['path'])==item['sha256'],'External repair review input changed')
                bindings[str(Path(item['path']).resolve())]=item['sha256']
            result=summarize(cases,opportunity,judgments,repair_receipt=receipt,expected_repair_bindings=repair_binding)
    result.update(input_sha256=bindings,source_sha256={str(Path(__file__).resolve()):grade.sha(__file__),
        str(Path(grade.__file__).resolve()):grade.sha(grade.__file__)},new_model_calls=0,new_judge_calls=0)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=OUT/'selection_receipt.json')
    parser.add_argument('--manifest',type=Path,default=ART/'source_packet_manifest.jsonl')
    parser.add_argument('--opportunity',type=Path,default=ART/'reader/opportunity.json')
    parser.add_argument('--reader-plan',type=Path)
    parser.add_argument('--repair-receipt',type=Path)
    parser.add_argument('--output',type=Path,default=OUT/'result_summary.json')
    args=parser.parse_args(argv)
    try:
        result=analyze(selection_path=args.selection,manifest_path=args.manifest,opportunity_path=args.opportunity,
                       reader_plan=args.reader_plan,repair_receipt_path=args.repair_receipt)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError)as exc:
        result=dict(schema_version=1,experiment='T039_HEADROOM',status='RESOURCE_OR_EVALUATION_INCOMPLETE',
            formal_denominator=48,valid_effects_estimate_available=False,correct_counts=None,paired_comparisons=None,
            repair_certification=dict(status='not_assessed',certified_cases=None,certified_sample_ids=None),
            reason_type=type(exc).__name__,reason=str(exc),new_model_calls=0,new_judge_calls=0)
    grade.save_once(args.output,result)
    print(json.dumps(dict(status=result['status'],output_path=str(args.output),output_sha256=grade.sha(args.output))))
    return 2 if result['status']=='RESOURCE_OR_EVALUATION_INCOMPLETE'else 0


if __name__=='__main__':raise SystemExit(main())
