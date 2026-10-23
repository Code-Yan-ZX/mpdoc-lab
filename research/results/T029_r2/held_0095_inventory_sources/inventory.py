"""Read-only held-case inventory; no judging, score application or statistics.

Existing raw verdicts are candidates under the unchanged exact-reuse contract.
This file never creates a score row for any new key and never alters a phase.
Live generation journals are individually locked snapshots, not one global time.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/home/yzx/doct/mpdoc-lab')
sys.path.insert(0,str(ROOT))
from src.t029 import grade

BASE = ROOT/'research/results/T029_r2'
PHASE = BASE/'judging_pending'
SEALED = BASE/'judging_recovery_v2'
SID = 'mmlb-0095'


def need(value,message):
    if not value: raise ValueError(message)


def sha(value): return hashlib.sha256(value).hexdigest()
def file_sha(path): return grade.sha(path)
def key(row): return grade.result_key(row)
def enc(value): return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


def snapshot(path,limit=None):
    path=Path(path)
    if not path.exists(): return b'',[],dict(path=str(path),exists=False)
    with path.open('rb')as handle:
        fcntl.flock(handle,fcntl.LOCK_SH)
        body=handle.read()if limit is None else handle.read(limit)
    need(not body or body.endswith(b'\n'),'Incomplete locked snapshot: '+str(path))
    lines=body.splitlines(keepends=True)
    return body,[(i,json.loads(raw),raw)for i,raw in enumerate(lines,1)if raw.strip()],dict(
        path=str(path),exists=True,captured_bytes=len(body),captured_lines=len(lines),captured_sha256=sha(body),prefix_only=limit is not None)


def run(output):
    need(not output.exists(),'Inventory already exists; choose a new --output for another snapshot')
    plan_bytes=(BASE/'plan.json').read_bytes();plan=json.loads(plan_bytes);ph=sha(plan_bytes)
    need(json.loads((BASE/'freeze.json').read_text())['plan_sha256']==ph,'Plan/freeze mismatch')
    case=next(c for c in plan['cases']if c['sample_id']==SID)
    expected={(SID,int(rep),arm)for rep,arms in case['replica_arms'].items()for arm in arms}
    need(len(expected)==33 and sum(k[1]==1 for k in expected)==29 and sum(k[1]==3 for k in expected)==4,'Held33 layout changed')
    private=grade.analysis_case(case)
    need(file_sha(grade.EVALUATOR)==grade.EVALUATOR_SHA256,'Standing evaluator changed')
    supplement=json.loads((PHASE/'supplement_freeze.json').read_text())
    incident=json.loads((PHASE/'incident.json').read_text())
    pending=json.loads((PHASE/'pending_case.json').read_text())
    need(file_sha(PHASE/'pending_case.json')==supplement['pending_case_sha256'],'Held-case contract changed')
    old_data,old_records,old_snapshot=snapshot(SEALED/'judgments.jsonl')
    need(sha(old_data)==incident['parent_scores']['sha256'],'Sealed parent score changed')
    held={key(row):(line,row,raw)for line,row,raw in old_records if row['sample_id']==SID}
    need(len(held)==29 and sum(not row['unresolved_judge']for _,row,_ in held.values())==17
         and sum(row['unresolved_judge']for _,row,_ in held.values())==12,'Held17/12 parent changed')
    canonical_prefix,_,canonical_snapshot=snapshot(PHASE/'judgments.jsonl',len(old_data))
    need(canonical_prefix==old_data,'Canonical sealed prefix changed')
    working,working_records,working_snapshot=snapshot(PHASE/'resolved_working_scores.jsonl',supplement['initial_working_prefix_bytes'])
    need(sha(working)==supplement['initial_working_prefix_sha256'],'Initial working prefix changed')
    working_held={key(row):raw for _,row,raw in working_records if row['sample_id']==SID}
    need(len(working_held)==17 and all(working_held[k]==raw for k,(_,row,raw)in held.items()if not row['unresolved_judge']),
         'Seventeen preserved working labels differ')

    generated={};bindings=[]
    for sid,rep,arm in sorted(expected):
        path=BASE/'arms'/f'r{rep}'/arm/'results.jsonl'
        _,records,binding=snapshot(path);bindings.append(binding)
        matching=[(line,row,raw)for line,row,raw in records if row['sample_id']==SID]
        need(len(matching)<=1,'Duplicate held generation')
        if not matching: continue
        line,row,raw=matching[0]
        grade.validate_result(row,{SID:case},expected,ph)
        need(row['seed']==plan['config']['seed_base']+case['dataset_index'],'Generation seed changed')
        fingerprint=grade.fingerprint(row,case)
        if (sid,rep,arm)in held:
            need(held[sid,rep,arm][1]['generation_fingerprint']==fingerprint,'Existing label generation differs')
            grade.validate_score(held[sid,rep,arm][1],{SID:case},{(sid,rep,arm):row},ph)
        generated[sid,rep,arm]=dict(result=row,generation_fingerprint=fingerprint,
            source=dict(path=str(path),line=line,line_sha256=sha(raw),snapshot_sha256=binding['captured_sha256']))
    need(all(k in generated for k in held),'Existing held verdict lacks its original generation')

    groups={};candidates={};candidate_rows={}
    def group(prediction):
        gid=grade.digest(dict(prediction=prediction))
        groups.setdefault(gid,dict(group_id=gid,exact_predicted_answer=prediction,predicted_answer_utf8_sha256=sha(prediction.encode()),
            existing_score_keys=[],existing_raw_candidate_ids=[],existing_null_keys=[],execution_zero_keys=[],generated_keys=[],r3_keys=[],known_physical_attempts=[]))
        return groups[gid]
    def candidate(row,source,category):
        prediction=row['predicted_answer'];need(grade.valid_raw(row,private,prediction),'Ineligible raw candidate')
        identity=grade.digest(dict(source=source,raw_result_sha256=grade.digest(row['raw_result'])))
        candidates[identity]=dict(candidate_id=identity,category=category,exact_predicted_answer=prediction,
            predicted_answer_utf8_sha256=sha(prediction.encode()),raw_result_sha256=grade.digest(row['raw_result']),
            original_binary_label=row['score'],raw_result=row['raw_result'],source=source,
            same_case_GT_final_and_standing_contract_verified=True,not_applied=True)
        candidate_rows[identity]=row
        if identity not in group(prediction)['existing_raw_candidate_ids']:
            group(prediction)['existing_raw_candidate_ids'].append(identity)
        return identity
    for k,(line,row,raw)in held.items():
        g=group(row['predicted_answer']);g['existing_score_keys'].append(list(k))
        if row['unresolved_judge']:g['existing_null_keys'].append(list(k))
        elif row['execution_failure']:g['execution_zero_keys'].append(list(k))
        else:
            candidate(row,dict(path=str(SEALED/'judgments.jsonl'),line=line,line_sha256=sha(raw),
                file_sha256=old_snapshot['captured_sha256'],generation_fingerprint=row['generation_fingerprint'],
                judgment_source=row['judgment_source']),'current_sealed_valid_raw')
    # Exactly the old lookup and precedence used by the frozen grader; it does
    # not inspect arbitrary judges, the interrupted T029 labels, or new scores.
    prior=grade.prior_judgments({SID:case})
    prior_bindings={}
    for (sid,prediction),(row,source)in prior.items():
        need(sid==SID,'Unexpected prior case')
        candidate(row,source,'frozen_standing_prior_lookup_choice')
        prior_bindings[source['path']]=source['file_sha256']
    ledger_data,events,ledger_snapshot=snapshot(SEALED/'judge_requests.jsonl')
    need(sha(ledger_data)==incident['parent_journal']['sha256'],'Sealed physical ledger changed')
    starts={row['request_id']:row for _,row,_ in events if row['event']=='request_start'}
    ends={row['request_id']:row for _,row,_ in events if row['event']=='request_end'}
    for rid,start in starts.items():
        parts=start['label'].split(':')
        if len(parts)<4 or parts[2]!=SID:continue
        gid=parts[3]
        if gid not in groups:continue
        end=ends[rid]
        groups[gid]['known_physical_attempts'].append(dict(request_id=rid,label=start['label'],
            payload_sha256=start['payload_sha256'],success=end.get('success'),status_code=end.get('status_code'),
            error_type=end.get('error_type'),source_journal=str(SEALED/'judge_requests.jsonl'),
            error_evidence=end.get('error_evidence'),old_HTTP400_reason='unknown'if rid in(3783,3784,3787)else None))

    jobs=[]
    for k in sorted(expected):
        existing=held.get(k);found=generated.get(k)
        item=dict(key=list(k),generated=found is not None,existing_judgment_present=existing is not None,not_applied=True)
        if existing:
            line,row,raw=existing
            item['existing_judgment']=dict(source_path=str(SEALED/'judgments.jsonl'),line=line,line_sha256=sha(raw),
                execution_failure=row['execution_failure'],unresolved_judge=row['unresolved_judge'],
                existing_score=row['score'],raw_result_sha256=grade.digest(row['raw_result'])if row['raw_result']is not None else None,
                judgment_source=row['judgment_source'])
        if not found:
            item['inventory_class']='generation_not_present_in_snapshot'
            jobs.append(item);continue
        row=found['result'];prediction=row['predicted_answer'];g=group(prediction)
        g['generated_keys'].append(list(k))
        if k[1]==3:g['r3_keys'].append(list(k))
        eligible=[cid for cid in g['existing_raw_candidate_ids']if grade.valid_raw(candidate_rows[cid],private,prediction)]
        labels=sorted({candidate_rows[cid]['score']for cid in eligible})
        item.update(generation_fingerprint=found['generation_fingerprint'],generation_source=found['source'],
            predicted_answer=prediction,predicted_answer_utf8_sha256=sha(prediction.encode()),execution_status=row['execution_status'],
            final_extraction=row['final_extraction'],final_finish_reason=row.get('final_finish_reason'),
            seed=row['seed'],gpu_id=row['gpu_id'],trace_path=row['trace_path'],trace_sha256=row['trace_sha256'],
            exact_string_group_id=g['group_id'],eligible_existing_raw_candidate_ids=eligible,
            conflicting_candidate_labels=len(labels)>1)
        if row['execution_status']=='failed':item['inventory_class']='generation_execution_failure_no_raw_reuse'
        elif len(labels)>1:item['inventory_class']='conflicting_existing_raw_candidates_no_choice_made'
        elif eligible:item['inventory_class']='exact_case_GT_final_standing_raw_candidate_available'
        elif g['existing_null_keys']:item['inventory_class']='same_exact_string_as_unresolved_group_no_valid_raw'
        else:item['inventory_class']='new_exact_string_without_eligible_raw'
        jobs.append(item)
    value=dict(version='T029_held_0095_readonly_inventory_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        not_applied=True,new_API_calls=0,new_judge_calls=0,new_score_rows_created=0,phase_files_modified=False,
        correctness_decisions_by_inventory=0,overall_accuracy_computed=False,
        scope='Facts and candidate lineage only. Existing labels are quoted unchanged; no choice between conflicting labels and no score is applied to a new key.',
        snapshot_semantics='Each generation journal is captured under its own shared lock. Missing rows are pending, never execution failures or score0.',
        plan_sha256=ph,sample_id=SID,public_input=case['input'],analysis_input=private['input'],analysis_input_sha256=grade.digest(private['input']),
        judge=grade.JUDGE,evaluator_sha256=grade.EVALUATOR_SHA256,
        planned_jobs=33,generated_jobs_in_snapshot=len(generated),existing_judgment_rows=29,
        existing_resolved_rows=17,existing_null_rows=12,planned_r3_jobs=4,
        existing_resolved_raw_rows=sum(not r['unresolved_judge']and not r['execution_failure']for _,r,_ in held.values()),
        existing_execution_zero_rows=sum(r['execution_failure']for _,r,_ in held.values()),
        jobs=jobs,exact_string_groups=list(groups.values()),raw_candidates=list(candidates.values()),
        prior_lookup_scope='Frozen grade.prior_judgments exact same-case/GT/final and standing-contract lookup with its existing precedence; not an exhaustive search over other judges.',
        sources=dict(sealed_scores=old_snapshot,sealed_journal=ledger_snapshot,canonical_parent_prefix=canonical_snapshot,
            working_initial_prefix=working_snapshot,generation_journals=bindings,prior_raw_source_hashes=prior_bindings,
            pending_case_sha256=file_sha(PHASE/'pending_case.json'),pending_supplement_sha256=file_sha(PHASE/'supplement_freeze.json')),
        inventory_helper=dict(path=str(Path(__file__).resolve()),sha256=file_sha(__file__)),
        application_policy='Deferred. Any eventual exact reuse or new original-item/original-judge handling requires a separately recorded final-stage policy; this inventory does not authorize it.')
    output.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    return dict(output=str(output),output_sha256=file_sha(output),not_applied=True,planned_jobs=33,
        generated_jobs_in_snapshot=len(generated),r3_inventory=[dict(key=j['key'],generated=j['generated'],inventory_class=j['inventory_class'],
        eligible_existing_raw_candidates=len(j.get('eligible_existing_raw_candidate_ids',[])))for j in jobs if j['key'][1]==3],new_API_calls=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=BASE/'held_0095_inventory.json')
    args=parser.parse_args()
    print(json.dumps(run(args.output),ensure_ascii=False,indent=2))
