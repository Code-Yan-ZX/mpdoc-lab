"""Read-only, zero-API proof of the single pending truncation recovery.

This independently verifies the frozen old pending streams, their sibling
working/canonical derivation, one actual original-payload verdict, and the
non0095 continuation. It never computes overall accuracy, rewrites a record,
or declares all1091 standing judgments complete. Once bound by the resume
supplement this source is immutable; later adaptations must use a new file.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile

from src.t029 import grade
from src.t029 import judge_recovery_v2_audit as ancestor_audit

ROOT = grade.ROOT
GENERATION_ROOT = ROOT/'research/results/T029_r2'
VIEW1 = GENERATION_ROOT/'judging_recovery'
VIEW2 = GENERATION_ROOT/'judging_recovery_v2'
PARENT = GENERATION_ROOT/'judging_pending'
OUT = GENERATION_ROOT/'judging_pending_resume'
PROTOCOL = ROOT/'research/protocols/T029_pending_truncated_judge_recovery.md'
REGISTRATION = GENERATION_ROOT/'judge_pending_resume_incident.json'
HELPER = ROOT/'src/t029/judge_pending_resume.py'
WORKING = 'resolved_working_scores.jsonl'
ORIGINAL_WORKING = 'original_working_scores.jsonl'
SID = 'mmlb-0095'
TARGET = ('mmlb-1045',1,'c1n0o0q1')
OLD_ID, NEW_ID = 5226,5232
FAILED = (3410,3411,3783,3784,3787,3789)
UNUSABLE_SUCCESS = (OLD_ID,)
PROJECTION_OMIT = FAILED+UNUSABLE_SUCCESS
LOCK_NAMES = {'.pending.lock','judgments.lock','resolved_working_scores.lock'}
need,sha,raw_rows = ancestor_audit.need,ancestor_audit.sha,ancestor_audit.raw_rows
original = ancestor_audit.original


def valid(row):
    return row.get('unresolved_judge')is False and type(row.get('score'))in(int,float)and row['score']in(0,1)


def digest_bytes(body):return hashlib.sha256(body).hexdigest()


def canonical_bytes(base,working):
    base_rows=[json.loads(line)for line in base.splitlines()]
    keys={original.key(row)for row in base_rows}
    return base+b''.join(line for line in working.splitlines(keepends=True)if original.key(json.loads(line))not in keys)


def source_contract(check=need):
    """Allowed before prepare: frozen parent evidence, no effect calculation."""
    registration=json.loads(REGISTRATION.read_text())
    check(Path(registration['parent_output']).resolve()==PARENT.resolve()
          and Path(registration['planned_resume_output']).resolve()==OUT.resolve()
          and registration['physical_requests_settled']==5231
          and registration['unusable_response_request_id']==OLD_ID,'registered_stopped_pending_identity')
    sealed=registration['sealed_parent_files']
    check(len(sealed)==20,'all20_stopped_parent_files_registered')
    actual={str(path.resolve())for path in PARENT.rglob('*')if path.is_file()and not path.is_symlink()and path.name not in LOCK_NAMES}
    check(set(sealed)==actual,'all_regular_parent_files_sealed_except_three_runtime_locks')
    for path,spec in sealed.items():
        value=Path(path)
        check(value.is_relative_to(PARENT)and not value.is_symlink()and value.stat().st_size==spec['bytes']
              and sha(value)==spec['sha256'],'parent20_file_bytes_unchanged:'+value.name)
    prior=ancestor_audit.metadata(VIEW2,check)
    pending_incident=json.loads((PARENT/'incident.json').read_text())
    pending_supplement=json.loads((PARENT/'supplement_freeze.json').read_text())
    for path,wanted in {**pending_supplement['sources'],**pending_supplement['sealed_parent_artifacts']}.items():
        check(sha(path)==wanted,'all_original_pending_sources_and_ancestors_unchanged:'+path)
    check(pending_supplement['prior_supplement_sha256']==sha(VIEW2/'supplement_freeze.json')
          and pending_supplement['incident_sha256']==sha(PARENT/'incident.json')
          and pending_supplement['links_manifest_sha256']==sha(PARENT/'links_manifest.json'),
          'original_pending_contract_binds_second_recovery_ancestor')
    ph=sha(GENERATION_ROOT/'plan.json')
    check(ph==pending_supplement['plan_sha256']==pending_incident['plan_sha256'],'same_original_plan')
    for name,wanted in pending_supplement['original_bindings'].items():
        check(sha(GENERATION_ROOT/name)==sha(PARENT/name)==wanted,'original_generation_grading_binding:'+name)
    parent_bytes,parent_lines,parent_rows=raw_rows(PARENT/'judgments.jsonl')
    work_bytes,work_lines,work_rows=raw_rows(PARENT/WORKING)
    ledger_bytes,ledger_lines,events=raw_rows(PARENT/'judge_requests.jsonl')
    starts,ends=original.settled(events,'request_start','request_end')
    check(set(starts)==set(ends)==set(range(1,5232)),'old5231_requests_settled_and_continuous')
    check({rid for rid,end in ends.items()if end.get('success')is not True}==set(FAILED),'six_original_transport_HTTP_failures')
    check({rid for rid,end in ends.items()if not isinstance((end.get('response')or{}).get('usage'),dict)}==set(FAILED),
          'old_six_usage_unreported_separate_from_known_truncated_response')
    check(len(parent_rows)==11890 and sum(valid(row)for row in parent_rows)==11878
          and len(work_rows)==16228 and sum(valid(row)for row in work_rows)==16227,
          'old_canonical_working_resolution_counts_without_accuracy')
    check(len({original.key(row)for row in work_rows})==16228,'old_working_keys_unique')
    check(digest_bytes(work_bytes)==registration['working']['sha256']
          and digest_bytes(parent_bytes)==registration['canonical']['sha256'],'registered_original_stream_hashes')
    v2bytes,v2lines,v2rows=raw_rows(VIEW2/'judgments.jsonl')
    v2ledger,_,v2events=raw_rows(VIEW2/'judge_requests.jsonl')
    v2starts,v2ends=original.settled(v2events,'request_start','request_end')
    check(set(v2starts)==set(v2ends)==set(range(1,3790))and v2ends[3789].get('success')is False
          and v2ends[3789].get('status_code')==400 and v2ends[3789].get('error_type')=='BadRequestError'
          and not v2ends[3789].get('response'),'second_diagnostic_only_one_actual_failed_request3789')
    for rid in(3783,3784,3787):
        check(ends[rid].get('success')is False and ends[rid].get('status_code')==400
              and ends[rid].get('error_type')=='BadRequestError'and not ends[rid].get('response'),
              'three_original_HTTP400_causes_still_unrecorded_not_inferred')
    v1bytes,v1lines,v1rows=raw_rows(VIEW1/'judgments.jsonl')
    _,v1ledger_lines,v1events=raw_rows(VIEW1/'judge_requests.jsonl')
    v1starts,v1ends=original.settled(v1events,'request_start','request_end')
    first=ancestor_audit.first_round(prior,v1bytes,v1lines,v1rows,v1ledger_lines,v1starts,v1ends,check)
    check(parent_bytes==v2bytes==v1bytes and ledger_bytes.startswith(v2ledger),'unchanged11890_canonical_and_full_prior_journal')
    prefix=b''.join(line for row,line in zip(v2rows,v2lines)if valid(row))
    check(len(prefix)==pending_supplement['initial_working_prefix_bytes']
          and digest_bytes(prefix)==pending_supplement['initial_working_prefix_sha256']
          and work_bytes.startswith(prefix)and len([row for row in v2rows if valid(row)])==11878,
          'old11878_valid_prefix_to_stopped16228_working')
    check(all(row['sample_id']!=SID for row in work_rows[11878:]),'old_pending_added_no0095_rows')
    held=[row for row in parent_rows if row['sample_id']==SID]
    check(len(held)==29 and sum(valid(row)for row in held)==17
          and sum(row.get('unresolved_judge')is True for row in held)==12,'original0095_17_valid_12_null_four_ungraded')
    unresolved=[(i,row,raw)for i,(row,raw)in enumerate(zip(work_rows,work_lines),1)if not valid(row)]
    check(len(unresolved)==1 and unresolved[0][0]==16221 and original.key(unresolved[0][1])==TARGET
          and unresolved[0][1].get('unresolved_judge')is True and unresolved[0][1]['score']is None,
          'sole_registered1045_null_working_line16221')
    line,row,raw=unresolved[0];frozen=registration['new_unresolved']
    check(frozen['line']==line and frozen['line_sha256']==digest_bytes(raw)
          and tuple(frozen['key'])==TARGET and frozen['original_judgment']==row
          and frozen['generation_fingerprint']==row['generation_fingerprint'],'original_null_exact_bytes_key_and_fingerprint')
    start,end=starts[OLD_ID],ends[OLD_ID]
    check(start==frozen['original_start']and end==frozen['original_end']
          and start['sdk_max_retries']==0 and start['payload_sha256']==original.digest(start['payload']),
          'original5226_actual_payload_and_events_unchanged')
    payload=start['payload'];choice=end['response']['choices'][0];usage=end['response']['usage']
    check(payload['model']=='gpt-6-luna'and payload['max_tokens']==512 and payload['temperature']==0
          and end.get('success')is True and choice['finish_reason']=='length'and choice['message']['content']==''
          and usage['prompt_tokens']==573 and usage['completion_tokens']==512 and usage['total_tokens']==1085
          and usage['completion_tokens_details']['reasoning_tokens']==512 and row['judge_truncated']is True,
          'HTTP_success_length_empty_content_known573_512_1085_tokens')
    plan=json.loads((GENERATION_ROOT/'plan.json').read_text())
    case=next(case for case in plan['cases']if case['sample_id']==TARGET[0])
    gt=grade.analysis_case(case)['input'];prediction=row['predicted_answer']
    prompt=(f"Question: {gt['question']}\nPredicted Answer: {prediction}\nGround Truth Answer: {gt['answer']}\n\n"
            'Please evaluate if the predicted answer is correct compared to the ground truth.\n'
            'Score the answer on:\nBinary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect\n\n'
            'Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {"binary_correctness": 1}')
    check(payload==dict(model='gpt-6-luna',messages=[dict(role='user',content=prompt)],max_tokens=512,temperature=0.),
          'original5226_payload_exact_current_case_GT_prediction_and_standing_prompt')
    check(json.loads((PARENT/'grading_driver_state.json').read_text())['stage']=='stopped_requires_inspection',
          'old_pending_stopped_never_relabelled_awaiting')
    for rid,start in starts.items():
        if rid<=3789:continue
        parts=start['label'].split(':')
        check(len(parts)==4 and parts[:2]==['T029',ph]and parts[2]!=SID and start['sdk_max_retries']==0,
              'all_old_pending_calls_ordinary_non0095')
    initial=canonical_bytes(parent_bytes,work_bytes)
    initial_rows=[json.loads(raw)for raw in initial.splitlines()]
    check(len(initial_rows)==16240 and sum(not valid(row)for row in initial_rows)==13
          and initial.splitlines(keepends=True)[16232]==work_lines[16220],
          'CPU_initial_canonical16240_13null_and_target16233')
    error=pending_supplement['sealed_error_evidence'];body=Path(error['raw_body_path'])
    check(all(error.get(key)==value for key,value in v2ends[3789]['error_evidence'].items())
          and error['file_mode']=='0600'and error['copy_or_print_raw_body']is False
          and body.stat().st_size==error['bytes']==339 and sha(body)==error['sha256']
          and stat.S_IMODE(body.stat().st_mode)==0o600 and stat.S_IMODE(body.parent.stat().st_mode)==0o700,
          'old_private0095_diagnostic_evidence_retained_without_printing')
    return dict(registration=registration,prior=prior,pending_incident=pending_incident,pending_supplement=pending_supplement,
        plan_sha256=ph,parent_bytes=parent_bytes,parent_lines=parent_lines,parent_rows=parent_rows,
        work_bytes=work_bytes,work_lines=work_lines,work_rows=work_rows,ledger_bytes=ledger_bytes,
        ledger_lines=ledger_lines,starts=starts,ends=ends,initial_canonical=initial,first_recovery=first,
        target_original_row=row,target_line=line,target_line_sha256=digest_bytes(raw),target_usage=usage)


def metadata(output=OUT,check=need):
    output=Path(output).resolve()
    check(output==OUT.resolve(),'only_declared_pending_resume_sibling')
    check(all((output/name).is_file()for name in('incident.json','supplement_freeze.json','links_manifest.json')),
          'resume_not_prepared_refuse_without_reading_current_scores')
    parent=source_contract(check)
    incident=json.loads((output/'incident.json').read_text())
    supplement=json.loads((output/'supplement_freeze.json').read_text())
    links=json.loads((output/'links_manifest.json').read_text())
    check(Path(incident['generation_root']).resolve()==GENERATION_ROOT.resolve()
          and Path(incident['parent_output']).resolve()==PARENT.resolve()
          and Path(incident['view_output']).resolve()==output,'resume_directory_identity')
    check(incident['plan_sha256']==supplement['plan_sha256']==parent['plan_sha256']
          and incident['additional_API_calls_at_prepare']==supplement['additional_API_calls_before_supplement_freeze']==0,
          'same_plan_and_zero_API_supplement')
    check(sha(output/'incident.json')==supplement['incident_sha256']and sha(output/'links_manifest.json')==supplement['links_manifest_sha256']
          and supplement['prior_supplement_sha256']==sha(PARENT/'supplement_freeze.json'),'resume_contract_and_prior_bindings')
    for path in(HELPER,Path(__file__),PROTOCOL,REGISTRATION):
        check(supplement['sources'].get(str(path.resolve()))==sha(path),'required_new_source_protocol_incident_bound:'+path.name)
    for path,wanted in supplement['sources'].items():check(sha(path)==wanted,'all_resume_and_original_sources_unchanged:'+path)
    for path,wanted in supplement['sealed_parent_artifacts'].items():check(sha(path)==wanted,'all_original_ancestor_artifacts_unchanged:'+path)
    for path,spec in parent['registration']['sealed_parent_files'].items():
        check(supplement['sealed_parent_artifacts'].get(path)==spec['sha256'],'all20_parent_seals_in_resume_supplement')
    for path,wanted in parent['pending_supplement']['sources'].items():
        check(supplement['sources'].get(path)==wanted,'old_pending_source_bindings_inherited')
    for name,wanted in supplement['original_bindings'].items():
        check(sha(GENERATION_ROOT/name)==sha(output/name)==wanted,'same_original_plan_resources_and_grading:'+name)
    check(incident['root_registration']==dict(path=str(REGISTRATION),sha256=sha(REGISTRATION))
          and incident['protocol']==dict(path=str(PROTOCOL),sha256=sha(PROTOCOL)),'root_registration_and_protocol_bound')
    for field,path,raw,count in(('parent_canonical',PARENT/'judgments.jsonl',parent['parent_bytes'],11890),
                               ('parent_working',PARENT/WORKING,parent['work_bytes'],16228)):
        spec=incident[field]
        check(Path(spec['path']).resolve()==path.resolve()and spec['sha256']==digest_bytes(raw)
              and spec['bytes']==len(raw)and spec['rows']==count,'resume_parent_stream_spec:'+field)
    spec=incident['parent_journal']
    check(Path(spec['path']).resolve()==(PARENT/'judge_requests.jsonl').resolve()
          and spec['sha256']==digest_bytes(parent['ledger_bytes'])and spec['bytes']==len(parent['ledger_bytes'])
          and spec['starts']==spec['ends']==5231,'resume_parent_5231_journal_spec')
    spec=incident['initial_derived_canonical']
    check(spec['sha256']==digest_bytes(parent['initial_canonical'])and spec['bytes']==len(parent['initial_canonical'])
          and spec['rows']==16240 and spec['valid']==16227 and spec['unresolved']==13,'initial_derived_canonical_spec')
    check(incident['known_failed_request_ids']==list(FAILED)and incident['known_unusable_HTTP_success_request_ids']==[OLD_ID]
          and incident['known_truncated_response_usage']==parent['target_usage'],'unusable_success_distinct_from_six_usage_unknown_failures')
    check(incident['budget']==dict(new_segment_physical_limit=31720,parent_segment_spent=280,total_physical_limit=32000,
          conservative_full_segment_bound=30777,whole_experiment_bound=31057,recovery_requests_at_most=1,no_limit_increase=True),
          'one_extra_call_inside_unchanged_hard_budget')
    policy=incident['policy']
    for name in('one_explicit_original_payload_recovery','manually_inspected','no_0095_API','no_automatic_retry',
                'no_analyze_or_statistics','no_full_completion_claim','preserve_all16227_valid_working_lines_byte_for_byte',
                'preserve_all12_0095_nulls_byte_for_byte','preserve_complete_original_working_snapshot',
                'stop_on_recovery_failure_or_invalid','ordinary_batch_settles_then_stops_on_new_unresolved',
                'original_question_GT_prediction_payload_unchanged'):
        check(policy[name]is True,'explicit_resume_policy:'+name)
    check(policy['timeout_seconds']==600 and policy['sdk_max_retries']==0,'same_600s_wait_SDK0')
    check(supplement['original_working_sha256']==digest_bytes(parent['work_bytes'])
          and (output/ORIGINAL_WORKING).read_bytes()==parent['work_bytes']
          and supplement['initial_canonical_sha256']==digest_bytes(parent['initial_canonical']),
          'permanent_complete_original_working_copy')
    for name,field in(('pending_case.json','pending_case_sha256'),('selected_cases.json','selected_cases_sha256')):
        check((output/name).read_bytes()==(PARENT/name).read_bytes()and sha(output/name)==supplement[field],
              'same1090_selection_and_0095_partition:'+name)
    check(supplement['sealed_error_evidence']==parent['pending_supplement']['sealed_error_evidence']
          and incident['sealed_error_evidence']==supplement['sealed_error_evidence']
          and supplement['sealed_mechanism_bindings']==parent['pending_supplement']['sealed_mechanism_bindings'],
          'original0095_error_and_five_locked_fact_files_inherited')
    for name,wanted in supplement['sealed_mechanism_bindings'].items():
        check(sha(GENERATION_ROOT/name)==wanted,'locked_fact_evidence_unchanged:'+name)
    names=set()
    for link in links['links']:
        name=link['name'];check(Path(name).name==name and name not in names,'confined_unique_direct_generation_link')
        names.add(name)
        check((output/name).is_symlink()and os.readlink(output/name)==link['relative_target']
              and(output/name).resolve()==(GENERATION_ROOT/name).resolve(),'all_links_point_directly_to_real_R2')
    for name in links['own_outputs']:
        check(not(output/name).is_symlink()and(output/name).resolve().is_relative_to(output),'private_owned_resume_output')
    for name in('wire_audit_cache_index.json','wire_audit_cache_progress.json'):
        check(name not in names and not(output/name).is_symlink()
              and(output/name).is_file()and json.loads((output/name).read_text())['plan_sha256']==parent['plan_sha256']
              and Path(links['owned_snapshots'][name]['original_path']).resolve()==(GENERATION_ROOT/name).resolve()
              and links['owned_snapshots'][name]['mutable_private_snapshot']is True,'owned_mutable_cache_snapshot')
    check(not any((output/name).exists()for name in('metrics.json','independent_statistics.json','final_audit.json','per_case_contributions.csv')),
          'pending_resume_must_not_analyze_or_claim_original_allvalid_audit')
    return dict(output=output,incident=incident,supplement=supplement,links=links,parent=parent)


def recovered_raw(group,starts,ends,cases):
    from evaluation.evaluate_responses import normalize_pages,process_item
    original_row=group['affected_scores'][0]['original_score'];sid=original_row['sample_id'];pred=original_row['predicted_answer']
    case=grade.analysis_case(cases[sid]);gt=case['input'];wrapper=grade.ReplayWrapper(starts[NEW_ID],ends[NEW_ID])
    exact={(gt['doc_id'],gt['question'],normalize_pages(gt['evidence_pages'])):gt}
    with redirect_stdout(io.StringIO()):
        raw=process_item(dict(input=gt,final_answer=pred,processed_response=pred),wrapper,'gpt-6-luna',exact,
            {(gt['doc_id'],gt['question']):[gt]},512,0.,True)
    probe=dict(original_row,raw_result=raw,score=raw.get('score')if raw else None,
        raw_judge_score=raw.get('score')if raw else None,unresolved_judge=False,judge_truncated=wrapper.truncated)
    need(grade.valid_raw(probe,case,pred),'actual5232_response_valid_under_unchanged_evaluator_not_selected_by_score')
    return raw


def check_actual_sources(rows,raw_lines,starts,ends,ledger_lines,cases,results,ph,check=need):
    """Actual declared paths, including BOTH frozen and resumed working files."""
    roots=(GENERATION_ROOT,VIEW1,VIEW2,PARENT,OUT)
    limits=(3414,3788,3789,5231,len(starts))
    journals={(root/'judge_requests.jsonl').resolve():limit for root,limit in zip(roots,limits)}
    score_paths={(root/'judgments.jsonl').resolve()for root in roots}|{(PARENT/WORKING).resolve(),(OUT/WORKING).resolve()}
    journal_cache={};score_cache={};used=set();valid_lines=[];valid_keys=set()
    for row,line in zip(rows,raw_lines):
        if not valid(row):continue
        k=original.key(row);valid_keys.add(k);valid_lines.append(line)
        source=row['judgment_source'];kind=source['kind']
        if kind in('new_judge','completed_journal_replay'):
            path=Path(source['path']).resolve();check(path in journals,'explicit_actual_current_journal_path')
            if path not in journal_cache:
                ss,ee=original.settled(original.r.rows(path),'request_start','request_end')
                labels={start['label']:rid for rid,start in ss.items()}
                check(len(labels)==len(ss),'actual_source_unique_request_labels')
                journal_cache[path]=(ss,ee,labels)
            ss,ee,labels=journal_cache[path];rid=source.get('request_id')or labels[source['label']]
            check(rid in ss and rid in ee and rid<=journals[path]and ss[rid]==starts[rid]and ee[rid]==ends[rid]
                  and ee[rid].get('success')is True and rid not in PROJECTION_OMIT
                  and ee[rid]['response']['choices'][0]['message']['content'].strip()==row['raw_result']['explanation'],
                  'valid_raw_exact_actual_declared_journal_response')
            used.add(rid)
        elif kind=='T029_existing_same_case_answer':
            path=Path(source['path']).resolve();check(path in score_paths,'actual_old_or_resume_working_and_canonical_source_path')
            if path not in score_cache:
                ss=original.r.rows(path);index={r['generation_fingerprint']:r for r in ss}
                check(len(index)==len(ss),'actual_source_score_fingerprints_unique');score_cache[path]=index
            fp=source['generation_fingerprint'];check(fp in score_cache[path],'actual_reuse_origin_exists')
            origin=score_cache[path][fp]
            check(original.key(origin)!=k and origin['sample_id']==k[0]
                  and origin['predicted_answer']==row['predicted_answer']and origin['raw_result']==row['raw_result']
                  and original.digest(origin['raw_result'])==source['raw_result_sha256']
                  and grade.valid_raw(origin,grade.analysis_case(cases[k[0]]),row['predicted_answer']),
                  'reuse_actual_source_same_case_GT_final_fingerprint_raw')
            grade.validate_score(origin,cases,results,ph)
    # Genuine valid rows only, never hypothetical labels. The original raw/GT/
    # historical-reuse rules apply to this subset without an allvalid claim.
    check(set(starts)-used==set(PROJECTION_OMIT),'exactly_seven_unusable_physical_requests_without_valid_logical_source')
    auditor=original.Audit(OUT)
    with tempfile.TemporaryDirectory(prefix='t029_pending_resume_valid_raw_')as directory:
        projection=Path(directory)
        (projection/'judgments.jsonl').write_bytes(b''.join(valid_lines))
        (projection/'judge_requests.jsonl').write_bytes(b''.join(line for line in ledger_lines if json.loads(line)['request_id']not in PROJECTION_OMIT))
        auditor.output=projection
        _,cost=auditor.judge(json.loads((GENERATION_ROOT/'plan.json').read_text()),cases,results,valid_keys,ph)
    check(cost['physical_calls']+7==len(starts),'projection_count_preserves_all_seven_omitted_attempts_in_real_cost')
    # Add the reported tokens from the omitted successful-but-unusable5226.
    for field in('prompt_tokens','completion_tokens','total_tokens'):
        reported=sum(((end.get('response')or{}).get('usage')or{}).get(field,0)or 0 for end in ends.values())
        check(cost[field]+ends[OLD_ID]['response']['usage'][field]==reported,'truncated_success_known_tokens_counted_once:'+field)
    return dict(actual_valid_rows_checked=len(valid_keys),original_raw_rule_assertions=sum(auditor.counts.values()),
                explicit_journal_paths=[str(p)for p in journals],explicit_score_paths=sorted(str(p)for p in score_paths))


def verify_contract(output=OUT,mode='complete',check=need):
    """Return evidence for future final/bounds adapters; never writes a receipt."""
    check(mode in('prepared','recovery','complete'),'one_declared_resume_audit_mode')
    contract=metadata(output,check);output=contract['output'];parent=contract['parent'];incident=contract['incident']
    work,lines,rows=raw_rows(output/WORKING)
    canonical,canonical_lines,canonical_rows=raw_rows(output/'judgments.jsonl')
    ledger,ledger_lines,events=raw_rows(output/'judge_requests.jsonl')
    starts,ends=original.settled(events,'request_start','request_end')
    check(ledger.startswith(parent['ledger_bytes'])and set(starts)==set(ends)==set(range(1,len(starts)+1))
          and len(starts)<=min(31720,30777),'complete_parent_ledger_prefix_settled_continuous_within_budget')
    check({rid for rid,end in ends.items()if end.get('success')is not True}==set(FAILED),
          'new_failure_must_stop_and_cannot_pass_recovery_or_completion')
    labels={start['label']:rid for rid,start in starts.items()}
    check(len(labels)==len(starts),'no_hidden_retry_duplicate_labels')
    check(len(incident['recovery_requests'])==1,'only_one_manual_recovery_group')
    group=incident['recovery_requests'][0];check(len(group['affected_scores'])==1,'only_one_registered_null_alias')
    entry=group['affected_scores'][0]
    check(group['failed_request_id']==OLD_ID and group['recovery_request_id']==NEW_ID
          and group['original_start']==parent['starts'][OLD_ID]and group['original_end']==parent['ends'][OLD_ID]
          and group['original_label']==parent['starts'][OLD_ID]['label']
          and group['recovery_label']==group['original_label']+':manual_pending_truncation_recovery:1'
          and group['payload']==parent['starts'][OLD_ID]['payload']
          and group['payload_sha256']==parent['starts'][OLD_ID]['payload_sha256'],
          'single_original5226_to5232_unchanged_payload_group')
    check(entry['line']==16221 and entry['canonical_line']==16233 and entry['canonical_line']==entry['line']+12
          and tuple(entry['key'])==TARGET and entry['original_score']==parent['target_original_row']
          and entry['line_sha256']==parent['target_line_sha256']
          and entry['generation_fingerprint']==parent['target_original_row']['generation_fingerprint'],
          'exact_original_working_to_canonical_single_line_mapping')
    check(len(lines)>=16228 and len(lines)<=31815 and len({original.key(row)for row in rows})==len(rows),
          'working_original_prefix_not_truncated_or_duplicated')
    restored=(output/'transport_recovery_complete.json').is_file()
    if mode=='prepared':
        check(not restored and len(starts)==5231 and work==parent['work_bytes']and canonical==parent['initial_canonical'],
              'prepared_view_zero_new_API_and_all13_original_nulls_preserved')
    else:check(restored,'explicit_single_recovery_completion_required')
    for line,old in enumerate(parent['work_lines'],1):
        if not restored or line!=entry['line']:
            check(lines[line-1]==old,'all16227_original_valid_working_lines_byte_identical')
    check(canonical==canonical_bytes(parent['parent_bytes'],work)and canonical.startswith(parent['parent_bytes']),
          'CPU_canonical_is_exact_old11890_plus_every_new_working_row_including_nulls')
    check(len(canonical_rows)==len(rows)+12 and len({original.key(row)for row in canonical_rows})==len(canonical_rows),
          'canonical_working_key_counts_unique')
    plan=json.loads((output/'plan.json').read_text());cases={case['sample_id']:case for case in plan['cases']}
    selected={(sid,int(rep),arm)for sid,case in cases.items()for rep,arms in case['replica_arms'].items()for arm in arms if sid!=SID}
    expected=grade.planned_keys(cases)
    check(len(cases)==1091 and len(expected)==31831 and len(selected)==31798,'original_full_and_selected_denominators')
    selected_ids=json.loads((output/'selected_cases.json').read_text())
    check(selected_ids==dict(sample_ids=[sid for sid in cases if sid!=SID],selected_case_count=1090,
          selected_jobs=31798,full_cases=1091,full_jobs=31831),'exact_original1090_selected_case_order_and_scope')
    args=grade.parser().parse_args(['check','--plan',str(output/'plan.json'),'--scores',str(output/WORKING),
        '--judge-requests',str(output/'judge_requests.jsonl')])
    _,ph,loaded_cases=grade.load_plan(args)
    check(cases==loaded_cases and ph==incident['plan_sha256'],'frozen_plan_and_cohort_same_case_records')
    results=grade.indexed_results(args,cases,ph)
    working_keys=set()
    for row in rows:
        key=grade.validate_score(row,cases,results,ph);working_keys.add(key)
        check(type(row.get('unresolved_judge'))is bool,'real_unresolved_flag_boolean')
    original_keys={original.key(row)for row in parent['work_rows']}
    check(working_keys-original_keys<=selected and all(row['sample_id']!=SID for row in rows[16228:]),
          'all_new_rows_original_non0095_selected_keys_only')
    if restored:
        check(NEW_ID in starts and ends[NEW_ID].get('success')is True,'actual5232_successful_response_required')
        request=starts[NEW_ID]
        check(request['label']==group['recovery_label']and ends[NEW_ID]['label']==group['recovery_label']
              and request['payload']==group['payload']and request['payload_sha256']==group['payload_sha256']
              and request['sdk_max_retries']==0
              and request['unix']>=datetime.fromisoformat(contract['supplement']['created_utc']).timestamp(),
              'exact_once_manual5232_after_frozen_supplement')
        ancestor_audit.overlay(group,parent['target_original_row'],rows[entry['line']-1],entry,output,sha(output/'incident.json'),check)
        raw=recovered_raw(group,starts,ends,cases)
        check(rows[entry['line']-1]['raw_result']==raw,'recovered_raw_exact_unchanged_evaluator_replay')
        completion=json.loads((output/'transport_recovery_complete.json').read_text())
        check(completion['completed']is True and completion['actual_recovery_requests']==1
              and completion['resolved_logical_scores']==1 and completion['recovery_request_ids']==[NEW_ID]
              and completion['original_unusable_request_ids']==[OLD_ID]
              and completion['incident_sha256']==sha(output/'incident.json')
              and completion['supplement_freeze_sha256']==sha(output/'supplement_freeze.json')
              and completion['initial_resolved_working_sha256']==digest_bytes(b''.join(lines[:16228]))
              and completion['initial_resolved_canonical_sha256']==digest_bytes(b''.join(canonical_lines[:16240]))
              and completion['recovery_ledger_sha256']==digest_bytes(b''.join(line for line in ledger_lines if json.loads(line)['request_id']<=NEW_ID))
              and completion['all16227_valid_working_lines_preserved']is True and completion['original_files_modified']is False
              and completion['all0095_rows_untouched']is True and completion['SDK_automatic_retries']==0,
              'single_recovery_marker_binds_both_stream_prefixes_and_actual_5232_ledger')
    else:
        check(set(starts)-set(parent['starts'])==set(),'no_ordinary_call_before_single_recovery_marker')
    for rid,start in starts.items():
        if rid<=NEW_ID:continue
        parts=start['label'].split(':')
        check(restored and len(parts)==4 and parts[:2]==['T029',ph]and parts[2]!=SID and parts[2]in cases
              and start['sdk_max_retries']==0 and start['payload_sha256']==original.digest(start['payload'])
              and start['unix']>=ends[NEW_ID]['unix'],'ordinary_non0095_only_after_successful_single_recovery')
    unresolved=[original.key(row)for row in rows if not valid(row)]
    sidecar=(output/'unresolved_working_scores.jsonl').read_bytes()
    state=json.loads((output/'unresolved_working_state.json').read_text())
    check(sidecar==b''.join(line for row,line in zip(rows,lines)if not valid(row))
          and state['source_working_sha256']==digest_bytes(work)
          and state['unresolved_keys']==[list(key)for key in unresolved]
          and state['physical_in_flight']==[]and state['no_forced_zero']is True and state['no_automatic_retry']is True,
          'every_unknown_preserved_in_working_canonical_and_explicit_sidecars')
    if restored:
        if unresolved:
            phase=json.loads((output/'grading_driver_state.json').read_text())
            check(phase['stage']=='stopped_requires_inspection','new_null_requires_stopped_phase')
        check(not unresolved,'new_null_blocks_recovery_or_complete_PASS_never_silently_dropped')
    else:check(unresolved==[TARGET],'prepared_unresolved_scope_is_only_original1045')
    held=[row for row in canonical_rows if row['sample_id']==SID]
    old_held={original.key(row):line for row,line in zip(parent['parent_rows'],parent['parent_lines'])if row['sample_id']==SID}
    new_held={original.key(row):line for row,line in zip(canonical_rows,canonical_lines)if row['sample_id']==SID}
    check(len(held)==29 and old_held==new_held and sum(valid(row)for row in held)==17
          and sum(not valid(row)for row in held)==12 and all((SID,3,arm)not in working_keys for arm in cases[SID]['replica_arms']['3']),
          'all0095_17valid_12null_4missing_unchanged')
    selection=json.loads((GENERATION_ROOT/'mechanism_selection.json').read_text())['selected_case_ids']
    _,root_lines,root_rows=raw_rows(GENERATION_ROOT/'judgments.jsonl')
    old_facts={original.key(row):line for row,line in zip(root_rows,root_lines)if row['sample_id']in selection and row['replica']==1}
    new_facts={original.key(row):line for row,line in zip(canonical_rows,canonical_lines)if row['sample_id']in selection and row['replica']==1}
    check(len(old_facts)==len(new_facts)==348 and old_facts==new_facts,'all348_locked_fact_verdict_bytes_preserved')
    source_summary=check_actual_sources(rows,lines,starts,ends,ledger_lines,cases,results,ph,check)
    selected_resolved=len(selected&{original.key(row)for row in rows if valid(row)})
    if mode=='complete':
        check(len(rows)==31815 and len(canonical_rows)==31827 and selected<=working_keys
              and selected_resolved==31798 and not unresolved,'selected1090_all31798_resolved_and_full_stream_counts')
        merge=json.loads((output/'merge_receipt.json').read_text())
        driver=json.loads((output/'grading_driver_state.json').read_text())
        check(merge['stage']==driver['stage']=='awaiting_manual_0095_recovery'
              and merge['selected_resolved_jobs']==31798 and merge['working_resolved_rows']==31815
              and merge['canonical_rows']==31827 and merge['canonical_pending_null_rows']==12 and merge['canonical_ungraded_rows']==4
              and merge['canonical_sha256']==digest_bytes(canonical)and merge['working_sha256']==digest_bytes(work)
              and merge['ledger_sha256']==digest_bytes(ledger)and merge['study_complete']is False and merge['analysis_allowed']is False
              and driver['study_complete']is False and driver['analysis_allowed']is False,
              'resume_awaiting_not_original_pending_stopped_and_not_full_study_complete')
    usage_unknown=[rid for rid,end in ends.items()if not isinstance((end.get('response')or{}).get('usage'),dict)]
    reported={field:sum(((end.get('response')or{}).get('usage')or{}).get(field,0)or 0 for end in ends.values())
              for field in('prompt_tokens','completion_tokens','total_tokens')}
    return dict(**contract,mode=mode,recovery_complete=restored,work_bytes=work,work_lines=lines,work_rows=rows,
        canonical_bytes=canonical,canonical_lines=canonical_lines,canonical_rows=canonical_rows,
        ledger_bytes=ledger,ledger_lines=ledger_lines,starts=starts,ends=ends,results=results,cases=cases,
        selected_resolved_jobs=selected_resolved,source_summary=source_summary,
        cost=dict(physical_requests=len(starts),known_truncated_success_request_id=OLD_ID,
            known_truncated_response_usage=parent['target_usage'],usage_unreported_request_ids=usage_unknown,reported_usage=reported,
            usage_scope='All actual full-prefix requests counted once; reported5226 usage retained; six original failed attempts have unknown usage.'))


def self_test():
    """Only synthetic row bytes and absent-view refusal; no model or accuracy."""
    def raw(sid,arm,unknown=False):
        return json.dumps(dict(sample_id=sid,replica=1,arm=arm,unresolved_judge=unknown,
                               score=None if unknown else 0),sort_keys=True).encode()+b'\n'
    base=raw('held','valid')+raw('held','null',True)+raw('a','old')
    working=raw('held','valid')+raw('a','old')+raw('target','recover',True)+raw('b','new')
    derived=canonical_bytes(base,working)
    need(derived==base+raw('target','recover',True)+raw('b','new'),'synthetic_derived_stream_retains_both_unknowns')
    after=working.replace(raw('target','recover',True),raw('target','recover'))
    new=canonical_bytes(base,after)
    need(len(derived.splitlines())==len(new.splitlines())==5 and new.startswith(base),
         'synthetic_recovery_never_changes_old_null_prefix')
    before_lines=working.splitlines(keepends=True);after_lines=after.splitlines(keepends=True)
    need([i for i,(a,b)in enumerate(zip(before_lines,after_lines),1)if a!=b]==[3],
         'synthetic_exact_one_line_overlay')
    need(derived.splitlines(keepends=True)[3]==before_lines[2]
         and new.splitlines(keepends=True)[3]==after_lines[2],'synthetic_working_canonical_offset_binding')
    return dict(passed=True,synthetic_only=True,API_calls=0,actual_scores_opened=False,
                null_retention=True,single_line_overlay=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--check-source',action='store_true')
    modes.add_argument('--self-test',action='store_true')
    modes.add_argument('--check-prepared',action='store_true')
    modes.add_argument('--check-recovery',action='store_true')
    modes.add_argument('--check-complete',action='store_true')
    args=parser.parse_args()
    if args.self_test:result=self_test()
    elif args.check_source:
        parent=source_contract()
        engine=next(node for node in ast.parse(HELPER.read_text()).body if isinstance(node,ast.ClassDef)and node.name=='ResumeEngine')
        need([node.name for node in engine.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))]==['__init__'],
             'scientific_resume_engine_methods_inherited_only_initializer_changes')
        result=dict(passed=True,scope='Immutable source/old parent/targeted5226 facts only; no new-view or method-effect audit.',
            source_sha256=sha(__file__),helper_sha256=sha(HELPER),parent_files=20,original_working_rows=16228,
            original_valid_rows=16227,target_original_line=16221,target_canonical_line=16233,
            original_known_usage={key:parent['target_usage'][key]for key in('prompt_tokens','completion_tokens','total_tokens')},
            API_calls=0,overall_accuracy_computed=False)
    else:
        mode='complete'if args.check_complete else'recovery'if args.check_recovery else'prepared'
        data=verify_contract(args.output,mode)
        result=dict(passed=True,mode=mode,source_sha256=sha(__file__),plan_sha256=data['incident']['plan_sha256'],
            recovery_complete=data['recovery_complete'],working_rows=len(data['work_rows']),canonical_rows=len(data['canonical_rows']),
            unresolved_working_rows=sum(not valid(row)for row in data['work_rows']),
            unresolved_canonical_rows=sum(not valid(row)for row in data['canonical_rows']),
            selected_resolved_jobs=data['selected_resolved_jobs'],physical_requests=len(data['starts']),
            original16227_valid_rows_byte_preserved=True,original0095_partition_untouched=True,
            actual_source_validation=data['source_summary'],cost=data['cost'],
            study_complete=False,analysis_allowed=False,API_calls=0,overall_accuracy_computed=False,
            bindings={str((data['output']/name).resolve()):sha(data['output']/name)for name in(
                'incident.json','supplement_freeze.json','links_manifest.json',WORKING,ORIGINAL_WORKING,'judgments.jsonl','judge_requests.jsonl')})
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
