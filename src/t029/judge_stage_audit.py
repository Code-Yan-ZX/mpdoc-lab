"""Read-only CPU proof of explicit ordinary-judge recovery stages.

One immutable scientific/transport implementation may be reused with distinct
human-registered, pre-API frozen stage contracts. This is not an automatic retry
policy. A failed manual request can never become a new stage target. All real
attempts and unknowns remain evidence, including known5226 usage. No accuracy,
method effect, API call, label mutation, preparation, or final-DONE claim occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from src.t029 import grade
from src.t029 import judge_pending_resume_audit as resume
from src.t029 import judge_transport_recovery as transport

ROOT=grade.ROOT
GENERATION_ROOT=ROOT/'research/results/T029_r2'
RESUME=GENERATION_ROOT/'judging_pending_resume'
OLD_PENDING=GENERATION_ROOT/'judging_pending'
VIEW1=GENERATION_ROOT/'judging_recovery'
VIEW2=GENERATION_ROOT/'judging_recovery_v2'
OUT=GENERATION_ROOT/'judging_stage_01'
HELPER=ROOT/'src/t029/judge_stage.py'
WORKING='resolved_working_scores.jsonl'
ORIGINAL_WORKING='original_working_scores.jsonl'
SID='mmlb-0095'
ORIGINAL_FAILED=(3410,3411,3783,3784,3787,3789)
LOCK_NAMES={'.pending.lock','.pending_resume.lock','.judge_stage.lock','judgments.lock','resolved_working_scores.lock'}
need,sha,raw_rows=resume.need,resume.sha,resume.raw_rows
original=resume.original


def read(path):return json.loads(Path(path).read_text())
def digest(body):return hashlib.sha256(body).hexdigest()
def valid(row):return resume.valid(row)
def canonical(base,working):return resume.canonical_bytes(base,working)


def selected(plan):
    cases={c['sample_id']:c for c in plan['cases']}
    expected=grade.planned_keys(cases)
    return cases,expected,{key for key in expected if key[0]!=SID}


def settled(raw):
    events=[json.loads(line)for line in raw.splitlines()]
    starts,ends=original.settled(events,'request_start','request_end')
    need(set(starts)==set(ends)==set(range(1,len(starts)+1)),'settled_continuous_physical_request_ids')
    need(len({start['label']for start in starts.values()})==len(starts),'request_labels_unique_no_hidden_retry')
    return starts,ends


def usage(starts,ends):
    tokens=Counter(prompt_tokens=0,completion_tokens=0,total_tokens=0);unknown=[]
    for rid,end in ends.items():
        value=(end.get('response')or{}).get('usage')
        if not isinstance(value,dict):unknown.append(rid);continue
        for field in tokens:tokens[field]+=value.get(field,0)or 0
    return dict(physical_requests=len(starts),settled_requests=len(ends),reported_usage=dict(tokens),
        excluded_parent_physical_requests=280,whole_experiment_physical_requests=len(starts)+280,
        usage_unreported_request_ids=sorted(unknown),usage_known_requests=len(starts)-len(unknown),
        known_truncated_response_request_id=5226,known_truncated_response_usage=ends[5226]['response']['usage'],
        scope='All actual full-prefix attempts counted once; reported usage only, including5226. Missing usage is unknown, never zero.')


def standing_payload(case,prediction):
    gt=grade.analysis_case(case)['input']
    prompt=(f"Question: {gt['question']}\nPredicted Answer: {prediction}\nGround Truth Answer: {gt['answer']}\n\n"
            'Please evaluate if the predicted answer is correct compared to the ground truth.\n'
            'Score the answer on:\nBinary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect\n\n'
            'Return only a string with these scores in a dictionary and can be parsed by json.loads, e.g. {"binary_correctness": 1}')
    return dict(model='gpt-6-luna',messages=[dict(role='user',content=prompt)],max_tokens=512,temperature=0.)


def replay(start,end,case,prediction):
    if end.get('success')is not True:return None
    from evaluation.evaluate_responses import normalize_pages,process_item
    gt=grade.analysis_case(case)['input'];wrapper=grade.ReplayWrapper(start,end)
    exact={(gt['doc_id'],gt['question'],normalize_pages(gt['evidence_pages'])):gt}
    try:
        with redirect_stdout(io.StringIO()):
            result=process_item(dict(input=gt,final_answer=prediction,processed_response=prediction),wrapper,
                'gpt-6-luna',exact,{(gt['doc_id'],gt['question']):[gt]},512,0.,True)
    except(ValueError,KeyError,TypeError,IndexError,AttributeError):return None
    probe=dict(raw_result=result,execution_status='success',execution_failure=False,unresolved_judge=False,
        judge_truncated=wrapper.truncated,judge_model='gpt-6-luna',judge_max_tokens=512,judge_temperature=0,
        add_notanswerable=True,evaluator_sha256=grade.EVALUATOR_SHA256,sample_id=case['sample_id'],
        predicted_answer=prediction,score=result.get('score')if result else None,raw_judge_score=result.get('score')if result else None)
    return result if grade.valid_raw(probe,grade.analysis_case(case),prediction)else None


def ordinary(start,ph,cases,check=need):
    parts=start['label'].split(':')
    check(len(parts)==4 and parts[:2]==['T029',ph]and parts[2]in cases and parts[2]!=SID,
          'ordinary_original_non0095_label_never_manual_or_held')
    check(start['sdk_max_retries']==0 and start['payload_sha256']==original.digest(start['payload']),
          'ordinary_payload_hash_SDK0')
    return parts[2]


def fresh_original(start,starts,ph,cases,check=need):
    sid=ordinary(start,ph,cases,check)
    check(not any(other['label'].startswith(start['label']+':manual_')for other in starts.values()),
          'never_recover_same_original_case_label_payload_with_prior_manual_attempt_under_new_stage_name')
    return sid


def source_identity(check=need):
    from src.t029 import judge_stage as helper
    check(set(name for name,value in helper.StageEngine.__dict__.items()if callable(value))=={'__init__'},
          'stage_engine_overrides_only_initialization_not_scientific_methods')
    check(helper.StageEngine.execute is helper.v1.TransportEngine.execute
          and all(getattr(helper.StageEngine,name)is getattr(grade.Engine,name)
                  for name in('selected','ready','refresh','run_batch')),
          'same_frozen_600s_execute_and_original_scientific_method_identity')
    return dict(helper_sha256=sha(HELPER),source_sha256=sha(__file__),original_methods_inherited=True)


def stage_path(output,check=need):
    output=Path(output).resolve()
    check(output.parent==GENERATION_ROOT.resolve()and re.fullmatch(r'judging_stage_[0-9]{2,}',output.name)is not None,
          'explicit_confined_numbered_stage_sibling')
    return output


def regular_files(parent):
    return {str(path.resolve())for path in Path(parent).rglob('*')
        if path.is_file()and not path.is_symlink()and path.name not in LOCK_NAMES}


def verify_seals(sealed,parent,check=need):
    check(set(sealed)==regular_files(parent),'all_and_only_stopped_parent_regular_files_sealed_except_runtime_locks')
    for path,spec in sealed.items():
        value=Path(path)
        check(value.is_relative_to(parent)and not value.is_symlink()and value.stat().st_size==spec['bytes']
              and sha(value)==spec['sha256'],'sealed_parent_regular_bytes:'+path)


def base_resume(check=need):
    """Prove immutable5232 recovery even after later ordinary failures stop it."""
    meta=resume.metadata(RESUME,check);parent=meta['parent']
    work,lines,rows=raw_rows(RESUME/WORKING)
    can,canlines,canrows=raw_rows(RESUME/'judgments.jsonl')
    ledger,jlines,_=raw_rows(RESUME/'judge_requests.jsonl');starts,ends=settled(ledger)
    check(ledger.startswith(parent['ledger_bytes'])and 5232 in starts and ends[5232].get('success')is True,
          'resume_preserves_original5231_prefix_and_actual5232_success')
    group=meta['incident']['recovery_requests'][0];entry=group['affected_scores'][0]
    check(len(meta['incident']['recovery_requests'])==1 and len(group['affected_scores'])==1
          and entry['line']==16221 and entry['canonical_line']==16233 and tuple(entry['key'])==resume.TARGET
          and entry['original_score']==parent['target_original_row']and entry['line_sha256']==parent['target_line_sha256']
          and entry['generation_fingerprint']==parent['target_original_row']['generation_fingerprint'],
          'original_single1045_row16221_and_canonical16233_exact_frozen_alias')
    check(group['failed_request_id']==5226 and group['recovery_request_id']==5232
          and group['original_start']==starts[5226]and group['original_end']==ends[5226]
          and group['payload']==starts[5226]['payload']and group['payload_sha256']==starts[5226]['payload_sha256']
          and starts[5232]['payload']==group['payload']and starts[5232]['payload_sha256']==group['payload_sha256']
          and group['recovery_label']==group['original_label']+':manual_pending_truncation_recovery:1'
          and starts[5232]['label']==group['recovery_label']and starts[5232]['sdk_max_retries']==0
          and starts[5232]['unix']>=datetime.fromisoformat(meta['supplement']['created_utc']).timestamp()
          and ends[5232]['unix']>=starts[5232]['unix'],
          'original_single5226_to5232_payload_and_request_identity')
    check(len(lines)>=16228 and len({original.key(row)for row in rows})==len(rows),'resume16228_prefix_never_truncated_or_duplicated')
    for number,old in enumerate(parent['work_lines'],1):
        if number!=entry['line']:check(lines[number-1]==old,'resume_all16227_original_valid_bytes_preserved')
    resume.ancestor_audit.overlay(group,parent['target_original_row'],rows[entry['line']-1],entry,RESUME,sha(RESUME/'incident.json'),check)
    plan=read(GENERATION_ROOT/'plan.json');cases,expected,scope=selected(plan)
    actual=replay(starts[5232],ends[5232],cases['mmlb-1045'],rows[entry['line']-1]['predicted_answer'])
    check(actual is not None and rows[entry['line']-1]['raw_result']==actual,'resume5232_actual_valid_raw_replayed_without_API')
    marker=read(RESUME/'transport_recovery_complete.json')
    check(marker['completed']is True and marker['actual_recovery_requests']==1
          and marker['recovery_request_ids']==[5232]and marker['original_unusable_request_ids']==[5226]
          and marker['resolved_logical_scores']==1 and marker['incident_sha256']==sha(RESUME/'incident.json')
          and marker['supplement_freeze_sha256']==sha(RESUME/'supplement_freeze.json')
          and marker['initial_resolved_working_sha256']==digest(b''.join(lines[:16228]))
          and marker['initial_resolved_canonical_sha256']==digest(canonical(parent['parent_bytes'],b''.join(lines[:16228])))
          and marker['recovery_ledger_sha256']==digest(b''.join(raw for raw in jlines if json.loads(raw)['request_id']<=5232))
          and marker['all16227_valid_working_lines_preserved']is True and marker['all0095_rows_untouched']is True
          and marker['original_files_modified']is False and marker['SDK_automatic_retries']==0,
          'resume_completed5232_marker_preserves_closed_recovery_prefix_after_new_natural_stop')
    check(all(valid(row)for row in rows[:16228]),'resume_initial16228_are_actual_valid_not_new_unknowns')
    check(can==canonical(parent['parent_bytes'],work)and can.startswith(parent['parent_bytes']),
          'resume_canonical_exact_base_plus_all_working_tail_including_new_nulls')
    for rid,start in starts.items():
        if rid>5232:
            ordinary(start,meta['incident']['plan_sha256'],cases,check)
            check(start['unix']>=ends[5232]['unix'],'resume_ordinary_after_single5232_recovery')
    return dict(output=RESUME,metadata=meta,work_bytes=work,work_lines=lines,work_rows=rows,
        canonical_bytes=can,canonical_lines=canlines,canonical_rows=canrows,
        ledger_bytes=ledger,ledger_lines=jlines,starts=starts,ends=ends,
        base_bytes=parent['parent_bytes'],base_lines=parent['parent_lines'],base_rows=parent['parent_rows'],
        original_parent=parent,first_recovery=parent['first_recovery'],plan=plan,cases=cases,expected=expected,scope=scope,
        chain_views=[GENERATION_ROOT,VIEW1,VIEW2,OLD_PENDING,RESUME],
        journal_limits={str(GENERATION_ROOT/'judge_requests.jsonl'):3414,str(VIEW1/'judge_requests.jsonl'):3788,
            str(VIEW2/'judge_requests.jsonl'):3789,str(OLD_PENDING/'judge_requests.jsonl'):5231,
            str(RESUME/'judge_requests.jsonl'):len(starts)},manual_groups=[group])


def private_error(evidence,check=need):
    if evidence.get('available')is not True:return
    path=Path(evidence['raw_body_path'])
    check(evidence['complete']is True and evidence['representation']=='httpx_response.content'
          and path.stat().st_size==evidence['bytes']and sha(path)==evidence['sha256']
          and stat.S_IMODE(path.stat().st_mode)==0o600 and stat.S_IMODE(path.parent.stat().st_mode)==0o700,
          'actual_available_HTTP_body_kept_private_and_hash_bound_without_printing')


def validate_streams(proof,check=need,with_sources=True):
    """All existing valid rows and all nulls, without summing correctness."""
    cases,expected,scope=proof['cases'],proof['expected'],proof['scope']
    ph=sha(GENERATION_ROOT/'plan.json')
    args=grade.parser().parse_args(['check','--plan',str(GENERATION_ROOT/'plan.json')])
    loaded_plan,loaded_ph,loaded_cases=grade.load_plan(args)
    check(loaded_plan==proof['plan']and loaded_ph==ph and loaded_cases==cases
          and len(cases)==1091 and len(expected)==31831 and len(scope)==31798,
          'original_full_plan_resources_sources_cohort_and_denominators_unchanged')
    results=grade.indexed_results(args,cases,ph)
    rows,lines=proof['work_rows'],proof['work_lines'];canrows,canlines=proof['canonical_rows'],proof['canonical_lines']
    keys={grade.validate_score(row,cases,results,ph)for row in rows}
    check(all(type(row.get('unresolved_judge'))is bool for row in rows),'unresolved_flags_are_actual_booleans')
    check(len(keys)==len(rows)and len(canrows)==len(rows)+12,'unique_working_keys_and_exact_canonical_offset')
    check(all(original.key(row)in scope for row in rows[11878:]),'all_added_keys_from_original1090_scope')
    oldheld={original.key(row):raw for row,raw in zip(proof['base_rows'],proof['base_lines'])if row['sample_id']==SID}
    newheld={original.key(row):raw for row,raw in zip(canrows,canlines)if row['sample_id']==SID}
    check(oldheld==newheld and len(oldheld)==29
          and sum(valid(row)for row in canrows if row['sample_id']==SID)==17,
          'all0095_17valid_12null_4missing_rows_byte_preserved')
    check(not any(key[0]==SID and key[1]==3 for key in keys),'0095_four_replica3_keys_still_unjudged')
    factids=read(GENERATION_ROOT/'mechanism_selection.json')['selected_case_ids']
    _,factlines,factrows=raw_rows(GENERATION_ROOT/'judgments.jsonl')
    before={original.key(row):raw for row,raw in zip(factrows,factlines)if row['sample_id']in factids and row['replica']==1}
    after={original.key(row):raw for row,raw in zip(canrows,canlines)if row['sample_id']in factids and row['replica']==1}
    check(len(before)==len(after)==348 and before==after,'all348_locked_fact_rows_byte_identical')
    if with_sources:source_summary=actual_sources(proof,results,check)
    else:source_summary=None
    return results,source_summary


def actual_sources(proof,results,check=need):
    starts,ends=proof['starts'],proof['ends'];cases=proof['cases'];ph=sha(GENERATION_ROOT/'plan.json')
    journals={Path(path).resolve():limit for path,limit in proof['journal_limits'].items()}
    score_paths={(Path(root)/'judgments.jsonl').resolve()for root in proof['chain_views']}
    score_paths|={(Path(root)/WORKING).resolve()for root in proof['chain_views']if root not in(GENERATION_ROOT,VIEW1,VIEW2)}
    jc={};sc={};used=set();validlines=[];validkeys=set()
    for row,line in zip(proof['work_rows'],proof['work_lines']):
        if not valid(row):continue
        k=original.key(row);validkeys.add(k);validlines.append(line);source=row['judgment_source'];kind=source['kind']
        if kind in('new_judge','completed_journal_replay'):
            path=Path(source['path']).resolve();check(path in journals,'explicit_actual_ancestor_or_stage_journal_source')
            if path not in jc:
                ss,ee=settled(Path(path).read_bytes());labels={start['label']:rid for rid,start in ss.items()};jc[path]=(ss,ee,labels)
            ss,ee,labels=jc[path];rid=source.get('request_id')or labels[source['label']]
            check(rid in ss and rid<=journals[path]and ss[rid]==starts[rid]and ee[rid]==ends[rid]
                  and ee[rid].get('success')is True
                  and ee[rid]['response']['choices'][0]['message']['content'].strip()==row['raw_result']['explanation'],
                  'valid_raw_exact_actual_declared_journal_response')
            used.add(rid)
        elif kind=='T029_existing_same_case_answer':
            path=Path(source['path']).resolve();check(path in score_paths,'explicit_actual_old_or_stage_canonical_and_working_source')
            if path not in sc:
                rr=original.r.rows(path);index={r['generation_fingerprint']:r for r in rr}
                check(len(index)==len(rr),'actual_origin_score_fingerprints_unique');sc[path]=index
            origin=sc[path][source['generation_fingerprint']]
            check(original.key(origin)!=k and origin['sample_id']==k[0]and origin['predicted_answer']==row['predicted_answer']
                  and origin['raw_result']==row['raw_result']and original.digest(origin['raw_result'])==source['raw_result_sha256']
                  and grade.valid_raw(origin,grade.analysis_case(cases[k[0]]),row['predicted_answer']),
                  'actual_reuse_origin_same_case_GT_final_fingerprint_raw')
            grade.validate_score(origin,cases,results,ph)
    omitted=set(starts)-used
    check(set(ORIGINAL_FAILED)|{5226}<=omitted,'original_six_failures_and_known5226_unusable_success_not_valid_sources')
    for rid in omitted:
        if rid in ORIGINAL_FAILED or rid==5226:continue
        sid=ordinary(starts[rid],ph,cases,check)
        payload=starts[rid]['payload'];question=grade.analysis_case(cases[sid])['input']['question']
        check(payload['messages'][0]['content'].startswith('Question: '+question+'\nPredicted Answer: '),
              'unusable_extra_request_is_registered_original_case_payload')
        # A valid response without its genuine row is not a transport omission.
        aliases=[row for row in proof['work_rows']if row['sample_id']==sid
                 and payload==standing_payload(cases[sid],row['predicted_answer'])]
        check(aliases and replay(starts[rid],ends[rid],cases[sid],aliases[0]['predicted_answer'])is None,
              'each_additional_omitted_request_is_actual_unusable_ordinary_response')
    auditor=original.Audit(proof['output'])
    with tempfile.TemporaryDirectory(prefix='t029_stage_actual_valid_')as directory:
        projection=Path(directory)
        (projection/'judgments.jsonl').write_bytes(b''.join(validlines))
        (projection/'judge_requests.jsonl').write_bytes(b''.join(line for line in proof['ledger_lines']if json.loads(line)['request_id']in used))
        auditor.output=projection
        _,cost=auditor.judge(proof['plan'],cases,results,validkeys,ph)
    reported=usage(starts,ends)
    for field in('prompt_tokens','completion_tokens','total_tokens'):
        omitted_known=sum(((ends[rid].get('response')or{}).get('usage')or{}).get(field,0)or 0 for rid in omitted)
        check(cost[field]+omitted_known==reported['reported_usage'][field],'all_actual_reported_usage_including_omitted_success_counted_once')
    return dict(valid_rows_checked=len(validkeys),omitted_unusable_request_ids=sorted(omitted),
        original_raw_rule_assertions=sum(auditor.counts.values()),journal_paths=sorted(map(str,journals)),score_paths=sorted(map(str,score_paths)))


def registration_contract(path,check=need,seen=None,with_sources=True):
    """Inspect a sealed natural stop; this function never writes parent files."""
    check(with_sources is True,'actual_parent_contract_requires_full_raw_and_source_verification')
    path=Path(path).resolve();reg=read(path);output=stage_path(reg['planned_output'],check)
    check(path.parent==GENERATION_ROOT.resolve()and reg['version']=='T029_manual_judge_stage_incident_v1',
          'explicit_root_incident_inside_real_R2')
    check(type(reg['stage_id'])is int and reg['stage_id']>0
          and output.name==f"judging_stage_{reg['stage_id']:02d}"
          and Path(reg['generation_root']).resolve()==GENERATION_ROOT.resolve(),
          'registered_stage_number_and_real_generation_root')
    parent=Path(reg['parent_output']).resolve()
    check(parent!=output,'stage_cannot_parent_itself')
    visited=set(seen or());check(str(output)not in visited,'no_stage_ancestry_cycle');visited.add(str(output))
    verify_seals(reg['sealed_parent_files'],parent,check)
    if reg['parent_kind']=='resume':
        check(parent==RESUME.resolve()and reg['stage_id']==1,'stage01_starts_only_from_original_frozen_resume')
        proof=base_resume(check)
    else:
        check(reg['parent_kind']=='stage','only_declared_resume_or_stage_parent')
        stage_path(parent,check)
        proof=verify_contract(parent,'stopped_parent',check=check,_seen=visited,with_sources=with_sources)
        check(proof['incident']['stage_id']+1==reg['stage_id'],'strictly_next_explicit_registered_stage')
    check(read(parent/'grading_driver_state.json')['stage']=='stopped_requires_inspection',
          'natural_stopped_parent_never_automatically_resumed_or_complete')
    check(proof['canonical_bytes']==canonical(proof['base_bytes'],proof['work_bytes']),
          'registered_parent_exact_base_plus_all_working_rows_including_unknowns')
    for field,name,raw,rows in(('parent_working',WORKING,proof['work_bytes'],proof['work_rows']),
                               ('parent_canonical','judgments.jsonl',proof['canonical_bytes'],proof['canonical_rows'])):
        spec=reg[field]
        check(Path(spec['path']).resolve()==(parent/name).resolve()and spec['sha256']==digest(raw)
              and spec['bytes']==len(raw)and spec['rows']==len(rows)
              and spec['valid']==sum(valid(row)for row in rows)and spec['null']==sum(not valid(row)for row in rows),
              'root_registered_exact_parent_stream:'+field)
    spec=reg['parent_journal'];starts,ends=proof['starts'],proof['ends']
    check(Path(spec['path']).resolve()==(parent/'judge_requests.jsonl').resolve()
          and spec['sha256']==digest(proof['ledger_bytes'])and spec['bytes']==len(proof['ledger_bytes'])
          and spec['starts']==spec['ends']==spec['requests']==len(starts),'root_registered_settled_parent_journal')
    base=reg['canonical_base']
    check(Path(base['path']).resolve()==(VIEW2/'judgments.jsonl').resolve()
          and base['sha256']==digest(proof['base_bytes'])==sha(VIEW2/'judgments.jsonl')
          and base['bytes']==len(proof['base_bytes'])and base['rows']==11890,'permanent_original11890_canonical_base')
    failed=sorted(rid for rid,end in ends.items()if end.get('success')is not True)
    check(reg['known_failed_request_ids']==failed and set(ORIGINAL_FAILED)<=set(failed),
          'root_actual_failure_set_includes_new_ordinary_failure')
    unusable=reg['known_unusable_HTTP_success_ids']
    check(unusable==sorted(set(unusable))and 5226 in unusable,'known_unusable_successes_separate_from_failures')
    for rid in unusable:
        check(ends[rid].get('success')is True,'known_unusable_success_is_HTTP_success')
        check(reg['known_unusable_HTTP_success_usage'][str(rid)]==(ends[rid].get('response')or{}).get('usage'),
              'all_known_unusable_success_usage_preserved')
    for end in ends.values():private_error(end.get('error_evidence')or{},check)
    check(ends[5226]['response']['usage']['total_tokens']==1085,'known5226_reported1085_not_unknown_or_zero')
    manual=sorted(rid for rid,start in starts.items()if len(start['label'].split(':'))>4)
    check(manual==reg['prior_extra_judge_request_ids'],'every_prior_actual_manual_extra_counted_once')
    groups=reg['recovery_groups'];check(groups,'explicit_nonempty_manual_recovery_registration')
    check(reg['planned_new_manual_request_ids']==list(range(len(starts)+1,len(starts)+1+len(groups))),
          'new_manual_IDs_follow_all_settled_parent_attempts')
    affected=set();neworiginals=set();ph=sha(GENERATION_ROOT/'plan.json')
    for group in groups:
        rid=group['original_request_id'];check(rid not in neworiginals,'original_request_registered_only_once');neworiginals.add(rid)
        check(rid in starts and starts[rid]==group['original_start']and ends[rid]==group['original_end']
              and group['original_label']==starts[rid]['label']and group['payload_sha256']==starts[rid]['payload_sha256'],
              'registered_original_actual_ordinary_request_and_end')
        sid=fresh_original(starts[rid],starts,ph,proof['cases'],check)
        aliases=group['aliases'];check(aliases,'all_affected_aliases_registered')
        matched=set()
        for entry in aliases:
            number=entry['working_line'];check(number not in affected,'one_original_alias_registered_once');affected.add(number)
            row=proof['work_rows'][number-1];raw=proof['work_lines'][number-1]
            check(not valid(row)and row.get('unresolved_judge')is True and row['score']is None
                  and row==entry['original_score']and original.key(row)==tuple(entry['key'])
                  and row['generation_fingerprint']==entry['generation_fingerprint']and digest(raw)==entry['line_sha256']
                  and row['sample_id']==sid and row['judgment_source']['kind']=='new_judge'
                  and row['judgment_source']['label']==starts[rid]['label']
                  and starts[rid]['payload']==standing_payload(proof['cases'][sid],row['predicted_answer'])
                  and starts[rid]['label'].split(':')[3]==original.digest(dict(prediction=row['predicted_answer']))
                  and replay(starts[rid],ends[rid],proof['cases'][sid],row['predicted_answer'])is None,
                  'registered_null_exact_raw_line_key_GT_final_payload_and_unusable_original_response')
            matched.add(original.key(row))
        allaliases={original.key(row)for row in proof['work_rows']if not valid(row)
            and row['judgment_source'].get('label')==starts[rid]['label']}
        check(matched==allaliases,'complete_original_shared_answer_alias_group')
    nulls={i for i,row in enumerate(proof['work_rows'],1)if not valid(row)}
    check(affected==nulls,'all_and_only_new_non0095_unknowns_registered_no_valid_row_regrading')
    prior_failures=set(ORIGINAL_FAILED)
    prior_unusable={5226}
    for group in proof['manual_groups']:
        prior_failures.add(group['failed_request_id'])
    check(set(failed)-prior_failures<=neworiginals,'no_unregistered_new_physical_failure_hidden')
    check(set(unusable)-prior_unusable<={g['failed_request_id']for g in proof['manual_groups']}|neworiginals,
          'no_unregistered_unusable_success_hidden')
    budget=reg['budget'];bound=30770+len(manual)+len(groups)+3
    check(budget['new_segment_physical_limit']==31720 and budget['parent_segment_spent']==280
          and budget['total_physical_limit']==32000 and budget['original_full_segment_bound']==30770
          and budget['reserved_final_0095_manual_requests']==3 and budget['no_limit_increase']is True
          and budget['conservative_full_segment_bound']==bound<=31720
          and budget['whole_experiment_bound']==bound+280<=32000,'all_extra_attempts_and_reserved_final_three_inside_unchanged_budgets')
    check(type(reg['workers'])is int and reg['workers']>0 and(reg['stage_id']!=1 or reg['workers']==8)
          and reg['generation_workers_per_gpu_unchanged']==4
          and reg['new_API_calls_at_declaration']==0 and reg['study_complete']is False,
          'declared_transport_workers8_generation4_zero_API_no_completion_claim')
    policy=reg['policy']
    for name in('root_inspected_before_declaration','reject_recovery_of_any_previous_manual_attempt',
                 'same_question_GT_prediction_payload','no_generation_rerun','no_rejudge_valid','no_ordinary_0095_API',
                 'no_automatic_new_stage','no_automatic_recovery','first_invalid_recovery_stops',
                 'ordinary_batch_settles_before_stop','no_statistics_until_required_final_gate'):
        check(policy[name]is True,'explicit_root_stage_policy:'+name)
    check(policy['manual_payload_attempts_per_original_group']==1 and policy['judge_model']=='gpt-6-luna'
          and policy['max_tokens']==512 and policy['temperature']==0 and policy['SDK_retries']==0
          and policy['timeout_seconds']==600,'standing_payload_and_single_600s_SDK0_attempt')
    results,summary=validate_streams(proof,check,with_sources)
    actual_unusable_success=sorted(rid for rid in summary['omitted_unusable_request_ids']if ends[rid].get('success')is True)
    check(actual_unusable_success==unusable,'all_and_only_actual_unusable_HTTP_successes_explicitly_registered')
    return dict(registration=reg,registration_path=path,output=output,parent=parent,parent_proof=proof,
        results=results,parent_source_summary=summary)


def metadata(output=OUT,check=need,_seen=None,with_sources=True):
    output=stage_path(output,check)
    check(all((output/name).is_file()for name in('incident.json','supplement_freeze.json','links_manifest.json')),
          'stage_not_prepared_refuse_before_scores_or_API')
    source_identity(check)
    incident=read(output/'incident.json');supp=read(output/'supplement_freeze.json');links=read(output/'links_manifest.json')
    registration=incident['root_registration'];path=Path(registration['path']).resolve()
    check(sha(path)==registration['sha256'],'root_registration_hash_bound_before_API')
    source=registration_contract(path,check,_seen,with_sources)
    check(source['output']==output and Path(incident['generation_root']).resolve()==GENERATION_ROOT.resolve()
          and Path(incident['parent_output']).resolve()==source['parent']and Path(incident['view_output']).resolve()==output
          and incident['stage_id']==source['registration']['stage_id']and incident['parent_kind']==source['registration']['parent_kind'],
          'stage_incident_directory_number_and_parent_identity')
    for name in('incident.json','links_manifest.json'):
        check(sha(output/name)==supp[name.replace('.json','_sha256')],'stage_incident_and_links_frozen')
    ph=sha(GENERATION_ROOT/'plan.json')
    check(incident['plan_sha256']==supp['plan_sha256']==ph
          and incident['additional_API_calls_at_prepare']==supp['additional_API_calls_before_supplement_freeze']==0,
          'same_plan_and_zero_API_before_supplement')
    for path,wanted in supp['sources'].items():check(sha(path)==wanted,'stage_and_ancestor_sources_unchanged:'+path)
    for path,wanted in supp['sealed_parent_artifacts'].items():check(sha(path)==wanted,'all_sealed_parent_and_ancestor_bytes_unchanged:'+path)
    for path,spec in source['registration']['sealed_parent_files'].items():
        check(supp['sealed_parent_artifacts'].get(path)==spec['sha256'],'all_stopped_parent_regular_files_inherited')
    parent_supp=read(source['parent']/'supplement_freeze.json')
    for path,wanted in parent_supp['sources'].items():check(supp['sources'].get(path)==wanted,'all_original_sources_inherited')
    for path,wanted in parent_supp['sealed_parent_artifacts'].items():
        check(supp['sealed_parent_artifacts'].get(path)==wanted,'all_original_artifact_seals_inherited')
    for end in source['parent_proof']['ends'].values():
        evidence=end.get('error_evidence')or{}
        if evidence.get('available')is True:
            private_error(evidence,check);body=Path(evidence['raw_body_path']).resolve()
            check(supp['sealed_parent_artifacts'].get(str(body))==sha(body),
                  'all_available_ancestor_HTTP_body_bytes_sealed_without_copy_or_printing')
    for path in(HELPER,Path(__file__),Path(incident['protocol']['path']),source['registration_path']):
        check(supp['sources'].get(str(path.resolve()))==sha(path),'required_stage_tool_protocol_incident_frozen:'+path.name)
    check(not any(Path(path).name in{'judge_finalize.py','judge_finalize_audit.py','judge_finalize_finish.py',
              'held_case_bounds.py','held_case_bounds_audit.py','held_case_bounds_finish.py'}for path in supp['sources']),
          'mutable_unactivated_final_helpers_not_frozen_into_activated_stage_chain')
    check(Path(incident['protocol']['path']).resolve()==(ROOT/'research/protocols/T029_explicit_judge_stages.md').resolve()
          and incident['protocol']['sha256']==sha(incident['protocol']['path']),'explicit_stage_protocol_bound')
    check(supp['prior_supplement_sha256']==sha(source['parent']/'supplement_freeze.json'),'prior_stage_supplement_bound')
    for name,wanted in supp['original_bindings'].items():
        check(sha(GENERATION_ROOT/name)==sha(output/name)==wanted,'original_generation_and_grading_contract:'+name)
    for name in('pending_case.json','selected_cases.json'):
        check((output/name).read_bytes()==(source['parent']/name).read_bytes(),'original1090_scope_and0095_partition_unchanged:'+name)
    check((output/ORIGINAL_WORKING).read_bytes()==source['parent_proof']['work_bytes'],
          'permanent_complete_parent_working_snapshot_including_nulls')
    names=set()
    for link in links['links']:
        name=link['name'];check(name not in names and Path(name).name==name,'unique_confined_generation_link');names.add(name)
        check((output/name).is_symlink()and os.readlink(output/name)==link['relative_target']
              and(output/name).resolve()==(GENERATION_ROOT/name).resolve(),'direct_real_R2_readonly_link')
    check(names==set(transport.LINKS),'all_and_only_original_readonly_generation_links')
    for name in links['own_outputs']:
        check(not(output/name).is_symlink()and(output/name).resolve().is_relative_to(output),'private_owned_stage_output')
    for name in('wire_audit_cache_index.json','wire_audit_cache_progress.json'):
        snapshot=links['owned_snapshots'][name]
        check(name not in names and not(output/name).is_symlink()and(output/name).is_file()
              and read(output/name)['plan_sha256']==ph
              and Path(snapshot['original_path']).resolve()==(GENERATION_ROOT/name).resolve()
              and snapshot['mutable_private_snapshot']is True,'two_owned_private_cache_snapshots_same_plan')
    check(set(links['owned_snapshots'])==set(transport.OWNED_CACHE_SNAPSHOTS),'exact_two_owned_cache_snapshots')
    check(not any((output/name).exists()for name in('metrics.json','independent_statistics.json','final_audit.json','per_case_contributions.csv')),
          'ordinary_stage_cannot_analyze_or_claim_full_completion')
    return dict(output=output,incident=incident,supplement=supp,links=links,source_contract=source)


def verify_contract(output=OUT,mode='complete',check=need,_seen=None,with_sources=True):
    """Reusable proof for future stages/finalizers; never writes a receipt."""
    check(with_sources is True,'actual_stage_contract_requires_full_raw_and_source_verification')
    check(mode in('prepared','recovery','complete','stopped_parent'),'one_explicit_stage_audit_mode')
    meta=metadata(output,check,_seen,with_sources);output=meta['output'];incident=meta['incident'];supp=meta['supplement']
    source=meta['source_contract'];parent=source['parent_proof'];reg=source['registration']
    work,lines,rows=raw_rows(output/WORKING);can,canlines,canrows=raw_rows(output/'judgments.jsonl')
    ledger,jlines,_=raw_rows(output/'judge_requests.jsonl');starts,ends=settled(ledger)
    n=len(parent['starts']);groups=incident['recovery_requests'];restored=(output/'transport_recovery_complete.json').is_file()
    check(ledger.startswith(parent['ledger_bytes'])and n<=len(starts)<=incident['budget']['conservative_full_segment_bound']<=31720,
          'full_parent_ledger_exact_prefix_settled_and_bounded')
    check(len(groups)==len(reg['recovery_groups'])and groups,'exact_registered_manual_group_count')
    check(incident['canonical_base']==reg['canonical_base'],'same_fixed11890_canonical_base_spec')
    for field,name,raw,count in(('parent_scores','judgments.jsonl',parent['canonical_bytes'],len(parent['canonical_rows'])),
                               ('parent_working',WORKING,parent['work_bytes'],len(parent['work_rows']))):
        spec=incident[field]
        check(Path(spec['path']).resolve()==(source['parent']/name).resolve()and spec['sha256']==digest(raw)
              and spec['bytes']==len(raw)and spec['rows']==count,'stage_incident_exact_parent_stream:'+field)
    check(incident['parent_working']['valid']==sum(valid(row)for row in parent['work_rows'])
          and incident['parent_working']['unresolved']==sum(not valid(row)for row in parent['work_rows']),
          'stage_incident_parent_valid_and_unknown_counts')
    spec=incident['parent_journal']
    check(Path(spec['path']).resolve()==(source['parent']/'judge_requests.jsonl').resolve()
          and spec['sha256']==digest(parent['ledger_bytes'])and spec['bytes']==len(parent['ledger_bytes'])
          and spec['starts']==spec['ends']==n,'stage_parent_settled_journal_identity')
    parent_fail=sorted(rid for rid,end in parent['ends'].items()if end.get('success')is not True)
    parent_usage=usage(parent['starts'],parent['ends'])
    for name,wanted in(('known_failed_request_ids',parent_fail),
                        ('known_unusable_HTTP_success_request_ids',reg['known_unusable_HTTP_success_ids']),
                        ('usage_unreported_request_ids',parent_usage['usage_unreported_request_ids']),
                        ('known_truncated_response_usage',parent['ends'][5226]['response']['usage'])):
        check(incident[name]==supp[name]==wanted,'stage_explicit_parent_cost_classification:'+name)
    check(incident['ordinary_judge_workers']==supp['ordinary_judge_workers']==reg['workers']
          and incident['transport_timeout_seconds']==600 and incident['sdk_max_retries']==0,
          'declared_workers8_600s_SDK0_not_a_payload_or_generation_change')
    check(incident['budget']=={k:reg['budget'][k]for k in('new_segment_physical_limit','parent_segment_spent',
          'total_physical_limit','conservative_full_segment_bound','whole_experiment_bound','no_limit_increase')},
          'stage_exact_registered_conservative_and_hard_budgets')
    for name in('no_0095_API','no_automatic_retry','no_analyze_or_statistics','no_full_completion_claim',
                 'recover_only_registered_ordinary_groups_once','never_reregister_a_manual_attempt',
                 'sequential_validate_before_next_request','ordinary_batch_settles_then_stops_on_new_unresolved',
                 'preserve_all_parent_valid_lines_byte_for_byte','preserve_all_parent_unknown_originals',
                 'canonical_rederived_from_fixed_base_and_complete_working'):
        check(incident['policy'][name]is True,'stage_policy:'+name)
    parent_supp=read(source['parent']/'supplement_freeze.json')
    check(supp['sealed_mechanism_bindings']==parent_supp['sealed_mechanism_bindings']
          and supp['sealed_error_evidence']==incident['sealed_error_evidence']==parent_supp['sealed_error_evidence'],
          'original_locked_fact_and_private_error_metadata_inherited')
    for name,wanted in supp['sealed_mechanism_bindings'].items():check(sha(GENERATION_ROOT/name)==wanted,'locked_fact_file_hash:'+name)
    private_error(supp['sealed_error_evidence'],check)
    check(supp['original_working_sha256']==digest(parent['work_bytes']),
          'stage_permanent_original_working_hash_matches_full_parent_snapshot')
    if mode=='prepared':
        check(not restored and work==parent['work_bytes']and can==parent['canonical_bytes']and ledger==parent['ledger_bytes'],
              'prepared_view_is_exact_parent_streams_with_original_unknowns_zero_new_API')
    else:check(restored,'successful_manual_completion_required_no_failed_manual_can_parent_next_stage')
    check(len(parent['work_rows'])<=len(rows)<=31815 and len({original.key(row)for row in rows})==len(rows),
          'working_parent_prefix_not_truncated_or_duplicated')
    check(can==canonical(parent['base_bytes'],work)and len(canrows)==len(rows)+12,
          'canonical_rederived_from_full_working_including_existing_recovered_positions_and_new_nulls')
    changed={};freeze_time=datetime.fromisoformat(supp['created_utc']).timestamp()
    for index,(group,registered)in enumerate(zip(groups,reg['recovery_groups']),1):
        failed,rid=group['failed_request_id'],group['recovery_request_id']
        check(failed==registered['original_request_id']and rid==n+index
              and group['original_start']==parent['starts'][failed]and group['original_end']==parent['ends'][failed]
              and group['original_label']==registered['original_label']
              and group['recovery_label']==group['original_label']+':manual_stage_recovery:'+str(incident['stage_id'])+':1'
              and group['payload']==parent['starts'][failed]['payload']
              and group['payload_sha256']==registered['payload_sha256'],
              'only_registered_original_payload_manual_once_with_new_sequential_ID')
        check(len(group['affected_scores'])==len(registered['aliases']),'complete_registered_alias_count')
        if restored:
            check(rid in starts and ends[rid].get('success')is True
                  and starts[rid]['label']==group['recovery_label']and ends[rid]['label']==group['recovery_label']
                  and starts[rid]['payload']==group['payload']and starts[rid]['payload_sha256']==group['payload_sha256']
                  and starts[rid]['sdk_max_retries']==0 and starts[rid]['unix']>=freeze_time
                  and(index==1 or starts[rid]['unix']>=ends[rid-1]['unix']),
                  'one_actual_successful_manual_request_after_freeze_and_previous_validation')
        for entry,original_entry in zip(group['affected_scores'],registered['aliases']):
            line=entry['line'];check(line not in changed,'manual_alias_line_not_repeated');changed[line]=entry
            before=parent['work_rows'][line-1]
            check(line==original_entry['working_line']and entry['line_sha256']==original_entry['line_sha256']
                  and entry['key']==original_entry['key']and entry['original_score']==original_entry['original_score']==before
                  and entry['generation_fingerprint']==before['generation_fingerprint']
                  and parent['canonical_lines'][entry['canonical_line']-1]==parent['work_lines'][line-1]
                  and original.key(parent['canonical_rows'][entry['canonical_line']-1])==tuple(entry['key']),
                  'working_and_existing_canonical_null_positions_exactly_bound')
            if restored:
                resume.ancestor_audit.overlay(group,before,rows[line-1],entry,output,sha(output/'incident.json'),check)
                raw=replay(starts[rid],ends[rid],parent['cases'][before['sample_id']],before['predicted_answer'])
                check(raw is not None and rows[line-1]['raw_result']==raw
                      and canlines[entry['canonical_line']-1]==lines[line-1],
                      'single_actual_raw_applied_to_every_alias_in_both_streams_accept_either_binary_label')
    check(set(changed)=={i for i,row in enumerate(parent['work_rows'],1)if not valid(row)},
          'all_and_only_registered_parent_working_nulls_eligible')
    for number,old in enumerate(parent['work_lines'],1):
        if not restored or number not in changed:check(lines[number-1]==old,'all_parent_valid_row_bytes_unchanged')
    if restored:
        marker=read(output/'transport_recovery_complete.json');prefix=len(parent['work_rows'])
        check(marker['completed']is True and marker['plan_sha256']==incident['plan_sha256']and marker['stage_id']==incident['stage_id']
              and marker['actual_recovery_requests']==len(groups)and marker['resolved_logical_scores']==len(changed)
              and marker['recovery_request_ids']==list(range(n+1,n+1+len(groups)))
              and marker['original_unusable_request_ids']==[g['failed_request_id']for g in groups]
              and marker['incident_sha256']==sha(output/'incident.json')and marker['supplement_freeze_sha256']==sha(output/'supplement_freeze.json')
              and marker['initial_resolved_working_sha256']==digest(b''.join(lines[:prefix]))
              and marker['initial_resolved_canonical_sha256']==digest(canonical(parent['base_bytes'],b''.join(lines[:prefix])))
              and marker['recovery_ledger_sha256']==digest(b''.join(raw for raw in jlines if json.loads(raw)['request_id']<=n+len(groups)))
              and marker['all_parent_valid_lines_preserved']is True and marker['all0095_rows_untouched']is True
              and marker['original_files_modified']is False and marker['SDK_automatic_retries']==0,
              'manual_completion_marker_binds_exact_score_and_ledger_prefixes_after_later_continuation')
        check(all(valid(row)for row in rows[:prefix]),'all_original_parent_rows_resolved_after_single_manual_recovery')
    else:check(len(starts)==n,'no_ordinary_or_manual_API_before_prepared_mode')
    for rid,start in starts.items():
        if rid<=n+len(groups):continue
        ordinary(start,incident['plan_sha256'],parent['cases'],check)
        check(restored and start['unix']>=ends[n+len(groups)]['unix'],'ordinary_non0095_only_after_complete_manual_phase')
    unknown=[original.key(row)for row in rows if not valid(row)]
    sidecar=(output/'unresolved_working_scores.jsonl').read_bytes();state=read(output/'unresolved_working_state.json')
    check(sidecar==b''.join(raw for row,raw in zip(rows,lines)if not valid(row))
          and state['source_working_sha256']==digest(work)and state['unresolved_keys']==[list(key)for key in unknown]
          and state['unresolved_score_rows']==len(unknown)and state['physical_in_flight']==[]
          and state['no_forced_zero']is True and state['no_automatic_retry']is True,
          'all_unknowns_retained_in_working_canonical_and_sidecars_no_inflight')
    current_failed={rid for rid,end in ends.items()if end.get('success')is not True}
    for end in ends.values():private_error(end.get('error_evidence')or{},check)
    if mode in('prepared','recovery','complete'):
        check(current_failed==set(incident['known_failed_request_ids']),'new_failure_blocks_prepared_recovery_complete_PASS')
    if mode=='stopped_parent':
        check(restored and unknown and read(output/'grading_driver_state.json')['stage']=='stopped_requires_inspection',
              'new_ordinary_unknown_requires_explicit_natural_stop_before_future_registration')
        for key in unknown:
            row=next(row for row in rows if original.key(row)==key);src=row['judgment_source']
            labels={start['label']:rid for rid,start in starts.items()};rid=labels.get(src.get('label'))
            check(src.get('kind')=='new_judge'and rid is not None and rid>n+len(groups),
                  'future_target_can_only_be_new_ordinary_not_any_manual_attempt')
    elif mode!='prepared':check(not unknown,'new_unknown_blocks_recovery_or_complete_PASS')
    proof=dict(output=output,metadata=meta,incident=incident,supplement=supp,parent_proof=parent,
        work_bytes=work,work_lines=lines,work_rows=rows,canonical_bytes=can,canonical_lines=canlines,canonical_rows=canrows,
        ledger_bytes=ledger,ledger_lines=jlines,starts=starts,ends=ends,
        base_bytes=parent['base_bytes'],base_lines=parent['base_lines'],base_rows=parent['base_rows'],
        first_recovery=parent['first_recovery'],plan=parent['plan'],cases=parent['cases'],expected=parent['expected'],scope=parent['scope'],
        chain_views=parent['chain_views']+[output],journal_limits={**parent['journal_limits'],str(output/'judge_requests.jsonl'):len(starts)},
        manual_groups=parent['manual_groups']+groups,recovery_complete=restored,mode=mode,cost=usage(starts,ends))
    results,summary=validate_streams(proof,check,with_sources)
    proof.update(results=results,source_summary=summary)
    resolved=len(parent['scope']&{original.key(row)for row in rows if valid(row)})
    proof['selected_resolved_jobs']=resolved
    if mode=='complete':
        check(len(rows)==31815 and len(canrows)==31827 and resolved==31798 and not unknown,
              'all_original1090_jobs_resolved_full_streams_preserve12_0095_nulls_four_missing')
        merge=read(output/'merge_receipt.json');driver=read(output/'grading_driver_state.json')
        check(merge['stage']==driver['stage']=='awaiting_manual_0095_recovery'
              and merge['selected_resolved_jobs']==31798 and merge['working_resolved_rows']==31815
              and merge['canonical_rows']==31827 and merge['canonical_pending_null_rows']==12 and merge['canonical_ungraded_rows']==4
              and merge['canonical_sha256']==digest(can)and merge['working_sha256']==digest(work)and merge['ledger_sha256']==digest(ledger)
              and merge['study_complete']is False and merge['analysis_allowed']is False
              and driver['study_complete']is False and driver['analysis_allowed']is False,
              'normal_selected_completion_is_awaiting_not_full_study_or_analysis_complete')
    return proof


def self_test():
    def raw(sid,arm,unknown=False):
        return json.dumps(dict(sample_id=sid,replica=1,arm=arm,unresolved_judge=unknown,score=None if unknown else 0)).encode()+b'\n'
    base=raw('held','valid')+raw('held','null',True)+raw('a','old')
    work=raw('held','valid')+raw('a','old')+raw('target','x',True)+raw('target','y',True)
    before=canonical(base,work);afterwork=work.replace(raw('target','x',True),raw('target','x')).replace(raw('target','y',True),raw('target','y'))
    after=canonical(base,afterwork)
    need(before==base+raw('target','x',True)+raw('target','y',True),'synthetic_all_original_nulls_preserved')
    need(after==base+raw('target','x')+raw('target','y'),'synthetic_existing_canonical_aliases_synchronously_overlay')
    need(after.startswith(base)and len(after.splitlines())==len(before.splitlines()),'synthetic_no_valid_or_held_prefix_mutation')
    need(30770+4+1+3==30778 and 30778+280==31058,'synthetic_stage01_extra_and_final_reserved_budget')
    payload=dict(model='gpt-6-luna');start=dict(label='T029:synthetic:a:prediction',sdk_max_retries=0,
        payload=payload,payload_sha256=original.digest(payload))
    cases={'a':{},'b':{}}
    need(fresh_original(start,{1:start},'synthetic',cases)=='a','synthetic_fresh_ordinary_target_accepted')
    manual=dict(start,label=start['label']+':manual_stage_recovery:1:1')
    for candidate,history in((manual,{1:manual}),(start,{1:start,2:manual})):
        try:fresh_original(candidate,history,'synthetic',cases)
        except AssertionError:pass
        else:raise AssertionError('synthetic_manual_or_previous_manual_must_be_rejected')
    other=dict(start,label='T029:synthetic:b:prediction')
    need(fresh_original(start,{1:start,2:dict(other,label=other['label']+':manual_stage_recovery:1:1')},
                        'synthetic',cases)=='a','synthetic_equal_HTTP_body_in_different_case_is_not_same_case_retry')
    case=dict(sample_id='synthetic-case',input=dict(doc_id='synthetic.pdf',question='Synthetic question?',
        answer='gold',evidence_pages=[1],answer_format='Str',doc_type='Synthetic'))
    payload=standing_payload(case,'prediction')
    for value,finish,content in((0,'stop','{"binary_correctness":0}'),(1,'stop','{"binary_correctness":1}'),
                                (None,'length','{"binary_correctness":1}'),(None,'stop','')):
        result=replay(dict(payload=payload),dict(success=True,response=dict(choices=[dict(
            message=dict(content=content),finish_reason=finish)])),case,'prediction')
        need((result is not None)==(value is not None),'synthetic_original_evaluator_accepts_valid0_or1_only')
        if result is not None:need(result['score']==value,'synthetic_valid_zero_is_not_a_service_failure')
    return dict(passed=True,synthetic_only=True,API_calls=0,actual_scores_opened=False,
        both_stream_alias_overlay=True,original_null_preservation=True,budget_extra_counted_once=True,
        manual_retry_rejected=True,different_case_identity_preserved=True,either_binary_label_accepted=True,
        empty_and_length_rejected=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--registration','--incident',dest='registration',type=Path)
    modes=parser.add_mutually_exclusive_group()
    for name in('check-source','check-prepared','check-recovery','check-complete','check-stopped-parent','self-test'):
        modes.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.self_test:result=self_test()
    elif args.check_source:
        need(args.registration is not None,'explicit_root_registration_required_for_source_parent_check')
        identity=source_identity()
        data=registration_contract(args.registration)
        parent=data['parent_proof']
        result=dict(passed=True,scope='Registered immutable parent and targeted transport failure only; no method effects or new stage audit.',
            source_sha256=sha(__file__),registration_sha256=sha(args.registration),stage_id=data['registration']['stage_id'],
            parent_rows=len(parent['work_rows']),parent_valid_rows=sum(valid(row)for row in parent['work_rows']),
            parent_null_rows=sum(not valid(row)for row in parent['work_rows']),parent_physical_requests=len(parent['starts']),
            parent_source_validation=data['parent_source_summary'],cost=usage(parent['starts'],parent['ends']),
            implementation_identity=identity,
            API_calls=0,overall_accuracy_computed=False)
    else:
        mode='complete'if args.check_complete else'recovery'if args.check_recovery else'stopped_parent'if args.check_stopped_parent else'prepared'
        data=verify_contract(args.output,mode)
        result=dict(passed=True,mode=mode,source_sha256=sha(__file__),stage_id=data['incident']['stage_id'],
            recovery_complete=data['recovery_complete'],working_rows=len(data['work_rows']),canonical_rows=len(data['canonical_rows']),
            unresolved_working_rows=sum(not valid(row)for row in data['work_rows']),selected_resolved_jobs=data['selected_resolved_jobs'],
            actual_sources=data['source_summary'],cost=data['cost'],study_complete=False,analysis_allowed=False,
            API_calls=0,overall_accuracy_computed=False)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
