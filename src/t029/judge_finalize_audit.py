"""CPU-only audit of explicit final completion of the held original case.

Original generation/factor/runtime/statistical auditors remain unchanged. Every
ancestor and the pending working stream remain evidence. A temporary successful
judge projection omits only the independently proved unusable parent attempts.
The full real ledger retains every attempt and every reported usage field,
including the reported573/512/1085 tokens of5226.
This auditor never calls a model, changes a label, or judges correctness itself.
This pre-activation revision supersedes earlier source-only receipts. It binds
an explicit effective-stage pointer and the immutable recursive stage proof;
no activated source is changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from src.t029 import grade
from src.t029 import judge_recovery_v2_audit as prior_audit
from src.t029 import judge_stage_audit as stage_audit

original = prior_audit.original
ROOT = prior_audit.ROOT
GENERATION_ROOT = ROOT/'research/results/T029_r2'
VIEW1 = GENERATION_ROOT/'judging_recovery'
VIEW2 = GENERATION_ROOT/'judging_recovery_v2'
OLD_PENDING = GENERATION_ROOT/'judging_pending'
POINTER = GENERATION_ROOT/'judge_effective_view.json'
OUT = GENERATION_ROOT/'judging_final'
SOURCE_REVISION = 'unprepared_final_effective_stage_v3'
SID = 'mmlb-0095'
ORIGINAL_NULL_REQUESTS = (3783,3784,3787)
need,sha,raw_rows = prior_audit.need,prior_audit.sha,prior_audit.raw_rows


def effective_parent(required=True,check=need):
    """Only pointer/contract metadata; never opens score or metric records."""
    if not POINTER.is_file():
        check(not required,'explicit_effective_view_pointer_required')
        return None
    value=json.loads(POINTER.read_text())
    check(set(value)=={'kind','stage_id','output','incident_sha256','supplement_sha256'}
          and value['kind']=='stage'and type(value['stage_id'])is int and value['stage_id']>0,
          'explicit_stage_only_effective_pointer_schema')
    parent=stage_audit.stage_path(value['output'],check)
    check(Path(value['output']).is_absolute()and parent.name==f"judging_stage_{value['stage_id']:02d}"
          and sha(parent/'incident.json')==value['incident_sha256']
          and sha(parent/'supplement_freeze.json')==value['supplement_sha256']
          and json.loads((parent/'incident.json').read_text())['stage_id']==value['stage_id'],
          'effective_pointer_matches_actual_frozen_stage_contract')
    return dict(output=parent,pointer=value,path=str(POINTER),sha256=sha(POINTER))


def parent_cost_contract(starts,ends,omitted,check=need):
    """Descriptive full-ledger classes, never a fixed historic failure list."""
    failed=sorted(rid for rid,end in ends.items()if end.get('success')is not True)
    unknown=sorted(rid for rid,end in ends.items()if not isinstance((end.get('response')or{}).get('usage'),dict))
    omitted=sorted(omitted)
    check(len(omitted)==len(set(omitted))and set(omitted)<=set(starts)==set(ends),
          'unusable_projection_requests_unique_and_in_actual_full_ledger')
    unusable=sorted(rid for rid in omitted if ends[rid].get('success')is True)
    manual=sorted(rid for rid,start in starts.items()if ':manual_'in start['label'])
    check(set(failed)<=set(omitted)and 5226 in unusable
          and ends[5226]['response']['usage']['prompt_tokens']==573
          and ends[5226]['response']['usage']['completion_tokens']==512
          and ends[5226]['response']['usage']['total_tokens']==1085,'actual_failed_unusable_and_known5226_usage_classes')
    bound=30770+len(manual)+3
    check(bound<=31720 and bound+280<=32000,'all_actual_manual_extras_plus_final_reserved_three_within_hard_budget')
    return dict(failed_request_ids=failed,unusable_success_request_ids=unusable,projection_omit=omitted,
        usage_unreported_request_ids=unknown,manual_extra_request_ids=manual,
        conservative_full_segment_bound=bound,whole_experiment_bound=bound+280)


def metadata(view,check=need):
    view=Path(view).resolve()
    check(view==OUT.resolve(),'only_declared_final_view')
    check(all((view/name).is_file() for name in ('incident.json','supplement_freeze.json','links_manifest.json')),
          'final_contract_not_prepared_no_audit_or_API')
    effective=effective_parent(True,check);parent=effective['output']
    prior=prior_audit.metadata(VIEW2,check)
    incident=json.loads((view/'incident.json').read_text())
    supplement=json.loads((view/'supplement_freeze.json').read_text())
    links=json.loads((view/'links_manifest.json').read_text())
    check(Path(incident['generation_root']).resolve()==GENERATION_ROOT.resolve()
          and Path(incident['parent_output']).resolve()==parent
          and Path(incident['view_output']).resolve()==view,'final_directory_identity')
    check(sha(view/'incident.json')==supplement['incident_sha256']
          and sha(view/'links_manifest.json')==supplement['links_manifest_sha256']
          and supplement['additional_API_calls_before_supplement_freeze']==0,'final_contract_frozen_before_API')
    for name in ('judge_finalize.py','judge_finalize_audit.py','judge_finalize_finish.py',
                 'held_case_bounds.py','held_case_bounds_audit.py','held_case_bounds_finish.py',
                 'judge_pending_resume_audit.py','judge_stage.py','judge_stage_audit.py'):
        check(str((ROOT/'src/t029'/name).resolve())in supplement['sources'],'final_helper_bound:'+name)
    for path,expected in supplement['sources'].items():
        check(sha(path)==expected,'all_ancestor_and_final_sources_unchanged:'+path)
    for path,expected in supplement['sealed_parent_artifacts'].items():
        check(sha(path)==expected,'all_sealed_ancestor_artifacts_unchanged:'+path)
    for name,expected in supplement['original_bindings'].items():
        check(sha(GENERATION_ROOT/name)==sha(view/name)==expected,'original_generation_grading_identity:'+name)
    check(incident['plan_sha256']==supplement['plan_sha256']==sha(GENERATION_ROOT/'plan.json'),'same_final_plan')
    frozen_pointer=dict(path=effective['path'],sha256=effective['sha256'],value=effective['pointer'])
    check(incident['source_revision']==supplement['source_revision']==SOURCE_REVISION
          and incident['effective_view_pointer']==supplement['effective_view_pointer']==frozen_pointer
          and incident['parent_kind']=='stage'and incident['parent_stage_id']==effective['pointer']['stage_id']
          and supplement['sealed_parent_artifacts'].get(effective['path'])==effective['sha256'],
          'explicit_effective_stage_pointer_bytes_sealed_before_final_API')
    check(supplement['prior_supplement_sha256']==sha(parent/'supplement_freeze.json')
          and supplement['evaluator_sha256']==grade.EVALUATOR_SHA256==sha(grade.EVALUATOR)
          and supplement['judge']==grade.JUDGE and supplement['all_existing_scientific_sources_unchanged']is True,
          'same_recursive_stage_chain_evaluator_and_judge')
    for protocol_name in('T029_final_held_case_completion.md','T029_held_case_identification_bounds.md'):
        path=ROOT/'research/protocols'/protocol_name
        check(supplement['sources'].get(str(path))==sha(path),'both_public_final_protocols_bound:'+protocol_name)
    plan=json.loads((GENERATION_ROOT/'plan.json').read_text())
    result_counts={}
    for case in plan['cases']:
        for replica,arms in case['replica_arms'].items():
            for arm in arms:
                path=str((GENERATION_ROOT/'arms'/f'r{replica}'/arm/'results.jsonl').resolve())
                result_counts[path]=result_counts.get(path,0)+1
    check(set(supplement['generation_results'])==set(result_counts) and sum(result_counts.values())==31831,
          'all_and_only_frozen_generation_result_files_bound')
    for path,spec in supplement['generation_results'].items():
        check(sha(path)==spec['sha256'] and Path(path).stat().st_size==spec['bytes']
              and spec['rows']==result_counts[path],'complete_generation_result_bytes_unchanged:'+path)
    generation_ledger=supplement['generation_ledger_binding']
    check(Path(generation_ledger['path']).resolve()==(GENERATION_ROOT/'physical_requests.jsonl').resolve()
          and sha(generation_ledger['path'])==generation_ledger['sha256']
          and Path(generation_ledger['path']).stat().st_size==generation_ledger['bytes']
          and generation_ledger['starts']==generation_ledger['ends']<=39475,
          'closed_physical_generation_ledger_bytes_unchanged')
    for field,name in (('parent_scores','judgments.jsonl'),('parent_working','resolved_working_scores.jsonl'),('parent_journal','judge_requests.jsonl')):
        spec=incident[field]
        check(Path(spec['path']).resolve()==(parent/name).resolve()
              and sha(spec['path'])==spec['sha256'] and Path(spec['path']).stat().st_size==spec['bytes'],
              'closed_pending_exact_bytes:'+field)
    check(supplement['sealed_mechanism_bindings']==prior['supplement']['sealed_mechanism_bindings'],
          'same_original_locked_fact_chain')
    for name,expected in supplement['sealed_mechanism_bindings'].items():
        check(sha(GENERATION_ROOT/name)==expected,'locked_fact_file:'+name)
    names=set()
    for link in links['links']:
        name=link['name']
        check(name not in names and Path(name).name==name,'unique_final_link:'+name)
        names.add(name)
        check((view/name).is_symlink() and os.readlink(view/name)==link['relative_target']
              and(view/name).resolve()==(GENERATION_ROOT/name).resolve(),'direct_real_R2_link:'+name)
    for name in links['own_outputs']:
        check(not(view/name).is_symlink() and(view/name).resolve().is_relative_to(view),'private_final_output:'+name)
    for name in ('wire_audit_cache_index.json','wire_audit_cache_progress.json'):
        snapshot=links['owned_snapshots'][name]
        check(name not in names and not(view/name).is_symlink()
              and Path(snapshot['original_path']).resolve()==(GENERATION_ROOT/name).resolve()
              and snapshot['mutable_private_snapshot']is True,'private_final_cache:'+name)
    check(set(links['owned_snapshots'])=={'wire_audit_cache_index.json','wire_audit_cache_progress.json'},
          'exact_two_owned_final_cache_snapshots')
    protocol=incident['protocol']
    check(Path(protocol['path']).resolve()==(ROOT/'research/protocols/T029_final_held_case_completion.md').resolve()
          and sha(protocol['path'])==protocol['sha256'] and protocol['path']in supplement['sources'],
          'explicit_final_policy_bound_before_labels')
    policy=incident['policy']
    for name in ('all31815_valid_lines_byte_preserved','replace_only_12_registered_nulls',
                 'first_grade_only_4_registered_r3_keys','original_question_GT_prediction_payload_unchanged',
                 'sequential_validate_before_next_request','first_recovery_failure_stops_remaining',
                 'ordinary_four_key_batch_uses_original_settle_then_stop_semantics','no_automatic_retry',
                 'no_generation_rerun','no_analysis_until_all31831_valid_and_settled','root_future_start_required'):
        check(policy[name]is True,'explicit_final_policy:'+name)
    check(policy['manual_attempts_per_group']==1 and policy['timeout_seconds']==600
          and policy['sdk_max_retries']==0 and incident['additional_API_calls_at_prepare']==0,
          'one_explicit_original_payload_attempt_after_zero_API_freeze')
    budget=incident['budget']
    check(budget['new_segment_physical_limit']==31720 and budget['parent_segment_spent']==280
          and budget['total_physical_limit']==32000 and budget['no_limit_increase']is True
          and budget['conservative_full_segment_bound']<=31720
          and budget['whole_experiment_bound']==budget['conservative_full_segment_bound']+280<=32000,
          'unchanged_hard_limits_and_explicit_dynamic_extra_bound')
    check(json.loads((parent/'grading_driver_state.json').read_text())['stage']=='awaiting_manual_0095_recovery',
          'effective_stage_awaiting_not_pretended_full_complete')
    check(json.loads((GENERATION_ROOT/'generation_complete.json').read_text())['completed']is True
          and json.loads((GENERATION_ROOT/'cache_watch_state.json').read_text())['stage']=='complete'
          and all(json.loads((GENERATION_ROOT/f'runtime_completion_gpu{g}.json').read_text())['live']is False for g in(1,2))
          and json.loads((GENERATION_ROOT/'runtime_completion.json').read_text())['live']is False,
          'full_generation_cache_and_GPU_release_before_final_case_handling')
    return dict(view=view,incident=incident,supplement=supplement,links=links,prior=prior,parent_output=parent,effective=effective)


def closed_ancestors(contract,check=need):
    """Recursively prove the explicitly selected stage and every prior overlay."""
    parent=contract['parent_output'];proof=stage_audit.verify_contract(parent,mode='complete',check=check)
    pbytes,plines,prows=proof['canonical_bytes'],proof['canonical_lines'],proof['canonical_rows']
    wrows=proof['work_rows'];jbytes,jlines=proof['ledger_bytes'],proof['ledger_lines']
    starts,ends=proof['starts'],proof['ends']
    check(sha(stage_audit.__file__)==contract['supplement']['sources'][str(Path(stage_audit.__file__).resolve())],
          'immutable_recursive_stage_auditor_bound_to_final_contract')
    evidence=proof['supplement']['sealed_error_evidence'];path=Path(evidence['raw_body_path'])
    check(all(evidence.get(key)==value for key,value in ends[3789]['error_evidence'].items())
          and evidence['file_mode']=='0600'and evidence['copy_or_print_raw_body']is False
          and all(contract['incident']['known_error_evidence'].get(key)==value for key,value in evidence.items())
          and all(contract['supplement']['known_error_evidence'].get(key)==value for key,value in evidence.items())
          and path.stat().st_size==evidence['bytes']==339 and sha(path)==evidence['sha256']
          and stat.S_IMODE(path.stat().st_mode)==0o600 and stat.S_IMODE(path.parent.stat().st_mode)==0o700,
          'historical_error_evidence_fields_and_private_declarations_preserved')
    check(len(prows)==31827 and len(wrows)==31815 and all(stage_audit.valid(row)for row in wrows),
          'effective_stage31815_actual_valid_and31827_canonical_rows')
    nulls=[(i,row,raw)for i,(row,raw)in enumerate(zip(prows,plines),1)if row.get('unresolved_judge')]
    held=[row for row in prows if row['sample_id']==SID]
    check(len(held)==29 and sum(stage_audit.valid(row)for row in held)==17 and len(nulls)==12
          and all(row['sample_id']==SID and row['score']is None for _,row,_ in nulls),
          'only0095_17valid_12null_four_missing_all_other_cases_known')
    cost=parent_cost_contract(starts,ends,proof['source_summary']['omitted_unusable_request_ids'],check)
    check(ends[5232]['success']is True and contract['incident']['known_truncated_response_usage']==ends[5226]['response']['usage'],
          'actual1045_recovery_and_reported5226_usage_fixed_not_unknown')
    for name,key in(('known_failed_request_ids','failed_request_ids'),
                     ('known_unusable_HTTP_success_request_ids','unusable_success_request_ids'),
                     ('usage_unreported_request_ids','usage_unreported_request_ids'),
                     ('projection_omit','projection_omit'),('manual_extra_request_ids','manual_extra_request_ids')):
        check(contract['incident'][name]==contract['supplement'][name]==cost[key],'dynamic_parent_cost_class:'+name)
    check(contract['incident']['parent_scores']['rows']==31827
          and contract['incident']['parent_scores']['valid']==31815
          and contract['incident']['parent_scores']['unresolved']==12
          and contract['incident']['parent_working']['rows']==31815
          and contract['incident']['parent_journal']['starts']==contract['incident']['parent_journal']['ends']==len(starts)
          and contract['incident']['parent_journal']['failed_ids']==cost['failed_request_ids']
          and contract['incident']['budget']['conservative_full_segment_bound']==cost['conservative_full_segment_bound']
          and contract['incident']['budget']['whole_experiment_bound']==cost['whole_experiment_bound']
          and len(starts)+7<=min(31720,cost['conservative_full_segment_bound']),
          'exact_closed_stage_counts_dynamic_failures_and_all_extra_budget')
    return dict(parent_bytes=pbytes,parent_lines=plines,parent_rows=prows,working_rows=wrows,
        ledger_bytes=jbytes,ledger_lines=jlines,starts=starts,ends=ends,nulls=nulls,
        first_recovery=proof['first_recovery'],known_error_evidence=evidence,stage_proof=proof,
        chain_views=proof['chain_views'],journal_limits=proof['journal_limits'],cost=proof['cost'],**cost)



def verify_contract(view,require_restored=True,check=need):
    contract=metadata(view,check);view=contract['view'];incident=contract['incident']
    ancestor=closed_ancestors(contract,check)
    _,lines,scores=raw_rows(view/'judgments.jsonl')
    ledger,ledger_lines,events=raw_rows(view/'judge_requests.jsonl')
    starts,ends=original.settled(events,'request_start','request_end')
    n=len(ancestor['starts'])
    check(ledger.startswith(ancestor['ledger_bytes']) and set(starts)==set(ends)==set(range(1,len(starts)+1))
          and len(starts)<=min(31720,ancestor['conservative_full_segment_bound'],n+7),'full_final_ledger_preserves_all_ancestor_attempts_and_budget')
    check({rid for rid,end in ends.items()if end.get('success')is not True}==set(ancestor['failed_request_ids']),'only_independently_proved_parent_failed_attempts')
    check({rid for rid,end in ends.items()if not isinstance((end.get('response')or{}).get('usage'),dict)}==set(ancestor['usage_unreported_request_ids']),
          'actual_parent_unreported_usage_set_preserved_without_new_unknown_usage')
    check(len(lines)>=31827 and len(lines)<=31831,'final_score_stream_expected_size_range')
    groups=incident['recovery_requests']
    check(tuple(g['failed_request_id']for g in groups)==ORIGINAL_NULL_REQUESTS
          and tuple(g['recovery_request_id']for g in groups)==tuple(range(n+1,n+4)),
          'three_original_payload_recoveries_after_closed_pending_prefix')
    restored=(view/'transport_recovery_complete.json').exists()
    check(not require_restored or restored,'final_twelve_null_recovery_must_complete')
    changed={};freeze_unix=datetime.fromisoformat(contract['supplement']['created_utc']).timestamp()
    for group,aliases in zip(groups,(4,6,2)):
        failed,rid=group['failed_request_id'],group['recovery_request_id']
        old,end=ancestor['starts'][failed],ancestor['ends'][failed]
        check(old==group['original_start'] and end==group['original_end'] and end.get('error_type')=='BadRequestError' and end.get('status_code')==400
              and end.get('success')is False and not end.get('response'),'exact_original_body_unrecorded_HTTP400:'+str(failed))
        check(group['original_label']==old['label'] and group['recovery_label']==old['label']+':manual_final_original_item:1'
              and group['payload']==old['payload'] and original.digest(old['payload'])==old['payload_sha256']==group['payload_sha256'],
              'unchanged_original_item_GT_prediction_payload:'+str(failed))
        check(len(group['affected_scores'])==aliases,'full_original_null_alias_group')
        if rid in starts:
            actual=starts[rid]
            check(actual['label']==group['recovery_label'] and ends[rid]['label']==actual['label']
                  and actual['payload']==old['payload'] and actual['payload_sha256']==group['payload_sha256']
                  and actual['sdk_max_retries']==0 and actual['unix']>=freeze_unix and ends[rid].get('success')is True,
                  'single_explicit_final_recovery_success_after_freeze:'+str(rid))
            check(rid==n+1 or actual['unix']>=ends[rid-1]['unix'],
                  'validate_each_recovery_before_sending_the_next:'+str(rid))
        else:check(not restored,'missing_final_recovery_physical_request')
        for entry in group['affected_scores']:
            line=entry['line'];before=ancestor['parent_rows'][line-1]
            check(line not in changed and before==entry['original_score'] and before['unresolved_judge']is True
                  and before['score']is None and before['sample_id']==SID
                  and list(original.key(before))==entry['key']
                  and before['generation_fingerprint']==entry['generation_fingerprint']
                  and hashlib.sha256(ancestor['parent_lines'][line-1]).hexdigest()==entry['line_sha256'],
                  'only_twelve_original_null_lines_replaced:'+str(line))
            changed[line]=entry
            if restored:prior_audit.overlay(group,before,scores[line-1],entry,view,sha(view/'incident.json'),check)
    check(len(changed)==12 and set(changed)=={i for i,_,_ in ancestor['nulls']},'exact_12_null_whitelist_no_other_relabeling')
    for i,raw in enumerate(ancestor['parent_lines'],1):
        if not restored or i not in changed:
            check(lines[i-1]==raw,'all31815_valid_parent_rows_byte_identical:'+str(i))
    r3={tuple(entry['key']):entry for entry in incident['r3_generations']}
    plan=json.loads((GENERATION_ROOT/'plan.json').read_text());case=next(c for c in plan['cases']if c['sample_id']==SID)
    r3_expected={(SID,3,a)for a in case['replica_arms']['3']}
    check(set(r3)==r3_expected and len(r3)==4,'only_four_frozen_replica3_keys')
    ordinary_hashes=set()
    for k,entry in r3.items():
        path=GENERATION_ROOT/'arms'/'r3'/k[2]/'results.jsonl'
        _,result_lines,result_rows=raw_rows(path)
        matches=[(line,result,raw)for line,(result,raw)in enumerate(zip(result_rows,result_lines),1)if result['sample_id']==SID]
        check(len(matches)==1,'one_actual_frozen_replica3_generation')
        line,result,raw=matches[0];source=entry['generation_source']
        check(grade.fingerprint(result,case)==entry['generation_fingerprint']
              and result['predicted_answer']==entry['predicted_answer'] and result['execution_status']==entry['execution_status']
              and Path(source['path']).resolve()==path.resolve() and source['line']==line
              and source['line_sha256']==hashlib.sha256(raw).hexdigest()
              and result['trace_path']==entry['trace_path'] and result['trace_sha256']==entry['trace_sha256']==sha(entry['trace_path']),
              'replica3_actual_original_record_trace_fingerprint_and_final')
        prediction_hash=original.digest(dict(prediction=result['predicted_answer']))
        check(entry['ordinary_label']==f"T029:{incident['plan_sha256']}:{SID}:{prediction_hash}",
              'replica3_exact_frozen_ordinary_label')
        ordinary_hashes.add(prediction_hash)
    check(contract['supplement']['r3_generation_fingerprints']=={
        ': '.join(map(str,entry['key'])):entry['generation_fingerprint'] for entry in r3.values()},
        'all_four_replica3_fingerprints_in_supplement')
    appended=scores[31827:]
    check(len({original.key(row)for row in appended})==len(appended)
          and {original.key(row)for row in appended}<=r3_expected,'only_four_replica3_rows_appended')
    for row in appended:check(row['generation_fingerprint']==r3[original.key(row)]['generation_fingerprint'],'appended_replica3_generation_unchanged')
    for rid,start in starts.items():
        if rid<=n+3:continue
        parts=start['label'].split(':')
        check(len(parts)==4 and parts[:3]==['T029',incident['plan_sha256'],SID] and parts[3]in ordinary_hashes,
              'only_frozen_held_replica3_first_judging_after_manual_recovery:'+str(rid))
        check(start['unix']>=ends[n+3]['unix'] and start['unix']>=freeze_unix,
              'replica3_first_judging_after_three_valid_manual_recoveries:'+str(rid))
    if restored:
        completion=json.loads((view/'transport_recovery_complete.json').read_text())
        check(completion['completed']is True and completion['resolved_logical_scores']==12
              and completion['actual_recovery_requests']==3
              and completion['recovery_request_ids']==list(range(n+1,n+4))
              and completion['original_failed_request_ids']==list(ORIGINAL_NULL_REQUESTS)
              and completion['incident_sha256']==sha(view/'incident.json')
              and completion['supplement_freeze_sha256']==sha(view/'supplement_freeze.json')
              and hashlib.sha256(b''.join(lines[:31827])).hexdigest()==completion['initial_resolved_view_sha256']
              and hashlib.sha256(b''.join(raw for raw in ledger_lines if json.loads(raw)['request_id']<=n+3)).hexdigest()==completion['recovery_ledger_sha256']
              and completion['all31815_parent_valid_lines_preserved']is True
              and completion['original_files_modified']is False and completion['SDK_automatic_retries']==0,
              'final_manual_recovery_completion_bound')
    else:check(set(starts)-set(ancestor['starts'])<=set(range(n+1,n+4)),'no_r3_first_judging_before_manual_recovery_complete')
    selection=json.loads((GENERATION_ROOT/'mechanism_selection.json').read_text());selected=selection['selected_case_ids']
    fact=json.loads((GENERATION_ROOT/'mechanism_fact_audit.json').read_text())
    receipt=json.loads((GENERATION_ROOT/'root_fact_replay_receipt.json').read_text())
    check(selection['final_selection']is True and len(selected)==len(set(selected))==12
          and fact['passed']is True and receipt['passed']is True
          and fact['selected_case_ids']==receipt['selected_case_ids']==selected
          and receipt['formal_fact_audit_sha256']==sha(GENERATION_ROOT/'mechanism_fact_audit.json')
          and receipt['fact_reviews_sha256']==fact['fact_reviews_sha256']==sha(GENERATION_ROOT/'fact_reviews.jsonl'),
          'existing_locked_fact_audit_and_root_receipt_bound_without_reselection')
    rootbytes,rootlines,rootrows=raw_rows(GENERATION_ROOT/'judgments.jsonl')
    prefix=fact['frozen_selection_judgment_prefix_binding']
    check(hashlib.sha256(rootbytes[:prefix['prefix_bytes']]).hexdigest()==prefix['sha256']==selection['judge_snapshot_sha256'],
          'original_locked_selection_prefix_still_exact')
    oldfacts={original.key(row):raw for row,raw in zip(rootrows,rootlines)if row['sample_id']in selected and row['replica']==1}
    newfacts={original.key(row):raw for row,raw in zip(scores,lines)if row['sample_id']in selected and row['replica']==1}
    check(len(oldfacts)==len(newfacts)==348 and oldfacts==newfacts,'all348_locked_fact_labels_still_byte_identical')
    return dict(**contract,ancestor=ancestor,starts=starts,ends=ends,scores=scores,ledger_lines=ledger_lines,
                recovery_complete=restored,replaced_null_rows=12 if restored else 0,appended_r3_rows=len(appended))


class Audit(original.Audit):
    def __init__(self,output=OUT):
        super().__init__(Path(output).resolve());self.contract=metadata(self.output,self.check)

    def judge(self,plan,cases,results,expected,ph):
        data=verify_contract(self.output,True,self.check);starts,ends=data['starts'],data['ends']
        roots=tuple(data['ancestor']['chain_views'])+(self.output,)
        journals={Path(path).resolve():limit for path,limit in data['ancestor']['journal_limits'].items()}
        journals[(self.output/'judge_requests.jsonl').resolve()]=None
        score_paths={(root/'judgments.jsonl').resolve()for root in roots}
        score_paths|={(root/'resolved_working_scores.jsonl').resolve()for root in roots if root not in(GENERATION_ROOT,VIEW1,VIEW2,self.output)}
        score_cache={};journal_cache={}
        def source_scores(path):
            if path not in score_cache:
                rows=original.r.rows(path);index={row['generation_fingerprint']:row for row in rows}
                self.check(len(index)==len(rows),'actual_current_source_fingerprints_unique:'+str(path));score_cache[path]=index
            return score_cache[path]
        def source_journal(path):
            if path not in journal_cache:
                actual_starts,actual_ends=original.settled(original.r.rows(path),'request_start','request_end')
                labels={start['label']:rid for rid,start in actual_starts.items()}
                self.check(len(labels)==len(actual_starts),'actual_source_journal_labels_unique:'+str(path))
                journal_cache[path]=(actual_starts,actual_ends,labels)
            return journal_cache[path]
        for row in data['scores']:
            source=row['judgment_source'];kind=source['kind'];k=original.key(row)
            if kind in('new_judge','completed_journal_replay'):
                path=Path(source['path']).resolve();self.check(path in journals,'only_explicit_recursive_stage_and_final_journal_paths')
                actual_starts,actual_ends,labels=source_journal(path)
                rid=source.get('request_id')or labels[source['label']]
                self.check(rid in actual_starts and rid in actual_ends and(journals[path]is None or rid<=journals[path])
                      and actual_starts[rid]==starts[rid] and actual_ends[rid]==ends[rid]
                      and actual_ends[rid].get('success')is True
                      and actual_ends[rid]['response']['choices'][0]['message']['content'].strip()==row['raw_result']['explanation'],
                      'raw_matches_the_actual_declared_source_file:'+str(k))
            elif kind=='T029_existing_same_case_answer':
                path=Path(source['path']).resolve();self.check(path in score_paths,'only_explicit_current_score_or_working_paths')
                actual=source_scores(path);fp=source['generation_fingerprint']
                self.check(fp in actual,'reuse_origin_exists_in_actual_source_file:'+str(k))
                origin=actual[fp];origin_key=original.key(origin)
                self.check(origin_key!=k and origin['sample_id']==k[0]
                      and origin['predicted_answer']==row['predicted_answer'] and origin['raw_result']==row['raw_result']
                      and original.digest(origin['raw_result'])==source['raw_result_sha256']
                      and grade.valid_raw(origin,grade.analysis_case(cases[k[0]]),row['predicted_answer']),
                      'actual_source_origin_same_case_GT_final_contract_and_raw:'+str(k))
                grade.validate_score(origin,cases,results,ph)
        real_output=self.output
        with tempfile.TemporaryDirectory(prefix='t029_final_success_checker_')as name:
            projection=Path(name);(projection/'judgments.jsonl').symlink_to(real_output/'judgments.jsonl')
            (projection/'judge_requests.jsonl').write_bytes(b''.join(raw for raw in data['ledger_lines']if json.loads(raw)['request_id']not in data['ancestor']['projection_omit']))
            try:
                self.output=projection;scores,cost=super().judge(plan,cases,results,expected,ph)
            finally:self.output=real_output
        omitted=data['ancestor']['projection_omit']
        self.check(cost['physical_calls']+len(omitted)==len(starts),'all_unusable_parent_attempts_kept_in_actual_cost')
        known_usage=ends[5226]['response']['usage']
        for field in('prompt_tokens','completion_tokens','total_tokens'):
            cost[field]+=sum(((ends[rid].get('response')or{}).get('usage')or{}).get(field,0)or 0 for rid in omitted)
            reported=sum(((end.get('response')or{}).get('usage')or{}).get(field,0)or 0 for end in ends.values())
            self.check(cost[field]==reported,'all_reported_tokens_including_every_unusable_success_counted_once:'+field)
        unknown=data['ancestor']['usage_unreported_request_ids']
        cost.update(physical_calls=len(starts),settled_events=len(ends),usage_known_requests=len(starts)-len(unknown),
            usage_unreported_request_ids=unknown,token_totals_scope='Every actual request counted once; reported usage retained; absent usage remains unknown.',
            prior_manual_attempts=len(data['ancestor']['manual_extra_request_ids']),final_manual_recovery_calls=3,
            known_unusable_HTTP_success_request_ids=data['ancestor']['unusable_success_request_ids'],
            known_truncated_response_usage=known_usage)
        self.final_summary=dict(first_recovery=data['ancestor']['first_recovery'],
            registered_failed_request_ids=data['ancestor']['failed_request_ids'],
            known_unusable_HTTP_success_request_ids=data['ancestor']['unusable_success_request_ids'],
            projection_omitted_request_ids=omitted,usage_unreported_request_ids=unknown,
            known_truncated_response_usage=known_usage,frozen_stage_auditor_sha256=sha(stage_audit.__file__),
            effective_view_pointer=data['incident']['effective_view_pointer'],
            actual_prior_extra_request_ids=data['ancestor']['manual_extra_request_ids'],
            all31815_valid_parent_score_lines_preserved=True,
            replaced_exact_original_null_lines=12,appended_exact_replica3_keys=4,held_case_partition=[17,12,4],
            all348_locked_fact_rows_preserved=True,no_regrading_of_valid_labels=True,
            explicit_projection='Only independently proved unusable parent attempts omitted from temporary success validator; full real ledger and all reported usage retained in every cost.',
            static_R2_request_upper_bound=data['ancestor']['conservative_full_segment_bound'],
            static_with_parent_request_upper_bound=data['ancestor']['whole_experiment_bound'],
            old_three_HTTP400_causes='Unknown: original error bodies were not recorded.',
            diagnostic_3789='Recorded content_filter error body; does not establish causes of earlier three HTTP400s.')
        return scores,cost

    def run(self,workers=4):
        prior_audit.first.refresh_completed_cache(self.output)
        proof=super().run(workers=workers);total=proof['total_cost']
        parent=total['parent'];parent_root=Path(parent['parent_output'])
        unknown=self.final_summary['usage_unreported_request_ids']
        total['judge'].update(usage_known_requests=parent['judge']['usage_known_requests']+total['recovery_judge']['physical_calls']-len(unknown),
            usage_unreported_request_ids=unknown,usage_unreported_namespace=str(self.output/'judge_requests.jsonl'),
            usage_unreported_by_namespace={str(parent_root/'judge_requests.jsonl'):parent['judge']['usage_unreported_request_ids'],
                str(self.output/'judge_requests.jsonl'):unknown},
            known_unusable_HTTP_success_request_ids=self.final_summary['known_unusable_HTTP_success_request_ids'],
            known_truncated_response_usage=self.final_summary['known_truncated_response_usage'],
            token_totals_scope='All reported usage, including every omitted successful-but-unusable response; unknown usage retained by actual ledger namespace.')
        total['final_held_case_completion']=self.final_summary
        original.r.save(self.output/'total_cost.json',total)
        proof.update(version='T029_terminal_audit_with_explicit_final_held_case_completion_effective_stage_v3',
            supplemental_auditor_path=str(Path(__file__).resolve()),supplemental_auditor_sha256=sha(__file__),
            final_held_case_completion=self.final_summary,total_cost=total,no_API_calls_by_supplemental_auditor=True)
        proof['bindings'].update(total_cost_sha256=sha(self.output/'total_cost.json'),supplemental_auditor_sha256=sha(__file__),
            final_incident_sha256=sha(self.output/'incident.json'),final_supplement_freeze_sha256=sha(self.output/'supplement_freeze.json'),
            final_links_manifest_sha256=sha(self.output/'links_manifest.json'),final_cache_snapshot_sha256=sha(self.output/'final_cache_snapshot.json'),
            all_sealed_ancestor_artifacts=self.contract['supplement']['sealed_parent_artifacts'])
        original.r.save(self.output/'final_audit.json',proof);return proof


def self_test():
    """Synthetic cost classes only; no real pointer, score, result or ledger."""
    failures=[3410,3411,3783,3784,3787,3789,5746]
    manual=[3415,3416,3789,5232,5750]
    known=dict(prompt_tokens=573,completion_tokens=512,total_tokens=1085)
    tiny=dict(prompt_tokens=11,completion_tokens=7,total_tokens=18)
    ids=set(failures+manual+[5226,1])
    starts={rid:dict(label='synthetic'+(':manual_test:1'if rid in manual else ':ordinary'))for rid in ids}
    ends={rid:dict(success=True,response=dict(usage=tiny))for rid in ids}
    for rid in failures:ends[rid]=dict(success=False)
    ends[5226]=dict(success=True,response=dict(usage=known))
    first=parent_cost_contract(starts,ends,failures+[5226])
    need(first['failed_request_ids']==failures and first['usage_unreported_request_ids']==failures
         and first['unusable_success_request_ids']==[5226]and len(first['projection_omit'])==8
         and first['conservative_full_segment_bound']==30778 and first['whole_experiment_bound']==31058,
         'synthetic_current_stage_dynamic_seven_failures_known5226_five_extras')
    starts[6000]=dict(label='synthetic:ordinary');ends[6000]=dict(success=False)
    starts[6001]=dict(label='synthetic:manual_stage_recovery:2:1');ends[6001]=dict(success=True,response=dict(usage=tiny))
    starts[6002]=dict(label='synthetic:ordinary');ends[6002]=dict(success=True,response=dict(usage=tiny))
    second=parent_cost_contract(starts,ends,failures+[5226,6000,6002])
    need(len(second['failed_request_ids'])==len(second['usage_unreported_request_ids'])==8
         and second['unusable_success_request_ids']==[5226,6002]
         and second['conservative_full_segment_bound']==30779 and second['whole_experiment_bound']==31059,
         'synthetic_future_stage_dynamic_failure_unusable_success_and_extra_budget')
    return dict(passed=True,synthetic_only=True,API_calls=0,actual_scores_opened=False,
        actual_pointer_opened=False,current_and_future_cost_classes=True,known5226_usage_preserved=True,
        future_stages_require_no_fixed_list_edit=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--check-ready',action='store_true')
    parser.add_argument('--check-incident',action='store_true')
    parser.add_argument('--check-recovery',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();need(sum((args.check_ready,args.check_incident,args.check_recovery,args.self_test))<=1,'Choose one check mode')
    if args.self_test:print(json.dumps(self_test(),ensure_ascii=False))
    elif args.check_ready:print(json.dumps(original.readiness(args.output),ensure_ascii=False))
    elif args.check_incident or args.check_recovery:
        result=verify_contract(args.output,args.check_recovery)
        print(json.dumps(dict(passed=True,recovery_complete=result['recovery_complete'],
            preserved_valid_parent_rows=31815,replaced_null_rows=result['replaced_null_rows'],appended_r3_rows=result['appended_r3_rows'],
            physical_requests=len(result['starts']),new_API_calls_by_auditor=0),ensure_ascii=False))
    else:print(json.dumps(Audit(args.output).run(args.workers),ensure_ascii=False))


if __name__=='__main__':main()
