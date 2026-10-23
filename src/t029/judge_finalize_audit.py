"""CPU-only audit of explicit final completion of the held original case.

Original generation/factor/runtime/statistical auditors remain unchanged. Every
ancestor and the pending working stream remain evidence. A temporary successful
judge projection omits fourteen start/end lines: six registered failed
attempts and the HTTP-successful but unusable5226. The real ledger and cost
retain every attempt, including the reported573/512/1085 tokens of5226.
This auditor never calls a model, changes a label, or judges correctness itself.
This pre-activation revision supersedes earlier source-only receipts. It binds
the independently frozen pending-resume proof; no activated source is changed.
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
from src.t029 import judge_pending_resume_audit as resume_audit

original = prior_audit.original
ROOT = prior_audit.ROOT
GENERATION_ROOT = ROOT/'research/results/T029_r2'
VIEW1 = GENERATION_ROOT/'judging_recovery'
VIEW2 = GENERATION_ROOT/'judging_recovery_v2'
OLD_PENDING = GENERATION_ROOT/'judging_pending'
PARENT = GENERATION_ROOT/'judging_pending_resume'
OUT = GENERATION_ROOT/'judging_final'
SOURCE_REVISION = 'unprepared_final_resume5232_parent_v2'
SID = 'mmlb-0095'
FAILED = (3410,3411,3783,3784,3787,3789)
UNUSABLE_SUCCESS = (5226,)
PROJECTION_OMIT = FAILED+UNUSABLE_SUCCESS
ORIGINAL_NULL_REQUESTS = (3783,3784,3787)
need,sha,raw_rows = prior_audit.need,prior_audit.sha,prior_audit.raw_rows


def metadata(view,check=need):
    view=Path(view).resolve()
    check(view==OUT.resolve(),'only_declared_final_view')
    check(all((view/name).is_file() for name in ('incident.json','supplement_freeze.json','links_manifest.json')),
          'final_contract_not_prepared_no_audit_or_API')
    prior=prior_audit.metadata(VIEW2,check)
    incident=json.loads((view/'incident.json').read_text())
    supplement=json.loads((view/'supplement_freeze.json').read_text())
    links=json.loads((view/'links_manifest.json').read_text())
    check(Path(incident['generation_root']).resolve()==GENERATION_ROOT.resolve()
          and Path(incident['parent_output']).resolve()==PARENT.resolve()
          and Path(incident['view_output']).resolve()==view,'final_directory_identity')
    check(sha(view/'incident.json')==supplement['incident_sha256']
          and sha(view/'links_manifest.json')==supplement['links_manifest_sha256']
          and supplement['additional_API_calls_before_supplement_freeze']==0,'final_contract_frozen_before_API')
    for name in ('judge_finalize.py','judge_finalize_audit.py','judge_finalize_finish.py',
                 'held_case_bounds.py','held_case_bounds_audit.py','held_case_bounds_finish.py',
                 'judge_pending_resume_audit.py'):
        check(str((ROOT/'src/t029'/name).resolve())in supplement['sources'],'final_helper_bound:'+name)
    for path,expected in supplement['sources'].items():
        check(sha(path)==expected,'all_ancestor_and_final_sources_unchanged:'+path)
    for path,expected in supplement['sealed_parent_artifacts'].items():
        check(sha(path)==expected,'all_sealed_ancestor_artifacts_unchanged:'+path)
    for name,expected in supplement['original_bindings'].items():
        check(sha(GENERATION_ROOT/name)==sha(view/name)==expected,'original_generation_grading_identity:'+name)
    check(incident['plan_sha256']==supplement['plan_sha256']==sha(GENERATION_ROOT/'plan.json'),'same_final_plan')
    check(incident['source_revision']==supplement['source_revision']==SOURCE_REVISION
          and Path(incident['stopped_pending_ancestor']).resolve()==OLD_PENDING.resolve()
          and incident['resume_supplement_sha256']==sha(PARENT/'supplement_freeze.json')
          and incident['known_unusable_HTTP_success_request_ids']==supplement['known_unusable_HTTP_success_request_ids']==[5226]
          and incident['known_truncated_response_usage']==supplement['known_truncated_response_usage'],
          'explicit_pre_activation_resume_revision_and_known_unusable_success_bound')
    check(supplement['prior_supplement_sha256']==sha(PARENT/'supplement_freeze.json')
          and supplement['evaluator_sha256']==grade.EVALUATOR_SHA256==sha(grade.EVALUATOR)
          and supplement['judge']==grade.JUDGE and supplement['all_existing_scientific_sources_unchanged']is True,
          'same_closed_pending_chain_evaluator_and_judge')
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
        check(Path(spec['path']).resolve()==(PARENT/name).resolve()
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
    check(incident['budget']==dict(new_segment_physical_limit=31720,parent_segment_spent=280,
          total_physical_limit=32000,conservative_full_segment_bound=30777,whole_experiment_bound=31057,
          no_limit_increase=True),'unchanged_actual_budget_and_disclosed_conservative_bound')
    check(json.loads((PARENT/'grading_driver_state.json').read_text())['stage']=='awaiting_manual_0095_recovery',
          'closed_pending_phase_not_pretended_full_complete')
    check(json.loads((GENERATION_ROOT/'generation_complete.json').read_text())['completed']is True
          and json.loads((GENERATION_ROOT/'cache_watch_state.json').read_text())['stage']=='complete'
          and all(json.loads((GENERATION_ROOT/f'runtime_completion_gpu{g}.json').read_text())['live']is False for g in(1,2))
          and json.loads((GENERATION_ROOT/'runtime_completion.json').read_text())['live']is False,
          'full_generation_cache_and_GPU_release_before_final_case_handling')
    return dict(view=view,incident=incident,supplement=supplement,links=links,prior=prior)


def closed_ancestors(contract,check=need):
    """Reuse the immutable independent dual-pending proof, including5226/5232."""
    proof=resume_audit.verify_contract(PARENT,mode='complete',check=check)
    pbytes,plines,prows=proof['canonical_bytes'],proof['canonical_lines'],proof['canonical_rows']
    wrows=proof['work_rows'];jbytes,jlines=proof['ledger_bytes'],proof['ledger_lines']
    starts,ends=proof['starts'],proof['ends']
    check(sha(resume_audit.__file__)==contract['supplement']['sources'][str(Path(resume_audit.__file__).resolve())],
          'frozen_resume_independent_auditor_bound_to_final_contract')
    evidence=proof['supplement']['sealed_error_evidence'];path=Path(evidence['raw_body_path'])
    original_evidence=ends[3789]['error_evidence']
    check(all(evidence.get(key)==value for key,value in original_evidence.items())
          and evidence['file_mode']=='0600'and evidence['copy_or_print_raw_body']is False
          and all(contract['incident']['known_error_evidence'].get(key)==value for key,value in evidence.items())
          and all(contract['supplement']['known_error_evidence'].get(key)==value for key,value in evidence.items())
          and path.stat().st_size==evidence['bytes']==339 and sha(path)==evidence['sha256']
          and stat.S_IMODE(path.stat().st_mode)==0o600 and stat.S_IMODE(path.parent.stat().st_mode)==0o700,
          'actual_error_evidence_original_fields_and_privacy_declarations_preserved')
    check(len(prows)==31827 and len(wrows)==31815
          and all(resume_audit.valid(row)for row in wrows),
          'resumed_pending_31815_actual_valid_and_31827_canonical_rows')
    nulls=[(i,row,raw)for i,(row,raw)in enumerate(zip(prows,plines),1)if row.get('unresolved_judge')]
    held=[row for row in prows if row['sample_id']==SID]
    check(len(held)==29 and sum(resume_audit.valid(row)for row in held)==17
          and len(nulls)==12 and all(row['sample_id']==SID and row['score']is None for _,row,_ in nulls),
          'only0095_17valid_12null_four_missing_after_actual1045_recovery')
    usage=ends[5226]['response']['usage']
    check(ends[5226]['success']is True and usage['prompt_tokens']==573
          and usage['completion_tokens']==512 and usage['total_tokens']==1085
          and ends[5232]['success']is True
          and contract['incident']['known_unusable_HTTP_success_request_ids']==[5226]
          and contract['incident']['known_truncated_response_usage']==usage,
          '1045_fixed_actual_response_and_known_cost_not_a_bounds_unknown')
    check(contract['incident']['parent_scores']['rows']==31827
          and contract['incident']['parent_scores']['valid']==31815
          and contract['incident']['parent_scores']['unresolved']==12
          and contract['incident']['parent_working']['rows']==31815
          and contract['incident']['parent_journal']['starts']==contract['incident']['parent_journal']['ends']==len(starts)
          and contract['incident']['parent_journal']['failed_ids']==list(FAILED)
          and len(starts)+7<=min(31720,30777),'final_exact_resumed_parent_counts_and_failure_set')
    return dict(parent_bytes=pbytes,parent_lines=plines,parent_rows=prows,working_rows=wrows,
        ledger_bytes=jbytes,ledger_lines=jlines,starts=starts,ends=ends,nulls=nulls,
        first_recovery=proof['parent']['first_recovery'],known_error_evidence=evidence,
        resume_proof=proof,known_unusable_HTTP_success_request_ids=[5226],known_truncated_response_usage=usage)


def verify_contract(view,require_restored=True,check=need):
    contract=metadata(view,check);view=contract['view'];incident=contract['incident']
    ancestor=closed_ancestors(contract,check)
    _,lines,scores=raw_rows(view/'judgments.jsonl')
    ledger,ledger_lines,events=raw_rows(view/'judge_requests.jsonl')
    starts,ends=original.settled(events,'request_start','request_end')
    n=len(ancestor['starts'])
    check(ledger.startswith(ancestor['ledger_bytes']) and set(starts)==set(ends)==set(range(1,len(starts)+1))
          and len(starts)<=min(31720,30777,n+7),'full_final_ledger_preserves_all_ancestor_attempts_and_budget')
    check({rid for rid,end in ends.items()if end.get('success')is not True}==set(FAILED),'only_six_registered_failed_attempts')
    check({rid for rid,end in ends.items()if not isinstance((end.get('response')or{}).get('usage'),dict)}==set(FAILED),
          'exactly_six_preserved_failures_have_unreported_usage')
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
        roots=(GENERATION_ROOT,VIEW1,VIEW2,OLD_PENDING,PARENT,self.output)
        max_ids=(3414,3788,3789,5231,len(data['ancestor']['starts']),None)
        journals={(root/'judge_requests.jsonl').resolve():limit for root,limit in zip(roots,max_ids)}
        score_paths={(root/'judgments.jsonl').resolve()for root in roots}|{(root/'resolved_working_scores.jsonl').resolve()for root in(OLD_PENDING,PARENT)}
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
                path=Path(source['path']).resolve();self.check(path in journals,'only_six_explicit_current_journal_paths')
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
            (projection/'judge_requests.jsonl').write_bytes(b''.join(raw for raw in data['ledger_lines']if json.loads(raw)['request_id']not in PROJECTION_OMIT))
            try:
                self.output=projection;scores,cost=super().judge(plan,cases,results,expected,ph)
            finally:self.output=real_output
        self.check(cost['physical_calls']+7==len(starts),'all_seven_unusable_attempts_kept_in_actual_cost')
        known_usage=ends[5226]['response']['usage']
        for field in('prompt_tokens','completion_tokens','total_tokens'):
            cost[field]+=known_usage[field]
            reported=sum(((end.get('response')or{}).get('usage')or{}).get(field,0)or 0 for end in ends.values())
            self.check(cost[field]==reported,'all_reported_tokens_including_unusable_success_counted_once:'+field)
        cost.update(physical_calls=len(starts),settled_events=len(ends),usage_known_requests=len(starts)-6,
            usage_unreported_request_ids=list(FAILED),token_totals_scope='Reported usage only; six registered unsuccessful R2 attempts have unreported, not zero, usage.',
            prior_manual_attempts=4,final_manual_recovery_calls=3,
            known_unusable_HTTP_success_request_ids=[5226],known_truncated_response_usage=known_usage)
        self.final_summary=dict(first_recovery=data['ancestor']['first_recovery'],
            six_registered_failed_request_ids=list(FAILED),known_unusable_HTTP_success_request_ids=[5226],
            known_truncated_response_usage=known_usage,frozen_resume_auditor_sha256=sha(resume_audit.__file__),
            all31815_valid_parent_score_lines_preserved=True,
            replaced_exact_original_null_lines=12,appended_exact_replica3_keys=4,held_case_partition=[17,12,4],
            all348_locked_fact_rows_preserved=True,no_regrading_of_valid_labels=True,
            explicit_projection='Only fourteen start/end lines of six registered failed attempts and unusable HTTP-success5226 omitted from temporary success validator; full real ledger and reported5226 usage retained in every cost.',
            static_R2_request_upper_bound=30777,static_with_parent_request_upper_bound=31057,
            old_three_HTTP400_causes='Unknown: original error bodies were not recorded.',
            diagnostic_3789='Recorded content_filter error body; does not establish causes of earlier three HTTP400s.')
        return scores,cost

    def run(self,workers=4):
        prior_audit.first.refresh_completed_cache(self.output)
        proof=super().run(workers=workers);total=proof['total_cost']
        parent=total['parent'];parent_root=Path(parent['parent_output'])
        total['judge'].update(usage_known_requests=parent['judge']['usage_known_requests']+total['recovery_judge']['physical_calls']-6,
            usage_unreported_request_ids=list(FAILED),usage_unreported_namespace=str(self.output/'judge_requests.jsonl'),
            usage_unreported_by_namespace={str(parent_root/'judge_requests.jsonl'):parent['judge']['usage_unreported_request_ids'],
                str(self.output/'judge_requests.jsonl'):list(FAILED)},
            known_unusable_HTTP_success_request_ids=[5226],known_truncated_response_usage=self.final_summary['known_truncated_response_usage'],
            token_totals_scope='Sum of reported usage including573/512/1085 from5226; unreported usage is retained by actual ledger namespace.')
        total['final_held_case_completion']=self.final_summary
        original.r.save(self.output/'total_cost.json',total)
        proof.update(version='T029_terminal_audit_with_explicit_final_held_case_completion_resume_v2',
            supplemental_auditor_path=str(Path(__file__).resolve()),supplemental_auditor_sha256=sha(__file__),
            final_held_case_completion=self.final_summary,total_cost=total,no_API_calls_by_supplemental_auditor=True)
        proof['bindings'].update(total_cost_sha256=sha(self.output/'total_cost.json'),supplemental_auditor_sha256=sha(__file__),
            final_incident_sha256=sha(self.output/'incident.json'),final_supplement_freeze_sha256=sha(self.output/'supplement_freeze.json'),
            final_links_manifest_sha256=sha(self.output/'links_manifest.json'),final_cache_snapshot_sha256=sha(self.output/'final_cache_snapshot.json'),
            all_sealed_ancestor_artifacts=self.contract['supplement']['sealed_parent_artifacts'])
        original.r.save(self.output/'final_audit.json',proof);return proof


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--check-ready',action='store_true')
    parser.add_argument('--check-incident',action='store_true')
    parser.add_argument('--check-recovery',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();need(sum((args.check_ready,args.check_incident,args.check_recovery))<=1,'Choose one check mode')
    if args.check_ready:print(json.dumps(original.readiness(args.output),ensure_ascii=False))
    elif args.check_incident or args.check_recovery:
        result=verify_contract(args.output,args.check_recovery)
        print(json.dumps(dict(passed=True,recovery_complete=result['recovery_complete'],
            preserved_valid_parent_rows=31815,replaced_null_rows=result['replaced_null_rows'],appended_r3_rows=result['appended_r3_rows'],
            physical_requests=len(result['starts']),new_API_calls_by_auditor=0),ensure_ascii=False))
    else:print(json.dumps(Audit(args.output).run(args.workers),ensure_ascii=False))


if __name__=='__main__':main()
