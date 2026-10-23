"""CPU-only audit of two explicit standing-judge recovery supplements.

All original frozen auditors remain unchanged. The first two timeout recoveries
are re-established from their exact completed prefixes, followed by the sealed
second parent and its three inspected HTTP400 recoveries. Only the five failed
physical attempts are omitted from a temporary success-validator projection;
the real ledger, statistical inputs and cumulative costs retain every attempt.
No API calls, new labels, manual correctness decisions or generation changes.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile

from src.t029 import judge_recovery_audit as first

original = first.original
ROOT = first.ROOT
GENERATION_ROOT = ROOT / 'research/results/T029_r2'
PARENT = GENERATION_ROOT / 'judging_recovery'
OUT = GENERATION_ROOT / 'judging_recovery_v2'
FAILED = (3410, 3411, 3783, 3784, 3787)
NEW_FAILED = (3783, 3784, 3787)
RECOVERED = (3789, 3790, 3791)
need, sha, raw_rows = first.need, first.sha, first.raw_rows
ALLOWED_CHANGES = {'raw_result','raw_judge_score','score','unresolved_judge',
                   'judge_truncated','utc','judgment_source','transport_recovery'}


def metadata(view, check=need):
    view = Path(view).resolve()
    check(view == OUT.resolve(), 'only_declared_second_judging_recovery_view')
    # This checks immutable first-round metadata, NOT its now-extended ledger.
    prior = first.load_contract(PARENT, check)
    incident = json.loads((view / 'incident.json').read_text())
    supplement = json.loads((view / 'supplement_freeze.json').read_text())
    links = json.loads((view / 'links_manifest.json').read_text())
    check(Path(incident['generation_root']).resolve() == GENERATION_ROOT.resolve()
          and Path(incident['parent_output']).resolve() == PARENT.resolve()
          and Path(incident['view_output']).resolve() == view, 'second_incident_directory_identity')
    check(sha(view / 'incident.json') == supplement['incident_sha256']
          and sha(view / 'links_manifest.json') == supplement['links_manifest_sha256']
          and supplement['additional_API_calls_before_supplement_freeze'] == 0,
          'second_supplement_before_API_and_exact_contracts')
    required_sources = ('judge_recovery_v2.py','judge_recovery_v2_audit.py','judge_recovery_v2_finish.py')
    for name in required_sources:
        check(str((ROOT / 'src/t029' / name).resolve()) in supplement['sources'],
              'second_supplement_binds_helper:' + name)
    for path, expected in supplement['sources'].items():
        check(sha(path) == expected, 'all_first_and_second_recovery_sources_unchanged:' + path)
    for name, expected in supplement['original_bindings'].items():
        check(sha(GENERATION_ROOT / name) == sha(view / name) == expected,
              'original_generation_and_grading_bindings:' + name)
    check(incident['plan_sha256'] == supplement['plan_sha256'] == sha(GENERATION_ROOT / 'plan.json'),
          'same_original_plan_in_both_recoveries')
    for name in ('incident.json','supplement_freeze.json','transport_recovery_complete.json','links_manifest.json'):
        check(str(PARENT/name) in supplement['sealed_parent_artifacts'], 'first_recovery_contract_is_sealed:' + name)
    for name, expected in supplement['sealed_parent_artifacts'].items():
        path = Path(name) if Path(name).is_absolute() else PARENT / name
        check(sha(path) == expected, 'sealed_first_recovery_contract:' + name)
    for field, name in (('original_scores','judgments.jsonl'),('original_journal','judge_requests.jsonl')):
        spec = incident[field]
        check(Path(spec['path']).resolve() == (PARENT / name).resolve()
              and sha(spec['path']) == spec['sha256'] and Path(spec['path']).stat().st_size == spec['bytes'],
              'sealed_second_parent_raw_bytes:' + field)
    check(supplement['sealed_mechanism_bindings'] == prior['supplement']['sealed_mechanism_bindings'],
          'same_five_locked_fact_files_across_recovery_supplements')
    for name, expected in supplement['sealed_mechanism_bindings'].items():
        check(sha(GENERATION_ROOT / name) == expected, 'original_locked_fact_file:' + name)
    names = set()
    for link in links['links']:
        name = link['name']
        check(name not in names and Path(name).name == name, 'unique_confined_generation_link:' + name)
        names.add(name)
        check((view/name).is_symlink() and os.readlink(view/name) == link['relative_target']
              and (view/name).resolve() == (GENERATION_ROOT/name).resolve(),
              'generation_link_directly_to_real_R2:' + name)
    for name in links['own_outputs']:
        check(not (view/name).is_symlink() and (view/name).resolve().is_relative_to(view),
              'second_view_owns_mutable_output:' + name)
    for name in ('wire_audit_cache_index.json','wire_audit_cache_progress.json'):
        check(name not in names and not (view/name).is_symlink(), 'second_owned_cache_snapshot:' + name)
    groups = incident['recovery_requests']
    check(tuple(group['failed_request_id'] for group in groups) == NEW_FAILED
          and tuple(group['recovery_request_id'] for group in groups) == RECOVERED,
          'exactly_three_inspected_HTTP400_recoveries')
    check(incident['budget']['new_segment_physical_limit'] == 31720
          and incident['budget']['original_requests_already_spent'] == 3788
          and incident['budget']['recovery_requests_at_most'] == 3
          and incident['budget']['parent_segment_spent'] == 280
          and incident['budget']['total_physical_limit'] == 32000
          and incident['budget']['preincident_full_segment_bound'] == 30772
          and incident['budget']['full_segment_bound_with_recoveries'] == 30775
          and incident['budget']['whole_experiment_bound'] == 31055, 'all_attempts_same_total_budget')
    check(incident['policy']['allowed_recoveries_per_failed_request'] == 1
          and incident['policy']['sdk_max_retries'] == 0
          and incident['policy']['no_automatic_retry'] is True
          and incident['policy']['no_generation_rerun'] is True, 'one_manual_attempt_per_inspected_HTTP400')
    check(supplement['transport']['timeout_seconds'] == 600
          and supplement['transport']['sdk_max_retries'] == 0, 'same_disclosed_600_second_wait')
    return dict(view=view,incident=incident,supplement=supplement,links=links,prior=prior)


def overlay(group, before, after, entry, view, incident_sha, check):
    shared = dict(incident_sha256=incident_sha,failed_request_id=group['failed_request_id'],
        recovery_request_id=group['recovery_request_id'],original_label=group['original_label'],
        payload_sha256=group['payload_sha256'],manual_single_attempt=True)
    check({k:v for k,v in before.items() if k not in ALLOWED_CHANGES}
          == {k:v for k,v in after.items() if k not in ALLOWED_CHANGES},
          'only_standing_verdict_fields_change:' + str(entry['line']))
    check(after['judgment_source'] == dict(kind='new_judge',label=group['recovery_label'],
            path=str(view/'judge_requests.jsonl'),transport_recovery=shared)
          and after['transport_recovery'] == dict(**shared,original_score_line=entry['line'],
                original_score_line_sha256=entry['line_sha256'])
          and after['unresolved_judge'] is False and type(after['score']) in (int,float)
          and after['score'] in (0,1), 'resolved_overlay_exact_lineage:' + str(entry['line']))


def first_round(contract, parent_data, parent_lines, parent_scores, ledger_lines, starts, ends, check):
    """Re-establish round1 on its historical completed prefix, not current totals."""
    prior = contract['prior']
    incident, supplement = prior['incident'], prior['supplement']
    root_data, root_lines, root_scores = raw_rows(GENERATION_ROOT/'judgments.jsonl')
    root_ledger, _, _ = raw_rows(GENERATION_ROOT/'judge_requests.jsonl')
    completion = json.loads((PARENT/'transport_recovery_complete.json').read_text())
    check(len(root_scores) == 10817
          and hashlib.sha256(b''.join(parent_lines[:10817])).hexdigest() == completion['initial_resolved_view_sha256'],
          'first_complete_10817_score_prefix_still_exact')
    first_ledger = b''.join(line for line in ledger_lines if json.loads(line)['request_id'] <= 3416)
    check(hashlib.sha256(first_ledger).hexdigest() == completion['recovery_ledger_sha256']
          and first_ledger.startswith(root_ledger), 'first_complete_3416_journal_prefix_still_exact')
    changed = {}
    freeze_unix = datetime.fromisoformat(supplement['created_utc']).timestamp()
    for group, n in zip(incident['recovery_requests'], (5,6)):
        failed, recovered = group['failed_request_id'], group['recovery_request_id']
        old, end, new = starts[failed], ends[failed], starts[recovered]
        check(old == group['original_start'] and end == group['original_end']
              and end.get('success') is False and end.get('error_type') == 'APITimeoutError'
              and end.get('status_code') is None and not end.get('response'), 'first_original_two_timeouts_unchanged:' + str(failed))
        check(new['label'] == group['recovery_label'] and new['payload'] == old['payload'] == group['payload']
              and new['payload_sha256'] == old['payload_sha256'] == group['payload_sha256']
              and original.digest(new['payload']) == group['payload_sha256']
              and new['sdk_max_retries'] == 0 and new['unix'] >= freeze_unix
              and ends[recovered].get('success') is True, 'first_manual_recovery_exact_payload:' + str(recovered))
        check(len(group['affected_scores']) == n, 'first_exact_alias_group_size')
        for entry in group['affected_scores']:
            line = entry['line']
            check(line not in changed and root_scores[line-1] == entry['original_score']
                  and hashlib.sha256(root_lines[line-1]).hexdigest() == entry['line_sha256']
                  and list(original.key(root_scores[line-1])) == entry['key']
                  and root_scores[line-1]['score'] is None and root_scores[line-1]['unresolved_judge'] is True,
                  'first_original_null_line_exact:' + str(line))
            overlay(group,root_scores[line-1],parent_scores[line-1],entry,PARENT,sha(PARENT/'incident.json'),check)
            changed[line] = entry
    check(len(changed) == 11, 'first_eleven_overlay_lines_retained')
    for line, raw in enumerate(root_lines,1):
        if line not in changed:
            check(parent_lines[line-1] == raw, 'first_all_10806_valid_original_lines_preserved:' + str(line))
    return dict(original_valid_score_lines_preserved=10806,restored_null_lines=11,
        original_failed_request_ids=[3410,3411],recovery_request_ids=[3415,3416],
        score_prefix_sha256=completion['initial_resolved_view_sha256'],ledger_prefix_sha256=completion['recovery_ledger_sha256'])


def verify_contract(view, require_restored=True, check=need):
    data = metadata(view,check)
    view, incident, supplement = data['view'],data['incident'],data['supplement']
    parent_data,parent_lines,parent_scores = raw_rows(PARENT/'judgments.jsonl')
    parent_ledger,parent_ledger_lines,parent_events = raw_rows(PARENT/'judge_requests.jsonl')
    _,lines,scores = raw_rows(view/'judgments.jsonl')
    ledger,ledger_lines,events = raw_rows(view/'judge_requests.jsonl')
    starts,ends = original.settled(events,'request_start','request_end')
    pstarts,pends = original.settled(parent_events,'request_start','request_end')
    check(len(parent_scores) == incident['original_scores']['rows'] == 11890
          and len(pstarts) == len(pends) == 3788 and set(pstarts) == set(range(1,3789)), 'complete_sealed_second_parent_counts')
    check(hashlib.sha256(parent_data).hexdigest() == incident['original_scores']['sha256']
          and hashlib.sha256(parent_ledger).hexdigest() == incident['original_journal']['sha256']
          and ledger.startswith(parent_ledger), 'complete_second_parent_byte_prefixes')
    check(set(starts) == set(ends) == set(range(1,len(starts)+1)) and len(starts) <= 31720,
          'all_physical_attempts_settled_contiguous_and_in_budget')
    check(len({row['label'] for row in starts.values()}) == len(starts), 'all_request_labels_unique')
    check({rid for rid,end in ends.items() if end.get('success') is not True} == set(FAILED),
          'only_five_explicitly_inspected_unsuccessful_attempts')
    missing_usage = [rid for rid,end in ends.items() if not isinstance((end.get('response') or {}).get('usage'),dict)]
    check(set(missing_usage) == set(FAILED), 'exactly_five_failed_attempts_with_unreported_usage')
    check(len(lines) >= len(parent_lines), 'complete_derived_second_parent_score_prefix')
    prior_summary = first_round(data,parent_data,parent_lines,parent_scores,parent_ledger_lines,pstarts,pends,check)
    restored = (view/'transport_recovery_complete.json').exists()
    check(not require_restored or restored, 'second_manual_recovery_completion_required')
    changed = {}
    freeze_unix = datetime.fromisoformat(supplement['created_utc']).timestamp()
    for group,n in zip(incident['recovery_requests'],(4,6,2)):
        failed,recovered = group['failed_request_id'],group['recovery_request_id']
        old,end = pstarts[failed],pends[failed]
        check(old == group['original_start'] and end == group['original_end']
              and end.get('success') is False and end.get('error_type') == 'BadRequestError'
              and end.get('status_code') == 400 and not end.get('response') and 'error_evidence' not in end,
              'only_inspected_original_HTTP400:' + str(failed))
        check(old['label'] == group['original_label']
              and group['recovery_label'] == old['label'] + ':manual_http_diagnostic:1'
              and old['payload'] == group['payload']
              and original.digest(old['payload']) == old['payload_sha256'] == group['payload_sha256']
              and old['sdk_max_retries'] == 0, 'second_exact_original_payload:' + str(failed))
        check(len(group['affected_scores']) == n, 'second_complete_alias_group')
        if recovered in starts:
            actual = starts[recovered]
            check(actual['label'] == group['recovery_label'] and ends[recovered]['label'] == actual['label']
                  and actual['payload'] == old['payload'] and actual['payload_sha256'] == group['payload_sha256']
                  and actual['sdk_max_retries'] == 0 and actual['unix'] >= freeze_unix
                  and ends[recovered].get('success') is True, 'one_second_recovery_after_freeze:' + str(recovered))
        else:
            check(not restored, 'missing_completed_second_recovery_request')
        for entry in group['affected_scores']:
            line = entry['line']
            check(line not in changed and 1 <= line <= len(parent_lines), 'unique_second_affected_line')
            before = parent_scores[line-1]
            check(hashlib.sha256(parent_lines[line-1]).hexdigest() == entry['line_sha256']
                  and before == entry['original_score'] and list(original.key(before)) == entry['key']
                  and before['generation_fingerprint'] == entry['generation_fingerprint']
                  and before['sample_id'] == 'mmlb-0095' and before['score'] is None
                  and before['unresolved_judge'] is True and before['execution_status'] == 'success'
                  and before['execution_failure'] is False and before['judgment_source']['label'] == group['original_label'],
                  'only_twelve_original_HTTP400_null_aliases:' + str(line))
            changed[line] = entry
            if restored:
                overlay(group,before,scores[line-1],entry,view,sha(view/'incident.json'),check)
    check(len(changed) == 12 and {i for i,row in enumerate(parent_scores,1) if row.get('unresolved_judge')} == set(changed),
          'recovery_selection_is_exact_transport_failure_set')
    for line,raw in enumerate(parent_lines,1):
        if not restored or line not in changed:
            check(lines[line-1] == raw, 'every_11878_valid_parent_score_line_unchanged:' + str(line))
    if restored:
        completion = json.loads((view/'transport_recovery_complete.json').read_text())
        check(completion['completed'] is True and completion['resolved_logical_scores'] == 12
              and completion['actual_recovery_requests'] == 3 and completion['recovery_request_ids'] == list(RECOVERED)
              and completion['incident_sha256'] == sha(view/'incident.json')
              and completion['supplement_freeze_sha256'] == sha(view/'supplement_freeze.json'),
              'second_completion_binds_exact_three_manual_attempts')
    else:
        check(set(starts)-set(pstarts) <= set(RECOVERED), 'no_second_continuation_before_manual_recovery')
    selection = json.loads((GENERATION_ROOT/'mechanism_selection.json').read_text())
    selected = selection['selected_case_ids']
    _,root_lines,root_scores = raw_rows(GENERATION_ROOT/'judgments.jsonl')
    root_selected = {original.key(row):raw for row,raw in zip(root_scores,root_lines) if row['sample_id'] in selected and row['replica'] == 1}
    current_selected = {original.key(row):raw for row,raw in zip(scores,lines) if row['sample_id'] in selected and row['replica'] == 1}
    fact = json.loads((GENERATION_ROOT/'mechanism_fact_audit.json').read_text())
    receipt = json.loads((GENERATION_ROOT/'root_fact_replay_receipt.json').read_text())
    check(len(selected) == len(set(selected)) == 12 and selection['final_selection'] is True
          and len(root_selected) == len(current_selected) == 348 and root_selected == current_selected
          and fact['passed'] is True and receipt['passed'] is True
          and fact['selected_case_ids'] == receipt['selected_case_ids'] == selected
          and receipt['formal_fact_audit_sha256'] == sha(GENERATION_ROOT/'mechanism_fact_audit.json')
          and receipt['fact_reviews_sha256'] == fact['fact_reviews_sha256'] == sha(GENERATION_ROOT/'fact_reviews.jsonl'),
          'all_348_locked_fact_rows_and_original_receipts_unchanged')
    return dict(**data,starts=starts,ends=ends,scores=scores,ledger_lines=ledger_lines,
        recovery_complete=restored,prior_recovery=prior_summary,original_valid_rows_preserved=11878,
        replaced_null_rows=12 if restored else 0,locked_fact_rows_preserved=348,selected_case_ids=selected)


class Audit(original.Audit):
    def __init__(self,output=OUT):
        super().__init__(Path(output).resolve())
        self.contract = metadata(self.output,self.check)

    def judge(self,plan,cases,results,expected,ph):
        data = verify_contract(self.output,True,self.check)
        starts,ends = data['starts'],data['ends']
        roots = (GENERATION_ROOT,PARENT,self.output)
        journals = {(root/'judge_requests.jsonl').resolve():limit for root,limit in zip(roots,(3414,3788,None))}
        score_paths = {(root/'judgments.jsonl').resolve() for root in roots}
        labels = {row['label']:rid for rid,row in starts.items()}
        for row in data['scores']:
            source = row['judgment_source']
            if source['kind'] == 'T029_existing_same_case_answer':
                self.check(Path(source['path']).resolve() in score_paths, 'only_three_declared_current_score_sources')
            elif source['kind'] in ('new_judge','completed_journal_replay'):
                path = Path(source['path']).resolve()
                self.check(path in journals, 'only_three_declared_current_journal_sources')
                rid = source.get('request_id') or labels[source['label']]
                self.check(journals[path] is None or rid <= journals[path], 'physical_source_present_in_its_sealed_prefix')
        real_output = self.output
        with tempfile.TemporaryDirectory(prefix='t029_v2_judge_success_checker_') as name:
            projection = Path(name)
            (projection/'judgments.jsonl').symlink_to(real_output/'judgments.jsonl')
            (projection/'judge_requests.jsonl').write_bytes(b''.join(line for line in data['ledger_lines'] if json.loads(line)['request_id'] not in FAILED))
            try:
                self.output = projection
                scores,cost = super().judge(plan,cases,results,expected,ph)
            finally:
                self.output = real_output
        self.check(cost['physical_calls'] + 5 == len(starts), 'all_five_failed_attempts_retained_in_cost')
        cost.update(physical_calls=len(starts),settled_events=len(ends),usage_known_requests=len(starts)-5,
            usage_unreported_request_ids=list(FAILED),manual_transport_recovery_calls=5,
            original_timeout_attempts_retained=2,original_HTTP400_attempts_retained=3,
            token_totals_scope='Reported usage only; original two timeouts and three HTTP400 attempts have unreported, not zero, usage.')
        self.recovery_summary = dict(first_round=data['prior_recovery'],
            second_round=dict(original_valid_score_lines_preserved=11878,replaced_null_lines=12,
                original_failed_request_ids=list(NEW_FAILED),recovery_request_ids=list(RECOVERED)),
            all_failed_request_ids=list(FAILED),all_manual_recovery_calls=5,all_locked_fact_rows_preserved=348,
            incident_sha256=sha(real_output/'incident.json'),supplement_freeze_sha256=sha(real_output/'supplement_freeze.json'),
            selected_case_ids=data['selected_case_ids'],original_files_changed=False,no_regrading_of_valid_labels=True,
            HTTP400_reason='Original bodies were not recorded; new diagnostic success/failure cannot establish the precise causes of the three old HTTP400s.',
            checker_projection='Only the ten start/end lines of the exact five inspected failures excluded from temporary success checker; full real ledger retained for all statistics and actual costs.',
            static_full_segment_request_upper_bound=30775,static_including_parent_request_upper_bound=31055)
        return scores,cost

    def run(self,workers=4):
        first.refresh_completed_cache(self.output)
        proof = super().run(workers=workers)
        total = proof['total_cost']
        total['judge'].update(usage_known_requests=total['judge']['physical_calls']-5,
            usage_unreported_request_ids=list(FAILED),usage_unreported_namespace=str(self.output/'judge_requests.jsonl'),
            token_totals_scope='Reported usage only; five preserved unsuccessful R2 judging attempts have unreported usage.')
        total['manual_judge_recoveries'] = self.recovery_summary
        original.r.save(self.output/'total_cost.json',total)
        proof.update(version='T029_terminal_audit_with_two_explicit_manual_judge_recoveries_v2',
            supplemental_auditor_path=str(Path(__file__).resolve()),supplemental_auditor_sha256=sha(__file__),
            manual_judge_recoveries=self.recovery_summary,total_cost=total,no_API_calls_by_supplemental_auditor=True)
        proof['bindings'].update(total_cost_sha256=sha(self.output/'total_cost.json'),
            supplemental_auditor_sha256=sha(__file__),incident_sha256=sha(self.output/'incident.json'),
            supplement_freeze_sha256=sha(self.output/'supplement_freeze.json'),
            links_manifest_sha256=sha(self.output/'links_manifest.json'),
            final_cache_snapshot_sha256=sha(self.output/'final_cache_snapshot.json'),
            first_round_contracts=self.contract['supplement']['sealed_parent_artifacts'],
            sealed_fact_files=self.contract['supplement']['sealed_mechanism_bindings'])
        original.r.save(self.output/'final_audit.json',proof)
        return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--check-ready',action='store_true')
    parser.add_argument('--check-incident',action='store_true')
    parser.add_argument('--check-recovery',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    need(sum((args.check_ready,args.check_incident,args.check_recovery)) <= 1,'Choose one check mode')
    if args.check_ready:
        print(json.dumps(original.readiness(args.output),ensure_ascii=False))
    elif args.check_incident or args.check_recovery:
        result = verify_contract(args.output,args.check_recovery)
        print(json.dumps(dict(passed=True,recovery_complete=result['recovery_complete'],
            first_recovery=result['prior_recovery'],original_valid_rows_preserved=11878,
            replaced_null_rows=result['replaced_null_rows'],locked_fact_rows_preserved=348,
            physical_requests=len(result['starts']),new_API_calls_by_auditor=0),ensure_ascii=False))
    else:
        print(json.dumps(Audit(args.output).run(args.workers),ensure_ascii=False))


if __name__ == '__main__':
    main()
