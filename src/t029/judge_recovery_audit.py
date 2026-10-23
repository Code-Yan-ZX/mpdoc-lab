"""CPU-only terminal audit for the explicit two-request judging recovery.

The original terminal auditor is unchanged. Its generation, factor, provenance,
statistics and budget audits are inherited. Its successful-judge validator runs
against a temporary, disclosed projection excluding ONLY the two frozen failed
transport attempts. The real ledger retains both attempts and all their cost.
No API client is created; no label or original file is changed by this auditor.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from src.t029 import recovery_final_audit as original

ROOT = original.ROOT
PARENT = ROOT / 'research/results/T029_r2'
OUT = PARENT / 'judging_recovery'
BASE_SHA256 = 'abbbab9f2bf15e52f8d42e072be0ccb0dc0f485bcaa7717014b80a729c437271'
FAILED = (3410, 3411)
RECOVERED = (3415, 3416)
FACT_FILES = ('mechanism_selection.json', 'mechanism_fact_audit.json',
              'root_fact_replay_receipt.json', 'mechanism_review.json', 'fact_reviews.jsonl')


def need(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return original.wire_cache.file_sha(path)


def raw_rows(path):
    with Path(path).open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        data = handle.read()
    need(not data or data.endswith(b'\n'), 'Incomplete locked JSONL: ' + str(path))
    lines = data.splitlines(keepends=True)
    need(all(line.strip() for line in lines), 'Blank journal/score record')
    return data, lines, [json.loads(line) for line in lines]


def load_contract(view, check=need):
    """Check immutable metadata only, safe while the continued grader is busy."""
    view = Path(view).resolve()
    check(view == OUT.resolve() and not view.is_symlink(), 'only_declared_judging_recovery_view')
    incident = json.loads((view / 'incident.json').read_text())
    supplement = json.loads((view / 'supplement_freeze.json').read_text())
    links = json.loads((view / 'links_manifest.json').read_text())
    check(Path(incident['parent_output']).resolve() == PARENT.resolve()
          and Path(incident['view_output']).resolve() == view, 'incident_view_identity')
    check(Path(links['parent_output']).resolve() == PARENT.resolve()
          and Path(links['view_output']).resolve() == view, 'link_manifest_view_identity')
    check(sha(original.__file__) == BASE_SHA256, 'unchanged_original_terminal_auditor')
    check(sha(view / 'incident.json') == supplement['incident_sha256']
          and sha(view / 'links_manifest.json') == supplement['links_manifest_sha256'],
          'supplement_incident_and_link_bindings')
    check(supplement['additional_API_calls_before_supplement_freeze'] == 0,
          'supplement_precedes_recovery_API')
    sources = supplement['sources']
    for required in ('judge_transport_recovery.py', 'judge_recovery_audit.py', 'judge_recovery_finish.py'):
        check(str((ROOT / 'src/t029' / required).resolve()) in sources,
              'supplement_binds_recovery_helper:' + required)
    for path, expected in sources.items():
        check(sha(path) == expected, 'supplement_source_immutable:' + path)
    for name, expected in supplement['original_bindings'].items():
        check(sha(PARENT / name) == sha(view / name) == expected,
              'original_generation_and_grading_binding:' + name)
    check(sha(PARENT / 'plan.json') == incident['plan_sha256'] == supplement['plan_sha256']
          and sha(PARENT / 'freeze.json') == incident['original_freeze_sha256']
          and sha(PARENT / 'grading_freeze.json') == incident['original_grading_freeze_sha256'],
          'incident_original_freezes_unchanged')
    for field in ('original_scores', 'original_journal'):
        spec = incident[field]
        expected_name = 'judgments.jsonl' if field == 'original_scores' else 'judge_requests.jsonl'
        check(Path(spec['path']).resolve() == (PARENT / expected_name).resolve()
              and sha(spec['path']) == spec['sha256']
              and Path(spec['path']).stat().st_size == spec['bytes'],
              'sealed_original_bytes:' + field)
    check(supplement['original_scores_sha256'] == incident['original_scores']['sha256']
          and supplement['original_journal_sha256'] == incident['original_journal']['sha256'],
          'supplement_sealed_original_bindings')
    names = set()
    for link in links['links']:
        name = link['name']
        check(name not in names and Path(name).name == name, 'unique_confined_link_name:' + name)
        names.add(name)
        target = view / name
        check(target.is_symlink() and os.readlink(target) == link['relative_target']
              and target.resolve() == (PARENT / name).resolve(), 'declared_read_only_view_link:' + name)
    for name in ('judgments.jsonl', 'judge_requests.jsonl'):
        check((view / name).is_file() and not (view / name).is_symlink(), 'own_recovery_judging_file:' + name)
    facts = supplement['sealed_mechanism_bindings']
    check(set(facts) == set(FACT_FILES), 'all_five_frozen_fact_bindings')
    for name, expected in facts.items():
        check(sha(PARENT / name) == expected, 'original_fact_chain_immutable:' + name)
    groups = incident['recovery_requests']
    check(tuple(group['failed_request_id'] for group in groups) == FAILED
          and tuple(group['recovery_request_id'] for group in groups) == RECOVERED,
          'only_two_declared_transport_recoveries')
    check(incident['budget']['new_segment_physical_limit'] == 31720
          and incident['budget']['original_requests_already_spent'] == 3414
          and incident['budget']['recovery_requests_at_most'] == 2
          and incident['budget']['parent_segment_spent'] == 280
          and incident['budget']['total_physical_limit'] == 32000, 'all_attempts_budget_contract')
    check(incident['policy']['allowed_recoveries_per_failed_request'] == 1
          and incident['policy']['sdk_max_retries'] == 0
          and incident['policy']['no_automatic_retry'] is True
          and incident['policy']['no_generation_rerun'] is True, 'single_manual_transport_policy')
    check(incident['policy']['original_transport_timeout_seconds'] == 120
          and incident['policy']['transport_timeout_seconds'] == supplement['transport']['timeout_seconds'] == 600
          and supplement['transport']['original_timeout_seconds'] == 120
          and supplement['transport']['sdk_max_retries'] == 0,
          'explicit_120_to_600_client_wait_override_only')
    for name in ('wire_audit_cache_index.json', 'wire_audit_cache_progress.json'):
        check(name not in names and not (view / name).is_symlink(), 'mutable_cache_snapshot_must_be_owned:' + name)
    return dict(view=view,incident=incident,supplement=supplement,links=links)


def verify_contract(view, require_restored=True, check=need):
    """Independent exact-byte and recovery mapping checks; no scientific scoring."""
    contract = load_contract(view, check)
    view, incident, supplement = contract['view'], contract['incident'], contract['supplement']
    old_data, old_lines, old_scores = raw_rows(PARENT / 'judgments.jsonl')
    ledger_data, _, old_events = raw_rows(PARENT / 'judge_requests.jsonl')
    current_data, current_lines, scores = raw_rows(view / 'judgments.jsonl')
    active_data, active_lines, events = raw_rows(view / 'judge_requests.jsonl')
    check(hashlib.sha256(old_data).hexdigest() == incident['original_scores']['sha256']
          and hashlib.sha256(ledger_data).hexdigest() == incident['original_journal']['sha256'],
          'captured_sealed_score_and_journal_bytes_exact')
    old_starts, old_ends = original.settled(old_events, 'request_start', 'request_end')
    starts, ends = original.settled(events, 'request_start', 'request_end')
    check(len(old_scores) == incident['original_scores']['rows'] == 10817
          and len(old_starts) == len(old_ends) == 3414
          and set(old_starts) == set(old_ends) == set(range(1, 3415)), 'sealed_original_counts')
    check(active_data[:len(ledger_data)] == ledger_data, 'active_ledger_complete_original_byte_prefix')
    check(len(current_lines) >= len(old_lines), 'derived_score_prefix_has_all_original_rows')
    check(set(starts) == set(ends) == set(range(1, len(starts) + 1))
          and len(starts) <= 31720, 'all_actual_attempts_settled_contiguous_and_in_budget')
    labels = [row['label'] for row in starts.values()]
    check(len(set(labels)) == len(labels), 'no_reused_physical_label')
    check({rid for rid, end in ends.items() if end.get('success') is not True} == set(FAILED),
          'only_exact_two_original_timeouts_are_unsuccessful')
    unknown_usage = [rid for rid, end in ends.items() if not isinstance((end.get('response') or {}).get('usage'), dict)]
    check(set(unknown_usage) == set(FAILED), 'exactly_two_timeout_usage_unreported')
    affected = {}
    allowed_changes = {'raw_result', 'raw_judge_score', 'score', 'unresolved_judge',
                       'judge_truncated', 'utc', 'judgment_source', 'transport_recovery'}
    restored = (view / 'transport_recovery_complete.json').exists()
    check(not require_restored or restored, 'explicit_transport_recovery_completion_required')
    freeze_unix = datetime.fromisoformat(supplement['created_utc']).timestamp()
    for group, expected_aliases in zip(incident['recovery_requests'], (5, 6)):
        failed, recovered = group['failed_request_id'], group['recovery_request_id']
        start, end = old_starts[failed], old_ends[failed]
        check(start == group['original_start'] and end == group['original_end']
              and end.get('success') is False and end.get('error_type') == 'APITimeoutError'
              and end.get('status_code') is None and not end.get('response'),
              'only_inspected_no_response_APITimeoutError:' + str(failed))
        check(start['label'] == group['original_label']
              and group['recovery_label'] == start['label'] + ':manual_transport_recovery:1'
              and start['payload'] == group['payload']
              and original.digest(start['payload']) == start['payload_sha256'] == group['payload_sha256']
              and start['sdk_max_retries'] == 0, 'original_exact_payload_and_internal_label:' + str(failed))
        check(len(group['affected_scores']) == expected_aliases, 'all_original_aliases:' + str(failed))
        if recovered in starts:
            actual = starts[recovered]
            check(actual['label'] == group['recovery_label'] and ends[recovered]['label'] == actual['label']
                  and actual['payload'] == start['payload']
                  and actual['payload_sha256'] == group['payload_sha256']
                  and actual['sdk_max_retries'] == 0 and actual['unix'] >= freeze_unix
                  and ends[recovered].get('success') is True, 'one_new_exact_request_after_supplement:' + str(recovered))
        else:
            check(not restored, 'completed_recovery_request_is_missing:' + str(recovered))
        shared = dict(incident_sha256=sha(view / 'incident.json'),failed_request_id=failed,
                      recovery_request_id=recovered,original_label=group['original_label'],
                      payload_sha256=group['payload_sha256'],manual_single_attempt=True)
        for entry in group['affected_scores']:
            line = entry['line']
            check(line not in affected and 1 <= line <= len(old_lines), 'unique_affected_original_line')
            before = old_scores[line - 1]
            check(hashlib.sha256(old_lines[line - 1]).hexdigest() == entry['line_sha256']
                  and before == entry['original_score'] and list(original.key(before)) == entry['key']
                  and before['generation_fingerprint'] == entry['generation_fingerprint']
                  and before['sample_id'] == 'mmlb-0719' and before['score'] is None
                  and before['unresolved_judge'] is True and before['execution_status'] == 'success'
                  and before['execution_failure'] is False and before['judgment_source']['label'] == group['original_label'],
                  'only_original_null_alias_exact_byte_identity:' + str(line))
            affected[line] = entry
            if restored:
                after = scores[line - 1]
                check({k: v for k, v in before.items() if k not in allowed_changes}
                      == {k: v for k, v in after.items() if k not in allowed_changes},
                      'only_standing_raw_verdict_fields_changed:' + str(line))
                check(after['judgment_source'] == dict(kind='new_judge',label=group['recovery_label'],
                        path=str(view / 'judge_requests.jsonl'),transport_recovery=shared)
                      and after['transport_recovery'] == dict(**shared,original_score_line=line,
                            original_score_line_sha256=entry['line_sha256'])
                      and after['unresolved_judge'] is False and type(after['score']) in (int, float)
                      and after['score'] in (0, 1), 'new_valid_label_explicit_manual_recovery_lineage:' + str(line))
    check(len(affected) == 11 and len(current_lines) >= len(old_lines), 'complete_eleven_alias_overlay')
    check({i for i, row in enumerate(old_scores, 1) if row.get('unresolved_judge')} == set(affected),
          'no_outcome_selected_recovery_scope')
    for line, before in enumerate(old_lines, 1):
        if not restored or line not in affected:
            check(current_lines[line - 1] == before, 'every_valid_original_score_line_byte_preserved:' + str(line))
    if restored:
        completion = json.loads((view / 'transport_recovery_complete.json').read_text())
        check(completion['completed'] is True and completion['resolved_logical_scores'] == 11
              and completion['actual_recovery_requests'] == 2
              and completion['recovery_request_ids'] == list(RECOVERED)
              and completion['original_failed_request_ids'] == list(FAILED)
              and completion['original_timeout_usage_unreported'] == list(FAILED)
              and completion['incident_sha256'] == sha(view / 'incident.json')
              and completion['supplement_freeze_sha256'] == sha(view / 'supplement_freeze.json'),
              'manual_completion_binds_exact_two_attempts')
    else:
        check(set(starts) - set(old_starts) <= set(RECOVERED), 'no_continuation_before_manual_recovery')

    selection = json.loads((PARENT / 'mechanism_selection.json').read_text())
    fact = json.loads((PARENT / 'mechanism_fact_audit.json').read_text())
    receipt = json.loads((PARENT / 'root_fact_replay_receipt.json').read_text())
    selected = selection['selected_case_ids']
    check(selection['final_selection'] is True and len(selected) == len(set(selected)) == 12
          and fact['passed'] is True and receipt['passed'] is True
          and fact['selected_case_ids'] == receipt['selected_case_ids'] == selected
          and receipt['formal_fact_audit_sha256'] == sha(PARENT / 'mechanism_fact_audit.json')
          and receipt['fact_reviews_sha256'] == fact['fact_reviews_sha256'] == sha(PARENT / 'fact_reviews.jsonl'),
          'existing_locked_fact_audit_and_root_receipt_bound')
    old_selected = {original.key(row): raw for row, raw in zip(old_scores, old_lines)
                    if row['sample_id'] in selected and row['replica'] == 1}
    active_selected = {original.key(row): raw for row, raw in zip(scores, current_lines)
                       if row['sample_id'] in selected and row['replica'] == 1}
    check(len(old_selected) == len(active_selected) == 12 * 29 and old_selected == active_selected,
          'all_348_locked_fact_verdict_lines_byte_identical')
    frozen_prefix = fact['frozen_selection_judgment_prefix_binding']
    check(hashlib.sha256(old_data[:frozen_prefix['prefix_bytes']]).hexdigest() == frozen_prefix['sha256']
          == selection['judge_snapshot_sha256'], 'original_locked_selection_prefix_still_exact')
    return dict(**contract,starts=starts,ends=ends,scores=scores,ledger_lines=active_lines,
        original_valid_rows_preserved=10806,replaced_null_rows=11 if restored else 0,
        usage_unreported_request_ids=unknown_usage,recovery_complete=restored,
        locked_fact_rows_preserved=len(old_selected),selected_case_ids=selected)


class Audit(original.Audit):
    def __init__(self, output=OUT):
        super().__init__(Path(output).resolve())
        self.contract = load_contract(self.output, self.check)

    def judge(self, plan, cases, results, expected, ph):
        data = verify_contract(self.output, require_restored=True, check=self.check)
        starts, ends = data['starts'], data['ends']
        allowed_journals = {(PARENT / 'judge_requests.jsonl').resolve(), (self.output / 'judge_requests.jsonl').resolve()}
        allowed_scores = {(PARENT / 'judgments.jsonl').resolve(), (self.output / 'judgments.jsonl').resolve()}
        labels = {start['label']: rid for rid, start in starts.items()}
        for row in data['scores']:
            source = row['judgment_source']
            if source['kind'] == 'T029_existing_same_case_answer':
                self.check(Path(source['path']).resolve() in allowed_scores,
                           'only_explicit_original_or_recovery_score_source:' + str(original.key(row)))
            if source['kind'] in ('new_judge', 'completed_journal_replay'):
                path = Path(source['path']).resolve()
                self.check(path in allowed_journals,
                           'only_explicit_original_or_recovery_journal_source:' + str(original.key(row)))
                rid = source.get('request_id') or labels[source['label']]
                self.check(path != (PARENT / 'judge_requests.jsonl').resolve() or rid <= 3414,
                           'original_source_references_only_original_physical_request:' + str(rid))
        real_output = self.output
        with tempfile.TemporaryDirectory(prefix='t029_judge_success_validation_') as name:
            projection = Path(name)
            (projection / 'judgments.jsonl').symlink_to(real_output / 'judgments.jsonl')
            (projection / 'judge_requests.jsonl').write_bytes(b''.join(
                line for line in data['ledger_lines'] if json.loads(line)['request_id'] not in FAILED))
            try:
                self.output = projection
                scores, cost = super().judge(plan, cases, results, expected, ph)
            finally:
                self.output = real_output
        self.check(cost['physical_calls'] + 2 == len(starts), 'full_ledger_cost_includes_both_failed_original_attempts')
        cost.update(physical_calls=len(starts),settled_events=len(ends),
            usage_known_requests=len(starts)-2,usage_unreported_request_ids=list(FAILED),
            token_totals_scope='Sum of reported usage only; original two timeout attempts have unknown, not zero, usage.',
            manual_transport_recovery_calls=2,original_timeout_attempts_retained=2)
        self.transport_summary = dict(incident_sha256=sha(real_output / 'incident.json'),
            supplement_freeze_sha256=sha(real_output / 'supplement_freeze.json'),
            original_failed_request_ids=list(FAILED),recovery_request_ids=list(RECOVERED),
            original_valid_score_lines_preserved=10806,replaced_original_null_aliases=11,
            all_locked_fact_score_lines_preserved=348,
            explicit_checker_projection='Only the four start/end lines of original3410/3411 omitted from temporary success-only checker; complete real ledger retained for every cost and method estimate.',
            original_files_changed=False,no_regrading_of_valid_labels=True,
            selected_case_ids=data['selected_case_ids'])
        return scores, cost

    def run(self, workers=4):
        refresh_completed_cache(self.output)
        proof = super().run(workers=workers)
        total = proof['total_cost']
        total['judge'].update(usage_known_requests=total['judge']['physical_calls']-2,
            usage_unreported_request_ids=list(FAILED),
            usage_unreported_namespace=str(self.output / 'judge_requests.jsonl'),
            token_totals_scope='Reported usage only; two original R2 judging timeouts have unreported usage.')
        total['manual_judge_transport_recovery'] = self.transport_summary
        original.r.save(self.output / 'total_cost.json', total)
        proof.update(version='T029_terminal_audit_with_explicit_manual_judge_transport_recovery_v1',
            original_terminal_auditor_sha256=BASE_SHA256,
            supplemental_auditor_path=str(Path(__file__).resolve()),supplemental_auditor_sha256=sha(__file__),
            manual_judge_transport_recovery=self.transport_summary,total_cost=total,
            no_API_calls_by_supplemental_auditor=True)
        proof['bindings'].update(total_cost_sha256=sha(self.output / 'total_cost.json'),
            supplemental_auditor_sha256=sha(__file__),
            incident_sha256=sha(self.output / 'incident.json'),
            supplement_freeze_sha256=sha(self.output / 'supplement_freeze.json'),
            links_manifest_sha256=sha(self.output / 'links_manifest.json'),
            final_cache_snapshot_sha256=sha(self.output / 'final_cache_snapshot.json'),
            sealed_fact_files=self.contract['supplement']['sealed_mechanism_bindings'])
        original.r.save(self.output / 'final_audit.json', proof)
        return proof


def refresh_completed_cache(view):
    """Copy final private snapshots after the root decoder has released them."""
    view = Path(view).resolve()
    state = json.loads((PARENT / 'cache_watch_state.json').read_text())
    need(state.get('stage') == 'complete', 'Wait for root wire-cache decoder completion')
    ph = sha(view / 'plan.json')
    snapshots = {}
    for name in ('wire_audit_cache_index.json', 'wire_audit_cache_progress.json'):
        source, target = PARENT / name, view / name
        need(not target.is_symlink(), 'Private final cache snapshot cannot replace a link')
        body = source.read_bytes()
        value = json.loads(body)
        need(value['plan_sha256'] == ph, 'Root cache snapshot plan differs')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='wb',dir=view,delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            need(source.read_bytes() == body, 'Completed root cache changed during snapshot')
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        snapshots[name] = dict(source=str(source),sha256=hashlib.sha256(body).hexdigest(),bytes=len(body))
    original.r.save(view / 'final_cache_snapshot.json', dict(plan_sha256=ph,root_decoder_complete=True,
        original_files_modified=False,snapshots=snapshots,no_API_calls=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--check-ready', action='store_true')
    parser.add_argument('--check-incident', action='store_true',
                        help='Read-only contract checks; allows the pre-API unresolved view')
    parser.add_argument('--check-recovery', action='store_true',
                        help='Read-only exact recovery/alias checks; does not require full generation')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    need(sum((args.check_ready,args.check_incident,args.check_recovery)) <= 1, 'Choose at most one check mode')
    if args.check_ready:
        print(json.dumps(original.readiness(args.output), ensure_ascii=False))
    elif args.check_incident or args.check_recovery:
        result = verify_contract(args.output,require_restored=args.check_recovery)
        print(json.dumps(dict(passed=True,recovery_complete=result['recovery_complete'],
            original_valid_rows_preserved=result['original_valid_rows_preserved'],
            replaced_null_rows=result['replaced_null_rows'],locked_fact_rows_preserved=result['locked_fact_rows_preserved'],
            physical_requests=len(result['starts']),new_API_calls_by_auditor=0),ensure_ascii=False))
    else:
        print(json.dumps(Audit(args.output).run(args.workers),ensure_ascii=False))


if __name__ == '__main__':
    main()
