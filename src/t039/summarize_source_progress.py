"""Read-only mechanical summaries of bound T039 source-review records.

No source or QA judgment is made here. Certification/subgroup/control flags
come exclusively from the completed audit, whose input bytes and execution
receipt are checked. Review text is never copied to the output. Distinct
questions mean distinct sample_id values; physical pages use (PDF SHA, page).

Example (CPU only): --audit .../review_batch02_audit.json --execution
.../review_batch02_execution.json --packet-manifest .../packet_manifest.jsonl
--provenance .../review_batch01_provenance.json --provenance
.../review_batch02_provenance.json --output .../source_progress_prefix64.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
_SHA = re.compile(r'[0-9a-f]{64}')


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf8')


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _load(path):
    return json.loads(_path(path).read_text())


def _rows(path):
    return [json.loads(s) for s in _path(path).read_text().splitlines() if s.strip()]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _time(value):
    result = datetime.fromisoformat(value)
    _require(result.tzinfo is not None, 'Timing must include a timezone')
    return result


def _units(values):
    return dict(pairs=len(values), questions=len({v['sample_id'] for v in values}),
                physical_pdfs=len({v['pdf_sha256'] for v in values}))


def _group(values):
    def cell(predicate):
        return _units([v for v in values if predicate(v['lexical_controls'])])
    known = lambda c: c['testable'] is True and type(c['bm25_separates']) is bool and type(c['presence_separates']) is bool
    return dict(**_units(values), cheap_controls=dict(
        both_controls_known=cell(known),
        bm25_separates=cell(lambda c: c['bm25_separates'] is True),
        presence_separates=cell(lambda c: c['presence_separates'] is True),
        either_separates=cell(lambda c: c['bm25_separates'] is True or c['presence_separates'] is True),
        both_separate=cell(lambda c: c['bm25_separates'] is True and c['presence_separates'] is True),
        neither_separates_when_both_known=cell(lambda c: known(c) and not c['bm25_separates'] and not c['presence_separates']),
        at_least_one_control_unknown=cell(lambda c: not known(c))),
        candidate_membership_sha256=_digest(sorted(v['candidate_id'] for v in values)))


def _timing(receipt):
    """Preserve incomplete starts; first-to-last judgment is a partial segment."""
    start = receipt.get('source_review_started_at_utc')
    end = receipt.get('source_review_completed_at_utc', receipt.get('source_review_finished_at_utc'))
    declared = receipt.get('source_review_elapsed_seconds', receipt.get('source_review_wall_seconds'))
    exact = bool(start and end) and receipt.get('source_review_exact_start_was_pre_recorded') is not False
    exact = exact and receipt.get('start_record_preceded_first_packet_open') is not False
    duration = None
    if exact:
        duration = (_time(end) - _time(start)).total_seconds()
        _require(duration >= 0, 'Negative recorded review duration')
        if declared is not None:
            _require(type(declared) in (int, float) and math.isfinite(declared) and
                     abs(declared - duration) <= .01, 'Recorded review duration disagrees with timestamps')
    first, last = receipt.get('first_persisted_source_judgment_at_utc'), receipt.get('last_source_judgment_at_utc')
    partial = None
    if first is not None and last is not None:
        partial = (_time(last) - _time(first)).total_seconds()
        _require(partial >= 0, 'Negative first-to-last judgment segment')
        if receipt.get('first_to_last_judgment_wall_seconds') is not None:
            _require(abs(partial - receipt['first_to_last_judgment_wall_seconds']) <= .01,
                     'Partial judgment segment disagrees with timestamps')
    return dict(status='recorded_start_to_finish' if exact else 'exact_start_unknown',
        recorded_start=start, recorded_finish=end,
        complete_recorded_interval_seconds=duration,
        first_to_last_judgment_partial_segment_seconds=partial,
        first_persisted_judgment_at=first, last_persisted_judgment_at=last,
        earliest_preparation_artifact_at=receipt.get('earliest_review_preparation_artifact_at_utc'),
        first_durable_input_binding_completed_at=receipt.get('first_durable_input_binding_completed_at_utc'))


def _experiment_cost(receipt):
    scope = receipt.get('cost_scope', {})
    values = dict(inference_api_requests=scope.get('new_inference_API_calls', receipt.get('experiment_inference_api_requests')),
        qa_generation_calls=scope.get('QA_answer_generation_calls'), qa_judge_calls=scope.get('QA_judge_calls'),
        training_calls=scope.get('training_calls'), gpu_operations=scope.get('GPU_calls', receipt.get('gpu_operations')),
        model_services_launched=receipt.get('model_services_launched'))
    _require(all(v is None or type(v) is int and v >= 0 for v in values.values()),
             'Invalid source-review experiment counter; unknown must remain null')
    return values


def _page_union(pages):
    by_pdf = defaultdict(set)
    for pdf, page in pages:
        by_pdf[pdf].add(page)
    return dict(physical_pages=len(pages), physical_pdfs=len(by_pdf),
        pages_by_pdf=[dict(pdf_sha256=pdf, page_ids=sorted(by_pdf[pdf])) for pdf in sorted(by_pdf)],
        physical_page_union_sha256=_digest(sorted([pdf, page] for pdf, page in pages)))


def summarize(audit_path, execution_path, packet_manifest_path, provenance_paths):
    """Verify file bindings, then summarize existing decisions without inference.

    All provenance batches must form an unbroken prefix beginning at position1.
    Each declared reviewer must submit every item in each batch in that order.
    Unknowns are retained. Missing cost measurements are never converted to0.
    """
    bindings = {}

    def bound(path, expected=None):
        path = _path(path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(expected is None or actual == expected, f'File SHA mismatch: {path}')
        _require(str(path) not in bindings or bindings[str(path)] == actual, f'Input changed during summary: {path}')
        bindings[str(path)] = actual
        return actual

    bound(audit_path); bound(execution_path)
    report, execution = _load(audit_path), _load(execution_path)
    _require(_path(execution['audit_path']) == _path(audit_path), 'Execution binds a different audit')
    bound(audit_path, execution['audit_sha256'])
    _require(not report['integrity_errors'], 'Completed source audit has integrity errors')
    _require(execution['exit_code'] == (0 if report['passed'] else 2), 'Audit execution status differs')
    for path, expected in report['input_sha256'].items():
        bound(path, expected)
    bound(ROOT / 'src/t039/audit.py', report['audit_source_sha256'])
    reviewers = report['expected_reviewers']
    _require(len(reviewers) == 2 and len(set(reviewers)) == 2, 'Exactly two declared reviewers required')
    manifest_path = str(_path(packet_manifest_path))
    _require(manifest_path in report['input_sha256'], 'Manifest is not bound by audit')
    manifest = _rows(packet_manifest_path)
    order = [r['candidate_id'] for r in manifest]
    _require(len(order) == len(set(order)) and [r['review_position'] for r in manifest] == list(range(1, len(order) + 1)),
             'Review manifest must contain one complete ordered candidate list')
    expected_inputs = {r['candidate_id']: r for r in manifest}
    decisions = report['decisions']
    _require(len(decisions) == len(order) and {r['candidate_id'] for r in decisions} == set(order),
             'Audit dropped or duplicated candidate denominator')
    for row in decisions:
        _require(row['status'] in ('certified', 'unknown', 'rejected') and
                 type(row['same_answer']) is bool and type(row['nonlexical']) is bool,
                 'Invalid bound decision flags')
        _require(row['status'] == 'certified' or not row['same_answer'] and not row['nonlexical'],
                 'Uncertified item cannot enter a subgroup')
        if row['status'] == 'certified':
            controls = row['lexical_controls']
            _require(type(controls['testable']) is bool and all(controls[k] is None or type(controls[k]) is bool
                     for k in ('bm25_separates', 'presence_separates')), 'Invalid frozen control flags')

    provenance = []
    for path in provenance_paths:
        bound(path); provenance.append(_load(path))
    provenance.sort(key=lambda r: r['batch'])
    _require(provenance and [r['batch'] for r in provenance] == list(range(1, len(provenance) + 1)),
             'Provenance batches must start at1 without gaps or duplicates')
    covered, reviews_by_candidate, pages_by_reviewer = 0, defaultdict(dict), defaultdict(set)
    batch_costs, review_paths, session_owner = [], set(), {}
    for batch in provenance:
        lo, hi = batch['positions_inclusive']
        _require(type(lo) is int and type(hi) is int and lo == covered + 1 and lo <= hi <= len(order),
                 'Provenance is not a contiguous fixed-order prefix')
        _require(len(batch['reviewers']) == 2 and {r['id'] for r in batch['reviewers']} == set(reviewers),
                 'Provenance changes the declared reviewers')
        for entry in batch['reviewers']:
            reviewer = entry['id']; path = str(_path(entry['review_path']))
            _require(path not in review_paths and report['input_sha256'].get(path) == entry['review_sha256'],
                     'Provenance review is duplicated or not bound by audit')
            review_paths.add(path); bound(path, entry['review_sha256'])
            receipt_path = entry['receipt_path']; bound(receipt_path, entry['receipt_sha256'])
            receipt, reviews = _load(receipt_path), _rows(path)
            _require(receipt['reviewer_id'] == reviewer and len(reviews) == entry['rows'] == receipt['reviewed_items'] == hi - lo + 1,
                     'Reviewer receipt count/identity differs')
            _require([r['candidate_id'] for r in reviews] == order[lo - 1:hi], 'Review skips or reorders fixed-prefix candidates')
            receipt_output = receipt.get('output_path', receipt.get('review_path'))
            receipt_sha = receipt.get('output_sha256', receipt.get('review_sha256'))
            _require(_path(receipt_output) == _path(path), 'Cost receipt binds another review file')
            bound(receipt_output, receipt_sha)
            positions = receipt.get('positions', receipt.get('review_positions'))
            _require(positions in ([lo, hi], list(range(lo, hi + 1))), 'Cost receipt positions differ')
            _require(receipt.get('shared_packet_manifest_sha256', receipt.get('packet_manifest_sha256')) == bindings[manifest_path],
                     'Cost receipt manifest differs')
            for key, value in receipt.items():
                if key.endswith('_path') and isinstance(value, str) and isinstance(receipt.get(key[:-5] + '_sha256'), str):
                    bound(value, receipt[key[:-5] + '_sha256'])
            sessions = {r['review_session_id'] for r in reviews}
            _require(len(sessions) == 1, 'A batch must bind one source-review session')
            session = next(iter(sessions))
            _require(isinstance(session, str) and session and session not in session_owner, 'Review session is missing or reused')
            session_owner[session] = reviewer
            if 'review_session_id' in receipt:
                _require(receipt['review_session_id'] == session, 'Cost receipt session differs')
            viewed = set()
            for row in reviews:
                cid = row['candidate_id']; expected = expected_inputs[cid]
                _require(row['reviewer_id'] == reviewer and reviewer not in reviews_by_candidate[cid], 'Duplicate/foreign reviewer row')
                _require(row['candidate_sha256'] == expected['candidate_sha256'] and
                         row['review_input_sha256'] == expected['review_input_sha256'] and
                         _path(row['review_input_path']) == _path(expected['review_input_path']), 'Review packet identity differs')
                _require(row['independence'] == dict(other_review_seen=False, used_automatic_label_as_judgment=False, review_is_independent=True),
                         'Source-review independence attestation differs')
                reviews_by_candidate[cid][reviewer] = row
                for view in row['viewed_pages']:
                    _require(isinstance(view['pdf_sha256'], str) and _SHA.fullmatch(view['pdf_sha256']) and
                             type(view['page_id']) is int and view['page_id'] > 0, 'Invalid viewed physical page identity')
                    bound(view['render_path'], view['render_sha256'])
                    viewed.add((view['pdf_sha256'], view['page_id']))
            _require(len(viewed) == entry['unique_viewed_pages'] and len({p[0] for p in viewed}) == entry['unique_pdfs'],
                     'Provenance physical-page union differs from actual reviews')
            pages_by_reviewer[reviewer].update(viewed)
            batch_costs.append(dict(batch=batch['batch'], positions_inclusive=[lo, hi], reviewer_id=reviewer,
                review_session_id=session, reviewed_items=len(reviews), **_page_union(viewed),
                timing=_timing(receipt), experiment_counters=_experiment_cost(receipt),
                receipt_path=str(_path(receipt_path)), receipt_sha256=entry['receipt_sha256']))
        covered = hi
    _require(execution['review_positions_inclusive'] == [1, covered], 'Execution prefix differs')
    actual_review_paths = {p for p in report['input_sha256'] if p not in {manifest_path} and p in review_paths}
    _require(actual_review_paths == review_paths, 'Review binding mismatch')
    _require(set(reviews_by_candidate) == set(order[:covered]) and
             all(set(rs) == set(reviewers) for rs in reviews_by_candidate.values()), 'Incomplete double-reviewed prefix')
    _require(len(review_paths) == len(provenance) * 2 and len(report['input_sha256']) == 3 + len(review_paths),
             'Audit contains omitted or additional unaccounted input/review files')
    _require(report['counts']['candidate_pairs'] == len(order) and report['counts']['review_rows'] == covered * 2,
             'Audit denominator/review count differs')
    unreviewed = [r for r in decisions if r['candidate_id'] not in reviews_by_candidate]
    double_reviewed = [r for r in decisions if r['candidate_id'] in reviews_by_candidate]
    _require(all(r['status'] == 'unknown' for r in unreviewed), 'Unreviewed item has a source decision')
    certified = [r for r in decisions if r['status'] == 'certified']
    groups = dict(certified=_group(certified), same_answer=_group([r for r in certified if r['same_answer']]),
        nonlexical=_group([r for r in certified if r['nonlexical']]),
        same_answer_and_nonlexical=_group([r for r in certified if r['same_answer'] and r['nonlexical']]))
    controls = groups['certified']['cheap_controls']; signed = report['cheap_control_report']
    expected_counts = dict(certified_pairs=len(certified), both_controls_known_pairs=controls['both_controls_known']['pairs'],
        bm25_separates=controls['bm25_separates']['pairs'], presence_separates=controls['presence_separates']['pairs'],
        either_control_separates=controls['either_separates']['pairs'])
    _require(all(signed[k] == v for k, v in expected_counts.items()), 'Control cross-tab differs from signed audit totals')
    _require(report['counts']['certified_pairs'] == len(certified) and
             report['counts']['certified_pdfs'] == groups['certified']['physical_pdfs'] and
             report['counts']['same_answer_pairs'] == groups['same_answer']['pairs'] and
             report['counts']['nonlexical_pairs'] == groups['nonlexical']['pairs'], 'Subgroup totals differ from signed audit')
    known_intervals = [r['timing']['complete_recorded_interval_seconds'] for r in batch_costs
                       if r['timing']['complete_recorded_interval_seconds'] is not None]
    counters = {key: sum(r['experiment_counters'][key] for r in batch_costs) if all(
        r['experiment_counters'][key] is not None for r in batch_costs) else None for key in batch_costs[0]['experiment_counters']}
    return dict(status='PASS_BOUND_SOURCE_PROGRESS_SUMMARY', kind='mechanical_source_review_metadata_not_QA_accuracy',
        audit_passed=report['passed'], audit_status=report['status'], gates=report['gates'],
        denominator={k: report['counts'][k] for k in ('cohort_questions', 'cohort_pdfs', 'candidate_pairs')},
        coverage=dict(fixed_prefix=[1, covered], double_reviewed_pairs=covered, review_rows=covered * 2,
            questions_with_double_reviewed_candidate=len({r['sample_id'] for r in double_reviewed}),
            pdfs_with_double_reviewed_candidate=len({r['pdf_sha256'] for r in double_reviewed}),
            reviewed_unknown_pairs=sum(r['status'] == 'unknown' for r in decisions if r['candidate_id'] in reviews_by_candidate),
            unreviewed_unknown_pairs=len(unreviewed), rejected_pairs=sum(r['status'] == 'rejected' for r in decisions),
            reviewed_candidate_ids_sha256=_digest(order[:covered]), complete_candidate_order_sha256=_digest(order)),
        groups=groups, reviewer_page_unions={r: _page_union(pages_by_reviewer[r]) for r in reviewers},
        all_reviewers_page_union=_page_union(set().union(*pages_by_reviewer.values())),
        costs=dict(per_reviewer_batch=batch_costs, recorded_complete_intervals=len(known_intervals),
            total_reviewer_batches=len(batch_costs), measurable_interval_sum_seconds=round(sum(known_intervals), 6),
            complete_review_time_seconds=round(sum(known_intervals), 6) if len(known_intervals) == len(batch_costs) else None,
            experiment_counter_sums=counters, agent_llm_tokens=None, agent_vision_tokens=None, agent_price=None,
            agent_review_compute_is_not_claimed_zero=True),
        input_sha256=bindings, summary_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Source certification and subgroup labels are adopted from the bound existing audit; no source or answer judgment is performed.',
            'Separate-session independence attestations and render hashes do not independently prove semantic correctness or reviewer independence.',
            'Neither-separated counts require both cheap controls known; an unknown control is not counted as a hard negative.',
            'Measured review intervals are summed reviewer-time segments, not elapsed study wall time. Missing exact starts and unavailable agent token/vision/price usage remain unknown.',
            'A data gate establishes neither QA headroom, scalable supervision, training benefit, algorithm novelty nor SOTA evidence.'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--execution', required=True)
    parser.add_argument('--packet-manifest', required=True)
    parser.add_argument('--provenance', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    report = summarize(args.audit, args.execution, args.packet_manifest, args.provenance)
    output = _path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    _require(str(output) not in report['input_sha256'], 'Summary output must not overwrite a bound input')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status=report['status'], coverage=report['coverage'],
        groups={name: {k: row[k] for k in ('pairs', 'questions', 'physical_pdfs')} for name, row in report['groups'].items()})))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
