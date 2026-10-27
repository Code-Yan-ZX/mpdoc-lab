"""Prepare complete-denominator source-review packets after standing grading.

Register/check modes read no predictions or scores. Packet mode requires every
generation and standing judgment to be complete and valid before opening score
rows. All private review material stays in the artifact directory. No model,
GPU, judge API, or current human mechanism-review file is accessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.t043 import runner, grade

SCHEMA = 't043_complete_source_review_packets_v1'
CATEGORIES = [
    'visual_reading_or_recognition', 'subject_year_metric_scope_binding',
    'reasoning_or_computation', 'distractor_interference_or_source_selection',
    'format_or_terminal_extraction', 'refusal_or_uncertainty',
    'resampling_without_identified_mechanism', 'source_or_ground_truth_mismatch',
    'multiple_possible_causes', 'indeterminate',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash_value(value):
    return value.get('sha256') if isinstance(value, dict) else value


def source_registration(plan, ph, cases, selection_path):
    """Bind source certificates without reading any generated answer or score."""
    selection_path = runner.absolute(selection_path)
    selection = json.loads(selection_path.read_bytes())
    require(_hash_value(selection['output_sha256']['cases.jsonl']) == plan['cases_sha256'],
            'Selection receipt does not bind the frozen case bytes')
    formal = [case for case in cases if case['split'] == 'formal']
    require(selection['selected_formal_ids'] == [case['sample_id'] for case in formal],
            'Selection receipt order differs from complete formal denominator')
    bindings = selection['bindings']
    certificates = []
    for case in formal:
        source = case['source']
        path = runner.absolute(source['certification_path'])
        expected = _hash_value(bindings.get(str(path)))
        require(expected is not None and runner.sha(path) == expected, 'Source certificate binding differs')
        certificate = json.loads(path.read_bytes())
        require(source['certification_status'] == 'SOURCE_CERTIFIED', 'Formal case is not source certified')
        require(certificate['support_pages'] == source['support_pages'], 'Certificate support pages differ')
        support_images = case.get('images_by_arm', {}).get('O', [])
        require([image['page'] for image in support_images] == source['support_pages'],
                'Oracle images differ from complete certified support')
        require(len(case['images']) == 8 and set(source['support_pages']) <= {image['page'] for image in case['images']},
                'Expected complete support inside the supplied eight pages')
        certificates.append(dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
                                 path=str(path), sha256=expected, support_pages=source['support_pages']))
    return dict(schema=SCHEMA, plan_sha256=ph, cases_sha256=plan['cases_sha256'],
                selection_receipt_path=str(selection_path), selection_receipt_sha256=runner.sha(selection_path),
                formal_case_count=len(formal), formal_order=[case['sample_id'] for case in formal],
                source_certificates=certificates, scores_read=False)


def _blank_source_review():
    return dict(
        status='UNASSESSED',
        review_is_not_blind_to_question_native_gt_or_standing_labels=True,
        standing_accuracy_must_not_be_replaced_by_human_source_review=True,
        question_ground_truth_support_compatibility=dict(
            question_subject_time_metric_scope='UNASSESSED', native_gt_supported='UNASSESSED',
            certified_set_sufficient='UNASSESSED', physical_page_mapping_valid='UNASSESSED',
            source_witnesses=[], uncertainties=[]),
        A_failure=dict(primary_category='UNASSESSED', specific_source_fact_error=None,
                       source_witnesses=[], competing_explanations=[], uncertainties=[]),
        changes={arm: dict(primary_explanation='UNASSESSED', source_witnesses=[],
                           change_in_fact_reading_or_usage=None,
                           cannot_exclude_resampling=True, refusal_or_format_change=None,
                           uncertainties=[]) for arm in ('O', 'B', 'C')},
        witness_requirement='Give physical page, visible source fact, and the exact observed prediction/notes difference. '
                            'A correct final answer or evidence-page hit alone is not mechanism evidence.',
    )


def _queue_tags(sid, results, scores):
    labels = {arm: scores[sid, arm]['score'] for arm in ('A', 'O', 'B', 'C')}
    status = {arm: results[sid, arm]['execution_status'] for arm in labels}
    tags = []
    if status['A'] == 'success' and labels['A'] == 0:
        tags.append('A_NORMAL_GENERATION_STANDING_WRONG')
    if labels['O'] == 1 and labels['A'] == 0:
        tags.append('O_MINUS_A_STANDING_WIN_REQUIRES_SOURCE_EXPLANATION')
    if labels['C'] == 1 and labels['B'] == 0 and status['C'] == status['B'] == 'success':
        tags.append('C_MINUS_B_BOTH_NORMAL_STANDING_WIN')
    for arm in ('O', 'B', 'C'):
        if labels[arm] == 0 and labels['A'] == 1:
            tags.append(f'{arm}_REGRESSION_VS_A')
    if labels['C'] == 0 and labels['B'] == 1:
        tags.append('C_REGRESSION_VS_B')
    return tags


def _stage_records(result, starts, ends):
    records = []
    for job in result['job_ids']:
        start, end = starts[job], ends[job]
        text, finish, usage, valid = runner.response_text(Path(end['response_path']).read_bytes(), end['status_code'])
        require(runner.sha(start['request_path']) == start['request_sha256'] and
                runner.sha(end['response_path']) == end['response_sha256'], 'Stage wire changed')
        records.append(dict(stage=start['stage'], request_id=start['request_id'],
                            request_path=start['request_path'], request_sha256=start['request_sha256'],
                            response_path=end['response_path'], response_sha256=end['response_sha256'],
                            response_text=text, finish_reason=finish, usage=usage, response_valid=valid,
                            http_status=end['status_code']))
    return records


def packets(plan_path, registration_path, output):
    plan, ph, cases = runner.load_plan(plan_path, verify_images=False)
    require(plan['experiment'] == 'T043' and plan.get('phase') == 'conditional', 'This packet contract is the T043 conditional diagnostic')
    run = Path(plan['output_dir'])
    # Do not inspect partial score rows. Both complete receipts must already exist.
    require((run/'generation_complete.json').exists() and (run/'grading_complete.json').exists(),
            'Complete generation and grading receipts required; no partial score access')
    grade.verify_generation_complete(plan, ph, cases)
    results = runner.collect_results(plan, ph, cases)
    scores = grade.validate_scores(plan, ph, results, cases, require_complete=True)
    grading = json.loads((run/'grading_complete.json').read_bytes())
    require(grading.get('plan_sha256') == ph and grading.get('judgments') == len(cases)*len(plan['arms'])
            and grading.get('unresolved') == 0 and grading.get('judgments_sha256') == runner.sha(run/'judgments.jsonl'),
            'Complete grading receipt hash/count differs')
    registration = json.loads(Path(registration_path).read_bytes())
    require(registration['plan_sha256'] == ph and registration['cases_sha256'] == plan['cases_sha256'],
            'Source-review registration belongs to another frozen plan')
    selection = Path(registration['selection_receipt_path'])
    require(runner.sha(selection) == registration['selection_receipt_sha256'], 'Registered selection receipt changed')
    reconstructed = source_registration(plan, ph, cases, selection)
    require(all(registration.get(k) == v for k, v in reconstructed.items()), 'Source-review registration changed')
    certificates = {item['sample_id']: item for item in registration['source_certificates']}
    physical = runner.rows(run/'generation_requests.jsonl')
    starts = {row['job_id']: row for row in physical if row['event'] == 'pending'}
    ends = {row['job_id']: row for row in physical if row['event'] == 'end'}
    judgment_lines = {(row['sample_id'], row['arm']): number for number, row in enumerate(runner.rows(run/'judgments.jsonl'), 1)}
    formal = [case for case in cases if case['split'] == 'formal']
    manifest, queue, counts = [], [], Counter()
    output = Path(output)
    for position, case in enumerate(formal):
        sid = case['sample_id']
        certificate = certificates[sid]
        require(runner.sha(certificate['path']) == certificate['sha256'], 'Registered source certificate changed')
        for image in case['images']:
            require(runner.sha(image['path']) == image['sha256'], 'Review PNG differs from actual supplied source')
        arm_records = {}
        for arm in ('A', 'O', 'B', 'C'):
            result, score = results[sid, arm], scores[sid, arm]
            arm_records[arm] = dict(
                predicted_answer=result['predicted_answer'], execution_status=result['execution_status'],
                terminal_extraction=deepcopy(result['final_extraction']), standing_score=score['score'],
                standing_score_source=dict(path=str(run/'judgments.jsonl'), line=judgment_lines[sid, arm],
                                           file_sha256=grading['judgments_sha256'],
                                           generation_fingerprint=score['generation_fingerprint'],
                                           evaluator_sha256=score['evaluator_sha256'],
                                           judge_model=score['judge_model'],
                                           judgment_source=deepcopy(score['judgment_source']),
                                           raw_standing_result=deepcopy(score['raw_result']),
                                           human_source_reassessment=False),
                supplied_images=deepcopy(case.get('images_by_arm', {}).get(arm, case['images'])),
                stages=_stage_records(result, starts, ends),
            )
        tags = _queue_tags(sid, results, scores)
        counts.update(tags)
        packet = dict(schema=SCHEMA, plan_sha256=ph, sample_id=sid, formal_source_order=position,
                      split='formal', input=deepcopy(case['input']), native_source_answer=deepcopy(case['source']['native_answer']),
                      source_certificate=dict(**certificate, content=json.loads(Path(certificate['path']).read_bytes())),
                      source_provenance=deepcopy(case['source']),
                      pdf=dict(path=case['pdf_path'], sha256=case['pdf_sha256']),
                      complete_eight_page_images=deepcopy(case['images']),
                      certified_support_images=deepcopy(case['images_by_arm']['O']),
                      arms=arm_records, priority_queue_tags=tags, review_template=_blank_source_review(),
                      existing_current_human_reviews_read=False)
        filename = f'{position:02d}_{runner.digest(sid)[:12]}.json'
        path = output/'packets'/filename
        runner.save(path, packet)
        item = dict(sample_id=sid, formal_source_order=position, pdf_sha256=case['pdf_sha256'],
                    packet_path=str(path), packet_sha256=runner.sha(path), priority_queue_tags=tags,
                    scores={a:arm_records[a]['standing_score'] for a in arm_records},
                    execution={a:arm_records[a]['execution_status'] for a in arm_records})
        manifest.append(item)
        if tags:
            queue.append(item)
    runner.save(output/'manifest.jsonl', b''.join(runner.encoded(item)+b'\n' for item in manifest))
    runner.save(output/'priority_queue.jsonl', b''.join(runner.encoded(item)+b'\n' for item in queue))
    summary = dict(schema=SCHEMA, plan_sha256=ph, original_formal_denominator=len(formal),
                   manifest_cases=len(manifest), priority_queue_cases=len(queue), tag_counts=dict(counts),
                   source_registration_path=str(registration_path), source_registration_sha256=runner.sha(registration_path),
                   generation_receipt_sha256=runner.sha(run/'generation_complete.json'),
                   grading_receipt_sha256=runner.sha(run/'grading_complete.json'),
                   standing_judgments_sha256=grading['judgments_sha256'],
                   all_A_normal_wrong_included=True, successful_repairs_only_selection=False,
                   priority_order='original_frozen_formal_case_order',
                   source_review_is_not_blind_to_native_gt_or_standing_labels=True,
                   source_reviews_never_replace_standing_correctness_labels=True,
                   allowed_explanation_categories=CATEGORIES,
                   current_human_review_files_accessed=False)
    runner.save(output/'packet_receipt.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--mode', choices=('check', 'register', 'packets'), default='check')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--selection-receipt', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plan, ph, cases = runner.load_plan(args.plan, verify_images=False)
    artifact = Path(plan['artifact_dir']).parent
    registration_path = args.registration or artifact/'source_review_registration.json'
    selection_path = args.selection_receipt or artifact/'selection_receipt.json'
    if args.mode == 'packets':
        report = packets(args.plan, registration_path, args.output or Path(plan['artifact_dir'])/'source_review_packets')
    else:
        registration = source_registration(plan, ph, cases, selection_path)
        if args.mode == 'register':
            if registration_path.exists():
                existing = json.loads(registration_path.read_bytes())
                require(all(existing.get(k) == v for k, v in registration.items()), 'Prior source registration differs')
            else:
                runner.save(registration_path, dict(**registration, registered_unix=time.time(),
                            registration_stage='during_generation_before_complete_grading'))
        report = dict(status='SOURCE_INTERFACE_CHECKED_NO_SCORES_READ', mode=args.mode, plan_sha256=ph,
                      formal_cases=registration['formal_case_count'],
                      source_certificates=len(registration['source_certificates']),
                      scores_read=False, model_calls=0, judge_calls=0)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
