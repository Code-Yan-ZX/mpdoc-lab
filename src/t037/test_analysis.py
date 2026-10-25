"""Synthetic complete-plan grading and stop/go invariants; never call a model."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from .analysis import (REGISTERED_GATES, build_analysis, costs, mechanism_queue, paired_contrast,
                       paired_csv, source_mechanism_gate, usage_summary, validate_scores)
from .grade import (BudgetJournal, EVALUATOR_SHA256, JUDGE, fingerprint,
                    journal_entries, load_evaluation_cases, require_complete_generation,
                    study_judge_count)


PLAN_HASH = 'a'*64


def synthetic(d_wins=4, c_wins=0):
    cases, results, scores, evaluation = [], {}, {}, {}
    for index in range(48):
        sid = f'case-{index:02d}'
        case = dict(sample_id=sid, pdf_sha256=f'{index+1:064x}', split='confirm',
                    stratum='single' if index < 24 else 'multi',
                    question_type='lookup' if index % 2 else 'aggregate', task_tag='text',
                    input=dict(doc_id=f'doc-{index}', question='PRIVATE_QUESTION_CANARY'),
                    pages=[dict(page=p, image=dict(sha256=f'image-{sid}-{p}')) for p in (1, 2)],
                    candidate_pages=[1, 2])
        cases.append(case)
        sample = dict(case['input'], answer='PRIVATE_GT_CANARY', evidence_pages=[2])
        evaluation[sid] = dict(case, analysis_input=sample)
        for arm in ('A', 'B', 'C', 'D'):
            score = int(index < d_wins and arm == 'D' or d_wins <= index < d_wins+c_wins and arm == 'C')
            prediction = 'correct reply' if score else 'incorrect reply'
            result = dict(sample_id=sid, arm=arm, input=case['input'], pdf_sha256=case['pdf_sha256'],
                          execution_status='success', predicted_answer=prediction,
                          pages_for_qa=[2] if arm == 'D' else [1], plan_sha256=PLAN_HASH,
                          request_id=f'{sid}-{arm}')
            results[sid, arm] = result
            raw = dict(doc_id=sample['doc_id'], question=sample['question'],
                       ground_truth=sample['answer'], evidence_pages=sample['evidence_pages'],
                       predicted_answer=prediction, score=score, error=None,
                       explanation=json.dumps(dict(binary_correctness=score)))
            scores[sid, arm] = dict(sample_id=sid, arm=arm, plan_sha256=PLAN_HASH,
                generation_fingerprint=fingerprint(result, evaluation[sid]), predicted_answer=prediction,
                execution_status='success', execution_failure=False, unresolved_judge=False,
                evaluator_sha256=EVALUATOR_SHA256, judge_model=JUDGE['model'],
                judge_max_tokens=512, judge_temperature=0, add_notanswerable=True,
                judge_truncated=False, score=score, raw_judge_score=score, raw_result=raw)
    plan = dict(arms=['A', 'B', 'C', 'D'], cases=cases, registered_gates=REGISTERED_GATES,
                config=dict(page_budget=8))
    return plan, results, scores, evaluation


def reviews(plan, results, scores):
    queue = mechanism_queue(plan, PLAN_HASH, results, scores)
    items = []
    for target in queue['review_targets']:
        winner = target['d_score'] > target['c_score']
        items.append(dict(sample_id=target['sample_id'], source_images_reviewed=True,
            reviewed_pages=[1, 2], reviewed_image_sha256={str(p): f'image-{target["sample_id"]}-{p}' for p in (1, 2)},
            new_evidence_pages=[2] if winner else [], new_necessary_source_fact=winner,
            d_used_fact_correctly=winner, same_question_scope=True,
            solely_format_change=False, summary_answer_leakage=False, refusal_change_only=False,
            question_or_annotation_conflict=False, judge_contract_change=False,
            verified_new_evidence_repair=winner, evidence_note='PRIVATE_SOURCE_FACT_CANARY newly necessary fact.'))
    return dict(plan_sha256=PLAN_HASH, reviews=items)


def jsonl(path, values):
    Path(path).write_text(''.join(json.dumps(row)+'\n' for row in values))


class CompleteOutcomeTest(unittest.TestCase):
    def test_missing_outcome_and_interface_plan_cannot_be_graded(self):
        plan, results, _, _ = synthetic()
        self.assertEqual(len(require_complete_generation(plan, results)), 192)
        results.pop(('case-47', 'D'))
        with self.assertRaisesRegex(RuntimeError, '192'):
            require_complete_generation(plan, results)
        plan, results, _, _ = synthetic()
        plan['cases'][0]['split'] = 'interface'
        with self.assertRaises(RuntimeError):
            require_complete_generation(plan, results)

    def test_all_valid_standing_evidence_required_and_unknown_is_not_zero(self):
        plan, results, scores, evaluation = synthetic()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'scores.jsonl'
            jsonl(path, scores.values())
            self.assertEqual(len(validate_scores(plan, PLAN_HASH, results, path, evaluation)), 192)
            jsonl(path, list(scores.values())[:-1])
            with self.assertRaisesRegex(RuntimeError, 'All192'):
                validate_scores(plan, PLAN_HASH, results, path, evaluation)
            unknown = copy.deepcopy(scores)
            unknown['case-00', 'C'].update(unresolved_judge=True, score=None)
            jsonl(path, unknown.values())
            with self.assertRaisesRegex(RuntimeError, 'unknown'):
                validate_scores(plan, PLAN_HASH, results, path, evaluation)

    def test_failed_generation_zero_distinct_from_unknown_judge(self):
        plan, results, scores, evaluation = synthetic()
        key = ('case-00', 'C')
        results[key].update(execution_status='failed', predicted_answer='')
        scores[key].update(execution_failure=True, execution_status='failed', raw_result=None,
                           score=0, predicted_answer='', generation_fingerprint=fingerprint(results[key], evaluation[key[0]]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'scores.jsonl'
            jsonl(path, scores.values())
            validated = validate_scores(plan, PLAN_HASH, results, path, evaluation)
            self.assertEqual(validated[key]['score'], 0)
            scores[key]['execution_failure'] = False
            jsonl(path, scores.values())
            with self.assertRaisesRegex(ValueError, 'Raw'):
                validate_scores(plan, PLAN_HASH, results, path, evaluation)

    def test_labels_match_public_and_physical_identity_and_official_one_based_pages(self):
        plan, _, _, evaluation = synthetic()
        labels = [dict(sample_id=sid, split='confirm', pdf_sha256=case['pdf_sha256'],
                       answer=case['analysis_input']['answer'], evidence_pages_1based=[2],
                       input=case['analysis_input']) for sid, case in evaluation.items()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'labels.jsonl'
            jsonl(path, labels)
            joined = load_evaluation_cases(plan, path)
            self.assertEqual(joined['case-00']['analysis_input']['evidence_pages'], [2])
            for answer in (7, 2.5, ['alpha', 'beta']):
                typed = copy.deepcopy(labels)
                typed[0]['answer'] = typed[0]['input']['answer'] = answer
                jsonl(path, typed)
                self.assertEqual(load_evaluation_cases(plan, path)['case-00']['analysis_input']['answer'], answer)
            for field, value in (('pdf_sha256', 'wrong'), ('split', 'interface')):
                changed = copy.deepcopy(labels); changed[0][field] = value
                jsonl(path, changed)
                with self.assertRaisesRegex(ValueError, 'identity'):
                    load_evaluation_cases(plan, path)
            changed = copy.deepcopy(labels); changed[0]['input']['evidence_pages'] = [3]
            jsonl(path, changed)
            with self.assertRaisesRegex(ValueError, 'aliases'):
                load_evaluation_cases(plan, path)


class GateAndMechanismTest(unittest.TestCase):
    def test_numerical_gate_never_auto_certifies_from_page_coverage(self):
        plan, results, scores, _ = synthetic()
        report = build_analysis(plan, PLAN_HASH, results, scores, {'all_checks_passed': True}, repetitions=100)
        self.assertTrue(report['numerical_gate_passed'])
        self.assertIsNone(report['continuation_gate_passed'])
        self.assertEqual(report['source_mechanism_review']['certified_repairs'], 0)
        self.assertEqual(report['decision'], 'source_review_required')
        self.assertFalse(report['training_authorized'])
        self.assertFalse(report['sota_evidence'])

    def test_independent_confirmation_gate_requires_four_certified_repairs(self):
        plan, results, scores, _ = synthetic()
        review = reviews(plan, results, scores)
        report = build_analysis(plan, PLAN_HASH, results, scores, {'all_checks_passed': True}, review, repetitions=100)
        self.assertTrue(report['continuation_gate_passed'])
        self.assertEqual(report['decision'], 'eligible_for_larger_independent_confirmation')
        self.assertEqual(report['source_mechanism_review']['certified_pdf_clusters'], 4)
        self.assertNotIn('PRIVATE_SOURCE_FACT_CANARY', json.dumps(report))
        for entry in review['reviews']:
            entry['verified_new_evidence_repair'] = False
        report = build_analysis(plan, PLAN_HASH, results, scores, {'all_checks_passed': True}, review, repetitions=100)
        self.assertFalse(report['continuation_gate_passed'])
        self.assertEqual(report['decision'], 'stop_this_recipe')

    def test_c_correct_losses_still_stop_net_gain_of_four(self):
        plan, results, scores, _ = synthetic(d_wins=6, c_wins=2)
        report = build_analysis(plan, PLAN_HASH, results, scores, {'all_checks_passed': True}, repetitions=100)
        self.assertEqual(report['aggregate']['contrasts']['D-C']['net_correct'], 4)
        self.assertEqual(report['aggregate']['contrasts']['D-C']['losses'], 2)
        self.assertFalse(report['numerical_gate_passed'])
        self.assertFalse(report['continuation_gate_passed'])

    def test_budget_or_shared_input_failure_blocks_numerical_gate(self):
        plan, results, scores, _ = synthetic()
        report = build_analysis(plan, PLAN_HASH, results, scores, {'all_checks_passed': False}, repetitions=100)
        self.assertFalse(report['numerical_gate_passed'])
        self.assertFalse(report['continuation_gate_passed'])

    def test_changed_registered_threshold_is_not_a_new_posthoc_gate(self):
        plan, results, scores, _ = synthetic()
        plan['registered_gates'] = dict(REGISTERED_GATES, min_d_minus_c_net=3)
        with self.assertRaisesRegex(ValueError, 'continuation rule'):
            build_analysis(plan, PLAN_HASH, results, scores, {'all_checks_passed': True}, repetitions=100)

    def test_all_divergences_include_same_score_answer_changes_and_losses(self):
        plan, results, scores, _ = synthetic(d_wins=4, c_wins=1)
        results['case-05', 'D']['predicted_answer'] = 'different wrong answer'
        queue = mechanism_queue(plan, PLAN_HASH, results, scores)
        self.assertEqual([item['sample_id'] for item in queue['review_targets']],
                         [f'case-{i:02d}' for i in range(6)])
        review = reviews(plan, results, scores)
        review['reviews'].pop()
        gate = source_mechanism_gate(plan, PLAN_HASH, results, scores, review)
        self.assertFalse(gate['review_complete'])
        self.assertIsNone(gate['source_gate_passed'])

    def test_terminal_recovery_or_existing_page_cannot_be_source_repair(self):
        plan, results, scores, _ = synthetic()
        review = reviews(plan, results, scores)
        results['case-00', 'C']['execution_status'] = 'failed'
        with self.assertRaisesRegex(ValueError, 'normal C final'):
            source_mechanism_gate(plan, PLAN_HASH, results, scores, review)
        results['case-00', 'C']['execution_status'] = 'success'
        results['case-00', 'D']['pages_for_qa'] = [1]
        with self.assertRaisesRegex(ValueError, 'unavailable to C'):
            source_mechanism_gate(plan, PLAN_HASH, results, scores, review)

    def test_source_image_identity_and_exclusion_flags_are_required(self):
        plan, results, scores, _ = synthetic()
        for field in ('solely_format_change', 'summary_answer_leakage', 'refusal_change_only',
                      'question_or_annotation_conflict', 'judge_contract_change'):
            review = reviews(plan, results, scores)
            review['reviews'][0][field] = True
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'clean'):
                source_mechanism_gate(plan, PLAN_HASH, results, scores, review)
        review = reviews(plan, results, scores)
        review['reviews'][0]['reviewed_image_sha256']['2'] = 'wrong source image'
        with self.assertRaisesRegex(ValueError, 'image identities'):
            source_mechanism_gate(plan, PLAN_HASH, results, scores, review)


class PairedAndCostTest(unittest.TestCase):
    def test_cost_ledgers_use_frozen_producer_root_and_missing_is_unknown(self):
        plan, results, _, _ = synthetic()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            producer, run, destination = base/'producer', base/'formal', base/'alternate-output'
            for path in (producer, run, destination):
                path.mkdir()
            plan['config'].update(study_output_dir=str(producer), deadline_unix=time.time()+100)
            # A misleading receipt in --output must never be used as a producer.
            jsonl(destination/'prep_gpu_sessions.jsonl', [])
            (destination/'source_index.json').write_text('{"seconds":999}')
            with patch('src.t037.analysis.checked_journal', return_value=({}, {})), \
                 patch('src.t037.analysis.study_request_count', return_value=0), \
                 patch('src.t037.analysis.integrity_checks', return_value={}):
                summary = costs(plan, PLAN_HASH, run, destination, results, study_root=base)
            self.assertEqual(summary['producer_ledger_root'], str(producer))
            self.assertIsNone(summary['offline_encoder_gpu_seconds'])
            self.assertIsNone(summary['owned_service_gpu_seconds'])
            self.assertIsNone(summary['offline_summary_requests'])
            self.assertIsNone(summary['offline_source_parsing_seconds'])
            self.assertFalse(summary['checks']['required_producer_ledgers_present'])
            self.assertFalse(summary['checks']['synthetic_scorer_probe_passed'])
            self.assertIsNone(summary['offline_scorer_probe_requests'])
            self.assertIsNone(summary['study_physical_qwen_requests'])
            self.assertFalse(summary['all_checks_passed'])

    def test_paired_bootstrap_and_wins_losses_are_reproducible(self):
        plan, results, scores, _ = synthetic(d_wins=4, c_wins=1)
        before = paired_contrast(plan['cases'], results, scores, 'D', 'C', repetitions=200)
        after = paired_contrast(plan['cases'], results, scores, 'D', 'C', repetitions=200)
        self.assertEqual(before, after)
        self.assertEqual((before['wins'], before['losses'], before['net_correct']), (4, 1, 3))
        self.assertEqual(before['accuracy_difference'], 3/48)
        self.assertLessEqual(before['paired_bootstrap_ci95'][0], before['paired_bootstrap_ci95'][1])

    def test_unknown_usage_is_not_zero_and_public_csv_excludes_dataset_content(self):
        usage = usage_summary([dict(prompt_tokens=5, completion_tokens=2, total_tokens=7), None])
        self.assertIsNone(usage['token_sums'])
        self.assertEqual(usage['unknown_usage_requests'], 1)
        self.assertEqual(usage['known_token_sums_lower_bound']['total_tokens'], 7)
        plan, results, scores, _ = synthetic()
        text = paired_csv(plan, results, scores)
        self.assertNotIn('PRIVATE', text)
        self.assertNotIn('correct reply', text)
        self.assertEqual(len(text.splitlines()), 49)


class PhysicalJudgeJournalTest(unittest.TestCase):
    def test_unknown_or_failed_request_cannot_be_automatically_resent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'judge_requests.jsonl'
            start = dict(event='request_start', request_id=1, label='case-unique',
                         payload=dict(model='gpt-6-luna', max_tokens=512, temperature=0),
                         sdk_max_retries=0)
            from .grade import digest
            start['payload_sha256'] = digest(start['payload'])
            jsonl(path, [start])
            with self.assertRaisesRegex(RuntimeError, 'Unknown'):
                journal_entries(path)
            jsonl(path, [start, dict(event='request_end', request_id=1, label='case-unique', success=False)])
            with self.assertRaisesRegex(RuntimeError, 'transport failed'):
                journal_entries(path)

    def test_deadline_and_cap_reserve_no_new_physical_request(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'judge_requests.jsonl'
            client = Mock()
            journal = BudgetJournal(path, 192, threading.Event(), time.time()-1)
            with self.assertRaisesRegex(RuntimeError, 'deadline'):
                journal.request(client, 'expired', dict(model='gpt-6-luna', max_tokens=512, temperature=0))
            self.assertEqual(journal.count, 0)
            self.assertFalse(path.exists())
            self.assertFalse(client.mock_calls)
            journal = BudgetJournal(path, 0, threading.Event(), time.time()+100)
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                journal.request(client, 'cap', dict(model='gpt-6-luna', max_tokens=512, temperature=0))
            self.assertFalse(client.mock_calls)

    def test_study_count_deduplicates_overlapping_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            client = Mock()
            response = Mock()
            response.model_dump.return_value = dict(usage=dict(total_tokens=1))
            client.with_options.return_value.chat.completions.create.return_value = response
            for name in ('interface', 'confirm'):
                journal = BudgetJournal(base/name/'judge_requests.jsonl', 192, threading.Event(), time.time()+60)
                journal.request(client, name, dict(model='gpt-6-luna', max_tokens=512, temperature=0))
            self.assertEqual(study_judge_count(base, (base/'confirm',)), 2)


if __name__ == '__main__':
    unittest.main()
