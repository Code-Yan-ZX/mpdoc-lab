"""Decision-rule and missing-label tests on synthetic data only."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from src.t035.analysis import (ARMS, build_analysis, historical_score, intervention_diagnosis,
                               oracle_gate, paired_contrast, source_mechanism_gates,
                               usage_summary, validate_scores)
from src.t035.grade import BudgetJournal, fingerprint, journal_entries
from src.t024.grade import EVALUATOR_SHA256, JUDGE
from src.t035.runner import digest


GATE = dict(n=32, historical_wrong_n=16, historical_correct_n=16, min_intervention_rescues=4,
            min_rescue_pdf_clusters=3, max_historical_correct_losses=1,
            max_paired_control_losses=1, min_paired_net_exclusive=0)


def cohort():
    return [dict(sample_id=str(index), pdf_sha256=f'{index:064x}', historical_score=int(index >= 16),
                 input=dict(doc_id=str(index), question='synthetic'),
                 analysis_input=dict(doc_id=str(index), question='synthetic', answer='synthetic', evidence_pages=[]),
                 pages_for_qa=[1, 2], diagnostic_scope='same_available_pages', representation='table') for index in range(32)]


def labels(cases):
    return {(case['sample_id'], arm): dict(score=case['historical_score']) for case in cases for arm in ARMS}


def outputs(cases):
    return {(case['sample_id'], arm): dict(sample_id=case['sample_id'], arm=arm, predicted_answer='synthetic',
                                         execution_status='success', plan_sha256='plan')
            for case in cases for arm in ARMS}


class DecisionTests(unittest.TestCase):
    def test_rescue_requires_concurrent_control_still_wrong(self):
        cases, scores = cohort(), labels(cohort())
        scores['0', 'A']['score'] = scores['0', 'B']['score'] = 1
        scores['1', 'B']['score'] = 1
        diagnosis = intervention_diagnosis(cases, scores, 'B')
        self.assertEqual(diagnosis['historical_wrong_correct'], 2)
        self.assertEqual(diagnosis['rescue_ids'], ['1'])

    def test_pdf_count_is_physical_identity(self):
        cases, scores = cohort(), labels(cohort())
        for index in range(4):
            cases[index]['pdf_sha256'] = 'a' * 64
            scores[str(index), 'B']['score'] = 1
        diagnosis = intervention_diagnosis(cases, scores, 'B')
        contrast = paired_contrast(cases, outputs(cases), scores, 'B', repetitions=100)
        result = oracle_gate(diagnosis, contrast, GATE)
        self.assertEqual(diagnosis['concurrent_A_intervention_rescues'], 4)
        self.assertFalse(result['training_eligible'])
        self.assertFalse(result['gate_checks']['min_rescue_pdf_clusters'])

    def test_historical_loss_and_paired_loss_are_distinct(self):
        cases, scores = cohort(), labels(cohort())
        for index in range(4):
            scores[str(index), 'B']['score'] = 1
        for index in (16, 17):
            scores[str(index), 'A']['score'] = scores[str(index), 'B']['score'] = 0
        diagnosis = intervention_diagnosis(cases, scores, 'B')
        result = oracle_gate(diagnosis, paired_contrast(cases, outputs(cases), scores, 'B', repetitions=100), GATE)
        self.assertEqual(diagnosis['historical_correct_losses'], 2)
        self.assertEqual(diagnosis['historical_correct_paired_A_losses'], 0)
        self.assertFalse(result['training_eligible'])

    def test_oracles_have_independent_gate_results(self):
        cases, scores = cohort(), labels(cohort())
        for index in range(4):
            scores[str(index), 'C']['score'] = 1
        plan = dict(cases=cases, registered_gates=GATE)
        report = build_analysis(plan, 'plan', outputs(cases), scores, dict(all_budgets_respected=True))
        self.assertFalse(report['oracle_gate_results']['B']['training_eligible'])
        self.assertTrue(report['oracle_gate_results']['C']['numerical_gate_passed'])
        self.assertIsNone(report['oracle_gate_results']['C']['training_eligible'])
        self.assertIsNone(report['any_oracle_training_eligible'])
        self.assertEqual(report['decision'], 'source_review_required_before_training')
        self.assertEqual(report['primary_contrast'], 'B-A')
        self.assertNotIn('best_oracle', report)

    def test_nonpositive_net_stops_even_with_four_rescues(self):
        cases, scores = cohort(), labels(cohort())
        for index in range(4):
            scores[str(index), 'B']['score'] = 1
        for index in range(4, 8):
            scores[str(index), 'A']['score'] = 1
        diagnosis = intervention_diagnosis(cases, scores, 'B')
        contrast = paired_contrast(cases, outputs(cases), scores, 'B', repetitions=100)
        self.assertEqual(contrast['net_correct'], 0)
        self.assertFalse(oracle_gate(diagnosis, contrast, GATE)['training_eligible'])

    def test_unknown_usage_not_zero(self):
        result = usage_summary([dict(prompt_tokens=10, completion_tokens=2, total_tokens=12), None])
        self.assertIsNone(result['token_sums'])
        self.assertEqual(result['unknown_usage_requests'], 1)
        self.assertEqual(result['known_token_sums_lower_bound']['total_tokens'], 12)

    def test_cluster_bootstrap_is_reproducible(self):
        cases, scores = cohort(), labels(cohort())
        for index in (0, 1, 2):
            scores[str(index), 'D']['score'] = 1
        scores['16', 'D']['score'] = 0
        first = paired_contrast(cases, outputs(cases), scores, 'D', repetitions=1000)
        second = paired_contrast(cases, outputs(cases), scores, 'D', repetitions=1000)
        self.assertEqual(first, second)
        self.assertEqual(first['net_correct'], 2)
        self.assertEqual(first['physical_pdf_clusters'], 32)

    def test_historical_score_bool_rejected(self):
        with self.assertRaises(ValueError):
            historical_score(dict(historical_score=True))


class SourceMechanismTests(unittest.TestCase):
    def setUp(self):
        self.cases = cohort()
        self.scores = labels(self.cases)
        self.results = outputs(self.cases)
        for index in range(4):
            self.scores[str(index), 'C']['score'] = 1
        self.plan = dict(cases=self.cases, registered_gates=GATE)
        self.review = dict(plan_sha256='plan', reviews=[dict(sample_id=str(index), arm='C',
            source_images_reviewed=True, verified_reading_repair=True, solely_format_change=False,
            answer_leakage=False, same_question_scope=True, evidence_note='Synthetic literal cell was read correctly.',
            reviewed_pages=[1]) for index in range(4)])

    def test_four_clean_source_repairs_complete_both_gates(self):
        report = build_analysis(self.plan, 'plan', self.results, self.scores,
                                dict(all_budgets_respected=True), self.review)
        self.assertTrue(report['oracle_gate_results']['C']['training_eligible'])
        self.assertTrue(report['source_mechanism_review']['oracle_arms']['C']['source_mechanism_gate_passed'])
        self.assertEqual(report['decision'], 'eligible_to_consider_independent_training_study')

    def test_three_verified_repairs_cannot_pass_source_gate(self):
        self.review['reviews'] = self.review['reviews'][:3]
        report = build_analysis(self.plan, 'plan', self.results, self.scores,
                                dict(all_budgets_respected=True), self.review)
        self.assertTrue(report['oracle_gate_results']['C']['numerical_gate_passed'])
        self.assertFalse(report['oracle_gate_results']['C']['source_mechanism_gate_passed'])
        self.assertFalse(report['any_oracle_training_eligible'])
        self.assertEqual(report['decision'], 'stop_this_direction_change_direction')

    def test_format_or_leak_or_changed_scope_cannot_be_verified(self):
        for field, value in [('solely_format_change', True), ('answer_leakage', True), ('same_question_scope', False)]:
            with self.subTest(field=field):
                entry = self.review['reviews'][0]
                original = entry[field]
                entry[field] = value
                with self.assertRaises(ValueError):
                    source_mechanism_gates(self.plan, 'plan', self.results, self.scores, self.review)
                entry[field] = original

    def test_source_page_must_have_been_in_original_qa(self):
        self.review['reviews'][0]['reviewed_pages'] = [99]
        with self.assertRaises(ValueError):
            source_mechanism_gates(self.plan, 'plan', self.results, self.scores, self.review)

    def test_current_control_recovery_is_not_verified_intervention(self):
        self.scores['0', 'A']['score'] = 1
        with self.assertRaises(ValueError):
            source_mechanism_gates(self.plan, 'plan', self.results, self.scores, self.review)

    def test_numeric_failure_stops_when_source_review_is_pending(self):
        self.scores = labels(self.cases)
        report = build_analysis(self.plan, 'plan', self.results, self.scores, dict(all_budgets_respected=True))
        self.assertFalse(report['any_oracle_numerical_gate_passed'])
        self.assertFalse(report['any_oracle_training_eligible'])
        self.assertEqual(report['decision'], 'stop_this_direction_change_direction')


class CompletePlanTests(unittest.TestCase):
    def setUp(self):
        self.cases = cohort()
        self.plan = dict(cases=self.cases, arms=list(ARMS))
        self.results = outputs(self.cases)
        self.score_rows = []
        for (sid, arm), result in self.results.items():
            result['execution_status'] = 'failed'
            self.score_rows.append(dict(sample_id=sid, arm=arm, plan_sha256='plan',
                generation_fingerprint=fingerprint(result, self.cases[int(sid)]),
                evaluator_sha256=EVALUATOR_SHA256, unresolved_judge=False, score=0,
                predicted_answer='synthetic', execution_failure=True, raw_result=None))

    def write_rows(self, path, values):
        path.write_text(''.join(json.dumps(value) + '\n' for value in values))

    def test_all_128_failure_zero_overlays_are_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scores.jsonl'
            self.write_rows(path, self.score_rows)
            self.assertEqual(len(validate_scores(self.plan, 'plan', self.results, path)), 128)

    def test_missing_score_prevents_any_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scores.jsonl'
            self.write_rows(path, self.score_rows[:-1])
            with self.assertRaises(RuntimeError):
                validate_scores(self.plan, 'plan', self.results, path)

    def test_unresolved_null_is_not_a_failure_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scores.jsonl'
            self.score_rows[0].update(unresolved_judge=True, score=None)
            self.write_rows(path, self.score_rows)
            with self.assertRaises(RuntimeError):
                validate_scores(self.plan, 'plan', self.results, path)

    def test_duplicate_labels_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scores.jsonl'
            self.write_rows(path, self.score_rows + self.score_rows[:1])
            with self.assertRaises(ValueError):
                validate_scores(self.plan, 'plan', self.results, path)

    def test_unknown_physical_request_blocks_reissue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'judge.jsonl'
            payload = dict(model=JUDGE['model'], temperature=0, max_tokens=512, messages=[])
            self.write_rows(path, [dict(event='request_start', request_id=1, label='test', payload=payload,
                                        payload_sha256=digest(payload), sdk_max_retries=0)])
            with self.assertRaises(RuntimeError):
                journal_entries(path)

    def test_failed_physical_request_blocks_reissue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'judge.jsonl'
            payload = dict(model=JUDGE['model'], temperature=0, max_tokens=512, messages=[])
            self.write_rows(path, [dict(event='request_start', request_id=1, label='test', payload=payload,
                                        payload_sha256=digest(payload), sdk_max_retries=0),
                                  dict(event='request_end', request_id=1, label='test', success=False)])
            with self.assertRaises(RuntimeError):
                journal_entries(path)

    def test_expired_deadline_reserves_no_request_or_client_call(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'judge.jsonl'
            client = Mock()
            journal = BudgetJournal(path, 128, threading.Event(), time.time() - 1)
            with self.assertRaisesRegex(RuntimeError, 'deadline reached'):
                journal.request(client, 'must-not-dispatch', dict(model=JUDGE['model'], temperature=0, max_tokens=512))
            self.assertFalse(path.exists())
            self.assertEqual(journal.count, 0)
            self.assertEqual(client.mock_calls, [])

    def test_remaining_deadline_bounds_transport_without_changing_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'judge.jsonl'
            client = Mock()
            response = Mock()
            response.model_dump.return_value = dict(usage=dict(total_tokens=1))
            client.with_options.return_value.chat.completions.create.return_value = response
            payload = dict(model=JUDGE['model'], temperature=0, max_tokens=512, messages=[])
            deadline = time.time() + 30
            journal = BudgetJournal(path, 128, threading.Event(), deadline)
            journal.request(client, 'synthetic-dispatch', payload)
            options = client.with_options.call_args.kwargs
            self.assertGreater(options['timeout'], 0)
            self.assertLessEqual(options['timeout'], 30)
            self.assertEqual(options['max_retries'], 0)
            client.with_options.return_value.chat.completions.create.assert_called_once_with(**payload)
            starts, _ = journal_entries(path)
            self.assertEqual(starts[1]['payload'], payload)
            self.assertEqual(starts[1]['deadline_unix'], deadline)


if __name__ == '__main__':
    unittest.main()
