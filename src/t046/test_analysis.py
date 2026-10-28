"""CPU-only T046 completeness, physical-cluster and attribution tests."""
from copy import deepcopy
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.t046.analysis import (
    CONTROL, TREATMENT, EVALUATOR_SHA256, analyze_data, attach_request_accounting,
    _audit_generation_wires, _audit_generation_outcomes, _audit_judge_wires, _judge_accounting,
    generation_fingerprint, write_report,
)
from src.t045.common import digest
from src.t046.common import sha, wire

PLAN = 'c' * 64
REFERENCE_PLAN = 'd' * 64


def fixture(c_scores=(0, 1, 0), c2_scores=(1, 0, 0), *, reuse=(False, False, True), pdfs=None):
    n = len(c_scores)
    public, truth, references, results, grades = [], [], [], [], []
    for i, (a, b) in enumerate(zip(c_scores, c2_scores, strict=True)):
        sid = f's{i}'
        true = dict(sample_id=sid, split='formal', group='multi' if i % 2 else 'single',
                    pdf_sha256=(pdfs or [format(j+1, '064x') for j in range(n)])[i],
                    input=dict(doc_id=f'alias-{i}.pdf', question=f'Question {i}?', answer='yes'))
        case = dict(sample_id=sid, split='formal', doc_id=true['input']['doc_id'],
                    question=true['input']['question'], pdf_sha256=true['pdf_sha256'],
                    seed=42, input_sha256=digest(true['input']),
                    target_payload_sha256=digest(['payload', i]),
                    reference_payload_sha256=digest(['payload' if reuse[i] else 'old_payload', i]),
                    selected_reader_pages=[1, 2] if reuse[i] else [2, 3], reuse_generation=reuse[i],
                    bm25_all_zero=not reuse[i], pages_changed=not reuse[i])
        original = dict(sample_id=sid, split='formal', arm=CONTROL,
                        pdf_sha256=true['pdf_sha256'], input_sha256=case['input_sha256'],
                        plan_sha256=REFERENCE_PLAN, predicted_answer='yes' if a else 'no',
                        execution_status='success', final_finish_reason='stop',
                        final_extraction=dict(answer='yes' if a else 'no', status='success'),
                        calls=1, request_ids=[f'old{i}'], prompt_tokens=100,
                        completion_tokens=10, unknown_usage_calls=0, image_exposures=2,
                        length_choices=0, model_http_seconds=2, elapsed_seconds=3,
                        pages_for_qa=[1, 2])
        def grade(result, score, ph, arm):
            return dict(sample_id=sid, arm=arm, split='formal', pdf_sha256=true['pdf_sha256'],
                        plan_sha256=ph, predicted_answer=result['predicted_answer'],
                        generation_fingerprint=generation_fingerprint(result, true),
                        unresolved_judge=False, score=score, judge_model='gpt-6-luna',
                        judge_max_tokens=512, judge_temperature=0, add_notanswerable=True,
                        evaluator_sha256=EVALUATOR_SHA256,
                        execution_failure=False)
        old_grade = grade(original, a, REFERENCE_PLAN, CONTROL)
        ref = dict(**true, generation=original, judgment=old_grade,
                   reference_payload_sha256=case['reference_payload_sha256'])
        result = deepcopy(original)
        result.update(arm=TREATMENT, plan_sha256=PLAN,
                      target_payload_sha256=case['target_payload_sha256'],
                      outcome_known=True, pages_for_qa=case['selected_reader_pages'],
                      generation_source='reference_reuse' if reuse[i] else 'new_http')
        if reuse[i]:
            result['reference_generation_sha256'] = digest(original)
        if not reuse[i]:
            result.update(predicted_answer='yes' if b else 'no',
                          final_extraction=dict(answer='yes' if b else 'no', status='success'),
                          request_ids=[f'new{i}'])
        label = grade(result, b, PLAN, TREATMENT)
        label.update(input_sha256=case['input_sha256'], target_payload_sha256=case['target_payload_sha256'],
                     result_sha256=digest(result), group=true['group'],
                     generation_source=result['generation_source'], execution_status='success',
                     judgment_source='reference_judgment_reuse' if reuse[i] else 'standing_evaluator')
        if reuse[i]:
            label.update(reference_generation_sha256=digest(original), reference_judgment_sha256=digest(old_grade))
        public.append(case); truth.append(true); references.append(ref)
        results.append(result); grades.append(label)
    plan = dict(reference_plan_sha256=REFERENCE_PLAN, model='Qwen3.5-9B', arm=TREATMENT, reference_arm=CONTROL,
                expected_new_generations=sum(not r for r in reuse), expected_reused_generations=sum(reuse))
    return plan, public, truth, references, results, grades


def analyze(data, **kwargs):
    return analyze_data(*data, plan_sha256=PLAN, splits=('formal',),
                        expected_counts={'formal': len(data[1])}, **kwargs)


def rebind(data, index):
    result, grade = data[4][index], data[5][index]
    grade.update(generation_fingerprint=generation_fingerprint(result, data[2][index]),
                 result_sha256=digest(result),
                 predicted_answer=result['predicted_answer'],
                 execution_failure=result['execution_status'] != 'success',
                 execution_status=result['execution_status'])


class CompleteDenominatorTests(unittest.TestCase):
    def test_complete_reference_and_treatment_required_and_stale_csv_removed(self):
        data = fixture()
        full = analyze(data)
        self.assertEqual(full['status'], 'complete')
        self.assertEqual(full['effects']['formal']['paired'][0]['n'], 3)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_report(directory, full)
            with (directory/'paired.csv').open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)
            data[4].pop()
            report = analyze(data)
            self.assertEqual(report['status'], 'progress_only')
            self.assertNotIn('effects', report)
            self.assertEqual(report['progress']['formal']['missing_generation_ids'], ['s2'])
            write_report(directory, report)
            with (directory/'paired.csv').open() as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])
            with (directory/'groups_paired.csv').open() as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])
            self.assertNotIn('effects', json.loads((directory/'summary.json').read_text()))

    def test_missing_unresolved_duplicate_or_stale_grade_blocks_all_effects(self):
        for kind in ('missing', 'unresolved', 'duplicate', 'stale', 'bool', 'reference_unresolved'):
            with self.subTest(kind=kind):
                data = fixture()
                if kind == 'missing':
                    data[5].pop()
                elif kind == 'unresolved':
                    data[5][-1].update(unresolved_judge=True, score=None)
                elif kind == 'duplicate':
                    data[5].append(deepcopy(data[5][-1]))
                elif kind == 'stale':
                    data[5][-1]['generation_fingerprint'] = 'stale'
                elif kind == 'bool':
                    data[5][-1]['score'] = False
                else:
                    data[3][-1]['judgment'].update(unresolved_judge=True, score=None)
                report = analyze(data)
                self.assertNotEqual(report['status'], 'complete')
                self.assertNotIn('effects', report)
                self.assertEqual(report['decision']['status'], 'withheld_incomplete_or_invalid')

    def test_default_formal_denominator_is_160(self):
        report = analyze_data(*fixture(), plan_sha256=PLAN, splits=('formal',))
        self.assertEqual(report['status'], 'invalid_progress_only')
        self.assertNotIn('effects', report)
        self.assertIn('formal case denominator 3 != expected 160', report['validation_errors'])

    def test_order_payload_input_and_source_bindings_cannot_drift(self):
        for kind in ('order', 'payload', 'input', 'source', 'pdf', 'answer'):
            with self.subTest(kind=kind):
                data = fixture()
                if kind == 'order':
                    data[2].reverse()
                elif kind == 'payload':
                    data[4][0]['target_payload_sha256'] = 'f'*64
                    rebind(data, 0)
                elif kind == 'input':
                    data[2][0]['input']['question'] = 'Other question'
                elif kind == 'source':
                    data[4][0]['generation_source'] = 'reference_reuse'
                    rebind(data, 0)
                elif kind == 'pdf':
                    data[1][0]['pdf_sha256'] = 'a'*64
                else:
                    data[4][0]['predicted_answer'] = 'other'
                    rebind(data, 0)
                self.assertEqual(analyze(data)['status'], 'invalid_progress_only')

    def test_execution_failure_counts_and_must_score_zero(self):
        data = fixture()
        row = data[4][0]
        row.update(execution_status='failed', predicted_answer='', final_extraction=None, known_execution_failure=True)
        data[5][0]['score'] = 0
        rebind(data, 0)
        report = analyze(data)
        stats = report['effects']['formal']['arms'][TREATMENT]
        self.assertEqual((stats['n'], stats['execution_failures']), (3, 1))
        data[5][0]['score'] = 1
        self.assertEqual(analyze(data)['status'], 'invalid_progress_only')


class PairingAndAttributionTests(unittest.TestCase):
    def test_c2_minus_original_c_direction_and_group_reconstruction(self):
        data = fixture(c_scores=(0, 0, 1), c2_scores=(1, 1, 0), reuse=(False, False, False))
        report = analyze(data)
        effect = report['effects']['formal']
        pair = effect['paired'][0]
        self.assertEqual(pair['direction'], f'{TREATMENT} - {CONTROL}')
        self.assertEqual((pair['b_wins'], pair['b_losses'], pair['net_correct']), (2, 1, 1))
        self.assertAlmostEqual(pair['net_percentage_points'], 100/3)
        self.assertEqual(pair['mcnemar_exact_two_sided_p'], 1)
        self.assertEqual(pair['b_greater_exact_one_sided_p'], .5)
        for key in ('n', 'b_wins', 'b_losses', 'net_correct'):
            self.assertEqual(sum(v['paired'][0][key] for v in effect['by_group'].values()), pair[key])
        self.assertFalse(report['decision']['innovation_claim'])
        self.assertFalse(report['decision']['sota_claim'])
        self.assertEqual(report['decision']['automatic_actions'], [])

    def test_aliases_of_single_physical_pdf_move_as_one_cluster(self):
        data = fixture(c_scores=(0, 0, 1), c2_scores=(1, 1, 0),
                       reuse=(False, False, False), pdfs=['a'*64]*3)
        pair = analyze(data)['effects']['formal']['paired'][0]
        self.assertEqual(pair['pdf_clusters'], 1)
        self.assertEqual(pair['bootstrap_replicates'], 20_000)
        self.assertAlmostEqual(pair['cluster_bootstrap_ci95_low_pp'], 100/3)
        self.assertAlmostEqual(pair['cluster_bootstrap_ci95_high_pp'], 100/3)

    def test_cluster_bootstrap_is_deterministic_and_question_weighted(self):
        data = fixture(c_scores=(0,)*9+(1,), c2_scores=(1,)*9+(0,),
                       reuse=(False,)*10, pdfs=['a'*64]*9+['b'*64])
        first = analyze(data)['effects']['formal']['paired'][0]
        second = analyze(data)['effects']['formal']['paired'][0]
        self.assertEqual(first, second)
        self.assertEqual(first['net_percentage_points'], 80)
        self.assertEqual((first['cluster_bootstrap_ci95_low_pp'], first['cluster_bootstrap_ci95_high_pp']), (-100, 100))

    def test_reuse_is_not_free_method_cost(self):
        report = analyze(fixture())
        cost = report['effects']['formal']['cost']
        self.assertEqual(cost['new_physical_generation']['calls'], 2)
        self.assertEqual(cost['reused_reference_attributed_generation']['calls'], 1)
        self.assertEqual(cost['full_method_attributed_generation']['calls'], 3)
        self.assertEqual(cost['new_physical_generation']['prompt_tokens'], 200)
        self.assertEqual(cost['reused_reference_attributed_generation']['prompt_tokens'], 100)
        self.assertEqual(cost['full_method_attributed_generation']['prompt_tokens'], 300)
        reused = report['effects']['formal']['by_generation_source']['reference_reuse']['paired'][0]
        self.assertEqual((reused['b_wins'], reused['b_losses']), (0, 0))


def receipt_events(data):
    """Three old physical calls, two genuinely new calls for the default cohort."""
    new, old = [], []
    for public, ref, result in zip(data[1], data[3], data[4], strict=True):
        for row, target, payload_hash in ((ref['generation'], old, public['reference_payload_sha256']),
                                          (result, new, public['target_payload_sha256'])):
            if row is result and public['reuse_generation']:
                continue
            start = dict(event='start', request_id=row['request_ids'][0], sample_id=public['sample_id'],
                         arm=row['arm'], split='formal', plan_sha256=row['plan_sha256'],
                         payload_sha256=payload_hash, n=1, image_count=2, seed=42)
            end = dict(start, event='end', outcome='received', choices_count=1,
                       finish_reasons=['stop'], status_code=200,
                       usage=dict(prompt_tokens=100, completion_tokens=10))
            target.extend([start, end])
    return new, old


class ReceiptAuditTests(unittest.TestCase):
    def test_cost_receipts_separate_actual_49_style_subset_from_full_method(self):
        data = fixture()
        report = analyze(data)
        new, old = receipt_events(data)
        attach_request_accounting(report, data[1], data[2], data[3], data[4], new, old, REFERENCE_PLAN)
        self.assertEqual(report['status'], 'complete')
        cost = report['request_accounting']['by_split']['formal']
        actual = cost['genuinely_new_physical_generation']
        reused = cost['reused_reference_attributed_generation']
        full = cost['full_c2_method_attributed_generation']
        self.assertEqual((actual['physical_http_calls'], reused['physical_http_calls'], full['physical_http_calls']), (2, 1, 3))
        self.assertEqual((actual['generated_candidates'], reused['generated_candidates'], full['generated_candidates']), (2, 1, 3))
        self.assertEqual((actual['image_blocks_sent'], reused['image_blocks_sent'], full['image_blocks_sent']), (4, 2, 6))
        self.assertEqual(full['prompt_tokens'], 300)

    def test_wrong_reference_payload_or_new_receipt_cost_withholds_effects(self):
        for kind in ('old_payload', 'new_usage', 'missing_response', 'retry'):
            with self.subTest(kind=kind):
                data = fixture()
                report = analyze(data)
                new, old = receipt_events(data)
                if kind == 'old_payload':
                    old[0]['payload_sha256'] = 'f'*64
                elif kind == 'new_usage':
                    new[1]['usage']['prompt_tokens'] = 999
                elif kind == 'missing_response':
                    new.pop()
                else:
                    extra = deepcopy(new[:2])
                    for row in extra:
                        row['request_id'] = 'extra-retry'
                    new.extend(extra)
                attach_request_accounting(report, data[1], data[2], data[3], data[4], new, old, REFERENCE_PLAN)
                self.assertNotEqual(report['status'], 'complete')
                self.assertNotIn('effects', report)

    def test_generation_raw_response_usage_is_not_trusted_from_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = dict(model='synthetic', messages=[])
            response = dict(choices=[dict(finish_reason='stop')], usage=dict(prompt_tokens=20, completion_tokens=3))
            event = dict(event='end', request_id='synthetic-call', split='formal', outcome='received',
                         request=wire(root/'request.json.gz', request), response=wire(root/'response.json.gz', response),
                         payload_sha256=digest(request), choices_count=1, finish_reasons=['stop'], usage=response['usage'])
            self.assertEqual(_audit_generation_wires([event], ('formal',)), [])
            event['usage'] = dict(prompt_tokens=2, completion_tokens=3)
            self.assertTrue(_audit_generation_wires([event], ('formal',)))

    def test_judge_integer_ids_and_transport_retry_have_honest_cost(self):
        fp = 'f'*64
        label = f'grade:{TREATMENT}:synthetic:{fp}'
        start = dict(event='start', request_id=1, label=label, attempt=1, plan_sha256=PLAN)
        failed = dict(start, event='end', outcome='transport_error', error_type='APITimeoutError', usage=None)
        retry = dict(start, request_id=2, attempt=2)
        success = dict(retry, event='end', outcome='received', valid_response=True,
                       usage=dict(prompt_tokens=40, completion_tokens=5))
        grade = dict(sample_id='synthetic', split='formal', generation_fingerprint=fp,
                     judgment_source='standing_evaluator', judge_request_ids=[1, 2], new_judge_physical_requests=2)
        cost = _judge_accounting([start, failed, retry, success], [grade], PLAN, ('formal',))
        self.assertEqual(cost['validation_errors'], [])
        self.assertEqual(cost['physical_http_calls'], 2)
        self.assertIsNone(cost['prompt_tokens'])
        self.assertEqual(cost['prompt_tokens_recorded_subtotal'], 40)
        self.assertEqual(cost['unknown_usage_calls'], 1)
        failed['error_type'] = 'HTTPError'
        self.assertTrue(_judge_accounting([start, failed, retry, success], [grade], PLAN, ('formal',))['validation_errors'])

    def test_new_prediction_cannot_diverge_from_http_response(self):
        from src.t046.runner import known_result
        body = dict(choices=[dict(finish_reason='stop', message=dict(content='<answer>5</answer>'))])
        with tempfile.TemporaryDirectory() as directory:
            spec = wire(Path(directory)/'response.json.gz', body)
            event = dict(event='end', request_id='new-call', outcome='received', response=spec, status_code=200)
            result = dict(known_result(body, 200, [1]), sample_id='synthetic', split='formal',
                          generation_source='new_http', request_ids=['new-call'])
            self.assertEqual(result['predicted_answer'], '5')
            self.assertEqual(_audit_generation_outcomes([event], [result], ('formal',)), [])
            result['predicted_answer'] = 'fabricated'
            self.assertTrue(_audit_generation_outcomes([event], [result], ('formal',)))

    def test_stored_judge_response_is_bound_by_real_evaluator_replay(self):
        from src.t046.grade import evaluate, objectify
        truth = dict(sample_id='synthetic', split='formal', pdf_sha256='a'*64,
                     input=dict(doc_id='fictional.pdf', question='Fictional value?', answer='5', evidence_pages=[1]))
        body = dict(choices=[dict(finish_reason='stop', message=dict(content='{"binary_correctness":1}'))],
                    usage=dict(prompt_tokens=40, completion_tokens=5))
        class Capture:
            def create(self, **payload):
                self.payload = payload
                return objectify(body)
        capture = Capture()
        with redirect_stdout(io.StringIO()):
            raw = evaluate(truth, '5', capture)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = root/'response.bin'
            response.write_text(json.dumps(body))
            start = dict(event='start', request_id=1, request=wire(root/'request.json.gz', capture.payload),
                         payload_sha256=digest(capture.payload))
            end = dict(event='end', request_id=1, status_code=200,
                       response=dict(path=str(response), sha256=sha(response)), usage=body['usage'], finish_reason='stop')
            grade = dict(sample_id='synthetic', split='formal', judgment_source='standing_evaluator',
                         judge_request_ids=[1], raw_judgment=raw, score=1)
            result = dict(sample_id='synthetic', predicted_answer='5')
            args = ([start, end], [grade], [result], {'synthetic': truth}, ('formal',))
            self.assertEqual(_audit_judge_wires(*args), [])
            result['predicted_answer'] = 'different'
            self.assertTrue(_audit_judge_wires(*args))

    def test_reuse_cannot_change_outcome_score_or_attributed_usage(self):
        for field in ('prompt_tokens', 'calls', 'model_http_seconds', 'request_ids', 'score'):
            with self.subTest(field=field):
                data = fixture()
                if field == 'score':
                    data[5][2]['score'] = 1
                else:
                    data[4][2][field] = [] if field == 'request_ids' else 0
                    rebind(data, 2)
                report = analyze(data)
                self.assertEqual(report['status'], 'invalid_progress_only')
                self.assertNotIn('effects', report)

    def test_unknown_usage_is_null_with_known_subtotal(self):
        data = fixture()
        data[4][0].update(unknown_usage_calls=1, prompt_tokens=0)
        rebind(data, 0)
        cost = analyze(data)['effects']['formal']['cost']
        self.assertIsNone(cost['full_method_attributed_generation']['prompt_tokens'])
        self.assertEqual(cost['full_method_attributed_generation']['prompt_tokens_recorded_subtotal'], 200)
        self.assertEqual(cost['reused_reference_attributed_generation']['prompt_tokens'], 100)


if __name__ == '__main__':
    unittest.main()
