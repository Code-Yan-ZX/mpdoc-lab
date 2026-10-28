"""CPU-only adversarial identity, replay, and budget tests; no real clients."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.t046 import grade as g


def fixture(*, prediction='5', source='reference_reuse', status='success'):
    inp = dict(doc_id='synthetic.pdf', question='What is the fictional value?', answer='5',
               evidence_pages=[1], evidence_sources=['table'], answer_format='number')
    truth = dict(sample_id='synthetic-formal-0', split='formal', input=inp,
                 group='single', pdf_sha256=g.digest('physical-pdf'))
    public = dict(sample_id=truth['sample_id'], split='formal', doc_id=inp['doc_id'],
                  question=inp['question'], pdf_sha256=truth['pdf_sha256'],
                  input_sha256=g.digest(inp), target_payload_sha256=g.digest('target'),
                  selected_reader_pages=[1, 4], reuse_generation=source == 'reference_reuse')
    old = dict(sample_id=truth['sample_id'], arm=g.REFERENCE_ARM, split='formal',
               pdf_sha256=truth['pdf_sha256'], input_sha256=g.digest(inp),
               plan_sha256=g.digest('old-plan'), predicted_answer='5', execution_status='success',
               pages_for_qa=[1, 4], final_extraction=dict(status='success', answer='5'),
               final_finish_reason='stop')
    raw = dict(doc_id=inp['doc_id'], question=inp['question'], ground_truth='5',
               predicted_answer='5', evidence_pages=[1], evidence_sources=['table'],
               is_notanswerable_gt=False, score=1, explanation='{"binary_correctness":1}', error=None)
    judgment = dict(sample_id=truth['sample_id'], arm=g.REFERENCE_ARM, split='formal',
                    pdf_sha256=truth['pdf_sha256'], plan_sha256=old['plan_sha256'],
                    generation_fingerprint=g.fingerprint(old, truth), predicted_answer='5',
                    score=1, unresolved_judge=False, execution_failure=False,
                    evaluator_sha256=g.EVALUATOR_SHA, judge_model=g.MODEL, judge_max_tokens=512,
                    judge_temperature=0, add_notanswerable=True, judgment_source='standing_evaluator')
    reference = dict(truth, generation=old, judgment=judgment, raw_judgment=raw,
                     reference_provenance={'freeze_sha256': g.digest('old-freeze')})
    result = dict(sample_id=truth['sample_id'], arm=g.ARM, split='formal',
                  pdf_sha256=truth['pdf_sha256'], input_sha256=g.digest(inp),
                  plan_sha256=g.digest('new-plan'), target_payload_sha256=public['target_payload_sha256'],
                  pages_for_qa=[1, 4], predicted_answer=prediction, execution_status=status,
                  final_extraction=dict(status='success' if status == 'success' else 'missing_terminal', answer=prediction),
                  final_finish_reason='stop', generation_source=source, outcome_known=True)
    if source == 'reference_reuse':
        result['reference_generation_sha256'] = g.digest(reference['generation'])
    return public, truth, reference, result


def response_bytes(score=1, *, finish='stop'):
    return json.dumps(dict(model=g.MODEL, choices=[dict(finish_reason=finish,
        message=dict(content=json.dumps({'binary_correctness': score})))],
        usage=dict(prompt_tokens=40, completion_tokens=5, total_tokens=45))).encode()


def payload():
    return dict(model=g.MODEL, max_tokens=512, temperature=0,
                messages=[dict(role='user', content='Synthetic journal test')])


class FakeClient:
    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [response_bytes()])
        self.calls, self.options = [], []
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self.create)))

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, tuple):
            status, outcome = outcome
        else:
            status = 200
        return SimpleNamespace(status_code=status, http_response=SimpleNamespace(content=outcome))

    def close(self):
        self.closed = True


class IdentityTests(unittest.TestCase):
    def test_exact_native_identity_and_prediction_reuse_without_client(self):
        public, truth, reference, result = fixture()
        g.validate_result(result, public, truth, result['plan_sha256'])
        make_client = Mock(side_effect=AssertionError('No client should be built'))
        record = g.grade_result(result, truth, reference, result['plan_sha256'], None, make_client)
        self.assertEqual(record['score'], 1)
        self.assertEqual(record['judgment_source'], 'reference_judgment_reuse')
        self.assertEqual(record['reference_generation_sha256'], g.digest(reference['generation']))
        self.assertEqual(record['new_judge_physical_requests'], 0)
        g.validate_prior(record, result, truth, result['plan_sha256'], reference=reference)
        make_client.assert_not_called()

    def test_reuse_must_name_full_reference_result_not_public_projection(self):
        _, truth, reference, result = fixture()
        projected = {key: value for key, value in reference['generation'].items() if key != 'plan_sha256'}
        altered = dict(result, reference_generation_sha256=g.digest(projected))
        with self.assertRaisesRegex(ValueError, 'complete original result SHA'):
            g.reusable_reference(altered, truth, reference)

    def test_same_question_different_gt_or_metadata_never_reuses(self):
        _, truth, reference, result = fixture(source='new_http')
        for key, value in [('answer', '6'), ('answer_format', 'text'), ('evidence_pages', [2])]:
            changed = deepcopy(truth)
            changed['input'][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'full input/GT'):
                g.reusable_reference(result, changed, reference)
        changed = dict(result, predicted_answer='6')
        self.assertIsNone(g.reusable_reference(changed, truth, reference))
        with self.assertRaisesRegex(ValueError, 'prediction or execution'):
            g.reusable_reference(dict(changed, generation_source='reference_reuse'), truth, reference)

    def test_mutated_reference_or_bool_labels_are_rejected(self):
        _, truth, reference, result = fixture()
        for key, value in [('score', True), ('unresolved_judge', True), ('judge_model', 'other'),
                           ('generation_fingerprint', g.digest('changed'))]:
            bad = deepcopy(reference)
            bad['judgment'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                g.reusable_reference(result, truth, bad)
        for raw_key, raw_value in [('score', True), ('ground_truth', 'different'),
                                   ('explanation', '{"binary_correctness":1,"binary_correctness":0}')]:
            bad = deepcopy(reference)
            bad['raw_judgment'][raw_key] = raw_value
            with self.subTest(key=raw_key), self.assertRaisesRegex(ValueError, 'raw judge'):
                g.reusable_reference(result, truth, bad)

    def test_known_method_failure_zero_without_client_unknown_is_rejected(self):
        public, truth, reference, result = fixture(prediction='', source='new_http', status='failed')
        g.validate_result(result, public, truth, result['plan_sha256'])
        make_client = Mock(side_effect=AssertionError('No client for a known method failure'))
        record = g.grade_result(result, truth, reference, result['plan_sha256'], None, make_client)
        self.assertEqual((record['score'], record['judgment_source']), (0, 'execution_failure_zero'))
        for changed in [dict(result, outcome_known=False), dict(result, execution_status='unknown')]:
            with self.assertRaises(ValueError):
                g.validate_result(changed, public, truth, result['plan_sha256'])
        make_client.assert_not_called()

    def test_result_payload_pdf_and_parser_bindings_are_required(self):
        public, truth, _, result = fixture()
        for key, value in [('pdf_sha256', g.digest('other-pdf')), ('input_sha256', g.digest('other-input')),
                           ('target_payload_sha256', g.digest('other-wire')), ('pages_for_qa', [1, 3]),
                           ('predicted_answer', 'different')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                g.validate_result(dict(result, **{key: value}), public, truth, result['plan_sha256'])

    def test_fingerprint_binds_full_result_native_input_and_physical_pdf(self):
        _, truth, _, result = fixture()
        original = g.fingerprint(result, truth)
        self.assertNotEqual(original, g.fingerprint(dict(result, extra_cost=1), truth))
        changed = deepcopy(truth)
        changed['input']['answer_format'] = 'altered'
        self.assertNotEqual(original, g.fingerprint(result, changed))
        self.assertNotEqual(original, g.fingerprint(result, dict(truth, pdf_sha256=g.digest('alias'))))

    def test_reused_failed_generation_keeps_original_failure(self):
        _, truth, reference, result = fixture(prediction='', status='failed')
        reference['generation'].update(predicted_answer='', execution_status='failed', final_extraction={'status': 'missing_terminal', 'answer': ''})
        reference['judgment'].update(predicted_answer='', score=0, execution_failure=True,
                                     raw_result=None, judgment_source='execution_failure_zero',
                                     generation_fingerprint=g.fingerprint(reference['generation'], truth))
        reference['raw_judgment'] = None
        result['reference_generation_sha256'] = g.digest(reference['generation'])
        record = g.grade_result(result, truth, reference, result['plan_sha256'], None, Mock())
        self.assertEqual(record['score'], 0)
        self.assertEqual(record['judgment_source'], 'reference_judgment_reuse')


class WireTests(unittest.TestCase):
    def test_strict_binary_normal_finish_and_no_duplicate_fields(self):
        for score in (0, 1, 0.0, 1.0):
            self.assertTrue(g.inspect_response(response_bytes(score), 200)['valid'])
        for score in (True, False, '1', None, 2):
            self.assertFalse(g.inspect_response(response_bytes(score), 200)['valid'])
        self.assertFalse(g.inspect_response(response_bytes(finish='length'), 200)['valid'])
        self.assertFalse(g.inspect_response(response_bytes(), 500)['valid'])
        self.assertFalse(g.inspect_response(b'not JSON', 200)['valid'])
        body = json.loads(response_bytes())
        body['choices'][0]['message']['content'] = '{"binary_correctness":1,"binary_correctness":0}'
        self.assertFalse(g.inspect_response(json.dumps(body), 200)['valid'])

    def test_standing_prompt_notanswerable_and_swallowed_errors(self):
        _, truth, _, _ = fixture()
        truth['input']['answer'] = 'Not answerable'
        class Capture:
            def create(self, **kwargs):
                self.payload = kwargs
                return g.objectify(json.loads(response_bytes()))
        capture = Capture()
        raw = g.evaluate(truth, 'Not answerable', capture)
        self.assertTrue(g.valid_raw_judgment(raw, truth, 'Not answerable'))
        self.assertEqual(capture.payload['model'], g.MODEL)
        self.assertEqual(capture.payload['max_tokens'], 512)
        self.assertEqual(capture.payload['temperature'], 0)
        self.assertIn('Ground Truth Answer: Not answerable', capture.payload['messages'][0]['content'])
        class Broken:
            def create(self, **kwargs):
                raise RuntimeError('Synthetic transport failure')
        invalid = g.evaluate(truth, 'Not answerable', Broken())
        self.assertEqual(invalid['score'], 0)
        self.assertFalse(g.valid_raw_judgment(invalid, truth, 'Not answerable'))


class InterfaceGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.public, self.results, self.labels, self.truths, self.references = [], [], [], {}, {}
        self.ph = g.digest('new-plan')
        for index in range(6):
            public, truth, reference, result = fixture()
            sid = f'synthetic-interface-{index}'
            for row in (public, truth, reference, reference['generation'], reference['judgment'], result):
                row.update(sample_id=sid, split='interface')
            reference['judgment']['generation_fingerprint'] = g.fingerprint(reference['generation'], truth)
            result['reference_generation_sha256'] = g.digest(reference['generation'])
            label = g.grade_result(result, truth, reference, self.ph, None,
                                   Mock(side_effect=AssertionError('No API for a reused interface')))
            self.public.append(public)
            self.results.append(result)
            self.labels.append(label)
            self.truths[sid], self.references[sid] = truth, reference

    def write(self, labels=None):
        return g.write_interface_gate(self.public, self.results,
            self.labels if labels is None else labels, self.truths, self.references,
            self.ph, out=self.root)

    def test_complete_receipt_contains_only_public_bindings_no_gt_score_or_raw(self):
        receipt = self.write()
        self.assertTrue(receipt['settled'])
        self.assertEqual(receipt['count'], 6)
        self.assertEqual(receipt['generation_results_sha256'],
                         g.digest(sorted(self.results, key=lambda row: row['sample_id'])))
        self.assertEqual(set(receipt), {'plan_sha256', 'count', 'settled', 'entries', 'generation_results_sha256'})
        for entry, result, label in zip(receipt['entries'], self.results, self.labels):
            self.assertEqual(set(entry), {'sample_id', 'split', 'arm', 'result_sha256', 'predicted_answer', 'label_sha256'})
            self.assertEqual(entry['result_sha256'], g.digest(result))
            self.assertEqual(entry['label_sha256'], g.digest(label))
        self.assertEqual(json.loads((self.root / 'interface_gate.json').read_text()), receipt)

    def test_partial_or_unresolved_labels_never_leave_passing_receipt(self):
        self.assertIsNone(self.write(self.labels[:-1]))
        self.assertFalse((self.root / 'interface_gate.json').exists())
        self.write()
        self.assertIsNone(self.write(self.labels[:-1]))
        self.assertFalse((self.root / 'interface_gate.json').exists())
        self.write()
        bad = deepcopy(self.labels)
        bad[-1]['unresolved_judge'] = True
        bad[-1]['score'] = None
        with self.assertRaisesRegex(RuntimeError, 'unresolved/invalid'):
            self.write(bad)
        self.assertFalse((self.root / 'interface_gate.json').exists())


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = dict(deadline_unix=time.time() + 1000, limits={'judge_http': 220})
        self.ph = g.digest('synthetic-plan')

    def journal(self, directory='main'):
        return g.Journal(self.plan, self.ph, art=self.root / directory / 'art', out=self.root / directory / 'out')

    def test_wire_persists_before_inspection_and_success_replays_without_http(self):
        journal = self.journal()
        client = FakeClient()
        inspect = g.inspect_response
        def check(data, status):
            self.assertEqual((journal.art / 'judge_wire/0001.response.bin').read_bytes(), data)
            return inspect(data, status)
        with patch.object(g, 'inspect_response', side_effect=check):
            journal.request(client, 'formal:0', payload())
        self.assertEqual(client.options[0]['max_retries'], 0)
        self.assertLessEqual(client.options[0]['timeout'], 600)
        again = self.journal().request(client, 'formal:0', payload())
        self.assertEqual(again.choices[0].finish_reason, 'stop')
        self.assertEqual(len(client.calls), 1)
        with self.assertRaisesRegex(ValueError, 'payload changed'):
            self.journal().request(client, 'formal:0', dict(payload(), messages=[]))

    def test_one_explicit_retry_only_for_connection_or_timeout(self):
        for name in ('APIConnectionError', 'APITimeoutError'):
            error = type(name, (Exception,), {})('synthetic')
            journal = self.journal(name)
            client = FakeClient([error, response_bytes()])
            journal.request(client, 'formal:0', payload())
            self.assertEqual(len(client.calls), 2)
            self.assertEqual([r['attempt'] for r in journal.starts.values()], [1, 2])
            self.assertEqual(len(self.journal(name).starts), 2)
        error = type('APIConnectionError', (Exception,), {})('synthetic')
        journal = self.journal('twice')
        client = FakeClient([error, error])
        with self.assertRaisesRegex(RuntimeError, 'transport failed'):
            journal.request(client, 'formal:0', payload())
        self.assertEqual(len(client.calls), 2)
        with self.assertRaisesRegex(RuntimeError, 'Failed/unknown'):
            self.journal('twice')

    def test_status_parse_and_length_failures_never_retry_or_become_zero(self):
        for name, outcome in [('parse', b'not json'), ('length', response_bytes(finish='length')),
                              ('status', (429, response_bytes())), ('other-error', RuntimeError('synthetic'))]:
            journal = self.journal(name)
            client = FakeClient([outcome])
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                journal.request(client, 'interface:0', payload())
            self.assertEqual(len(client.calls), 1)
            with self.assertRaises(RuntimeError):
                self.journal(name)

    def test_pending_or_reset_journal_cannot_be_resumed(self):
        journal = self.journal()
        journal.request(FakeClient(), 'formal:0', payload())
        original = journal.path.read_bytes()
        journal.path.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'truncated/reset'):
            self.journal()
        journal.path.write_bytes(original)
        start = g.rows(journal.path)[0]
        journal.path.write_text(json.dumps(start) + '\n')
        g.save(journal.anchor, dict(plan_sha256=self.ph, reserved=1, journal_sha256=g.sha(journal.path)))
        with self.assertRaisesRegex(RuntimeError, 'Unknown pending'):
            self.journal()

    def test_global_220_cap_applies_across_splits_and_restart(self):
        journal = self.journal()
        client = FakeClient()
        for index in range(220):
            journal.request(client, f'{"interface" if index < 6 else "formal"}:{index}', payload())
        self.assertEqual(len(client.calls), 220)
        resumed = self.journal()
        with self.assertRaisesRegex(RuntimeError, 'physical request bound'):
            resumed.request(client, 'formal:extra', payload())
        self.assertEqual(len(client.calls), 220)

    def test_new_grade_and_prior_are_bound_to_the_durable_wire(self):
        _, truth, reference, result = fixture(prediction='6', source='new_http')
        journal = self.journal()
        client = FakeClient([response_bytes(0)])
        record = g.grade_result(result, truth, reference, self.ph, journal, lambda: client)
        self.assertEqual((record['score'], record['unresolved_judge']), (0, False))
        self.assertEqual(record['new_judge_physical_requests'], 1)
        g.validate_prior(record, result, truth, self.ph, reference=reference, journal=journal)
        with self.assertRaisesRegex(ValueError, 'raw judge label'):
            g.validate_prior(dict(record, score=1), result, truth, self.ph, reference=reference, journal=journal)
        changed = deepcopy(record)
        changed['raw_judgment']['explanation'] = '{"binary_correctness":0,"extra":"tamper"}'
        with self.assertRaisesRegex(ValueError, 'durable evaluator replay'):
            g.validate_prior(changed, result, truth, self.ph, reference=reference, journal=journal)

    def test_invalid_judge_record_remains_unresolved(self):
        _, truth, reference, result = fixture(prediction='6', source='new_http')
        journal = self.journal()
        client = FakeClient([response_bytes(True)])
        record = g.grade_result(result, truth, reference, self.ph, journal, lambda: client)
        self.assertIsNone(record['score'])
        self.assertTrue(record['unresolved_judge'])
        self.assertEqual(len(client.calls), 1)

    def test_recovered_judgment_attributes_prior_t046_http_cost(self):
        _, truth, reference, result = fixture(prediction='6', source='new_http')
        journal = self.journal()
        client = FakeClient([response_bytes(0)])
        first = g.grade_result(result, truth, reference, self.ph, journal, lambda: client)
        recovered = g.grade_result(result, truth, reference, self.ph, self.journal(), lambda: client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(recovered['new_judge_physical_requests'], 1)
        self.assertEqual(recovered['judge_requests_sent_this_invocation'], 0)
        self.assertEqual(first['judge_request_ids'], recovered['judge_request_ids'])

    def test_sdk_http_exception_keeps_raw_response_and_never_retries(self):
        error = RuntimeError('Synthetic SDK status error')
        error.response = SimpleNamespace(status_code=429, content=b'{"error":"synthetic"}')
        client = FakeClient([error])
        journal = self.journal()
        with self.assertRaisesRegex(RuntimeError, 'HTTP error'):
            journal.request(client, 'formal:0', payload())
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(journal.ends[1]['outcome'], 'received')
        self.assertEqual(Path(journal.ends[1]['response']['path']).read_bytes(), error.response.content)


if __name__ == '__main__':
    unittest.main()
