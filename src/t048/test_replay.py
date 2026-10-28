"""No-network exact control-flow replay and input isolation tests."""
import asyncio
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

from src.t048.common import digest, encoded, wire
from src.t048.replay import (normalize_payload, ReplayRecorder, ReplayMismatch, BoundaryReached,
    old_journal_pairs, project_case)
from src.t048.prepare import public_pair, public_projection, cost_from_pairs


def body(answer='ok'):
    return dict(choices=[dict(message=dict(content=answer), finish_reason='stop')],
                usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=12))


def fixture(root):
    case = dict(sample_id='s', split='formal', seed=11, dataset_index=3, pdf_path='/original.pdf',
        pdf_sha256='pdf', input=dict(doc_id='x.pdf', question='q', answer='PRIVATE_GT'),
        candidate_pages=[1], summary_path='/summary', group='PRIVATE_GROUP')
    pairs, payloads = [], []
    for step in range(1, 4):
        payload = normalize_payload(dict(messages=[dict(role='user', content=f'question step {step}')], temperature=.7), case['seed'])
        start = dict(event='start', request_id=f'old{step}', sample_id='s', split='formal', arm='B_doclens',
            stage=f'stage{step}', attempt=1, step=step, plan_sha256='PRIVATE_GT_DERIVED_PLAN',
            payload_sha256=digest(payload), request=wire(root / f'{step}.request.gz', payload),
            unix=1, n=1, image_count=0, seed=11)
        end = dict(start, event='end', unix=2, seconds=1, outcome='unknown' if step == 3 else 'received', usage=None)
        if step != 3:
            response = body(str(step))
            end.update(status_code=200, response=wire(root / f'{step}.response.gz', response),
                choices_count=1, finish_reasons=['stop'], usage=response['usage'])
        pairs.append((start, end))
        payloads.append(payload)
    return case, pairs, payloads


class ReplayTests(unittest.TestCase):
    def test_real_dispatch_normalization_preserves_every_method_parameter(self):
        source = dict(model='method-model', max_completion_tokens=100, temperature=.7, n=8,
            messages=[{'role': 'user', 'content': 'q'}], extra_body={'top_k': 20, 'min_p': 0},
            chat_template_kwargs={'other': 'retained', 'enable_thinking': True})
        value = normalize_payload(source, 9)
        self.assertEqual(value['n'], 8)
        self.assertEqual(value['top_k'], 20)
        self.assertEqual(value['temperature'], .7)
        self.assertEqual(value['model'], 'docmemo-model')
        self.assertEqual(value['max_tokens'], 16384)
        self.assertFalse(value['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(value['chat_template_kwargs']['other'], 'retained')
        self.assertNotIn('max_completion_tokens', value)
        self.assertNotIn('extra_body', value)
        self.assertTrue(source['chat_template_kwargs']['enable_thinking'])

    def test_exact_received_prefix_reaches_unknown_without_any_transport(self):
        with tempfile.TemporaryDirectory() as temp:
            case, pairs, payloads = fixture(Path(temp))
            recorder = ReplayRecorder(case, 'B_doclens', pairs)
            self.assertEqual(asyncio.run(recorder.complete(payloads[0], 'stage1'))['choices'][0]['message']['content'], '1')
            asyncio.run(recorder.complete(payloads[1], 'stage2'))
            with self.assertRaises(BoundaryReached) as raised:
                asyncio.run(recorder.complete(payloads[2], 'stage3'))
            self.assertEqual(raised.exception.value['prefix_received_responses_replayed'], 2)
            self.assertEqual(raised.exception.value['original_unknown_request_id'], 'old3')
            self.assertTrue(raised.exception.value['boundary_exact'])

    def test_changed_prompt_or_stage_does_not_reach_unknown_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            case, pairs, payloads = fixture(Path(temp))
            for payload, stage in ((dict(payloads[0], temperature=.71), 'stage1'), (payloads[0], 'different stage')):
                recorder = ReplayRecorder(case, 'B_doclens', pairs)
                with self.assertRaises(ReplayMismatch):
                    asyncio.run(recorder.complete(payload, stage))

    def test_only_last_unknown_is_eligible_and_original_receipts_are_not_modified(self):
        with tempfile.TemporaryDirectory() as temp:
            case, pairs, _ = fixture(Path(temp))
            events = [event for pair in pairs for event in pair]
            original = deepcopy(events)
            self.assertEqual(len(old_journal_pairs('s', 'B_doclens', events)), 3)
            self.assertEqual(events, original)
            changed = deepcopy(events)
            changed[1]['outcome'] = 'unknown'
            with self.assertRaises(ReplayMismatch):
                old_journal_pairs('s', 'B_doclens', changed)

    def test_public_case_and_journal_projection_exclude_truth_and_old_plan_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            case, pairs, _ = fixture(Path(temp))
            projected_case = project_case(case)
            projected_pair = public_pair(*pairs[0])
            text = encoded(dict(case=projected_case, pair=projected_pair))
            for sentinel in ('PRIVATE_GT', 'PRIVATE_GROUP', 'PRIVATE_GT_DERIVED_PLAN'):
                self.assertNotIn(sentinel.encode(), text)
            self.assertEqual(projected_pair[0]['payload_sha256'], pairs[0][0]['payload_sha256'])

    def test_old_unknown_cost_remains_unknown_and_counts_as_physical(self):
        with tempfile.TemporaryDirectory() as temp:
            _, pairs, _ = fixture(Path(temp))
            cost = cost_from_pairs(pairs)
            self.assertEqual(cost['calls'], 3)
            self.assertEqual(cost['unknown_usage_calls'], 1)
            self.assertEqual(cost['prompt_tokens'], 20)
            self.assertEqual(cost['requested_candidates'], 3)
            self.assertEqual(cost['generated_candidates'], 2)
            self.assertEqual(cost['request_ids'], ['old1', 'old2', 'old3'])

    def test_completed_public_projection_does_not_expose_gt_derived_identities(self):
        original = dict(sample_id='s', split='formal', arm='D_docpilot', pdf_sha256='pdf',
            plan_sha256='PRIVATE_GT_DERIVED_PLAN', input_sha256='PRIVATE_GT_DERIVED_INPUT',
            group='PRIVATE_GROUP', predicted_answer='observed candidate', execution_status='success',
            final_extraction=dict(answer='observed candidate', status='success', response_type='docpilot_native_state',
                native_candidate={'answer': 'observed candidate'}, future_private='PRIVATE_GT'),
            pages_for_qa=[3], calls=1, request_ids=['old'], trace_path='PRIVATE_TRACE')
        projected = public_projection(original)
        serialized = encoded(projected)
        for sentinel in ('PRIVATE_GT_DERIVED_PLAN', 'PRIVATE_GT_DERIVED_INPUT', 'PRIVATE_GROUP', 'PRIVATE_GT', 'PRIVATE_TRACE'):
            self.assertNotIn(sentinel.encode(), serialized)
        self.assertEqual(projected['final_extraction']['answer'], 'observed candidate')
        self.assertNotIn('native_candidate', projected['final_extraction'])


if __name__ == '__main__':
    unittest.main()
