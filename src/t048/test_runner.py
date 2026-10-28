"""No API tests of exact replacement, restart, and cumulative physical budgets."""
import asyncio
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest

from src.t048.common import ARMS, digest, rows
from src.t048.prepare import cost_from_pairs, public_pair
from src.t048.replay import normalize_payload, ReplayMismatch
from src.t048.runner import (Journal, Recorder, OutcomeUnknown, StudyBudgetExceeded, BudgetExceeded,
    ServiceFailure, PhysicalRequestFailure, event_cost, empty_cost, sum_cost, interface_gate)
from src.t048.test_replay import fixture, body


def plan():
    return dict(deadline_unix=time.time() + 600, original_generation_physical_calls=2950,
                limits={'generation_http': 6050})


class RunnerTests(unittest.TestCase):
    def test_old_prefix_replacement_and_future_calls_keep_cost_and_logical_ids_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, pairs, payloads = fixture(root)
            replay = dict(pairs=[public_pair(*pair) for pair in pairs], reference_cost=cost_from_pairs(pairs),
                unknown_request_id='old3')
            calls = []
            async def fake(payload):
                calls.append(payload)
                return 200, body('new')
            journal = Journal(plan(), 'ph', art=root / 'art', out=root / 'out')
            recorder = Recorder(plan(), 'ph', case, ARMS[0], journal, replay, fake)
            for step, payload in enumerate(payloads, 1):
                asyncio.run(recorder.complete(payload, f'stage{step}'))
            future = normalize_payload({'messages': [{'role': 'user', 'content': 'future'}]}, case['seed'])
            asyncio.run(recorder.complete(future, 'stage4'))
            self.assertEqual(len(calls), 2)
            cost = sum_cost([recorder.reference_cost, recorder.cost()])
            self.assertEqual(cost['calls'], 5)
            self.assertEqual(cost['unknown_usage_calls'], 1)
            self.assertEqual(cost['prompt_tokens'], 40)
            self.assertEqual(recorder.replayed, ['old1', 'old2'])
            self.assertNotIn('old3', recorder.logical_request_ids)
            starts = [event for event in rows(root / 'out/generation_requests.jsonl') if event['event'] == 'start']
            self.assertEqual(starts[0]['replaces_unknown_request_id'], 'old3')
            self.assertEqual(starts[0]['payload_sha256'], pairs[-1][0]['payload_sha256'])
            self.assertEqual([start['step'] for start in starts], [4, 5])
            self.assertEqual([start['logical_step'] for start in starts], [3, 4])
            # A process restart replays its already received new replies too.
            resumed = Recorder(plan(), 'ph', case, ARMS[0], journal, replay, fake)
            for step, payload in enumerate([*payloads, future], 1):
                asyncio.run(resumed.complete(payload, f'stage{step}'))
            self.assertEqual(len(calls), 2)
            self.assertEqual(resumed.new_response_replays, 2)
            self.assertEqual(resumed.cost(), recorder.cost())

    def test_changed_unknown_payload_stops_before_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, pairs, payloads = fixture(root)
            replay = dict(pairs=[public_pair(*pair) for pair in pairs], reference_cost=cost_from_pairs(pairs), unknown_request_id='old3')
            async def forbidden(payload):
                self.fail('No request is authorized for a changed original payload')
            recorder = Recorder(plan(), 'ph', case, ARMS[0], Journal(plan(), 'ph', art=root / 'art', out=root / 'out'), replay, forbidden)
            for step in (1, 2):
                asyncio.run(recorder.complete(payloads[step - 1], f'stage{step}'))
            with self.assertRaises(ReplayMismatch):
                asyncio.run(recorder.complete(dict(payloads[2], temperature=.71), 'stage3'))
            self.assertFalse((root / 'out/generation_requests.jsonl').exists())

    def test_second_unknown_is_not_given_an_ordinary_retry_or_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, _, payloads = fixture(root)
            calls = []
            async def timeout(payload):
                calls.append(payload)
                raise TimeoutError('unknown remote completion')
            journal = Journal(plan(), 'ph', art=root / 'art', out=root / 'out')
            with self.assertRaises(OutcomeUnknown):
                asyncio.run(journal.complete(case, ARMS[0], payloads[0], 's', 1, 1, 0, transport=timeout))
            starts, ends = journal.snapshot()
            self.assertEqual(len(starts), len(ends))
            with self.assertRaises(OutcomeUnknown):
                asyncio.run(journal.complete(case, ARMS[0], payloads[0], 's', 1, 1, 0, transport=timeout))
            self.assertEqual(len(calls), 1)
            self.assertEqual(rows(root / 'out/generation_requests.jsonl')[-1]['outcome'], 'unknown')
            self.assertFalse((root / 'out/arms').exists())

    def test_one_unknown_blocks_reservation_but_other_inflight_reply_can_settle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, _, payloads = fixture(root)
            journal = Journal(plan(), 'ph', art=root / 'art', out=root / 'out')
            second_inflight = asyncio.Event()
            calls = []
            async def fail(payload):
                calls.append('failing')
                await second_inflight.wait()
                raise TimeoutError('First request outcome is unknown')
            async def receive(payload):
                calls.append('received')
                second_inflight.set()
                await asyncio.sleep(.01)
                return 200, body('settled after other unknown')
            async def concurrent():
                return await asyncio.gather(
                    journal.complete(case, ARMS[0], payloads[0], 's', 1, 1, 0, transport=fail),
                    journal.complete(case, ARMS[1], payloads[0], 's', 1, 1, 0, transport=receive),
                    return_exceptions=True)
            values = asyncio.run(concurrent())
            self.assertIsInstance(values[0], OutcomeUnknown)
            self.assertEqual(values[1][1]['outcome'], 'received')
            starts, ends = journal.snapshot()
            self.assertEqual(len(starts), 2)
            self.assertEqual(len(ends), 2)
            self.assertEqual(sorted(end['outcome'] for end in ends.values()), ['received', 'unknown'])
            with self.assertRaises(OutcomeUnknown):
                asyncio.run(journal.complete(case, ARMS[1], payloads[1], 's2', 1, 2, 0, transport=receive))
            self.assertEqual(calls, ['failing', 'received'])

    def test_global_budget_counts_original_unknown_and_all_new_physical_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, _, payloads = fixture(root)
            bounded = plan()
            bounded['original_generation_physical_calls'] = 8999
            bounded['limits']['generation_http'] = 1
            calls = []
            async def fake(payload):
                calls.append(payload)
                await asyncio.sleep(0)
                return 200, body()
            journal = Journal(bounded, 'ph', art=root / 'art', out=root / 'out')
            async def concurrent():
                return await asyncio.gather(*(journal.complete(case, arm, payloads[0], 's', 1, 1, 0, transport=fake)
                                              for arm in ARMS), return_exceptions=True)
            values = asyncio.run(concurrent())
            self.assertEqual(len(calls), 1)
            self.assertEqual(sum(isinstance(value, StudyBudgetExceeded) for value in values), 1)

    def test_per_case_budget_counts_old_unknown_before_dispatching(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, _, payloads = fixture(root)
            journal = Journal(plan(), 'ph', art=root / 'art', out=root / 'out')
            async def forbidden(payload):
                self.fail('Per-case physical limit already exhausted')
            with self.assertRaises(BudgetExceeded):
                asyncio.run(journal.complete(case, ARMS[0], payloads[0], 's', 1, 64, 64, transport=forbidden))
            self.assertEqual(journal.snapshot(), ({}, {}))

    def test_observed_server_error_stops_but_known_4xx_is_execution_failure(self):
        for status, expected in ((503, ServiceFailure), (400, PhysicalRequestFailure)):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                case, _, payloads = fixture(root)
                async def fake(payload):
                    return status, {'error': 'observed'}
                journal = Journal(plan(), 'ph', art=root / 'art', out=root / 'out')
                recorder = Recorder(plan(), 'ph', case, ARMS[0], journal, transport=fake)
                with self.assertRaises(expected):
                    asyncio.run(recorder.complete(payloads[0], 's'))
                self.assertEqual(recorder.cost()['calls'], 1)
                self.assertEqual(recorder.cost()['unknown_usage_calls'], 1)

    def test_received_5xx_blocks_next_reservation_but_other_inflight_reply_settles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, _, payloads = fixture(root)
            journal = Journal(plan(), 'ph', art=root / 'art', out=root / 'out')
            both_reserved = asyncio.Event()
            calls = []
            async def service_error(payload):
                calls.append('5xx')
                await both_reserved.wait()
                return 503, {'error': 'known service failure'}
            async def success(payload):
                calls.append('200')
                both_reserved.set()
                await asyncio.sleep(.01)
                return 200, body()
            async def concurrent():
                return await asyncio.gather(
                    journal.complete(case, ARMS[0], payloads[0], 's', 1, 1, 0, transport=service_error),
                    journal.complete(case, ARMS[1], payloads[0], 's', 1, 1, 0, transport=success))
            asyncio.run(concurrent())
            starts, ends = journal.snapshot()
            self.assertEqual(len(starts), len(ends))
            self.assertEqual(sorted(end['status_code'] for end in ends.values()), [200, 503])
            with self.assertRaises(ServiceFailure):
                asyncio.run(journal.complete(case, ARMS[1], payloads[1], 's2', 1, 2, 0, transport=success))
            self.assertEqual(calls, ['5xx', '200'])

    def test_sampling_candidates_do_not_multiply_actual_token_usage(self):
        event = dict(request_id='r', n=8, image_count=3, seconds=1, finish_reasons=['stop'] * 8,
            choices_count=8, usage=dict(prompt_tokens=120, completion_tokens=60))
        cost = event_cost(event)
        self.assertEqual(cost['prompt_tokens'], 120)
        self.assertEqual(cost['completion_tokens'], 60)
        self.assertEqual(cost['image_exposures'], 24)
        self.assertEqual(cost['image_blocks_sent'], 3)
        self.assertEqual(cost['requested_candidates'], 8)

    def test_interface_gate_contains_only_bound_public_settlement(self):
        cases = [dict(sample_id=str(i), split='interface') for i in range(6)]
        results = [dict(sample_id=str(i), split='interface', arm=arm) for i in range(6) for arm in ARMS]
        entries = [dict(sample_id=value['sample_id'], arm=value['arm'], settled=True, result_sha256=digest(value)) for value in results]
        receipt = dict(plan_sha256='ph', count=12, settled=True, entries=entries,
            generation_results_sha256=digest(sorted(results, key=lambda value: (value['sample_id'], value['arm']))))
        interface_gate(results, receipt, cases, 'ph')
        changed = deepcopy(receipt)
        changed['entries'][0]['score'] = 0
        with self.assertRaises(ReplayMismatch):
            interface_gate(results, changed, cases, 'ph')


if __name__ == '__main__':
    unittest.main()
