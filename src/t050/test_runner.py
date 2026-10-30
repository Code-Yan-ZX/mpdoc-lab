"""No-network tests of bounded physical execution and full cost attribution."""
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import time
import unittest

from src.t050.common import ARMS, COST_FIELDS, digest, rows
from src.t047.prepare import build_payload
from src.t047.test_prepare import public_fixture
from src.t050.runner import (Journal, OutcomeUnknown, SharedServiceFailure, known_result,
    attributed_cost, total_cost, materialized_result, interface_gate, validate_payload)


def fixture():
    public = public_fixture()
    images = {page: b'PNG' + bytes([page]) for page in public['selected_reader_pages']}
    payloads = {arm: build_payload(public, arm, images) for arm in ARMS}
    public['target_payloads'] = {arm: {'sha256': digest(payload)} for arm, payload in payloads.items()}
    public['page_image_sha256'] = {str(page): hashlib.sha256(body).hexdigest() for page, body in images.items()}
    public['reference_public_sha256'] = {'A_sd': 'a' * 64, 'C2_zero_bm25_fallback': 'b' * 64}
    reference = {key: 0 for key in COST_FIELDS}
    reference.update(calls=3, prompt_tokens=300, completion_tokens=50, image_exposures=6,
        model_http_seconds=9, request_ids=['old-a-nav', 'old-a-qa', 'old-c2-qa'],
        requested_candidates=3, generated_candidates=3, image_blocks_sent=6)
    public['reference_cost'] = reference
    plan = dict(deadline_unix=time.time() + 600, limits={'generation_http': 332})
    return plan, public, payloads


def response(answer='7'):
    return {'choices': [{'message': {'content': '<scratchpad>Evidence checked.</scratchpad><answer>' + answer + '</answer>'},
                         'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 90, 'completion_tokens': 12}}


class RunnerTests(unittest.TestCase):
    def test_both_arms_always_make_fresh_calls_and_resume_without_reissuing(self):
        plan, public, payloads = fixture()
        calls = []
        async def fake(value):
            calls.append(value)
            await asyncio.sleep(0)
            return 200, response()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            journal = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            async def both():
                return await asyncio.gather(*(journal.complete(public, arm, payloads[arm], fake) for arm in ARMS))
            outcomes = asyncio.run(both())
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(journal.starts), 2)
            recovered = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            for arm in ARMS:
                asyncio.run(recovered.complete(public, arm, payloads[arm], fake))
            self.assertEqual(len(calls), 2)
            for arm, (_, end) in zip(ARMS, outcomes):
                result = materialized_result(public, arm, 'ph', end)
                self.assertEqual(result['calls'], 4)
                self.assertEqual(result['new_cost']['calls'], 1)
                self.assertEqual(result['reference_cost']['calls'], 3)
                self.assertEqual(result['prompt_tokens'], 390)
                self.assertEqual(result['new_http_calls'], 1)
                self.assertEqual(result['reused_http_calls'], 3)

    def test_same_loop_concurrent_reservations_cannot_overrun_global_cap(self):
        plan, public, payloads = fixture()
        plan['limits']['generation_http'] = 1
        calls = []
        async def fake(value):
            calls.append(value)
            await asyncio.sleep(0)
            return 200, response()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            journal = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            async def both():
                return await asyncio.gather(*(journal.complete(public, arm, payloads[arm], fake) for arm in ARMS), return_exceptions=True)
            outcomes = asyncio.run(both())
            self.assertEqual(len(calls), 1)
            self.assertEqual(sum(isinstance(value, RuntimeError) for value in outcomes), 1)

    def test_unknown_transport_blocks_resume_without_zero_or_retry(self):
        plan, public, payloads = fixture()
        async def fail(value):
            raise TimeoutError('Unknown remote outcome')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            journal = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            with self.assertRaises(OutcomeUnknown):
                asyncio.run(journal.complete(public, ARMS[0], payloads[ARMS[0]], fail))
            with self.assertRaises(OutcomeUnknown):
                Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            self.assertFalse((root / 'out/arms').exists())
            self.assertEqual(rows(root / 'out/generation_requests.jsonl')[-1]['outcome'], 'unknown')

    def test_5xx_receipt_is_preserved_but_cannot_be_materialized_as_zero(self):
        plan, public, payloads = fixture()
        calls = []
        async def server_error(value):
            calls.append(value)
            return 503, {'error': 'unavailable'}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            journal = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            _, end = asyncio.run(journal.complete(public, ARMS[0], payloads[ARMS[0]], server_error))
            with self.assertRaises(SharedServiceFailure):
                materialized_result(public, ARMS[0], 'ph', end)
            replay = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            asyncio.run(replay.complete(public, ARMS[0], payloads[ARMS[0]], server_error))
            self.assertEqual(len(calls), 1)
            self.assertFalse((root / 'out/arms').exists())

    def test_known_4xx_and_missing_terminal_are_execution_failures(self):
        self.assertEqual(known_result({'error': 'bad request'}, 400, [1])['execution_status'], 'failed')
        body = response()
        body['choices'][0]['message']['content'] = '<query_update>more pages</query_update>'
        result = known_result(body, 200, [1])
        self.assertTrue(result['known_execution_failure'])
        self.assertEqual(result['predicted_answer'], '')
        for body in ({'choices': None}, {'choices': [None]}, {'choices': [{'message': None}]}):
            self.assertEqual(known_result(body, 200, [])['execution_status'], 'failed')

    def test_tampered_caption_image_bytes_seed_and_hidden_retry_are_rejected(self):
        _, public, payloads = fixture()
        arm, payload = ARMS[0], payloads[ARMS[0]]
        for altered in (dict(payload, seed=999), dict(payload, n=2)):
            with self.assertRaises(ValueError):
                validate_payload(altered, public, arm)
        for index, part in ((1, {'type': 'text', 'text': 'Printed page 1'}),
                            (2, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,eA==', 'detail': 'high'}})):
            altered = deepcopy(payload)
            altered['messages'][0]['content'][index] = part
            alternate_public = deepcopy(public)
            alternate_public['target_payloads'][arm]['sha256'] = digest(altered)
            with self.assertRaises(ValueError):
                validate_payload(altered, alternate_public, arm)

    def test_interface_gate_needs_both_arms_all_six_and_reads_no_scores(self):
        cases = [dict(sample_id=str(i), split='interface') for i in range(6)]
        results = [dict(sample_id=str(i), split='interface', arm=arm) for i in range(6) for arm in ARMS]
        entries = [dict(sample_id=result['sample_id'], arm=result['arm'], result_sha256=digest(result), settled=True) for result in results]
        receipt = dict(plan_sha256='ph', settled=True, count=12, entries=entries,
            generation_results_sha256=digest(sorted(results, key=lambda row: (row['sample_id'], row['arm']))))
        interface_gate(results, receipt, cases, 'ph')
        with self.assertRaises(ValueError):
            interface_gate(results, dict(receipt, entries=entries[:-1]), cases, 'ph')
        changed = deepcopy(receipt)
        changed['entries'][0]['score'] = 1
        with self.assertRaises(ValueError):
            interface_gate(results, changed, cases, 'ph')

    def test_deadline_prevents_new_request_but_does_not_invent_a_result(self):
        plan, public, payloads = fixture()
        plan['deadline_unix'] = 0
        async def forbidden(value):
            self.fail('HTTP transport must not run')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            journal = Journal(plan, 'ph', art=root / 'art', out=root / 'out')
            with self.assertRaises(RuntimeError):
                asyncio.run(journal.complete(public, ARMS[0], payloads[ARMS[0]], forbidden))
            self.assertEqual(journal.starts, {})


if __name__ == '__main__':
    unittest.main()
