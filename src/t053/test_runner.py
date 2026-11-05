"""Exercise crash replay, identical-payload reuse, and shared-service failure."""
import asyncio
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from src.t053 import runner
from src.t053.common import encoded, rows, save, append


class Response:
    def __init__(self, status=200):
        self.status_code = status

    def json(self):
        if self.status_code == 500:
            return {'error': 'injected service failure'}
        return {'choices': [{'message': {'content': '<answer>5</answer>'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 5}}


class ReaderDurability(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.art = Path(self.directory.name) / 'art'
        self.out = Path(self.directory.name) / 'out'
        self.art.mkdir(); self.out.mkdir()
        self.ph = 'a' * 64
        self.cases = [dict(sample_id=f'case-{i}', input=dict(doc_id=f'{i}.pdf', question=f'Q{i}'),
                           seed=i, pdf_sha256=str(i) * 64, split='formal') for i in range(3)]
        case_path = self.art / 'public.jsonl'
        case_path.write_bytes(b''.join(encoded(case) + b'\n' for case in self.cases))
        rankings = [dict(sample_id=case['sample_id'], arms={arm: {'pages': [1]}
                    for arm in ('fixed10', 'visar10')}) for case in self.cases]
        ranking_path = self.out / 'retrieval.jsonl'
        ranking_path.write_bytes(b''.join(encoded(row) + b'\n' for row in rankings))
        self.plan = dict(public_cases_path=str(case_path), retrieval_path=str(ranking_path),
                         deadline_unix=time.time()+600, n=3, arms=['fixed10', 'visar10'],
                         max_generation_requests=20, endpoint='http://local.invalid/v1', service_identity={})
        save(self.out / 'smoke_gate.json', dict(plan_sha256=self.ph, passed=True))
        self.calls = 0
        self.status = 200
        owner = self
        class Client:
            def __init__(self, **kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def post(self, url, json):
                owner.calls += 1
                await asyncio.sleep(.01)
                return Response(owner.status)
        def payload(case, ranking, arm, plan):
            return dict(seed=case['seed'], messages=[case['input']]), dict(
                pages=[1], image_sha256=['pixel'], pixel_signatures=[], text_source='test', image_pipeline='test')
        self.patches = [patch.object(runner, 'ART', self.art), patch.object(runner, 'OUT', self.out),
                        patch.object(runner, 'load_plan', return_value=(self.plan, self.ph)),
                        patch.object(runner, 'verify_service', return_value=None),
                        patch.object(runner, 'payload_for', side_effect=payload), patch('httpx.AsyncClient', Client)]
        for mock in self.patches: mock.start()

    async def asyncTearDown(self):
        for mock in reversed(self.patches): mock.stop()
        self.directory.cleanup()

    async def test_shared_payload_and_resume_make_one_physical_call(self):
        await runner.run('run')
        self.assertEqual(self.calls, 3)
        for arm in self.plan['arms']:
            self.assertEqual(len(rows(self.out / 'arms' / arm / 'results.jsonl')), 3)
        await runner.run('run')
        self.assertEqual(self.calls, 3)

    async def test_received_response_is_recovered_after_missing_result(self):
        await runner.run('run')
        (self.out / 'arms/visar10/results.jsonl').unlink()
        await runner.run('run')
        self.assertEqual(self.calls, 3)
        self.assertEqual(len(rows(self.out / 'arms/visar10/results.jsonl')), 3)

    async def test_service_failure_stops_new_dispatch_and_cannot_be_reused_as_zero(self):
        self.status = 500
        with self.assertRaises(runner.UnsettledRequest):
            await runner.run('run')
        self.assertLessEqual(self.calls, 2)
        self.assertEqual(sum(len(rows(self.out / 'arms' / arm / 'results.jsonl'))
                             for arm in self.plan['arms']), 0)
        with self.assertRaises(runner.UnsettledRequest):
            await runner.run('run')
        self.assertLessEqual(self.calls, 2)

    async def test_existing_result_cannot_change_pages_or_prediction_source(self):
        await runner.run('run')
        path = self.out / 'arms/visar10/results.jsonl'
        records = rows(path)
        records[0]['pages_for_qa'] = [2]
        path.write_bytes(b''.join(encoded(row)+b'\n' for row in records))
        with self.assertRaises(ValueError):
            await runner.run('run')


if __name__ == '__main__':
    unittest.main()
