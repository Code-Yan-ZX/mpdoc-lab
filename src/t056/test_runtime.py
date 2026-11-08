"""CPU-only execution-contract tests: no network, service, GPU, or real judge."""
from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.t056 import runtime as runtime


class RuntimeContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='t056-runtime-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out, self.art = self.root / 'out', self.root / 'art'
        self.out.mkdir()
        self.art.mkdir()
        self.plan_path = self.out / 'plan.json'
        self.public = dict(sample_id='case-1', split='smoke', pdf_sha256='a' * 64,
                           input=dict(doc_id='fixture.pdf', question='What is the value?'))
        private = dict(self.public, input=dict(self.public['input'], answer='42', evidence_pages=[1]))
        for name, value in (('public.jsonl', self.public), ('private.jsonl', private)):
            (self.root / name).write_bytes(runtime.encoded(value) + b'\n')
        image = b'CPU fixture image bytes; never sent to a model'
        image_hash = hashlib.sha256(image).hexdigest()
        generation = dict(model='docmemo-model', n=1, max_tokens=128, temperature=.1)
        self.requests = []
        for arm in ('A', 'B'):
            payload = dict(generation, seed=7, messages=[dict(role='user', content=[
                dict(type='text', text=arm), dict(type='image_url', image_url=dict(
                    url='data:image/png;base64,' + base64.b64encode(image).decode()))])])
            self.requests.append(dict(sample_id='case-1', arm=arm, split='smoke', payload=payload,
                                      info=dict(pages=[1], image_sha256=[image_hash])))
        self.payload_path = self.root / 'payloads.jsonl'
        self.payload_path.write_bytes(b''.join(runtime.encoded(r) + b'\n' for r in self.requests))
        sources = [Path(runtime.__file__).resolve(), runtime.ROOT / 'src/t053/runtime.py',
                   runtime.ROOT / 'src/t053/judge.py', runtime.ROOT / 'src/t021_revision/response.py',
                   runtime.ROOT / 'evaluation/evaluate_responses.py', self.root / 'public.jsonl', self.payload_path]
        self.plan = dict(arms=['A', 'B'], public_cases_path=str(self.root / 'public.jsonl'),
                         cases_path=str(self.root / 'private.jsonl'), payloads_path=str(self.payload_path),
                         generation=generation, max_generation_requests=2, limits=dict(judge_http=2),
                         deadline_unix=time.time() + 3600, service_deadline_unix=time.time() + 2400,
                         manifest={str(p): runtime.sha(p) for p in sources},
                         private_manifest={str(self.root / 'private.jsonl'): runtime.sha(self.root / 'private.jsonl')})
        runtime.save(self.plan_path, self.plan)
        self.ph = runtime.sha(self.plan_path)

    def settle(self, index=0, raw='<answer>42</answer>', logical=True):
        request = self.requests[index]
        rid = str(index + 1)
        location = self.art / rid
        body = dict(choices=[dict(message=dict(content=raw), finish_reason='stop')],
                    usage=dict(prompt_tokens=10, completion_tokens=3, total_tokens=13))
        request_wire = runtime.standing.write_bytes(location.with_suffix('.request.gz'),
            gzip.compress(runtime.encoded(request['payload']), mtime=0))
        response_wire = runtime.standing.write_bytes(location.with_suffix('.response.gz'),
            gzip.compress(runtime.encoded(body), mtime=0))
        common = dict(request_id=rid, sample_id='case-1', arm=request['arm'], plan_sha256=self.ph,
                      payload_sha256=runtime.digest(request['payload']))
        start = dict(common, event='start', request=request_wire, image_sha256=request['info']['image_sha256'], unix=time.time())
        end = dict(common, event='end', outcome='received', response=response_wire, status_code=200,
                   seconds=.01, usage=body['usage'], unix=time.time())
        runtime.append(self.out / 'generation_requests.jsonl', start)
        runtime.append(self.out / 'generation_requests.jsonl', end)
        result = runtime.materialize(self.public, request, self.ph, end)
        if logical:
            runtime.append(self.out / 'arms' / request['arm'] / 'results.jsonl', result)
        return result

    @staticmethod
    def fake_judge(calls, *, failure=False):
        class Client:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self.create)))
            def with_options(self, **kwargs):
                assert kwargs['max_retries'] == 0
                return self
            def create(self, **payload):
                calls.append(payload)
                if failure:
                    raise RuntimeError('simulated uncertain transport outcome')
                data = runtime.encoded(dict(choices=[dict(message=dict(content='{"binary_correctness":1}'),
                    finish_reason='stop')], usage=dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)))
                return SimpleNamespace(http_response=SimpleNamespace(content=data), status_code=200)
            def close(self):
                pass
        return Client

    def test_source_and_data_freeze_fail_closed(self):
        self.assertEqual(runtime.check(self.plan_path)['planned_requests'], 2)
        with self.payload_path.open('ab') as handle:
            handle.write(b'\n')
        with self.assertRaisesRegex(ValueError, 'Frozen source/resource changed'):
            runtime.check(self.plan_path)
        self.plan['manifest'].pop(str(Path(runtime.__file__).resolve()))
        self.plan['manifest'][str(self.payload_path)] = runtime.sha(self.payload_path)
        runtime.save(self.plan_path, self.plan)
        with self.assertRaisesRegex(ValueError, 'Executable dependency'):
            runtime.check(self.plan_path)

    def test_wrong_plan_and_unknown_request_cannot_resume(self):
        runtime.append(self.out / 'generation_requests.jsonl',
            dict(event='start', request_id='x', plan_sha256='wrong'))
        with self.assertRaisesRegex(ValueError, 'Foreign physical'):
            runtime.check(self.plan_path)
        (self.out / 'generation_requests.jsonl').unlink()
        runtime.append(self.out / 'generation_requests.jsonl',
            dict(event='start', request_id='x', plan_sha256=self.ph))
        with self.assertRaisesRegex(RuntimeError, 'Unresolved/failed'):
            runtime.check(self.plan_path)

    def test_exact_wire_replay_and_materialized_tampering(self):
        self.settle(0)
        self.settle(1, 'unframed text')
        self.assertEqual(runtime.check(self.plan_path)['existing_results'], 2)
        path = self.out / 'arms/A/results.jsonl'
        result = runtime.rows(path)[0]
        result['predicted_answer'] = 'forged'
        path.write_bytes(runtime.encoded(result) + b'\n')
        with self.assertRaisesRegex(ValueError, 'exact response replay'):
            runtime.check(self.plan_path)

    def test_settled_response_recovers_without_running_service(self):
        self.settle(0, logical=False)
        self.settle(1, logical=False)
        with patch.object(runtime, '_owned_identity', side_effect=AssertionError('must replay from disk')):
            state = asyncio.run(runtime.generate(self.plan_path, art=self.art))
        self.assertTrue(state['all_generated'])
        self.assertEqual(state['physical_generation_requests'], 2)
        self.assertEqual(runtime.check(self.plan_path)['existing_results'], 2)

    def test_standing_judge_failure_zero_cache_and_physical_accounting(self):
        self.settle(0)
        self.settle(1, 'unframed text')
        calls = []
        summary = runtime.grade(self.plan_path, art=self.art, client_factory=self.fake_judge(calls))
        self.assertEqual(summary['judgment_count'], 2)
        self.assertEqual(len(calls), 1)
        labels = runtime.rows(self.out / 'judgments.jsonl')
        self.assertEqual([(x['score'], x['judgment_source']) for x in labels],
                         [(1, 'standing_evaluator'), (0, 'execution_failure_zero')])
        runtime.grade(self.plan_path, art=self.art,
                      client_factory=lambda: self.fail('Existing exact judgments must replay'))
        account = runtime.account(self.plan_path, art=self.art)
        self.assertEqual(account['generation']['physical_requests'], 2)
        self.assertEqual(account['generation']['known_usage']['total_tokens'], 26)
        self.assertEqual(account['judge']['physical_requests'], 1)
        self.assertEqual(account['judge']['unknown_usage_requests'], 0)

    def test_unknown_judge_never_retries_or_becomes_zero(self):
        self.settle(0)
        calls = []
        with self.assertRaises((ValueError, RuntimeError)):
            runtime.grade(self.plan_path, art=self.art, client_factory=self.fake_judge(calls, failure=True))
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.out / 'judgments.jsonl').exists())
        events = runtime.rows(self.out / 'judge_requests.jsonl')
        self.assertFalse(events[-1]['retryable'])
        with self.assertRaisesRegex(RuntimeError, 'requires review'):
            runtime.grade(self.plan_path, art=self.art, client_factory=lambda: self.fail('No retry'))

    def test_explicit_execution_guard_and_import_have_no_launch_side_effects(self):
        for mode in ('serve', 'workflow', 'grade'):
            proc = subprocess.run([sys.executable, '-m', 'src.t056.runtime', mode,
                                   '--plan', '/nonexistent/plan.json'], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn('requires explicit --execute', proc.stderr)
        code = ('import subprocess, urllib.request; '
                'subprocess.Popen=lambda *a,**k: (_ for _ in ()).throw(RuntimeError("launch")); '
                'urllib.request.urlopen=lambda *a,**k: (_ for _ in ()).throw(RuntimeError("network")); '
                'import src.t056.runtime')
        proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_judge_budget_is_checked_before_request(self):
        self.plan['limits']['judge_http'] = 1
        runtime.save(self.plan_path, self.plan)
        self.ph = runtime.sha(self.plan_path)
        journal = runtime.SingleAttemptJournal(self.plan, self.ph, out=self.out, art=self.art, min_interval=0)
        calls = []
        payload = dict(model='gpt-6-luna', messages=[], max_tokens=512, temperature=0)
        journal.request(self.fake_judge(calls)(), 'first', payload)
        with self.assertRaisesRegex(RuntimeError, 'limit reached'):
            journal.request(self.fake_judge(calls)(), 'second', payload)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
