"""Offline safety/resumption regressions; no GPU, model, or external API calls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.t053 import judge as j
from src.t053 import runtime as r


PAYLOAD = dict(model='gpt-6-luna', messages=[dict(role='user', content='test')], max_tokens=512, temperature=0)


def reply(score=1):
    return json.dumps(dict(choices=[dict(message=dict(content=json.dumps(dict(binary_correctness=score))),
                                         finish_reason='stop')], usage=dict(prompt_tokens=8, completion_tokens=4))).encode()


class FakeClock:
    def __init__(self): self.now = 100.
    def __call__(self): return self.now
    def sleep(self, seconds): self.now += seconds


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes); self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=self))
    def with_options(self, **kwargs): return self
    def create(self, **payload):
        self.calls.append(payload)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception): raise outcome
        return SimpleNamespace(http_response=SimpleNamespace(content=outcome), status_code=200)
    def close(self): pass


class RateLimitError(Exception):
    def __init__(self): self.response = SimpleNamespace(content=b'{"error":"limited"}', status_code=429)


class APIConnectionError(Exception): pass


class DurableJudgeTests(unittest.TestCase):
    def journal(self, base, clock):
        return j.Journal(dict(deadline_unix=10000, max_judge_requests=30), 'plan', art=base/'art',
                         out=base/'out', min_interval=0, sleep=clock.sleep, clock=clock)

    def test_rate_limit_backoff_and_replay_are_durable(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); clock = FakeClock(); journal = self.journal(base, clock)
            client = FakeClient([RateLimitError(), RateLimitError(), reply()])
            journal.request(client, 'case', PAYLOAD)
            self.assertEqual(len(client.calls), 3)
            self.assertEqual(clock.now, 190.)  # 30 then 60 seconds; no real sleeping.
            restored = self.journal(base, clock)
            forbidden = FakeClient([])
            restored.request(forbidden, 'case', PAYLOAD)
            self.assertEqual(forbidden.calls, [])
            self.assertEqual([e['status_code'] for e in restored.ends.values()], [429, 429, 200])

    def test_connection_retry_limit_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); clock = FakeClock(); journal = self.journal(base, clock)
            client = FakeClient([APIConnectionError(), APIConnectionError(), APIConnectionError()])
            with self.assertRaisesRegex(RuntimeError, 'unresolved'):
                journal.request(client, 'case', PAYLOAD)
            self.assertEqual(clock.now, 112.)
            restored = self.journal(base, clock)
            with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                restored.request(FakeClient([]), 'case', PAYLOAD)
            self.assertEqual(len(restored.starts), 3)

    def test_invalid_and_boolean_labels_are_not_scientific_zeroes(self):
        for data in (b'{"choices":[]}', reply(True), reply(0.5)):
            with self.assertRaises(RuntimeError): j.inspect_response(data, 200)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); clock = FakeClock(); journal = self.journal(base, clock)
            with self.assertRaises(RuntimeError): journal.request(FakeClient([reply(True)]), 'case', PAYLOAD)
            with self.assertRaisesRegex(RuntimeError, 'invalid'):
                self.journal(base, clock)

    def test_cache_identity_preserves_evidence_answer_and_pdf(self):
        case = dict(input=dict(doc_id='a.pdf', question='Q', answer='42', evidence_pages=[1]), pdf_sha256='a')
        identity = j.cache_identity(case, '42')
        for changed in (dict(case, pdf_sha256='b'), dict(case, input=dict(case['input'], evidence_pages=[2])),
                        dict(case, input=dict(case['input'], answer='43'))):
            self.assertNotEqual(identity, j.cache_identity(changed, '42'))

    def test_full_grading_reuses_identical_answer_and_resumes_without_http(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); out, art = base/'out', base/'art'; out.mkdir(); art.mkdir()
            case = dict(sample_id='sample', split='formal', pdf_sha256='pdf',
                        input=dict(doc_id='a.pdf', question='What?', answer='42', evidence_pages=[1]))
            j.append(art/'cases.jsonl', case)
            plan = dict(arms=['a', 'b', 'c'], cases_path=str(art/'cases.jsonl'), deadline_unix=time.time()+1000,
                        max_judge_requests=30, manifest={str(art/'cases.jsonl'): r.sha(art/'cases.jsonl')})
            r.save(out/'plan.json', plan); ph = r.sha(out/'plan.json')
            for arm in plan['arms']:
                j.append(out/'arms'/arm/'results.jsonl', dict(sample_id='sample', arm=arm, split='formal',
                         plan_sha256=ph, pdf_sha256='pdf', predicted_answer='42' if arm != 'c' else '',
                         execution_status='success' if arm != 'c' else 'failed', outcome_known=True))
            client = FakeClient([reply()])
            with contextlib.redirect_stdout(io.StringIO()):
                result = j.grade_available(out=out, art=art, min_interval=0, client_factory=lambda: client)
                again = j.grade_available(out=out, art=art, min_interval=0,
                                          client_factory=lambda: self.fail('Resume opened a client'))
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(result['judgment_count'], 3)
            self.assertEqual(again['physical_judge_requests'], 1)
            labels = j.rows(out/'judgments.jsonl')
            self.assertEqual([label['judgment_source'] for label in labels],
                             ['standing_evaluator', 'same_answer_cache', 'execution_failure_zero'])
            # Altering a cached score cannot survive replay against persisted HTTP bytes.
            labels[0]['score'] = 0
            with self.assertRaises(ValueError):
                j.validate_label(labels[0], j.rows(out/'arms/a/results.jsonl')[0], case, ph)


class ServiceSafetyTests(unittest.TestCase):
    def test_exact_memory_margin_and_preflight_refusal_do_not_launch(self):
        self.assertFalse(r.memory_feasible('2, 49140, 22514, 100', fraction=.48)['feasible'])
        self.assertTrue(r.memory_feasible('2, 49140, 22514, 100', fraction=.47)['feasible'])
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with patch.object(r, 'snapshot', return_value='2, 49140, 30000, 100'), \
                 patch.object(r.subprocess, 'Popen') as launch, patch.object(r, 'verify_weights') as weights:
                config = r.ServiceConfig(deadline_unix=time.time()+1000)
                with self.assertRaisesRegex(RuntimeError, 'Insufficient'): r.serve(config, art=base/'art', out=base/'out')
                launch.assert_not_called(); weights.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, 'already attempted'): r.serve(config, art=base/'art', out=base/'out')

    def test_terminal_markers_must_match_owner_and_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); out = base/'out'; out.mkdir(); ready = base/'ready'; ready.write_text('ready')
            r.save(out/'plan.json', dict(service_identity=dict(pid=10, service_ready_sha256=r.sha(ready))))
            ph = r.sha(out/'plan.json')
            r.save(out/'workflow_started.json', dict(plan_sha256=ph, unix=20))
            r.save(out/'generation_complete.json', dict(plan_sha256='foreign', unix=30))
            self.assertEqual(r.workflow_state(out, ready, 10, 10), 'running')
            r.save(out/'generation_complete.json', dict(plan_sha256=ph, unix=30))
            self.assertEqual(r.workflow_state(out, ready, 10, 10), 'generation_complete')
            self.assertEqual(r.workflow_state(out, ready, 11, 10), 'unstarted')


if __name__ == '__main__': unittest.main()
