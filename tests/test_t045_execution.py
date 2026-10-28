"""CPU-only execution protection for T045; all HTTP clients are mocked."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.t045 import runner, grade
from src.t045.common import encoded, rows, save, sha


class Fixture(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "out"
        self.art = self.root / "art"
        self.out.mkdir(); self.art.mkdir()
        for module in (runner, grade):
            for name, value in (("OUT", self.out), ("ART", self.art)):
                item = patch.object(module, name, value)
                item.start(); self.addCleanup(item.stop)
        self.pdf = self.root / "source.pdf"; self.pdf.write_bytes(b"frozen synthetic PDF")
        self.summary = self.root / "summary.json"; self.summary.write_bytes(b'{"pages":{}}')
        self.case = dict(sample_id="synthetic", dataset_index=0, split="formal", group="single", seed=45,
                         input=dict(doc_id="source.pdf", question="What value?", answer="PRIVATE_GT", evidence_pages=[99]),
                         candidate_pages=[1], pdf_path=str(self.pdf), pdf_sha256=sha(self.pdf),
                         summary_path=str(self.summary), summary_sha256=sha(self.summary))
        self.plan = dict(arms=["A_sd"], deadline_unix=time.time()+3600, max_calls_per_sample=5,
                         max_generation_requests=20, endpoint="http://127.0.0.1:9999/v1",
                         _case_resources={"synthetic": {str(self.pdf): sha(self.pdf)}})
        self.ph = "fixture-plan"

    def client(self, status=200, body=None):
        body = body if body is not None else dict(
            choices=[dict(index=i, message=dict(content='<answer>37</answer>'), finish_reason="stop")
                     for i in range(8)], usage=dict(prompt_tokens=10, completion_tokens=16, total_tokens=26))
        response = SimpleNamespace(status_code=status, json=lambda: body, text=json.dumps(body))
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.post = AsyncMock(return_value=response)
        return client

    def freeze_fixture(self):
        casepath = self.art / "cases.jsonl"
        casepath.write_bytes(encoded(self.case)+b"\n")
        source = self.root / "source.py"; source.write_bytes(b"# frozen synthetic source\n")
        prepared = self.root / "cards.json"; prepared.write_bytes(b'{"cards":{}}')
        absent = self.root / "previously_absent.txt"
        plan = dict(self.plan, cases_path=str(casepath), cases_sha256=sha(casepath))
        plan.pop("_case_resources")
        save(self.out / "plan.json", plan)
        save(self.out / "freeze.json", dict(plan_sha256=sha(self.out / "plan.json"),
            sources={str(source): sha(source)}, prepared_resources={str(prepared): sha(prepared)},
            case_resources=self.plan["_case_resources"], absent_paths=[str(absent)]))
        return source, prepared, absent


class GlobalStop(Fixture):
    async def test_global_budget_does_not_materialize_unrun_sample_as_zero(self):
        method = AsyncMock(side_effect=runner.StudyBudgetExceeded("global deadline"))
        second = dict(self.case, sample_id="never_started")
        with patch.object(runner, "load_plan", return_value=(self.plan, self.ph, [self.case, second])), \
             patch.object(runner, "simple", method):
            with self.assertRaises(runner.StudyBudgetExceeded):
                await runner.worker("A_sd", "formal")
        self.assertFalse((self.out / "arms/A_sd/results.jsonl").exists())
        events = rows(self.out / "arms/A_sd/samples.jsonl")
        self.assertEqual([(r["sample_id"], r["event"]) for r in events], [("synthetic", "start")])
        self.assertEqual(method.await_count, 1)

    async def test_service_failure_stops_without_known_zero(self):
        with patch.object(runner, "load_plan", return_value=(self.plan, self.ph, [self.case])), \
             patch.object(runner, "simple", AsyncMock(side_effect=runner.ServiceFailure("HTTP500"))):
            with self.assertRaises(runner.ServiceFailure):
                await runner.worker("A_sd", "formal")
        self.assertFalse((self.out / "arms/A_sd/results.jsonl").exists())

    async def test_total_budget_refuses_http_before_dispatch(self):
        self.plan["max_generation_requests"] = 0
        with patch("httpx.AsyncClient", side_effect=AssertionError("unexpected HTTP")):
            with self.assertRaises(runner.StudyBudgetExceeded):
                await runner.Recorder(self.plan, self.ph, self.case, "A_sd").complete(
                    dict(messages=[dict(role="user", content="synthetic")]))
        self.assertFalse((self.out / "generation_requests.jsonl").exists())


class FrozenInputs(Fixture):
    async def test_source_and_prepared_hash_changes_are_rejected(self):
        source, prepared, _ = self.freeze_fixture()
        runner.load_plan()
        for path, message in ((source, "frozen source"), (prepared, "prepared source input")):
            original = path.read_bytes()
            path.write_bytes(original+b"changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                runner.load_plan()
            path.write_bytes(original)

    async def test_previously_absent_source_cannot_appear_silently(self):
        _, _, absent = self.freeze_fixture()
        absent.write_text("new OCR text would change model input")
        with self.assertRaisesRegex(ValueError, "Previously absent"):
            runner.load_plan()

    async def test_per_case_source_change_rejected_before_sample_start(self):
        self.pdf.write_bytes(b"changed PDF")
        method = AsyncMock()
        with patch.object(runner, "load_plan", return_value=(self.plan, self.ph, [self.case])), \
             patch.object(runner, "simple", method):
            with self.assertRaisesRegex(ValueError, "per-case source resource"):
                await runner.worker("A_sd", "formal")
        method.assert_not_awaited()
        self.assertFalse((self.out / "arms/A_sd/samples.jsonl").exists())


class PhysicalRequests(Fixture):
    async def test_fixed_model_and_budget_normalization_preserve_native_sampling(self):
        public = runner.public_case(dict(self.case, old_prediction="PRIVATE_OLD", support_pages=[123], score=1))
        self.assertEqual(public["input"], dict(doc_id="source.pdf", question="What value?"))
        self.assertNotIn("PRIVATE_", str(public))
        original = dict(model="a-different-model", max_tokens=999999, max_completion_tokens=999999,
                        stream=True, n=8, temperature=.7, seed=999,
                        chat_template_kwargs=dict(enable_thinking=True),
                        messages=[dict(role="user", content=public["input"]["question"])])
        saved = deepcopy(original)
        client = self.client()
        recorder = runner.Recorder(self.plan, self.ph, self.case, "B_doclens")
        with patch("httpx.AsyncClient", return_value=client):
            await recorder.complete(original, stage="doclens/AnswerSampler")
        sent = client.post.call_args.kwargs["json"]
        self.assertEqual(original, saved)
        self.assertEqual((sent["model"], sent["max_tokens"], sent["seed"]), ("docmemo-model", 16384, 45))
        self.assertFalse(sent["stream"])
        self.assertFalse(sent["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual((sent["n"], sent["temperature"]), (8, .7))
        self.assertNotIn("max_completion_tokens", sent)
        self.assertNotIn("PRIVATE_", json.dumps(sent))
        events = rows(self.out / "generation_requests.jsonl")
        self.assertEqual([r["event"] for r in events], ["start", "end"])
        with gzip.open(events[0]["request"]["path"], "rt") as handle:
            self.assertEqual(json.load(handle), sent)
        self.assertEqual(recorder.summary()["completion_tokens"], 16)

    async def test_http500_is_received_service_failure_not_unknown_or_retried(self):
        client = self.client(500, {"error": "synthetic service failure"})
        with patch("httpx.AsyncClient", return_value=client):
            with self.assertRaises(runner.ServiceFailure):
                await runner.Recorder(self.plan, self.ph, self.case, "A_sd").complete(
                    dict(messages=[dict(role="user", content="synthetic")]))
        self.assertEqual(client.post.await_count, 1)
        events = rows(self.out / "generation_requests.jsonl")
        self.assertEqual([r["event"] for r in events], ["start", "end"])
        self.assertEqual(events[-1]["outcome"], "received")

    async def test_transport_unknown_is_preserved_and_not_retried(self):
        client = self.client(); client.post.side_effect = TimeoutError("synthetic timeout")
        with patch("httpx.AsyncClient", return_value=client):
            with self.assertRaises(runner.OutcomeUnknown):
                await runner.Recorder(self.plan, self.ph, self.case, "A_sd").complete(
                    dict(messages=[dict(role="user", content="synthetic")]))
        self.assertEqual(client.post.await_count, 1)
        events = rows(self.out / "generation_requests.jsonl")
        self.assertEqual(events[-1]["outcome"], "unknown")
        self.assertIsNone(events[-1]["usage"])


class JudgeContract(Fixture):
    async def test_judge_connection_retry_is_bounded_and_both_attempts_retained(self):
        failure = type("APIConnectionError", (Exception,), {})
        client = MagicMock()
        client.chat.completions.create.side_effect = failure("synthetic connection loss")
        journal = grade.Journal(self.ph)
        with self.assertRaises(failure):
            journal.request(client, "synthetic", dict(model="gpt-6-luna", max_tokens=512, temperature=0,
                                                      messages=[dict(role="user", content="synthetic")]))
        self.assertEqual(client.chat.completions.create.call_count, 2)
        events = rows(self.out / "judge_requests.jsonl")
        self.assertEqual([r["event"] for r in events], ["start", "end", "start", "end"])
        self.assertEqual([r["attempt"] for r in events if r["event"] == "start"], [1, 2])
        self.assertEqual(len({r["request_id"] for r in events}), 2)
        self.assertFalse(grade.valid_judgment(dict(score=0, explanation="Evaluation error: connection loss")))


if __name__ == "__main__":
    unittest.main()
