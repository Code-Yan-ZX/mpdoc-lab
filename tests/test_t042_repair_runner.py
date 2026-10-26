"""Independent, CPU-only input and journal checks; HTTP is always mocked."""

import base64
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from src.t021_revision.response import extract_final
from src.t042_repair import runner
from src.t042 import runner as frozen_runner


class RunnerInputs(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = []
        image_parts = []
        for page in (7, 2, 11):
            content = f"distinct-image-for-page-{page}".encode()
            path = self.root / f"{page}.png"
            path.write_bytes(content)
            self.images.append({"page": page, "path": str(path), "sha256": runner.sha(path)})
            image_parts.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(content).decode(), "detail": "high"}})
        self.original = {
            "model": "fixed-backbone", "max_tokens": 16384, "temperature": .1, "top_p": .001,
            "chat_template_kwargs": {"enable_thinking": False}, "seed": 101,
            "messages": [{"role": "user", "content": [{"type": "text", "text": (
                "Original final format instruction.\n<question>What is the fact?</question>\n"
                "<document_summary>Frozen navigation overview.</document_summary>\n"
                "<retrieved_pages>7, 2, 11</retrieved_pages>"
            )}] + image_parts}],
        }
        self.source = self.root / "original.json"
        self.source.write_bytes(runner.encoded(self.original))
        self.case = {
            "sample_id": "fake-case", "seed": 101, "pages_for_qa": [7, 2, 11], "images": self.images,
            "source_qa_payload_path": str(self.source),
            "input": {"question": "What is the fact?", "answer": "GT_SENTINEL_NOT_FOR_MODEL"},
            "analysis_input": {"answer": "ANALYSIS_SENTINEL_NOT_FOR_MODEL"},
            "historical_answer": "OLD_PREDICTION_NOT_FOR_MODEL",
        }

    def notes(self, keep=(True, True, True)):
        return [{"page": p, "keep_image": k, "notes": f"ALL_CLUES_PAGE_{p}"}
                for p, k in zip(self.case["pages_for_qa"], keep)]

    def test_a_exact_payload_and_source_bytes_unchanged(self):
        before = self.source.read_bytes()
        actual = runner.final_payload(self.case, "A", [])
        self.assertEqual(actual, self.original)
        self.assertEqual(runner.encoded(actual), before)
        self.assertEqual(self.source.read_bytes(), before)
        with self.assertRaises(ValueError):
            runner.final_payload(self.case, "A", self.notes())

    def test_page_budget_sampling_and_single_physical_image_match(self):
        for image in self.images:
            b = runner.page_payload(self.case, "B", image)
            c = runner.page_payload(self.case, "C", image)
            for payload in (b, c):
                self.assertEqual(payload["max_tokens"], 2048)
                self.assertEqual(payload["temperature"], .1)
                self.assertEqual(payload["top_p"], .001)
                self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(payload["seed"], 42001)
                parts = payload["messages"][0]["content"]
                self.assertEqual(len(parts), 2)
                self.assertIn(f"Physical PDF page: {image['page']}", parts[0]["text"])
                self.assertEqual(base64.b64decode(parts[1]["image_url"]["url"].split(",", 1)[1]),
                                 Path(image["path"]).read_bytes())
            self.assertEqual({k:v for k,v in b.items() if k != "messages"},
                             {k:v for k,v in c.items() if k != "messages"})

    def test_gt_and_old_answers_are_never_formatted_into_model_payloads(self):
        payloads = [runner.final_payload(self.case, arm, [] if arm == "A" else self.notes())
                    for arm in ("A", "B", "C")]
        payloads += [runner.page_payload(self.case, arm, im)
                     for arm in ("B", "C") for im in self.images]
        for payload in payloads:
            text = json.dumps(payload)
            self.assertNotIn("GT_SENTINEL", text)
            self.assertNotIn("ANALYSIS_SENTINEL", text)
            self.assertNotIn("OLD_PREDICTION", text)

    def test_filtering_images_preserves_all_notes_and_exact_page_association(self):
        result = runner.final_payload(self.case, "C", self.notes((False, True, False)))
        parts = result["messages"][0]["content"]
        text = "\n".join(p["text"] for p in parts if p["type"] == "text")
        for page in (7, 2, 11):
            self.assertIn(f"ALL_CLUES_PAGE_{page}", text)
        self.assertIn("<retrieved_pages>2\n</retrieved_pages>", parts[0]["text"])
        self.assertEqual(parts[2], {"type": "text", "text": "Physical PDF page 2."})
        self.assertEqual(parts[3], self.original["messages"][0]["content"][2])
        self.assertEqual(len(parts), 4)
        self.assertEqual(result["max_tokens"], 16384)
        self.assertIn("Frozen navigation overview.", parts[0]["text"])

    def test_all_filtered_still_passes_every_clue_without_images(self):
        result = runner.final_payload(self.case, "C", self.notes((False, False, False)))
        parts = result["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "text"])
        for page in (7, 2, 11):
            self.assertIn(f"ALL_CLUES_PAGE_{page}", parts[1]["text"])

    def test_missing_or_reordered_page_notes_are_rejected(self):
        for notes in (self.notes()[:2], list(reversed(self.notes()))):
            with self.assertRaises(ValueError):
                runner.final_payload(self.case, "C", notes)

    def test_original_final_parser_is_used_without_wrapper_changes(self):
        self.assertIs(runner.extract_final, extract_final)
        self.assertEqual(runner.extract_final("<answer>37</answer>", finish_reason="stop")["answer"], "37")
        self.assertNotEqual(runner.extract_final("<query_update>search</query_update>", finish_reason="stop")["status"], "success")

    def test_repair_payloads_are_byte_identical_to_original_builders(self):
        for arm in ('A', 'B', 'C'):
            notes = [] if arm == 'A' else self.notes((False, True, False))
            self.assertEqual(runner.encoded(runner.final_payload(self.case, arm, notes)),
                             frozen_runner.encoded(frozen_runner.final_payload(self.case, arm, notes)))
        for arm in ('B', 'C'):
            for image in self.images:
                self.assertEqual(runner.encoded(runner.page_payload(self.case, arm, image)),
                                 frozen_runner.encoded(frozen_runner.page_payload(self.case, arm, image)))


class DurableJournal(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch = patch.object(runner, "ART", self.root / "artifacts")
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.plan = {"output_dir": str(self.root / "out"), "max_generation_requests": 3,
                     "deadline_unix": time.time() + 3600, "endpoint": "http://must-never-be-contacted.invalid/v1"}
        self.payload = {"model": "mock", "messages": [{"role": "user", "content": "synthetic"}]}
        self.metadata = {"sample_id": "fake", "split": "formal", "arm": "B", "stage": "page", "page": 7}
        self.raw = runner.encoded({"choices": [{"message": {"content": "reading notes"}, "finish_reason": "stop"}],
                                   "usage": {"prompt_tokens": 10, "completion_tokens": 2}})

    def session(self, raw=None, status=200):
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.return_value.content = self.raw if raw is None else raw
        session.post.return_value.status_code = status
        return session

    def test_success_is_durable_before_reuse_and_never_resent(self):
        session = self.session()
        journal = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", return_value=session):
            result = journal.call("fake/B/page_7", self.payload, self.metadata)
        self.assertEqual(result[0], "reading notes")
        self.assertFalse(session.trust_env)
        self.assertEqual(session.post.call_count, 1)
        records = runner.rows(journal.path)
        self.assertEqual([r["event"] for r in records], ["start", "end"])
        self.assertEqual(Path(records[1]["response_path"]).read_bytes(), self.raw)
        resumed = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", side_effect=AssertionError("network during replay")):
            replay = resumed.call("fake/B/page_7", self.payload, self.metadata)
        self.assertEqual(result, replay)
        self.assertEqual(len(runner.rows(journal.path)), 2)

    def test_changed_request_never_reuses_or_resends_old_result(self):
        journal = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", return_value=self.session()):
            journal.call("fake/B/page_7", self.payload, self.metadata)
        changed = dict(self.payload, temperature=.7)
        with patch("requests.Session", side_effect=AssertionError("network on conflict")):
            with self.assertRaisesRegex(ValueError, "Reconstructed request differs"):
                runner.Journal(self.plan, "plan-hash").call("fake/B/page_7", changed, self.metadata)

    def test_unknown_transport_is_recorded_and_blocks_resumption(self):
        session = self.session()
        session.post.side_effect = TimeoutError("synthetic timeout")
        journal = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "Unknown generation outcome"):
                journal.call("fake/B/page_7", self.payload, self.metadata)
        self.assertEqual(session.post.call_count, 1)
        self.assertTrue(runner.rows(journal.path)[-1]["unknown_transport"])
        with self.assertRaisesRegex(RuntimeError, "no automatic resumption"):
            runner.Journal(self.plan, "plan-hash")

    def test_orphan_start_and_partial_jsonl_stop_without_network(self):
        path = Path(self.plan["output_dir"]) / "generation_requests.jsonl"
        runner.append(path, {"event": "start", "job_id": "orphan", "plan_sha256": "plan-hash"})
        with self.assertRaisesRegex(RuntimeError, "no automatic resumption"):
            runner.Journal(self.plan, "plan-hash")
        with path.open("ab") as f:
            f.write(b'{"partial":')
        with self.assertRaisesRegex(ValueError, "Truncated JSONL"):
            runner.Journal(self.plan, "plan-hash")

    def test_response_mutation_cannot_be_replayed(self):
        journal = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", return_value=self.session()):
            result = journal.call("fake/B/page_7", self.payload, self.metadata)
        Path(result[-1]["response_path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Durable response changed"):
            runner.Journal(self.plan, "plan-hash")

    def test_received_http_error_is_known_and_not_retried(self):
        session = self.session(raw=b'{"error":"synthetic bad request"}', status=400)
        journal = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", return_value=session):
            result = journal.call("fake/B/page_7", self.payload, self.metadata)
        self.assertFalse(result[3])
        self.assertFalse(result[-1]["unknown_transport"])
        with patch("requests.Session", side_effect=AssertionError("retry on HTTP error")):
            replay = runner.Journal(self.plan, "plan-hash").call("fake/B/page_7", self.payload, self.metadata)
        self.assertEqual(result, replay)

    def test_cache_http500_is_durable_then_stops_and_cannot_resume(self):
        raw = b'{"error":{"message":"Expected a cached item for mm_hash=synthetic"}}'
        session = self.session(raw=raw, status=500)
        journal = runner.Journal(self.plan, "plan-hash")
        with patch("requests.Session", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "stop without retry"):
                journal.call("fake/B/page_7", self.payload, self.metadata)
        self.assertEqual(session.post.call_count, 1)
        records = runner.rows(journal.path)
        self.assertEqual([r['event'] for r in records], ['start', 'end'])
        self.assertFalse(records[-1]['unknown_transport'])
        self.assertEqual(Path(records[-1]['response_path']).read_bytes(), raw)
        with patch("requests.Session", side_effect=AssertionError("network after infrastructure error")):
            with self.assertRaisesRegex(RuntimeError, "no automatic resumption"):
                runner.Journal(self.plan, "plan-hash")
            with self.assertRaisesRegex(RuntimeError, "no automatic resumption"):
                journal.call("fake/B/page_8", self.payload, self.metadata)

    def test_generic_http500_also_stops_without_retry(self):
        session = self.session(raw=b'{"error":{"message":"Internal server error"}}', status=500)
        with patch("requests.Session", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "HTTP 500 infrastructure failure"):
                runner.Journal(self.plan, "plan-hash").call("fake/B/page_7", self.payload, self.metadata)
        self.assertEqual(session.post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
