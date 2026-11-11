"""Offline HTTP mocks: exact reuse, logical cost, known/unknown outcomes.

No model, GPU, socket, external endpoint, or real experiment artifact is used.
"""
from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.t060 import client
from src.t060.common import answer_result, rows


GOOD = {"choices": [{"message": {"content": '{"answer":"15%"}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}
CASE = {"sample_id": "offline-case", "question": "What is the percentage?", "n_pages": 10,
        "pdf_path": "/never/opened.pdf", "pdf_sha256": "fake-source", "split": "smoke"}


class FakeResponse:
    def __init__(self, body, status_code=200):
        self.body, self.status_code = body, status_code
        self.text = json.dumps(body)
        self.content = self.text.encode()

    def json(self):
        return copy.deepcopy(self.body)


class FakeHTTP:
    def __init__(self):
        self.requests = []
        self.body = copy.deepcopy(GOOD)
        self.status_code = 200
        self.error = None

    def post(self, url, json):
        self.requests.append({"url": url, "payload": copy.deepcopy(json)})
        if self.error is not None:
            raise self.error
        return FakeResponse(self.body, self.status_code)

    def close(self):
        pass


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.http = FakeHTTP()
        self.plan = {"seed": 123, "endpoint": "http://unused.invalid/v1", "model_alias": "fake",
                     "deadline_unix": time.time() + 60,
                     "limits": {"generation_http": 20, "max_tokens": 2048, "max_images": 5,
                                "image_long_edge": 1024, "calls_per_arm_case": 6}}
        self.patches = [patch.object(client, "ART", self.root / "art"),
                        patch.object(client, "OUT", self.root / "out"),
                        patch.dict(sys.modules, {"httpx": SimpleNamespace(Client=lambda **kw: self.http)})]
        for item in self.patches:
            item.start()
        self.api = client.API(self.plan, "frozen-offline-hash")
        # Preserve page identity/order in the payload without rendering a PDF.
        self.parts = patch.object(self.api, "parts", side_effect=lambda case, pages, images: (
            [{"type": "text", "text": "mock page " + str(p)} for p in pages],
            [{"path": "mock", "width": 100, "height": 100, "pixels": 10000} for _ in pages]))
        self.parts.start()

    def tearDown(self):
        self.parts.stop()
        self.api.close()
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def events(self):
        return rows(self.root / "out/generation_requests.jsonl")

    def test_shared_preparation_reuses_physical_call_but_charges_both_logical_calls(self):
        first, second = self.api.scoped(CASE, "a"), self.api.scoped(CASE, "b")
        a = first.ask(CASE, "shared_prepare", "same prompt", [1, 2])
        b = second.ask(CASE, "shared_prepare", "same prompt", [1, 2])
        self.assertFalse(a["cached"])
        self.assertTrue(b["cached"])
        self.assertEqual(a["request_id"], b["request_id"])
        self.assertEqual(len(self.http.requests), 1)
        self.assertEqual(first.calls[0]["usage"], GOOD["usage"])
        self.assertEqual(second.calls[0]["usage"], GOOD["usage"])
        self.assertEqual(len(self.events()), 2)

    def test_stage_changes_seed_and_prevents_collapsing_repeated_sampling(self):
        for index in range(3):
            self.api.ask(CASE, f"sample_{index}", "same prompt", [1, 2], temperature=.7)
        seeds = {r["payload"]["seed"] for r in self.http.requests}
        self.assertEqual(len(seeds), 3)
        self.assertEqual(len(self.http.requests), 3)

    def test_page_order_changes_payload_even_with_same_stage_seed(self):
        first = self.api.ask(CASE, "sample_0", "same prompt", [1, 2])
        second = self.api.ask(CASE, "sample_0", "same prompt", [2, 1])
        self.assertNotEqual(first["request_id"], second["request_id"])
        self.assertEqual(self.http.requests[0]["payload"]["seed"], self.http.requests[1]["payload"]["seed"])

    def test_cached_calls_still_consume_per_arm_logical_budget(self):
        scoped = self.api.scoped(CASE, "a")
        for _ in range(6):
            scoped.ask(CASE, "same", "same", [])
        with self.assertRaises(RuntimeError):
            scoped.ask(CASE, "same", "same", [])
        self.assertEqual(len(self.http.requests), 1)
        self.assertEqual(len(scoped.calls), 6)

    def test_timeout_never_retries_same_payload_and_unrelated_work_remains_possible(self):
        self.http.error = OSError("synthetic timeout")
        with self.assertRaises(client.UnknownOutcome):
            self.api.ask(CASE, "unknown", "same", [])
        self.http.error = None
        with self.assertRaises(client.UnknownOutcome):
            self.api.ask(CASE, "unknown", "same", [])
        self.assertEqual(len(self.http.requests), 1)
        result = self.api.ask(CASE, "different", "different", [])
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(len(self.http.requests), 2)
        self.assertEqual([e["outcome"] for e in self.events() if e["event"] == "end"], ["unknown", "received"])

    def test_resume_preserves_unknown_payload_without_resending_it(self):
        self.http.error = OSError("synthetic disconnect")
        with self.assertRaises(client.UnknownOutcome):
            self.api.ask(CASE, "unknown", "same", [])
        self.http.error = None
        resumed = client.API(self.plan, "frozen-offline-hash")
        with patch.object(resumed, "parts", return_value=([], [])):
            with self.assertRaises(client.UnknownOutcome):
                resumed.ask(CASE, "unknown", "same", [])
        resumed.close()
        self.assertEqual(len(self.http.requests), 1)

    def test_cached_wire_corruption_is_rejected_before_any_new_request(self):
        self.api.ask(CASE, "same", "same", [])
        end = self.events()[-1]
        Path(end["response_path"]).write_bytes(gzip.compress(b'{"changed": true}'))
        with self.assertRaises(ValueError):
            self.api.ask(CASE, "same", "same", [])
        self.assertEqual(len(self.http.requests), 1)

    def test_received_http_error_is_known_and_is_not_retried(self):
        self.http.status_code = 500
        self.http.body = {"error": {"message": "synthetic failure"}}
        first = self.api.ask(CASE, "error", "same", [])
        second = self.api.ask(CASE, "error", "same", [])
        self.assertNotEqual(first["finish_reason"], "stop")
        self.assertTrue(second["cached"])
        self.assertEqual(len(self.http.requests), 1)
        ends = [e for e in self.events() if e["event"] == "end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["outcome"], "received")

    def test_malformed_received_schema_has_one_known_end_not_transport_unknown(self):
        self.http.body = {"choices": [None], "usage": GOOD["usage"]}
        error = None
        try:
            result = self.api.ask(CASE, "bad_schema", "same", [])
            self.assertNotEqual(result["finish_reason"], "stop")
        except Exception as exc:
            error = exc
        self.assertNotIsInstance(error, client.UnknownOutcome)
        ends = [e for e in self.events() if e["event"] == "end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["outcome"], "received")

    def test_missing_usage_is_explicit_without_being_silently_charged_zero(self):
        self.http.body = copy.deepcopy(GOOD)
        self.http.body.pop("usage")
        result = self.api.ask(CASE, "no_usage", "same", [])
        self.assertFalse(result.get("usage_valid", True))
        self.assertIsNone(result["usage"])
        self.assertEqual(result["finish_reason"], "stop")

    def test_inconsistent_usage_is_marked_unidentified(self):
        self.http.body = copy.deepcopy(GOOD)
        self.http.body["usage"]["total_tokens"] = 99
        result = self.api.ask(CASE, "bad_usage", "same", [])
        self.assertFalse(result.get("usage_valid", True))

    def test_private_label_fields_cannot_reach_payload(self):
        for key in ("answer", "evidence_pages", "historical_scores"):
            with self.assertRaises(ValueError):
                self.api.ask({**CASE, key: "private"}, "no", "same", [])
        self.assertEqual(self.http.requests, [])

    def test_invalid_page_indices_do_not_truncate_to_valid_pages(self):
        for page in (True, 1.9, 0, 11):
            with self.assertRaises(ValueError):
                self.api.ask(CASE, "invalid", "same", [page])
        self.assertEqual(self.http.requests, [])

    def test_image_limits_and_artifact_ownership(self):
        from PIL import Image
        self.parts.stop()
        image = self.root / "art/large.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (2000, 1200), "white").save(image)
        _, inventory = self.api.parts(CASE, [1], [str(image)])
        self.assertEqual(len(inventory), 1)
        self.assertLessEqual(inventory[0]["width"], 1024)
        self.assertLessEqual(inventory[0]["height"], 1024)
        with self.assertRaises(ValueError):
            self.api.parts(CASE, [1], [str(image)] * 6)
        outside = self.root / "outside.png"
        Image.new("RGB", (2, 2)).save(outside)
        with self.assertRaises(ValueError):
            self.api.parts(CASE, [1], [str(outside)])


class FinalAnswerTests(unittest.TestCase):
    def test_empty_nonfinite_and_boolean_answers_are_not_valid(self):
        for answer in ("", "  ", float("nan"), float("inf"), True, False):
            result = answer_result({"parsed": {"answer": answer}, "finish_reason": "stop"})
            self.assertFalse(result["valid"], repr(answer))

    def test_finite_numeric_answer_and_zero_are_valid(self):
        for answer in (0, 1.5, "15%"):
            result = answer_result({"parsed": {"answer": answer}, "finish_reason": "stop"})
            self.assertTrue(result["valid"])


if __name__ == "__main__":
    unittest.main()
