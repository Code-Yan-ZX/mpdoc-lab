"""CPU-only adapter differential and failure-boundary tests; no model calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src.t057.extractor import (
    BridgeAbort, ExtractorConfig, OFFICIAL_SOURCES, _load_official,
    extract_page, prepare_evidence_context, source_inventory,
)


LAYOUT = "<|box_start|>0 0 1000 1000<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>"
FINAL = '```json\n[{"evidence":"model evidence", "bbox":[100,100,900,900]}]\n```'
TOOL = '<tool_call>{"name":"image_zoom_and_ocr_tool","arguments":{"label":"table","bbox":[100,100,900,900],"angle":90,"type":"region"}}</tool_call>'


class FakeRecorder:
    def __init__(self, extractor_outputs, fail_role=None, fail_exception=None):
        self.outputs = list(extractor_outputs)
        self.calls = []
        self.fail_role = fail_role
        self.fail_exception = fail_exception

    def post_json(self, endpoint, payload, role, stage):
        self.calls.append({"endpoint": endpoint, "payload": copy.deepcopy(payload),
                           "role": role, "stage": stage})
        if role == self.fail_role:
            raise self.fail_exception
        if role == "extractor":
            content = self.outputs.pop(0)
        else:
            text = " ".join(p.get("text", "") for m in payload["messages"]
                            if isinstance(m.get("content"), list) for p in m["content"])
            content = LAYOUT if "Layout Detection" in text else "raw evidence"
        return {"id": f"fake-{len(self.calls)}", "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}


class ExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = self.root / "page_3.png"
        Image.new("RGB", (256, 192), (251, 250, 249)).save(self.image)
        self.config = ExtractorConfig("http://invalid/extractor", "trained-author-4b",
                                      "http://invalid/mineru", "real-mineru-1.2b", seed=13)

    def tearDown(self):
        self.temp.cleanup()

    def extract(self, recorder, **kw):
        args = dict(sample_id="cpu-fixture", page_id=3, question="Read the relevant evidence.",
                    image_path=str(self.image), work_dir=str(self.root / "page"),
                    config=self.config, recorder=recorder, execute=True)
        args.update(kw)
        return extract_page(**args)

    def test_real_upstream_tool_loop_and_final_raw_ocr_context(self):
        recorder = FakeRecorder([TOOL, FINAL])
        # Constructors must never create hidden clients, including /v1/models.
        with patch("httpx.Client", side_effect=AssertionError("hidden HTTP client")):
            page = self.extract(recorder)
            context = prepare_evidence_context(sample_id="cpu-fixture", pages=[page],
                work_dir=str(self.root / "context"), config=self.config, recorder=recorder, execute=True)
        self.assertEqual(page["status"], "success")
        self.assertEqual(page["episodes"], 1)
        self.assertEqual([c["role"] for c in recorder.calls],
                         ["extractor", "mineru", "mineru", "extractor", "mineru", "mineru"])
        self.assertEqual(len({c["stage"] for c in recorder.calls}), 6)
        self.assertEqual(recorder.calls[0]["payload"]["temperature"], 1.0)
        self.assertEqual(recorder.calls[0]["payload"]["max_tokens"], 8192)
        self.assertNotIn("chat_template_kwargs", recorder.calls[0]["payload"])
        self.assertEqual(recorder.calls[1]["payload"]["vllm_xargs"]["no_repeat_ngram_size"], 100)
        self.assertEqual(context["evidence_pages"], [3])
        self.assertEqual(context["image_count"], 2)
        self.assertEqual(len(context["requests"]), 2)
        text = "".join(c.get("text", "") for c in context["content"])
        self.assertIn("**Raw OCR Content**: raw evidence", text)
        self.assertIn("**Model Comments**: model evidence", text)
        event = next(e for e in context["tool_events"] if e["event"] == "final_bbox_start")
        self.assertEqual(event["padding_ratio"], 0.15)
        # Differential check against untouched upstream context construction,
        # supplying the same known OCR result without networking.
        modules = _load_official(self.config)
        rag = modules.rag.RAGAgent.__new__(modules.rag.RAGAgent)
        rag.use_page = rag.use_crop = rag.use_ocr = rag.use_ocr_both = True
        rag.use_page_ocr = rag.use_ocr_raw = False
        rag.max_page_pixels = self.config.max_page_pixels
        rag.max_crop_pixels = self.config.max_crop_pixels
        class KnownOCR:
            def extract_content_str(self, *args, **kw):
                return "raw evidence"
        modules.rag.MinerUBboxExtractor = KnownOCR
        expected = rag.build_context_message([modules.base.PageElement(**e) for e in page["elements"]])
        self.assertEqual(context["content"], expected)
        # Exact extraction result reuse issues no physical calls.
        again = self.extract(FakeRecorder([]))
        self.assertEqual(again, page)

    def test_legal_empty_uses_three_official_episodes_and_no_context_images(self):
        recorder = FakeRecorder(["```json\n[]\n```"] * 3)
        page = self.extract(recorder)
        self.assertEqual(page["status"], "success")
        self.assertTrue(page["empty_evidence"])
        self.assertFalse(page["parse_defaulted_empty"])
        self.assertEqual(page["parse_status"], "explicit_empty")
        self.assertEqual(page["episodes"], 3)
        self.assertEqual(len(recorder.calls), 3)
        context = prepare_evidence_context(sample_id="cpu-fixture", pages=[page],
            work_dir=str(self.root / "context"), config=self.config, recorder=recorder, execute=True)
        self.assertEqual(context["empty_pages"], [3])
        self.assertEqual(context["image_count"], 0)
        self.assertEqual(context["requests"], [])

    def test_malformed_final_keeps_author_fallback_but_discloses_parse_failure(self):
        # Upstream retries five times and returns [] after failed JSON parses.
        recorder = FakeRecorder(["```json\n[broken]\n```"] * 5)
        page = self.extract(recorder)
        self.assertEqual(page["status"], "success")
        self.assertTrue(page["empty_evidence"])
        self.assertTrue(page["parse_defaulted_empty"])
        self.assertEqual(page["parse_status"], "parse_failure_empty_fallback")
        self.assertEqual(len(recorder.calls), 5)
        context = prepare_evidence_context(sample_id="cpu-fixture", pages=[page],
            work_dir=str(self.root / "context"), config=self.config, recorder=recorder, execute=True)
        self.assertEqual(context["parse_defaulted_empty_pages"], [3])
        self.assertEqual(context["explicit_empty_pages"], [])
        self.assertEqual(context["requests"], [])

    def test_no_json_array_retains_original_three_episode_default_empty(self):
        raw = "The page may contain relevant information."
        recorder = FakeRecorder([raw] * 3)
        page = self.extract(recorder)
        self.assertEqual(page["status"], "success")
        self.assertTrue(page["parse_defaulted_empty"])
        self.assertEqual(page["parse_status"], "no_array_defaulted_empty")
        self.assertEqual(page["raw_final_response"], raw)
        self.assertEqual(page["evidence"], [])
        self.assertEqual(page["episodes"], 3)
        self.assertEqual(len(recorder.calls), 3)

    def test_author_missing_bbox_fallback_is_retained_and_disclosed(self):
        recorder = FakeRecorder(['```json\n[{"evidence":"model evidence"}]\n```'])
        page = self.extract(recorder)
        self.assertEqual(page["status"], "success")
        self.assertFalse(page["strict_schema_valid"])
        self.assertTrue(page["schema_issues"])
        self.assertEqual(page["elements"][0]["bbox"], [0, 0, 0, 0])
        self.assertEqual(page["elements"][0]["crop_path"], str(self.image))

    def test_unknown_mineru_call_escapes_all_nested_retries_and_restart(self):
        class UnknownOutcome(BaseException):
            pass
        recorder = FakeRecorder([TOOL], "mineru", UnknownOutcome("no durable response"))
        with self.assertRaises(UnknownOutcome):
            self.extract(recorder)
        self.assertEqual(len(recorder.calls), 2)
        self.assertFalse((self.root / "page/result.json").exists())
        with self.assertRaises(BridgeAbort):
            self.extract(recorder)
        self.assertEqual(len(recorder.calls), 2)

    def test_unknown_final_bbox_ocr_cannot_become_empty_raw_ocr_or_retry(self):
        class UnknownOutcome(BaseException):
            pass
        recorder = FakeRecorder([FINAL])
        page = self.extract(recorder)
        recorder.fail_role = "mineru"
        recorder.fail_exception = UnknownOutcome("unknown final bbox OCR")
        args = dict(sample_id="cpu-fixture", pages=[page],
                    work_dir=str(self.root / "context"), config=self.config,
                    recorder=recorder, execute=True)
        with self.assertRaises(UnknownOutcome):
            prepare_evidence_context(**args)
        self.assertEqual(len(recorder.calls), 2)
        self.assertFalse((self.root / "context/result.json").exists())
        with self.assertRaises(BridgeAbort):
            prepare_evidence_context(**args)
        self.assertEqual(len(recorder.calls), 2)

    def test_unexpected_transport_exception_and_unknown_usage_are_not_swallowed(self):
        recorder = FakeRecorder([TOOL], "extractor", RuntimeError("transport bug"))
        with self.assertRaises(BridgeAbort):
            self.extract(recorder)
        self.assertEqual(len(recorder.calls), 1)
        class NoUsage(FakeRecorder):
            def post_json(self, *args):
                out = super().post_json(*args)
                out.pop("usage")
                return out
        recorder = NoUsage([FINAL])
        with self.assertRaises(BridgeAbort):
            self.extract(recorder, work_dir=str(self.root / "no_usage"))
        self.assertEqual(len(recorder.calls), 1)

    def test_execution_guard_wrong_config_and_tampered_crop(self):
        recorder = FakeRecorder([FINAL])
        with patch("src.t057.extractor._load_official", side_effect=AssertionError("side effect")):
            with self.assertRaises(ValueError):
                self.extract(recorder, execute=False)
        self.assertFalse((self.root / "page").exists())
        page = self.extract(recorder)
        with self.assertRaises(BridgeAbort):
            self.extract(recorder, question="A different question")
        Path(page["elements"][0]["crop_path"]).write_bytes(b"tampered")
        with self.assertRaises(BridgeAbort):
            prepare_evidence_context(sample_id="cpu-fixture", pages=[page],
                work_dir=str(self.root / "context"), config=self.config, recorder=recorder, execute=True)
        self.assertEqual(len(recorder.calls), 1)

    def test_modified_official_source_fails_before_model_dispatch(self):
        source = Path(self.config.official_root)
        clone = self.root / "modified_official"
        clone.mkdir()
        (clone / ".git").symlink_to(source / ".git", target_is_directory=True)
        for rel in OFFICIAL_SOURCES:
            target = clone / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / rel).read_bytes())
        changed = clone / "src/agents/AgenticOCR.py"
        changed.write_text(changed.read_text() + "\n# changed\n")
        from dataclasses import replace
        altered = replace(self.config, official_root=str(clone))
        with self.assertRaises(BridgeAbort):
            source_inventory(altered)


if __name__ == "__main__":
    unittest.main()
