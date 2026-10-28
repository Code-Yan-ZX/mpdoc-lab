"""CPU-only DocLens bridge contracts; every completion is a synthetic fixture.

Run in the installed DocLens environment to exercise its actual agents and
image preparation without starting a model service or sending HTTP requests.
"""
import asyncio
import base64
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from src.t045 import doclens_adapter as adapter


class FatalRequest(BaseException):
    pass


class FakeRecorder:
    def __init__(self, failure=None):
        self.calls = []
        self.failure = failure

    async def complete(self, payload, stage, attempt=1):
        self.calls.append((payload, stage, attempt))
        if self.failure:
            raise self.failure
        if stage.endswith("PageNavigator"):
            text = '{"analysis":"fixture","located_pages":[1],"prediction":"37"}'
        elif stage.endswith("AnswerSampler"):
            text = '{"analysis":"fixture","prediction":"37"}'
        else:
            text = '{"analysis":"fixture","prediction":"37"}'
        return dict(choices=[dict(index=i, message=dict(content=text), finish_reason="stop")
                             for i in range(payload["n"])],
                    usage=dict(prompt_tokens=9, completion_tokens=3, total_tokens=12))


class ProjectionAndProtocol(unittest.TestCase):
    def test_only_document_and_question_enter_agents(self):
        original = dict(input=dict(doc_id="document.pdf", question="Question?", answer="SECRET", evidence_pages=[99]),
                        old_prediction="OLD", support_pages=[88], score=1)
        self.assertEqual(adapter.public_input(original), dict(doc_id="document.pdf", question="Question?"))
        self.assertEqual(original["input"]["answer"], "SECRET")

    def test_usage_unknown_is_fatal_not_implicitly_zero_or_retryable(self):
        with self.assertRaises(adapter.AdapterProtocolFailure):
            adapter._completion_object(dict(choices=[dict(message=dict(content="x"))]))
        value = adapter._completion_object(dict(choices=[], usage=dict(prompt_tokens=2, completion_tokens=3)))
        self.assertEqual(value.usage.total_tokens, 5)


class InstalledOfficialBridge(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        # These imports require the existing DocLens venv; they make no API calls.
        cls.modules = adapter._load_official(Path(adapter.DEFAULT_OFFICIAL_ROOT))
        from PIL import Image
        buffer = io.BytesIO()
        Image.new("RGB", (4, 4), "white").save(buffer, format="JPEG")
        cls.image = base64.b64encode(buffer.getvalue()).decode()

    async def asyncSetUp(self):
        self.sample = dict(sample_id="synthetic", input=dict(doc_id="fixture.pdf", question="How many?",
                                                           answer="PRIVATE_GT", evidence_pages=[99]))
        async def content(*args, **kwargs):
            return [dict(type="text", text="---- Screenshot of page 1 ----\n"),
                    dict(type="image", source=dict(type="base64", media_type="image/jpeg", data=self.image)),
                    dict(type="text", text="---- OCR of page 1 ----\nThere are 37 objects.")]
        self.patches = [
            patch.object(adapter, "inspect_resources", return_value=dict(ready=True, page_resources=[], pages=[1])),
            patch.object(self.modules.generation, "get_doc_content_list_async", content),
            patch.object(self.modules.generation, "_get_qwen_client", side_effect=AssertionError("network client forbidden")),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    async def test_actual_agents_preserve_sampling_and_every_request_uses_recorder(self):
        recorder = FakeRecorder()
        before = self.modules.generation._get_qwen_client
        result = await adapter.run(self.sample, dict(seed=45), recorder)
        self.assertEqual(result["execution_status"], "success")
        self.assertEqual(result["predicted_answer"], "37")
        self.assertEqual([call[0]["n"] for call in recorder.calls], [8, 8, 1])
        self.assertEqual([call[0]["temperature"] for call in recorder.calls], [.7, .7, 0])
        self.assertEqual(result["pages_for_qa"], [1])
        self.assertEqual(result["reading_pages"], 8)
        self.assertTrue(all(call[0]["seed"] == 45 for call in recorder.calls))
        self.assertTrue(all("PRIVATE_GT" not in str(call[0]) for call in recorder.calls))
        self.assertIs(self.modules.generation._get_qwen_client, before)
        self.assertFalse(adapter._ACTIVE)

    async def test_fatal_physical_failure_is_not_swallowed_or_retried(self):
        recorder = FakeRecorder(FatalRequest("received physical HTTP failure"))
        before = self.modules.generation._get_qwen_client
        with self.assertRaises(FatalRequest):
            await adapter.run(self.sample, {}, recorder)
        self.assertEqual(len(recorder.calls), 1)
        self.assertIs(self.modules.generation._get_qwen_client, before)
        self.assertFalse(adapter._ACTIVE)

    async def test_unknown_usage_stops_before_upstream_retry(self):
        recorder = FakeRecorder()
        original = recorder.complete
        async def incomplete(*args, **kwargs):
            value = await original(*args, **kwargs)
            value.pop("usage")
            return value
        recorder.complete = incomplete
        with self.assertRaises(adapter.AdapterProtocolFailure):
            await adapter.run(self.sample, {}, recorder)
        self.assertEqual(len(recorder.calls), 1)


if __name__ == "__main__":
    unittest.main()
