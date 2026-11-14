"""Real CPU processor protocol checks; no model weights or requests are used."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from .common import MODEL
from .server import normalize_messages


class ProcessorProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        cls.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)

    def encode(self, messages):
        return self.processor.apply_chat_template(normalize_messages(messages),
            tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors='pt', enable_thinking=False)

    def test_text_only_system_and_user_strings(self):
        messages = [{'role':'system','content':'Use document evidence.'},
                    {'role':'user','content':'Return JSON with an answer.'}]
        normalized = normalize_messages(messages)
        self.assertTrue(all(isinstance(message['content'], list) for message in normalized))
        self.assertIsInstance(messages[0]['content'], str)
        encoded = self.encode(messages)
        self.assertGreater(encoded['input_ids'].shape[-1], 0)

    def test_mixed_image_user_and_string_system(self):
        from PIL import Image
        stream = io.BytesIO()
        Image.new('RGB', (64,64), 'white').save(stream, format='PNG')
        url = 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()
        messages = [{'role':'system','content':'Use the supplied document image.'},
            {'role':'user','content':[{'type':'text','text':'Read this image.'},
                                     {'type':'image_url','image_url':{'url':url}}]}]
        encoded = self.encode(messages)
        self.assertEqual(encoded['image_grid_thw'].shape[0], 1)
        self.assertIn('pixel_values', encoded)
        self.assertGreater(encoded['pixel_values'].numel(), 0)

    def test_external_image_url_rejected_without_fetching(self):
        with self.assertRaisesRegex(ValueError, 'Only inline'):
            normalize_messages([{'role':'user','content':[{'type':'image_url',
                'image_url':{'url':'https://example.invalid/image.png'}}]}])


class ClientHTTPFailureTests(unittest.TestCase):
    def test_http_failure_is_durable_structural_error_including_cache_replay(self):
        from . import client
        class Response:
            status_code = 400
            content = b'{"detail":"processor protocol failure"}'
            text = content.decode()
            def json(self): return json.loads(self.content)
        class HTTP:
            calls = 0
            def post(self, *args, **kwargs):
                self.calls += 1
                return Response()
        api = object.__new__(client.API)
        api.plan = {'seed':42,'model_alias':'test-model','endpoint':'http://127.0.0.1:1/v1',
                    'deadline_unix':time.time()+60,
                    'limits':{'max_tokens':2048,'generation_http':2,'max_images':3,'image_long_edge':768,
                              'calls_per_arm_case':6}}
        api.ph = 'cpu-test'; api.lock = threading.RLock(); api.images_lock = threading.Lock()
        api.http = HTTP(); api.starts = {}; api.ends = {}; api.by_payload = {}
        case = {'sample_id':'cpu-test','question':'Which page?', 'n_pages':1}
        scoped = api.scoped(case, 'cpu-arm')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(client, 'ART', root/'art'), patch.object(client, 'OUT', root/'out'):
                for replay in (False, True):
                    with self.assertRaisesRegex(RuntimeError, 'Generation HTTP 400'):
                        scoped.ask(case, 'protocol-test', 'Return JSON.', [])
                self.assertEqual(api.http.calls, 1)
                self.assertEqual(len(api.starts), 1)
                self.assertEqual(api.ends[1]['outcome'], 'received')
                self.assertEqual(api.ends[1]['status_code'], 400)
                self.assertTrue(Path(api.ends[1]['response_path']).is_file())
                self.assertEqual(len(scoped.calls), 2)
                self.assertEqual([c['cached'] for c in scoped.calls], [False, True])
                self.assertTrue(all(c['request_id']==1 and c['outcome']=='received' and
                    c['finish_reason']=='http_error' and c['status_code']==400 for c in scoped.calls))


if __name__ == '__main__': unittest.main()
