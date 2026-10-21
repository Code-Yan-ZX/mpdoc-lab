"""Record and normalize every physical generation request, without a response cache.

The patch is installed inside isolated baseline workers. Semantic prompts,
temperature, sampling count, and method retries are preserved. Only backbone,
native thinking and output capacity are normalized at the actual HTTP boundary.
No authorization headers are persisted.
"""
import base64
from contextlib import contextmanager
from contextvars import ContextVar
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T021')
CURRENT = ContextVar('t021_sample', default=None)
LOCK = threading.Lock()
_installed = False


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _images(payload):
    images = []
    for msg in payload.get('messages', []):
        content = msg.get('content', [])
        if isinstance(content, list):
            for part in content:
                if part.get('type') == 'image_url':
                    url = part['image_url']['url']
                    if url.startswith('data:'):
                        data = base64.b64decode(url.split(',', 1)[1])
                        images.append(dict(sha256=sha(data), bytes=len(data)))
                    else:
                        images.append(dict(url=url))
    return images


class Recorder:
    def __init__(self, method, sample_id, output_dir):
        self.method, self.sample_id = method, sample_id
        self.output_dir = Path(output_dir)
        self.records = []

    def start(self, request):
        original = json.loads(request.content)
        payload = dict(original)
        payload['model'] = 'docmemo-model'
        payload.pop('max_completion_tokens', None)
        payload['max_tokens'] = 16384
        payload['chat_template_kwargs'] = dict(payload.get('chat_template_kwargs') or {}, enable_thinking=False)
        if payload.get('stream'):
            raise ValueError('Streaming has no complete-response audit path')
        body = json.dumps(payload, ensure_ascii=False).encode()
        images = _images(payload)
        rid = uuid.uuid4().hex
        path = ART / 'wire' / self.method / self.sample_id / (rid + '.request.json.gz')
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'wb') as f:
            f.write(body)
        row = dict(request_id=rid, method=self.method, sample_id=self.sample_id,
                   started_unix=time.time(), request_path=str(path), request_sha256=sha(body),
                   url=str(request.url), max_tokens=16384, enable_thinking=False,
                   original_max_tokens=original.get('max_tokens'),
                   original_model=original.get('model'), images=images,
                   image_count=len(images), n=payload.get('n', 1))
        append(self.output_dir / 'requests.jsonl', dict(event='start', **row))
        import httpx
        headers = dict(request.headers)
        headers.pop('content-length', None)
        return httpx.Request(request.method, request.url, headers=headers, content=body,
                             extensions=request.extensions), row

    def finish(self, row, response=None, error=None):
        result = dict(row, event='end', elapsed_seconds=time.time()-row['started_unix'])
        if response is not None:
            data = response.content
            path = ART / 'wire' / self.method / self.sample_id / (row['request_id'] + '.response.json.gz')
            with gzip.open(path, 'wb') as f:
                f.write(data)
            result.update(response_path=str(path), response_sha256=sha(data), status_code=response.status_code)
            try:
                parsed = response.json()
                result.update(usage=parsed.get('usage'),
                              choices=[dict(index=c.get('index'), finish_reason=c.get('finish_reason'),
                                            message=c.get('message')) for c in parsed.get('choices', [])],
                              server_error=parsed.get('error'))
            except ValueError:
                result['non_json_response'] = True
        if error is not None:
            result['error'] = repr(error)
        self.records.append(result)
        append(self.output_dir / 'requests.jsonl', result)

    def summary(self):
        usage = [r.get('usage') or {} for r in self.records]
        return dict(calls=len(self.records),
                    reading_pages=sum(r['image_count'] * r.get('n', 1) for r in self.records),
                    image_exposures=sum(r['image_count'] * r.get('n', 1) for r in self.records),
                    unique_images=len({i.get('sha256', i.get('url')) for r in self.records for i in r['images']}),
                    prompt_tokens=sum(u.get('prompt_tokens', 0) for u in usage),
                    completion_tokens=sum(u.get('completion_tokens', 0) for u in usage),
                    unknown_usage_calls=sum(not r.get('usage') for r in self.records),
                    model_http_seconds=sum(r['elapsed_seconds'] for r in self.records),
                    length_choices=sum(c.get('finish_reason') == 'length' for r in self.records for c in r.get('choices', [])),
                    generated_choices=sum(len(r.get('choices', [])) for r in self.records),
                    request_ids=[r['request_id'] for r in self.records])


@contextmanager
def record_sample(method, sample_id, output_dir):
    recorder = Recorder(method, sample_id, output_dir)
    token = CURRENT.set(recorder)
    try:
        yield recorder
    finally:
        CURRENT.reset(token)


def install():
    global _installed
    if _installed:
        return
    import httpx
    import openai
    old_send = httpx.Client.send
    old_async = httpx.AsyncClient.send

    def intercept(request):
        local = request.url.host in ('localhost', '127.0.0.1')
        return local and request.url.path.endswith('/chat/completions')

    def send(client, request, *args, **kwargs):
        if not intercept(request):
            return old_send(client, request, *args, **kwargs)
        rec = CURRENT.get()
        if rec is None:
            raise RuntimeError('Unrecorded generation refused')
        request, row = rec.start(request)
        try:
            response = old_send(client, request, *args, **kwargs)
            response.read()
        except BaseException as exc:
            rec.finish(row, error=exc)
            raise
        rec.finish(row, response=response)
        return response

    async def async_send(client, request, *args, **kwargs):
        if not intercept(request):
            return await old_async(client, request, *args, **kwargs)
        rec = CURRENT.get()
        if rec is None:
            raise RuntimeError('Unrecorded generation refused')
        request, row = rec.start(request)
        try:
            response = await old_async(client, request, *args, **kwargs)
            await response.aread()
        except BaseException as exc:
            rec.finish(row, error=exc)
            raise
        rec.finish(row, response=response)
        return response

    httpx.Client.send, httpx.AsyncClient.send = send, async_send
    # Keep method-level explicit retries, disable hidden SDK retries.
    for cls in (openai.OpenAI, openai.AsyncOpenAI):
        original_init = cls.__init__
        is_async = cls is openai.AsyncOpenAI
        def init(self, *args, _original_init=original_init, _is_async=is_async, **kwargs):
            kwargs['max_retries'] = 0
            # This installed SDK defaults to httpx2. Supply the explicitly
            # instrumented httpx backend rather than relying on its default.
            if kwargs.get('http_client') is None:
                client_cls = httpx.AsyncClient if _is_async else httpx.Client
                kwargs['http_client'] = client_cls(trust_env=False, timeout=kwargs.get('timeout', 600))
            _original_init(self, *args, **kwargs)
            expected = httpx.AsyncClient if _is_async else httpx.Client
            if not isinstance(self._client, expected):
                raise RuntimeError('OpenAI client bypassed instrumented HTTP backend')
        cls.__init__ = init
    _installed = True
