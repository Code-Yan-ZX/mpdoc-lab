"""Physical HTTP audit for the T024 paired candidate-source swap.

Original agents and their explicit retry policy remain in charge. This boundary
normalizes model/output capacity/native thinking and actually transmits the
paired seed. An ambiguous transport outcome aborts rather than silently retrying.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

ART = Path('/home/yzx/doct/artifacts/T024')
CURRENT = ContextVar('t024_recorder', default=None)
_LOCK = threading.Lock()
_INSTALLED = False


class OutcomeUnknown(BaseException):
    """Do not let an original ``except Exception`` retry an ambiguous call."""


def sha(body):
    return hashlib.sha256(body).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, path.open('a', encoding='utf-8') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle, fcntl.LOCK_UN)


def wire(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'xb') as handle:
        handle.write(body)
    return {'path': str(path), 'sha256': sha(body),
            'stored_sha256': sha(path.read_bytes())}


def images(payload):
    found = []
    for message in payload.get('messages', []):
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get('type') != 'image_url':
                continue
            url = part.get('image_url', {}).get('url', '')
            if not url.startswith('data:') or ';base64,' not in url:
                raise ValueError('Only local rendered inline images are allowed')
            body = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
            found.append({'sha256': sha(body), 'bytes': len(body)})
    return found


def retrieval_prompt(public, candidate_pages, summary_path, prompt_path):
    """Mirror the unchanged formatter solely to verify its actual HTTP input."""
    summary = json.loads(Path(summary_path).read_text())['pages']
    page_summaries = {str(p): summary[str(p)] for p in candidate_pages
                      if str(p) in summary}
    formatted = ''
    for page_num, page_data in sorted(page_summaries.items(), key=lambda pair: int(pair[0])):
        if 'summary' in page_data and page_data['summary']:
            formatted += f"Page {page_num}: {page_data['summary']}\n\n"
    template = Path(prompt_path).read_text()
    return (template.format(PAGE_SUMMARIES=formatted, USER_QUERY=public['question']),
            template.format(PAGE_SUMMARIES='{PAGE_SUMMARIES}', USER_QUERY=public['question']))


class Recorder:
    def __init__(self, *, arm, sample_id, output_dir, seed, plan_sha256,
                 public, candidate_pages, summary_path, prompt_path, stage_provider):
        self.arm, self.sample_id = arm, sample_id
        self.job_id = f'{arm}:{sample_id}'
        self.output_dir, self.seed = Path(output_dir), seed
        self.plan_sha256 = plan_sha256
        self.records = []
        self.stage_provider = stage_provider
        self.expected_prompt, self.common_prompt = retrieval_prompt(
            public, candidate_pages, summary_path, prompt_path)
        self.stage_calls = {'retrieval': 0, 'qa': 0}

    def start(self, request):
        stage = self.stage_provider()
        if stage not in self.stage_calls:
            raise ValueError('Physical generation does not bind a traced original stage')
        self.stage_calls[stage] += 1
        if self.stage_calls[stage] > 3:
            raise ValueError('Original per-stage three-attempt budget exceeded')
        original = json.loads(request.content)
        payload = copy.deepcopy(original)
        payload['model'] = 'docmemo-model'
        payload.pop('max_completion_tokens', None)
        payload['max_tokens'] = 16384
        payload['seed'] = self.seed
        payload['chat_template_kwargs'] = dict(payload.get('chat_template_kwargs') or {}, enable_thinking=False)
        if payload.get('stream') or payload.get('n', 1) != 1:
            raise ValueError('Only one nonstreamed completion is frozen')
        temperature, top_p = ((0.6, 0.95) if stage == 'retrieval' else (0.1, 0.001))
        if payload.get('temperature') != temperature or payload.get('top_p') != top_p:
            raise ValueError('Original stage sampling parameters changed')
        common = copy.deepcopy(payload)
        if stage == 'retrieval':
            if payload.get('messages') != [{'role': 'user', 'content': self.expected_prompt}]:
                raise ValueError('Actual selection prompt differs from frozen candidate arm/shared summary/template/question')
            common['messages'] = [{'role': 'user', 'content': self.common_prompt}]
        else:
            # QA messages legitimately depend on the arm's selected pages and
            # generated document summary; all physical sampling fields remain fixed.
            common.pop('messages', None)
        if str(request.url) != 'http://127.0.0.1:8049/v1/chat/completions':
            raise ValueError('Generation attempted outside the frozen owned endpoint')
        body = encoded(payload)
        rid = 't024-' + uuid.uuid4().hex
        path = ART / 'wire' / self.arm / self.sample_id / (rid + '.request.json.gz')
        saved = wire(path, body)
        found = images(payload)
        if stage == 'retrieval' and found:
            raise ValueError('Summary selection unexpectedly contains images')
        if stage == 'qa' and len(found) > 9:
            raise ValueError('Original nine-page QA cap exceeded')
        row = dict(request_id=rid, arm=self.arm, method='sdp', sample_id=self.sample_id,
                   job_id=self.job_id, stage=stage, stage_attempt=self.stage_calls[stage],
                   plan_sha256=self.plan_sha256, started_unix=time.time(),
                   request_path=saved['path'], request_sha256=saved['sha256'],
                   request_stored_sha256=saved['stored_sha256'], url=str(request.url),
                   max_tokens=16384, enable_thinking=False, seed=self.seed,
                   temperature=temperature, top_p=top_p,
                   original_max_tokens=original.get('max_tokens'),
                   original_model=original.get('model'), original_seed=original.get('seed'),
                   images=found, image_count=len(found), n=1,
                   common_payload_sha256=sha(encoded(common)))
        append(self.output_dir / 'requests.jsonl', dict(event='start', **row))
        import httpx
        headers = dict(request.headers)
        headers.pop('content-length', None)
        return httpx.Request(request.method, request.url, headers=headers, content=body,
                             extensions=request.extensions), row

    def finish(self, row, response=None, error=None):
        end = dict(row, event='end', elapsed_seconds=time.time() - row['started_unix'])
        if response is not None:
            saved = wire(ART / 'wire' / self.arm / self.sample_id /
                         (row['request_id'] + '.response.json.gz'), response.content)
            end.update(response_path=saved['path'], response_sha256=saved['sha256'],
                       response_stored_sha256=saved['stored_sha256'],
                       status_code=response.status_code, outcome='response_received')
            try:
                data = response.json()
                end.update(usage=data.get('usage'), server_error=data.get('error'),
                           choices=[dict(index=c.get('index'), finish_reason=c.get('finish_reason'),
                                         message=c.get('message')) for c in data.get('choices', [])])
            except ValueError:
                end['non_json_response'] = True
        if error is not None:
            end.update(error=repr(error), outcome='unknown')
        self.records.append(end)
        append(self.output_dir / 'requests.jsonl', end)

    def summary(self):
        usage = [record.get('usage') or {} for record in self.records]
        physical_pages = sum(record['image_count'] * record.get('n', 1)
                             for record in self.records)
        return dict(calls=len(self.records), reading_pages=physical_pages,
                    image_exposures=physical_pages,
                    unique_images=len({image['sha256'] for record in self.records for image in record['images']}),
                    prompt_tokens=sum(value.get('prompt_tokens', 0) for value in usage),
                    completion_tokens=sum(value.get('completion_tokens', 0) for value in usage),
                    total_tokens=sum(value.get('total_tokens', 0) for value in usage),
                    unknown_usage_calls=sum(not record.get('usage') for record in self.records),
                    unknown_outcome_calls=sum(record.get('outcome') == 'unknown' for record in self.records),
                    model_http_seconds=sum(record['elapsed_seconds'] for record in self.records),
                    length_choices=sum(choice.get('finish_reason') == 'length'
                                       for record in self.records for choice in record.get('choices', [])),
                    generated_choices=sum(len(record.get('choices', [])) for record in self.records),
                    stage_calls=dict(self.stage_calls),
                    request_ids=[record['request_id'] for record in self.records])


@contextmanager
def record_sample(**kwargs):
    recorder = Recorder(**kwargs)
    token = CURRENT.set(recorder)
    try:
        yield recorder
    finally:
        CURRENT.reset(token)


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    import httpx
    import openai
    old_send, old_async = httpx.Client.send, httpx.AsyncClient.send

    def intercept(request):
        return request.url.path.endswith('/chat/completions')

    def send(client, request, *args, **kwargs):
        if not intercept(request):
            return old_send(client, request, *args, **kwargs)
        recorder = CURRENT.get()
        if recorder is None:
            raise RuntimeError('Unrecorded generation refused')
        request, row = recorder.start(request)
        try:
            response = old_send(client, request, *args, **kwargs)
            response.read()
        except BaseException as exc:
            recorder.finish(row, error=exc)
            raise OutcomeUnknown(f'Ambiguous request {row["request_id"]}; inspect before retry') from exc
        recorder.finish(row, response=response)
        return response

    async def async_send(client, request, *args, **kwargs):
        if not intercept(request):
            return await old_async(client, request, *args, **kwargs)
        recorder = CURRENT.get()
        if recorder is None:
            raise RuntimeError('Unrecorded generation refused')
        request, row = recorder.start(request)
        try:
            response = await old_async(client, request, *args, **kwargs)
            await response.aread()
        except BaseException as exc:
            recorder.finish(row, error=exc)
            raise OutcomeUnknown(f'Ambiguous request {row["request_id"]}; inspect before retry') from exc
        recorder.finish(row, response=response)
        return response

    httpx.Client.send, httpx.AsyncClient.send = send, async_send
    for cls in (openai.OpenAI, openai.AsyncOpenAI):
        original_init = cls.__init__
        is_async = cls is openai.AsyncOpenAI

        def init(self, *args, _original_init=original_init, _is_async=is_async, **kwargs):
            kwargs['max_retries'] = 0
            if kwargs.get('http_client') is None:
                client_cls = httpx.AsyncClient if _is_async else httpx.Client
                kwargs['http_client'] = client_cls(trust_env=False, timeout=kwargs.get('timeout', 600))
            _original_init(self, *args, **kwargs)
            expected = httpx.AsyncClient if _is_async else httpx.Client
            if not isinstance(self._client, expected):
                raise RuntimeError('OpenAI client bypassed instrumented HTTP backend')

        cls.__init__ = init
    _INSTALLED = True
