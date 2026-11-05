"""One local-only, no-retry physical request recorder shared by every role."""
from __future__ import annotations

import gzip
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlparse

from .common import OUT, ART, append, digest, encoded, locked, rows, save, sha


class FatalTransport(BaseException):
    """Unknown physical state must escape upstream Exception handlers."""


class KnownRequestFailure(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class GlobalBudget(BaseException):
    """Study-wide limits pause the run and must never become scientific zeros."""


def image_count(value):
    if isinstance(value, list):
        return sum(image_count(v) for v in value)
    if isinstance(value, dict):
        return int(value.get('type') == 'image_url') + sum(image_count(v) for v in value.values())
    return 0


class Recorder:
    def __init__(self, runtime_path, sample_id, scope='online'):
        self.runtime_path = Path(runtime_path)
        self.runtime = json.loads(self.runtime_path.read_text())
        self.cfg = self.runtime['plan']
        self.sample_id = sample_id
        self.scope = scope
        parsed = urlparse(self.runtime['endpoint'])
        if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'}:
            raise ValueError('T054 only authorizes the local frozen 9B service')

    def request(self, messages, *, stage, max_tokens, tools=None, force_no_tools=False):
        if (OUT / 'STOP.json').exists():
            raise FatalTransport('T054 stopped after an unresolved transport event')
        if time.time() >= self.runtime['deadline_unix']:
            raise GlobalBudget('T054 wall-clock deadline reached')
        if sha(OUT / 'plan.json') != self.runtime['plan_sha256']:
            raise FatalTransport('Frozen plan changed')
        try:
            from .service import verify_service
            verify_service(self.runtime['service_identity'])
        except Exception as exc:
            save(OUT / 'STOP.json', dict(reason='model_service_identity_changed', error=str(exc)))
            raise FatalTransport('Frozen 9B service identity no longer holds') from exc
        payload = dict(model=self.cfg['model_alias'], messages=messages, temperature=0,
                       max_tokens=max_tokens, seed=self.runtime['seed'],
                       chat_template_kwargs={'enable_thinking': False})
        if tools and not force_no_tools:
            payload['tools'] = tools
            payload['tool_choice'] = 'auto'
            payload['parallel_tool_calls'] = False
        n_images = image_count(messages)
        if n_images > self.cfg['max_input_images']:
            raise KnownRequestFailure(f'Local image safety limit: {n_images}')
        journal = OUT / 'generation_requests.jsonl'
        with locked(OUT / '.physical.lock'):
            history = rows(journal)
            starts = [r for r in history if r['event'] == 'start']
            ends = {r['request_id'] for r in history if r['event'] == 'end'}
            pending = [r['request_id'] for r in starts if r['request_id'] not in ends]
            if pending:
                save(OUT / 'STOP.json', dict(reason='unresolved_start', request_ids=pending))
                raise FatalTransport('Unresolved physical request, refusing implicit retry')
            sample_starts = [r for r in starts if r['sample_id'] == self.sample_id and r['scope'] == self.scope]
            limit = (self.cfg['max_tree_calls_per_document'] if self.scope == 'tree'
                     else self.cfg['max_online_calls_per_sample'])
            if len(starts) >= self.cfg['max_generation_requests']:
                raise GlobalBudget('T054 overall physical request budget reached')
            if len(sample_starts) >= limit:
                raise BudgetExceeded(f'Physical call budget reached: {self.sample_id}/{self.scope}')
            rid = uuid.uuid4().hex
            wire_dir = ART / 'wires'
            wire_dir.mkdir(parents=True, exist_ok=True)
            input_path = wire_dir / f'{rid}.request.json.gz'
            with gzip.open(input_path, 'xb') as handle:
                handle.write(encoded(payload))
            start = time.time()
            append(journal, dict(event='start', request_id=rid, sample_id=self.sample_id,
                   scope=self.scope, stage=stage, time_unix=start, n_images=n_images,
                   payload_sha256=digest(payload), input_path=str(input_path),
                   input_sha256=sha(input_path), model=self.cfg['model_alias'],
                   plan_sha256=self.runtime['plan_sha256']))
            status, raw_bytes, error, unknown = None, None, None, False
            try:
                req = urllib.request.Request(self.runtime['endpoint'].rstrip('/') + '/chat/completions',
                      data=encoded(payload), headers={'Content-Type': 'application/json'}, method='POST')
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=self.cfg['timeout_seconds']) as response:
                    status, raw_bytes = response.status, response.read()
            except urllib.error.HTTPError as exc:
                status, raw_bytes = exc.code, exc.read()
                error = f'HTTP {status}'
                unknown = status in {408, 409, 429} or status >= 500
            except Exception as exc:
                error, unknown = f'{type(exc).__name__}: {exc}', True
            response_path = wire_dir / f'{rid}.response.json.gz'
            if raw_bytes is not None:
                with gzip.open(response_path, 'xb') as handle:
                    handle.write(raw_bytes)
            result = None
            if status == 200:
                try:
                    result = json.loads(raw_bytes)
                    if not isinstance(result.get('choices'), list) or not result['choices']:
                        raise ValueError('No completion choices')
                except Exception as exc:
                    error, unknown = f'Unparseable HTTP200: {exc}', True
            usage = result.get('usage') if isinstance(result, dict) else None
            append(journal, dict(event='end', request_id=rid, sample_id=self.sample_id,
                   scope=self.scope, stage=stage, time_unix=time.time(), status=status,
                   elapsed_seconds=time.time() - start, error=error, unknown=unknown,
                   usage=usage, n_images=n_images,
                   response_path=str(response_path) if raw_bytes is not None else None,
                   response_sha256=sha(response_path) if raw_bytes is not None else None,
                   finish_reason=(result['choices'][0].get('finish_reason') if result else None)))
            if unknown:
                save(OUT / 'STOP.json', dict(reason=error, request_id=rid, status=status))
                raise FatalTransport(error)
            if status != 200:
                raise KnownRequestFailure(error)
            return result

    def aux(self, system, user, *, stage, max_output_tokens=2000, **ignored):
        response = self.request([{'role': 'system', 'content': system},
                                 {'role': 'user', 'content': user}],
                                stage=stage, max_tokens=max_output_tokens)
        return response['choices'][0]['message'].get('content') or ''


def responses_to_chat(items):
    """Losslessly map tool call IDs and image labels into chat messages."""
    result = []
    for item in items:
        if item.get('type') == 'function_call':
            call = {'id': item['call_id'], 'type': 'function', 'function': {
                'name': item['name'], 'arguments': item.get('arguments') or '{}'}}
            if result and result[-1].get('role') == 'assistant' and 'tool_calls' in result[-1]:
                result[-1]['tool_calls'].append(call)
            else:
                result.append({'role': 'assistant', 'content': None, 'tool_calls': [call]})
        elif item.get('type') == 'function_call_output':
            result.append({'role': 'tool', 'tool_call_id': item['call_id'], 'content': item['output']})
        else:
            role = 'system' if item.get('role') == 'developer' else item['role']
            content = item.get('content', '')
            if isinstance(content, list):
                converted = []
                for part in content:
                    if part['type'] in {'input_text', 'output_text', 'text'}:
                        converted.append({'type': 'text', 'text': part['text']})
                    elif part['type'] == 'input_image':
                        converted.append({'type': 'image_url', 'image_url': {
                            'url': part['image_url'], 'detail': part.get('detail', 'auto')}})
                    else:
                        raise ValueError(f'Unsupported Responses part: {part["type"]}')
                content = converted
            result.append({'role': role, 'content': content})
    return result


class ChatBackend:
    def __init__(self, recorder):
        self.recorder = recorder
        self.history = {}

    def create_response(self, *, input_items, tools, previous_response_id, force_no_tools=False):
        from docatlas.llm.base import FunctionCall, NormalizedResponse
        all_items = self.history[previous_response_id] + list(input_items) if previous_response_id else list(input_items)
        chat_tools = [{'type': 'function', 'function': {k: v for k, v in t.items() if k != 'type'}} for t in tools]
        raw = self.recorder.request(responses_to_chat(all_items), stage='agent',
                 max_tokens=self.recorder.cfg['online_output_tokens'], tools=chat_tools,
                 force_no_tools=force_no_tools)
        self.recorder.last_agent_finish_reason = raw['choices'][0].get('finish_reason')
        message = raw['choices'][0]['message']
        calls = [FunctionCall(call_id=t['id'], name=t['function']['name'],
                              arguments_json=t['function']['arguments']) for t in message.get('tool_calls') or []]
        text = message.get('content') or ''
        mirror = list(all_items)
        for fc in calls:
            mirror.append(dict(type='function_call', call_id=fc.call_id, name=fc.name, arguments=fc.arguments_json))
        if not calls:
            mirror.append(dict(role='assistant', content=text))
        response_id = raw.get('id') or uuid.uuid4().hex
        self.history[response_id] = mirror
        usage = raw.get('usage') or {}
        return NormalizedResponse(response_id=response_id, text=text, function_calls=calls,
                   input_tokens=usage.get('prompt_tokens') or 0,
                   output_tokens=usage.get('completion_tokens') or 0, raw=raw)
