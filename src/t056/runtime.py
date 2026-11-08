"""Durable execution of frozen, prebuilt T056 requests.

Only ``serve``, ``workflow`` and ``grade`` can make network/model calls, and
their CLI requires --execute. Imports and ``check``/``account`` are passive.
The owned service and standing evaluator are imported unchanged from T053.
Unlike the old judge runner, an uncertain HTTP outcome is never retried here.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlparse
import uuid

from src.t053 import judge as standing
from src.t053.runtime import (ROOT, ServiceConfig, listener_owned,
                             process_start_ticks, save, serve, sha)

ART = Path('/home/yzx/doct/artifacts/T056')
OUT = ROOT / 'research/results/T056'
SAFE_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
append, digest, encoded, rows = standing.append, standing.digest, standing.encoded, standing.rows


def _safe_id(value, label):
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value) or value in ('.', '..'):
        raise ValueError('Unsafe ' + label)
    return value


def _deadline(plan, name, fallback=None):
    value = plan.get(name, plan.get('deadlines', {}).get(name, fallback))
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError('Missing finite ' + name)
    return float(value)


def load_plan(plan_path):
    path = Path(plan_path).resolve(strict=True)
    if path.name != 'plan.json':
        raise ValueError('Use a frozen plan.json, as required by the unchanged service/judge')
    plan = json.loads(path.read_text())
    standing.verify_manifest(plan)
    for source in (Path(__file__).resolve(), ROOT / 'src/t053/runtime.py', ROOT / 'src/t053/judge.py',
                   ROOT / 'src/t021_revision/response.py', ROOT / 'evaluation/evaluate_responses.py'):
        if str(source) not in plan['manifest']:
            raise ValueError('Executable dependency is absent from the frozen manifest: ' + str(source))
    _deadline(plan, 'deadline_unix')
    _deadline(plan, 'service_deadline_unix')
    if 'judge_deadline_unix' in plan:
        _deadline(plan, 'judge_deadline_unix')
    for name in ('public_cases_path', 'cases_path', 'payloads_path'):
        target = Path(plan[name])
        if not target.is_absolute():
            raise ValueError(name + ' must be absolute')
        frozen = {**plan['manifest'], **plan.get('private_manifest', {})}
        if str(target) not in frozen:
            raise ValueError(name + ' is absent from the frozen manifest')
    arms = plan['arms']
    if not isinstance(arms, list) or not arms or len(set(arms)) != len(arms):
        raise ValueError('Invalid or duplicate arms')
    for arm in arms:
        _safe_id(arm, 'arm')
    for limit in (plan.get('max_generation_requests'), plan.get('limits', {}).get('judge_http')):
        if type(limit) is not int or limit <= 0:
            raise ValueError('Positive integer physical request limits are required')
    generation = plan['generation']
    if (generation.get('model') != 'docmemo-model' or generation.get('n', 1) != 1
            or type(generation.get('max_tokens')) is not int or generation['max_tokens'] <= 0):
        raise ValueError('Expected one fixed docmemo-model completion and an explicit output cap')
    endpoint = urlparse(plan.get('endpoint', 'http://127.0.0.1:8056/v1/chat/completions'))
    port = int(plan.get('service', {}).get('port', 8056))
    if (endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1'
            or endpoint.port != port or endpoint.path != '/v1/chat/completions'
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
        raise ValueError('Generation endpoint must be the owned localhost service')
    # The unchanged standing judge reads top-level deadlines. Do not silently
    # normalize a different plan in memory and then grade under another contract.
    if 'deadline_unix' not in plan or 'service_deadline_unix' not in plan:
        raise ValueError('Place finite deadline_unix/service_deadline_unix at plan top level')
    return plan, sha(path), path.parent


def _payload_image_hashes(payload):
    hashes = []
    for message in payload['messages']:
        content = message.get('content')
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError('Invalid message content')
        for item in content:
            if item.get('type') == 'image_url':
                url = item.get('image_url', {}).get('url', '')
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('Only frozen inline images are supported')
                raw = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                hashes.append(hashlib.sha256(raw).hexdigest())
    if len(hashes) > 32:
        raise ValueError('Payload exceeds the fixed 32-image service limit')
    return hashes


def load_requests(plan):
    """Read public requests only; private truth is opened solely by grading."""
    cases = rows(plan['public_cases_path'])
    index = {}
    for case in cases:
        sid = _safe_id(case['sample_id'], 'sample identity')
        if sid in index or set(case['input']) != {'doc_id', 'question'}:
            raise ValueError('Duplicate case or non-public reader input')
        _safe_id(case['split'], 'split')
        if not isinstance(case.get('pdf_sha256'), str) or len(case['pdf_sha256']) != 64:
            raise ValueError('Public case lacks PDF identity')
        index[sid] = case
    requests, keys = rows(plan['payloads_path']), set()
    for request in requests:
        sid, arm = request['sample_id'], request['arm']
        case = index.get(sid)
        key = sid, arm
        if case is None or arm not in plan['arms'] or key in keys or request['split'] != case['split']:
            raise ValueError('Foreign/duplicate prebuilt request or split mismatch')
        keys.add(key)
        payload, info = request['payload'], request['info']
        if set(payload) != set(plan['generation']) | {'messages', 'seed'}:
            raise ValueError('Unexpected prebuilt payload field')
        if any(payload.get(k) != v for k, v in plan['generation'].items()):
            raise ValueError('Prebuilt generation settings differ from the frozen contract')
        if type(payload.get('seed')) is not int or not isinstance(payload.get('messages'), list):
            raise ValueError('Missing fixed request seed/messages')
        images = _payload_image_hashes(payload)
        if images != info.get('image_sha256'):
            raise ValueError('Payload image bytes do not match declared image SHA256 values')
        pages = info.get('pages')
        if (not isinstance(pages, list) or any(type(p) is not int or p < 1 for p in pages)
                or len(pages) != len(images)):
            raise ValueError('One declared physical page is required per actual image exposure')
    if not requests:
        raise ValueError('No frozen requests')
    return index, requests


def _generation_journal(out, ph):
    events = rows(Path(out) / 'generation_requests.jsonl')
    starts, ends = {}, {}
    for event in events:
        if event.get('plan_sha256') != ph:
            raise ValueError('Foreign physical generation event')
        target = starts if event['event'] == 'start' else ends if event['event'] == 'end' else None
        rid = event['request_id']
        if target is None or rid in target:
            raise ValueError('Invalid or duplicate physical generation event')
        target[rid] = event
    if set(starts) != set(ends) or any(e.get('outcome') != 'received' for e in ends.values()):
        raise RuntimeError('Unresolved/failed generation outcome; stop without automatic resend')
    for rid, start in starts.items():
        end = ends[rid]
        for key in ('sample_id', 'arm', 'payload_sha256'):
            if start.get(key) != end.get(key):
                raise ValueError('Physical generation start/end identity differs')
        request = standing.strict_json(gzip.decompress(standing.read_bytes(start['request'])))
        if digest(request) != start['payload_sha256']:
            raise ValueError('Original generation request wire changed')
        standing.read_bytes(end['response'])
    return starts, ends


def materialize(case, request, ph, end):
    from src.t021_revision.response import extract_final
    body = standing.strict_json(gzip.decompress(standing.read_bytes(end['response'])))
    if end['status_code'] != 200 or len(body.get('choices', [])) != 1:
        raise RuntimeError('Known HTTP/schema failure; preserve wire and stop further generation')
    choice = body['choices'][0]
    raw = choice['message'].get('content') or ''
    if not isinstance(raw, str):
        raise RuntimeError('Non-text generation content; stop before further generation')
    final = extract_final(raw, finish_reason=choice.get('finish_reason'))
    success = final.get('status') == 'success'
    info = request['info']
    return dict(sample_id=case['sample_id'], input=case['input'], arm=request['arm'], split=case['split'],
                pdf_sha256=case['pdf_sha256'], seed=request['payload']['seed'], plan_sha256=ph,
                execution_status='success' if success else 'failed', outcome_known=True,
                predicted_answer=final.get('answer', '') if success else '', raw_final_response=raw,
                final_extraction=final, final_finish_reason=choice.get('finish_reason'),
                pages_for_qa=info['pages'], image_sha256=info['image_sha256'], info=info,
                image_exposures=len(info['image_sha256']), payload_sha256=digest(request['payload']),
                request_id=end['request_id'], response=end['response'], status_code=end['status_code'],
                usage=body.get('usage'), unknown_usage=not isinstance(body.get('usage'), dict),
                model_http_seconds=end['seconds'], unix=time.time())


def _results(plan, out, ph, cases, requests, ends=None):
    wanted = {(r['sample_id'], r['arm']): r for r in requests}
    found = {}
    for arm in plan['arms']:
        for result in rows(Path(out) / 'arms' / arm / 'results.jsonl'):
            key = result['sample_id'], arm
            if key in found or key not in wanted or result.get('arm') != arm or result.get('plan_sha256') != ph:
                raise ValueError('Duplicate/foreign generation result')
            request = wanted[key]
            if (result.get('payload_sha256') != digest(request['payload'])
                    or result.get('split') != request['split']
                    or result.get('pdf_sha256') != cases[key[0]]['pdf_sha256']):
                raise ValueError('Saved logical result differs from frozen request')
            if ends is not None:
                end = ends.get(result['request_id'])
                if end is None:
                    raise ValueError('Logical result has no settled physical response')
                replay = materialize(cases[key[0]], request, ph, end)
                if any(result.get(k) != v for k, v in replay.items() if k != 'unix'):
                    raise ValueError('Logical result differs from exact response replay')
            found[key] = result
    return found


def _owned_identity(plan, art):
    ready_path = Path(art) / 'server_ready.json'
    ready = json.loads(ready_path.read_text())
    port = int(plan.get('service', {}).get('port', 8056))
    if (ready['config']['port'] != port or ready['config']['max_model_len'] != 65536
            or process_start_ticks(ready['pid']) != ready['proc_start_ticks']
            or not listener_owned(ready['pid'], port) or (Path(art) / 'server_released.json').exists()):
        raise RuntimeError('The original owned service is not live')
    identity = dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'],
                    service_ready_sha256=sha(ready_path))
    if 'service_identity' in plan and any(identity.get(k) != v for k, v in plan['service_identity'].items()):
        raise RuntimeError('Live service differs from frozen identity')
    return identity


async def generate(plan_path, *, art=ART, splits=None):
    import httpx
    plan, ph, out = load_plan(plan_path)
    art = Path(art)
    cases, requests = load_requests(plan)
    starts, ends = _generation_journal(out, ph)
    if len(starts) > plan['max_generation_requests']:
        raise RuntimeError('Existing generation journal exceeds budget')
    done = _results(plan, out, ph, cases, requests, ends)
    chosen = [r for r in requests if splits is None or r['split'] in splits]
    if not chosen:
        raise ValueError('Requested split has no planned requests')
    needed = [r for r in chosen if (r['sample_id'], r['arm']) not in done]
    physical_done = {(start['sample_id'], start['payload_sha256']) for start in starts.values()}
    requires_service = any((r['sample_id'], digest(r['payload'])) not in physical_done for r in needed)
    if requires_service:
        identity = _owned_identity(plan, art)
        save(out / 'workflow_started.json', dict(plan_sha256=ph, unix=time.time(), service_identity=identity))
    groups = {}
    for request in needed:
        groups.setdefault(request['sample_id'], []).append(request)
    semaphore, journal_lock, stopping = asyncio.Semaphore(2), asyncio.Lock(), asyncio.Event()
    endpoint = plan.get('endpoint', 'http://127.0.0.1:8056/v1/chat/completions')
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(900, connect=20)) as client:
        async def one_case(sid, items):
            async with semaphore:
                for request in items:
                    if stopping.is_set():
                        return
                    arm, payload = request['arm'], request['payload']
                    fp = digest(payload)
                    matches = [end for rid, end in ends.items()
                               if starts[rid]['sample_id'] == sid and starts[rid]['payload_sha256'] == fp]
                    try:
                        if matches:
                            if len(matches) != 1:
                                raise RuntimeError('Ambiguous exact-payload replay')
                            end = matches[0]
                        else:
                            remaining = min(_deadline(plan, 'deadline_unix'), _deadline(plan, 'service_deadline_unix')) - time.time()
                            if remaining <= 0:
                                raise RuntimeError('Frozen generation/service deadline reached')
                            rid = uuid.uuid4().hex
                            location = art / 'wire' / sid / arm / rid
                            wire = await asyncio.to_thread(standing.write_bytes,
                                location.with_suffix('.request.json.gz'), gzip.compress(encoded(payload), mtime=0))
                            async with journal_lock:
                                if stopping.is_set():
                                    return
                                if len(starts) >= plan['max_generation_requests']:
                                    raise RuntimeError('Physical generation request budget exhausted')
                                start = dict(event='start', request_id=rid, plan_sha256=ph, sample_id=sid, arm=arm,
                                             payload_sha256=fp, request=wire, pages=request['info']['pages'],
                                             image_sha256=request['info']['image_sha256'], unix=time.time())
                                append(out / 'generation_requests.jsonl', start)
                                starts[rid] = start
                            begun = time.monotonic()
                            try:
                                response = await client.post(endpoint, json=payload,
                                    timeout=httpx.Timeout(min(900., remaining), connect=min(20., remaining)))
                                spec = await asyncio.to_thread(standing.write_bytes,
                                    location.with_suffix('.response.json.gz'), gzip.compress(response.content, mtime=0))
                                try:
                                    body = standing.strict_json(response.content)
                                    usage = body.get('usage') if isinstance(body, dict) else None
                                except (ValueError, TypeError):
                                    usage = None
                                end = dict(event='end', request_id=rid, plan_sha256=ph, sample_id=sid, arm=arm,
                                           payload_sha256=fp, outcome='received', status_code=response.status_code,
                                           response=spec, seconds=time.monotonic()-begun, usage=usage,
                                           unknown_usage=not isinstance(usage, dict), unix=time.time())
                                append(out / 'generation_requests.jsonl', end)
                                ends[rid] = end
                            except BaseException as exc:
                                stopping.set()
                                # If persisting a received response itself failed, leaving the
                                # started request unresolved is safer than declaring a retry.
                                if rid not in ends:
                                    unknown = dict(event='end', request_id=rid, plan_sha256=ph, sample_id=sid, arm=arm,
                                        payload_sha256=fp, outcome='unknown', error_type=type(exc).__name__,
                                        seconds=time.monotonic()-begun, unknown_usage=True, unix=time.time())
                                    append(out / 'generation_requests.jsonl', unknown)
                                    ends[rid] = unknown
                                raise
                        result = materialize(cases[sid], request, ph, end)
                        append(out / 'arms' / arm / 'results.jsonl', result)
                        done[sid, arm] = result
                        print(json.dumps(dict(generated=sid, arm=arm, split=request['split'],
                            execution_status=result['execution_status'], physical=len(starts))), flush=True)
                    except BaseException:
                        stopping.set()
                        raise
        completed = await asyncio.gather(*(one_case(sid, items) for sid, items in groups.items()), return_exceptions=True)
        errors = [r for r in completed if isinstance(r, BaseException)]
        if errors:
            raise RuntimeError('Generation stopped; no automatic resend: ' + repr(errors[0])) from errors[0]
    if any((r['sample_id'], r['arm']) not in done for r in chosen):
        raise RuntimeError('Requested generation phase incomplete')
    complete = len(done) == len(requests)
    if complete:
        save(out / 'generation_complete.json', dict(plan_sha256=ph, unix=time.time(), logical_count=len(done)))
    return dict(plan_sha256=ph, physical_generation_requests=len(starts), logical_count=len(done), all_generated=complete)


class SingleAttemptJournal(standing.Journal):
    """Same evaluator contract and journal format, zero automatic HTTP retries."""
    def request(self, client, label, payload):
        self._validate(payload)
        previous = self.by_label.get(label, [])
        if previous:
            if len(previous) != 1 or previous[0]['payload_sha256'] != digest(payload):
                raise ValueError('Judge replay identity differs')
            end = self.ends[previous[0]['request_id']]
            if end.get('outcome') != 'received':
                raise RuntimeError('Prior judge outcome unresolved; no automatic resend')
            return standing.objectify(standing.inspect_response(standing.read_bytes(end['response']), end['status_code'])['body'])
        self.sleep(max(0, self.last_request_unix + self.min_interval - self.clock()))
        remaining = _deadline(self.plan, 'judge_deadline_unix', self.plan['deadline_unix']) - self.clock()
        if remaining <= 0 or len(self.starts) >= self.limit:
            raise RuntimeError('Judge deadline/request limit reached')
        rid = len(self.starts) + 1
        location = self.art / 'judge_wire' / f'{rid:05d}'
        request = standing.write_bytes(location.with_suffix('.request.json.gz'), gzip.compress(encoded(payload), mtime=0))
        start = dict(event='start', request_id=rid, label=label, attempt=1, plan_sha256=self.ph,
                     payload_sha256=digest(payload), unix=self.clock(), sdk_max_retries=0, request=request)
        self.by_label.setdefault(label, []).append(start)
        self._event(start)
        self.last_request_unix = start['unix']
        begun = time.monotonic()
        try:
            response = client.with_options(max_retries=0, timeout=min(600., remaining)).chat.completions.with_raw_response.create(**payload)
            data, status = response.http_response.content, response.status_code
        except Exception as exc:
            reply = getattr(exc, 'response', None)
            data, status = getattr(reply, 'content', None), getattr(reply, 'status_code', None)
            end = dict(event='end', request_id=rid, label=label, attempt=1, plan_sha256=self.ph,
                       unix=self.clock(), seconds=time.monotonic()-begun, error_type=type(exc).__name__,
                       outcome='http_error' if isinstance(data, bytes) else 'transport_error',
                       status_code=status, retryable=False, usage=None, unknown_usage=True)
            if isinstance(data, bytes):
                end['response'] = standing.write_bytes(location.with_suffix('.response.bin'), data)
            self._event(end)
            raise RuntimeError('Judge outcome unresolved; no automatic retry') from exc
        spec = standing.write_bytes(location.with_suffix('.response.bin'), data)
        end = dict(event='end', request_id=rid, label=label, attempt=1, plan_sha256=self.ph,
                   unix=self.clock(), seconds=time.monotonic()-begun, outcome='received',
                   status_code=status, response=spec, retryable=False)
        try:
            parsed = standing.inspect_response(data, status)
        except RuntimeError:
            end.update(outcome='invalid_response', usage=None, unknown_usage=True)
            self._event(end)
            raise
        end.update(usage=parsed['usage'], unknown_usage=not isinstance(parsed['usage'], dict))
        self._event(end)
        return standing.objectify(parsed['body'])


def grade(plan_path, *, art=ART, splits=None, client_factory=None):
    plan, ph, out = load_plan(plan_path)
    public_cases, requests = load_requests(plan)
    _, settled = _generation_journal(out, ph)
    _results(plan, out, ph, public_cases, requests, settled)
    _, _, cases, results = standing.load_inputs(out)
    clients = []
    def factory():
        if not clients:
            if client_factory is not None:
                clients.append(client_factory())
            else:
                import httpx
                from openai import OpenAI
                clients.append(OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),
                    base_url='https://llm-api.net/v1', max_retries=0, timeout=600,
                    http_client=httpx.Client(trust_env=False, timeout=600)))
        return clients[0]
    with (out / '.judge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = SingleAttemptJournal(plan, ph, art=art, out=out, min_interval=2)
        previous = rows(out / 'judgments.jsonl')
        prior = {(r['arm'], r['sample_id']): r for r in previous}
        generated = {(r['arm'], r['sample_id']): r for r in results}
        if len(prior) != len(previous) or not set(prior) <= set(generated):
            raise ValueError('Duplicate/foreign prior judgment')
        cache = {}
        for key, label in prior.items():
            standing.validate_label(label, generated[key], cases[key[1]], ph, journal)
            if label['judgment_source'] != 'execution_failure_zero':
                cache.setdefault(label['cache_identity'], label)
        try:
            for result in results:
                key = result['arm'], result['sample_id']
                if key in prior or (splits is not None and result['split'] not in splits):
                    continue
                truth = cases[key[1]]
                identity = standing.cache_identity(truth, result['predicted_answer'])
                label = dict(sample_id=key[1], arm=key[0], split=result['split'], plan_sha256=ph,
                    generation_sha256=digest(result), cache_identity=identity,
                    predicted_answer=result['predicted_answer'], contract=standing.CONTRACT,
                    unresolved_judge=False, unix=time.time())
                if result['execution_status'] == 'failed':
                    label.update(score=0, execution_failure=True, judgment_source='execution_failure_zero')
                elif identity in cache:
                    reference = cache[identity]
                    label.update(score=reference['score'], execution_failure=False, judgment_source='same_answer_cache',
                        raw_judgment=reference['raw_judgment'], judge_request_ids=reference['judge_request_ids'],
                        reference=dict(arm=reference['arm'], sample_id=reference['sample_id']))
                else:
                    raw = standing.evaluate(truth, result['predicted_answer'], standing.Wrapper(factory, journal, identity))
                    label.update(score=raw.get('score'), execution_failure=False, judgment_source='standing_evaluator',
                        raw_judgment=raw, judge_request_ids=[e['request_id'] for e in journal.by_label.get(identity, [])])
                    if type(label['score']) in (int, float) and label['score'] in (0, 1):
                        label['score'] = int(label['score'])
                standing.validate_label(label, result, truth, ph, journal)
                append(out / 'judgments.jsonl', label)
                prior[key] = label
                if not label['execution_failure']:
                    cache.setdefault(identity, label)
                print(json.dumps(dict(sample_id=key[1], arm=key[0], split=result['split'],
                    settled=True, source=label['judgment_source'])), flush=True)
        finally:
            for client in clients:
                client.close()
    return dict(plan_sha256=ph, generation_count=len(results), judgment_count=len(prior),
                physical_judge_requests=len(journal.starts))


def account(plan_path, *, art=ART):
    plan, ph, out = load_plan(plan_path)
    result = dict(plan_sha256=ph, unix=time.time())
    for prefix in ('generation', 'judge'):
        events = rows(out / (prefix + '_requests.jsonl'))
        if any(e.get('plan_sha256') != ph for e in events):
            raise ValueError('Foreign accounting event')
        starts = {e['request_id']: e for e in events if e['event'] == 'start'}
        ends = {e['request_id']: e for e in events if e['event'] == 'end'}
        usage = Counter()
        unknown = 0
        for rid in starts:
            end = ends.get(rid, {})
            raw = end.get('usage')
            if not isinstance(raw, dict):
                unknown += 1
            else:
                for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    if type(raw.get(key)) is int:
                        usage[key] += raw[key]
        result[prefix] = dict(physical_requests=len(starts), pending=len(set(starts)-set(ends)),
            unresolved=sum(ends.get(rid, {}).get('outcome') != 'received' for rid in starts),
            known_usage=dict(usage), unknown_usage_requests=unknown,
            http_seconds=sum(e.get('seconds', 0) for e in ends.values()))
        if prefix == 'generation':
            result[prefix]['image_exposures'] = sum(len(e.get('image_sha256', [])) for e in starts.values())
    released = Path(art) / 'server_released.json'
    result['service'] = json.loads(released.read_text()) if released.exists() else dict(released=False)
    return result


def check(plan_path):
    plan, ph, out = load_plan(plan_path)
    cases, requests = load_requests(plan)
    starts, ends = _generation_journal(out, ph)
    done = _results(plan, out, ph, cases, requests, ends)
    return dict(status='PASS', plan_sha256=ph, public_cases=len(cases), planned_requests=len(requests),
                split_counts=dict(Counter(r['split'] for r in requests)), existing_results=len(done),
                physical_generation_requests=len(starts), new_model_calls=0)


def workflow(plan_path, *, art=ART, splits=None):
    plan, ph, out = load_plan(plan_path)
    art = Path(art)
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    _, requests = load_requests(plan)
    order = plan.get('split_order', list(dict.fromkeys(r['split'] for r in requests)))
    available = {r['split'] for r in requests}
    if set(order) != available or len(order) != len(available):
        raise ValueError('split_order must list each planned split exactly once')
    if splits is not None and not set(splits) <= available:
        raise ValueError('Unknown requested split')
    selected = [split for split in order if splits is None or split in splits]
    all_generated, aborted = False, False
    with (out / '.workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for split in selected:
                state = asyncio.run(generate(plan_path, art=art, splits=[split]))
                all_generated = state['all_generated']
                gate = plan.get('smoke_gate', {})
                if gate.get('split') == split:
                    count = sum(r['execution_status'] == 'success' for arm in plan['arms']
                        for r in rows(out / 'arms' / arm / 'results.jsonl') if r['split'] == split)
                    minimum = gate['min_valid_terminal']
                    if type(minimum) is not int or minimum < 0:
                        raise ValueError('Invalid frozen smoke gate')
                    save(out / 'smoke_gate.json', dict(plan_sha256=ph, split=split,
                         valid_terminal=count, minimum=minimum, passed=count >= minimum, unix=time.time()))
                    if count < minimum:
                        raise RuntimeError('Frozen technical smoke gate failed')
            result = grade(plan_path, art=art, splits=selected)
            if all_generated and result['judgment_count'] == len(requests):
                save(out / 'workflow_complete.json', dict(result, unix=time.time()))
            else:
                save(out / 'workflow_phase_complete.json', dict(result, splits=selected, unix=time.time()))
            return result
        except BaseException as exc:
            aborted = True
            save(out / 'workflow_abort.json', dict(plan_sha256=ph, unix=time.time(),
                 error_type=type(exc).__name__, error=str(exc)))
            raise
        finally:
            if all_generated or aborted:
                (art / 'STOP_SERVER').touch()
            save(out / 'runtime_accounting.json', account(plan_path, art=art))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'serve', 'workflow', 'grade', 'account'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--art', type=Path, default=ART)
    parser.add_argument('--split', action='append')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.mode in ('serve', 'workflow', 'grade') and not args.execute:
        parser.error(args.mode + ' requires explicit --execute')
    if args.mode == 'serve':
        plan, _, out = load_plan(args.plan)
        config = plan.get('service', {})
        if set(config) - {'gpu', 'port', 'memory', 'idle_seconds', 'startup_seconds'}:
            raise ValueError('Unsupported service override; fixed original9B BF16/64k/32images/cache0')
        serve(ServiceConfig(gpu=config.get('gpu', 0), port=config.get('port', 8056),
              memory=config.get('memory', .47), idle_seconds=config.get('idle_seconds', 2700),
              startup_seconds=config.get('startup_seconds', 1200),
              deadline_unix=plan['service_deadline_unix']), art=args.art, out=out)
    elif args.mode == 'check':
        print(json.dumps(check(args.plan)), flush=True)
    elif args.mode == 'account':
        print(json.dumps(account(args.plan, art=args.art)), flush=True)
    else:
        result = globals()[args.mode](args.plan, art=args.art, splits=args.split)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
