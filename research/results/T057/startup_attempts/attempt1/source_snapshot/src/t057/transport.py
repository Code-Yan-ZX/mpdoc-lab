"""Durable one-attempt HTTP with owned model identities and finite budgets."""
import asyncio
import copy
import fcntl
import gzip
import json
from pathlib import Path
import threading
import time
import uuid

from src.t053.runtime import listener_owned, process_start_ticks
from src.t053.judge import read_bytes, strict_json, write_bytes
from src.t057.common import ART, OUT, append, digest, encoded, rows, save, sha


class Abort(BaseException):
    """Uncertain outcome/global exhaustion must cross upstream retry handlers."""


class KnownFailure(BaseException):
    """A received HTTP/schema/capacity failure; preserve the original response."""


def checked_response(body, status, n):
    """Identical failure semantics for first dispatch and exact wire replay."""
    if status >= 500 or status == 429:
        raise Abort('Common service HTTP failure; stop without resending')
    if status != 200 or not isinstance(body, dict):
        raise KnownFailure('Received HTTP/schema failure: ' + str(status))
    usage = body.get('usage')
    if not isinstance(usage, dict) or not all(type(usage.get(k)) is int and usage[k] >= 0
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')):
        raise Abort('Response usage incomplete; original response retained')
    if usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']:
        raise Abort('Response usage totals differ')
    if not isinstance(body.get('choices'), list) or len(body['choices']) != n:
        raise KnownFailure('Received completion count differs')
    return body


def ready_identity(plan, role):
    cfg = plan['services'][role]
    d = ART / 'services' / role
    p = d / 'server_ready.json'
    r = json.loads(p.read_text())
    if (r['config'] != cfg or r['plan_sha256'] != plan['_sha256']
            or (d / 'server_released.json').exists()
            or process_start_ticks(r['pid']) != r['proc_start_ticks']
            or not listener_owned(r['pid'], cfg['port'])):
        raise Abort('Owned service identity no longer live: ' + role)
    return dict(role=role, service_ready_sha256=sha(p), pid=r['pid'], proc_start_ticks=r['proc_start_ticks'])


def replay_events(ph):
    starts, ends = {}, {}
    for e in rows(OUT / 'generation_requests.jsonl'):
        if e.get('plan_sha256') != ph: raise Abort('Foreign journal entry')
        target = starts if e['event'] == 'start' else ends if e['event'] == 'end' else None
        if target is None or e['request_id'] in target: raise Abort('Duplicate/invalid journal event')
        target[e['request_id']] = e
    if starts.keys() != ends.keys(): raise Abort('Unsettled physical request; do not resend')
    for rid, s in starts.items():
        e = ends[rid]
        if e['payload_sha256'] != s['payload_sha256'] or e['outcome'] != 'received':
            raise Abort('Unresolved outcome; do not resend')
        if digest(strict_json(gzip.decompress(read_bytes(s['request'])))) != s['payload_sha256']:
            raise Abort('Original request wire changed')
        read_bytes(e['response'])
    return starts, ends


class Recorder:
    def __init__(self, plan, ph, case, arm):
        self.plan = dict(plan, _sha256=ph)
        self.ph, self.case, self.arm = ph, case, arm
        self.lock = threading.RLock()
        self.records, self.step = [], 0
        starts, ends = replay_events(ph)
        self.prior = {}
        for rid, start in starts.items():
            if start['sample_id'] == case['sample_id'] and start['arm'] == arm:
                key = start['role'], start['stage']
                if key in self.prior: raise Abort('A physical stage was dispatched twice')
                self.prior[key] = (start, ends[rid])

    def post_json(self, endpoint, payload, role, stage):
        import httpx
        with self.lock:
            cfg = self.plan['services'][role]
            wanted = f"http://127.0.0.1:{cfg['port']}/v1/chat/completions"
            endpoint = endpoint.rstrip('/')
            if endpoint.endswith('/v1'): endpoint += '/chat/completions'
            if endpoint != wanted: raise Abort('Unexpected model endpoint')
            payload = copy.deepcopy(payload)
            extra = payload.pop('extra_body', {}) or {}
            if set(extra) & set(payload): raise Abort('Ambiguous duplicate extra_body fields')
            payload.update(extra)
            if payload.get('model') != cfg['model_alias']: raise Abort('Unexpected served model alias')
            self.step += 1
            if role == 'extractor':
                payload.setdefault('max_tokens', self.plan['extractor']['max_tokens'])
                stable_seed = int(digest(['T057-seed-v1', self.case['seed'], role, str(stage)])[:8], 16) % (2**31)
                payload.setdefault('seed', stable_seed)
                if payload['max_tokens'] != self.plan['extractor']['max_tokens']:
                    raise Abort('Extractor output cap drift')
            if role == 'reader':
                payload.update(seed=self.case['seed'], stream=False,
                               chat_template_kwargs={'enable_thinking': False})
                payload.pop('max_completion_tokens', None)
                payload['max_tokens'] = 16384 if self.arm == 'L' else 4096
                if not 1 <= payload.get('n', 1) <= (8 if self.arm == 'L' else 1):
                    raise Abort('Reader multiplicity drift')
            payload['stream'] = False
            now = time.time()
            if now >= self.plan['deadline_unix']: raise Abort('Research deadline reached')
            images = []
            import base64, hashlib
            for msg in payload['messages']:
                if isinstance(msg.get('content'), list):
                    for part in msg['content']:
                        if part.get('type') == 'image_url':
                            url = part['image_url']['url']
                            if not url.startswith('data:image/'): raise Abort('Nonlocal image URL')
                            data = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                            images.append(dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
            if len(images) > cfg['max_images']: raise KnownFailure('Image capacity exceeded before dispatch')
            prior = self.prior.get((role, str(stage)))
            if prior is not None:
                start, end = prior
                if digest(payload) != start['payload_sha256']:
                    raise Abort('Attempted replay changed the exact payload')
                try: body = strict_json(read_bytes(end['response']))
                except (ValueError, TypeError): body = None
                self.records.append(end)
                return checked_response(body, end['status_code'], payload.get('n', 1))
            identity = ready_identity(self.plan, role)
            rid = uuid.uuid4().hex
            location = ART / 'wire' / self.case['sample_id'] / self.arm / rid
            wire = write_bytes(location.with_suffix('.request.json.gz'), gzip.compress(encoded(payload), mtime=0))
            start = dict(event='start', request_id=rid, sample_id=self.case['sample_id'], split=self.case['split'],
                         arm=self.arm, role=role, stage=str(stage), step=self.step, plan_sha256=self.ph,
                         payload_sha256=digest(payload), request=wire, service_identity=identity,
                         n=payload.get('n', 1), images=images, max_tokens=payload.get('max_tokens'), unix=now)
            with (OUT / '.request.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                path = OUT / 'generation_budget.json'
                b = json.loads(path.read_text()) if path.exists() else dict(plan_sha256=self.ph, reserved=0, per_sample={})
                key = self.case['sample_id'] + '/' + self.arm
                used = b['per_sample'].get(key, 0)
                if b['plan_sha256'] != self.ph or b['reserved'] >= self.plan['max_generation_requests']:
                    raise Abort('Global physical generation budget exhausted')
                cap = self.plan['max_extraction_http_per_case'] if self.arm == 'X' else self.plan['max_reader_http_per_case']
                if used >= cap: raise KnownFailure('Per-case method call budget exhausted')
                b['reserved'] += 1; b['per_sample'][key] = used + 1
                save(path, b); append(OUT / 'generation_requests.jsonl', start)
            began = time.monotonic()
            received = False
            try:
                timeout = min(1800., self.plan['deadline_unix'] - time.time())
                with httpx.Client(timeout=httpx.Timeout(timeout, connect=min(30., timeout)), trust_env=False) as client:
                    response = client.post(endpoint, json=payload)
                raw = response.content
                spec = write_bytes(location.with_suffix('.response.bin'), raw)
                try: body = strict_json(raw)
                except (ValueError, TypeError): body = None
                end = dict(start, event='end', status_code=response.status_code, response=spec,
                           outcome='received', seconds=time.monotonic()-began, unix=time.time(),
                           usage=body.get('usage') if isinstance(body, dict) else None,
                           unknown_usage=not isinstance(body, dict) or not isinstance(body.get('usage'), dict)
                           or not all(type(body['usage'].get(k)) is int for k in
                                      ('prompt_tokens', 'completion_tokens', 'total_tokens')))
                append(OUT / 'generation_requests.jsonl', end); self.records.append(end)
                received = True
                return checked_response(body, response.status_code, payload.get('n', 1))
            except (Abort, KnownFailure): raise
            except BaseException as exc:
                if not received:
                    append(OUT / 'generation_requests.jsonl', dict(start, event='end', outcome='unknown',
                           error_type=type(exc).__name__, seconds=time.monotonic()-began, unix=time.time(),
                           usage=None, unknown_usage=True))
                raise Abort('Physical outcome unknown; original request retained') from exc

    async def complete(self, payload, stage='reader', attempt=1):
        cfg = self.plan['services']['reader']
        return await asyncio.to_thread(self.post_json, f"http://127.0.0.1:{cfg['port']}/v1/chat/completions",
                                       payload, 'reader', str(stage) + '/attempt' + str(attempt))

    def summary(self):
        records = list({r['request_id']: r for r in self.records}.values())
        return dict(physical_requests=len(records), request_ids=[r['request_id'] for r in records],
                    known_usage={k: sum((r.get('usage') or {}).get(k, 0) for r in records)
                                 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                    unknown_usage_requests=sum(r['unknown_usage'] for r in records),
                    http_seconds=sum(r['seconds'] for r in records))
