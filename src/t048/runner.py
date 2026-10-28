"""Independent, bounded technical continuation of the frozen B/D adapters.

Old completed cases are reused. An interrupted control flow is reconstructed
with exact old responses; its last unknown gets one declared exact-payload
replacement. Original ledgers and workspaces are never written by this client.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import time
import traceback
import uuid

from src.t048.common import (ROOT, ART, OUT, ARMS, COST_FIELDS, OUTCOME_FIELDS, append,
    digest, encoded, rows, save, sha, wire, read_wire, load_frozen, require_deadline,
    require_server_identity, usage_cost)
from src.t048.replay import normalize_payload, ReplayMismatch, run_adapter, ORIGINAL_ART


class OutcomeUnknown(BaseException):
    pass


class PhysicalRequestFailure(BaseException):
    pass


class BudgetExceeded(BaseException):
    pass


class StudyBudgetExceeded(BaseException):
    pass


class ServiceFailure(BaseException):
    pass


def empty_cost():
    return {key: [] if key == 'request_ids' else 0 for key in COST_FIELDS}


def sum_cost(values):
    result = empty_cost()
    for value in values:
        if set(value) != set(COST_FIELDS):
            raise ReplayMismatch('Incomplete physical cost attribution')
        for key in COST_FIELDS:
            result[key] += value[key]
    return result


def event_cost(end):
    return dict(calls=1, **usage_cost(end.get('usage')),
        image_exposures=end['image_count'] * end['n'], model_http_seconds=end['seconds'],
        length_choices=sum(reason == 'length' for reason in end.get('finish_reasons', [])),
        request_ids=[end['request_id']], requested_candidates=end['n'],
        generated_candidates=end.get('choices_count', 0), image_blocks_sent=end['image_count'])


def inspect_images(payload):
    result = []
    for message in payload['messages']:
        if not isinstance(message.get('content'), list):
            continue
        for part in message['content']:
            if part.get('type') == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:'):
                    raise ReplayMismatch('Remote generation images forbidden')
                body = base64.b64decode(url.split(',', 1)[1], validate=True)
                result.append(dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body)))
    return result


def parse_events(events, ph):
    starts, ends = {}, {}
    for event in events:
        if event.get('plan_sha256') != ph or event.get('arm') not in ARMS or event.get('event') not in ('start', 'end'):
            raise ReplayMismatch('Foreign T048 physical journal event')
        target = starts if event['event'] == 'start' else ends
        if event['request_id'] in target:
            raise ReplayMismatch('Duplicate T048 physical journal event')
        target[event['request_id']] = event
    for rid, end in ends.items():
        if rid not in starts or any(end.get(key) != value for key, value in starts[rid].items() if key not in ('event', 'unix')):
            raise ReplayMismatch('T048 physical end changed its start identity')
        if end.get('outcome') not in ('received', 'unknown'):
            raise ReplayMismatch('Unclassified T048 terminal receipt')
    logical_keys = [(start['arm'], start['sample_id'], start['logical_step']) for start in starts.values()]
    replacements = [start['replaces_unknown_request_id'] for start in starts.values() if start.get('replaces_unknown_request_id')]
    if len(logical_keys) != len(set(logical_keys)) or len(replacements) != len(set(replacements)):
        raise ReplayMismatch('Duplicate logical step or repeated technical replacement')
    return starts, ends


class Journal:
    """File-locked cumulative ledger shared by the two isolated method workers."""
    def __init__(self, plan, ph, *, art=ART, out=OUT):
        self.plan, self.ph, self.art, self.out = plan, ph, Path(art), Path(out)
        self.path, self.anchor = self.out / 'generation_requests.jsonl', self.out / 'generation_budget.json'
        self.out.mkdir(parents=True, exist_ok=True)

    def _load_unlocked(self):
        events = rows(self.path)
        if self.anchor.exists():
            anchor = json.loads(self.anchor.read_text())
            if (not self.path.exists() or anchor['plan_sha256'] != self.ph or anchor['journal_sha256'] != sha(self.path)
                    or anchor['reserved'] != sum(event['event'] == 'start' for event in events)):
                raise OutcomeUnknown('New T048 journal/anchor changed or was interrupted')
        elif events:
            raise OutcomeUnknown('New T048 journal lacks its cumulative budget anchor')
        return parse_events(events, self.ph)

    def snapshot(self):
        with (self.out / '.request.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._load_unlocked()

    def _append_unlocked(self, event, starts):
        append(self.path, event)
        if event['event'] == 'start':
            starts[event['request_id']] = event
        save(self.anchor, dict(plan_sha256=self.ph, reserved=len(starts), journal_sha256=sha(self.path),
            original_physical_calls=self.plan['original_generation_physical_calls'],
            original_plus_new_physical_calls=self.plan['original_generation_physical_calls'] + len(starts)))

    async def complete(self, public, arm, payload, stage, attempt, logical_step,
                       original_calls, replaces_unknown_request_id=None, transport=None):
        """Reserve once globally; an existing settled reply is replayed locally."""
        with (self.out / '.request.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            starts, ends = self._load_unlocked()
            matches = [start for start in starts.values() if start['arm'] == arm and
                start['sample_id'] == public['sample_id'] and start['logical_step'] == logical_step]
            if matches:
                start = matches[0]
                if (start['request_id'] not in ends or start['payload_sha256'] != digest(payload)
                        or start['stage'] != str(stage) or start['attempt'] != attempt
                        or start.get('replaces_unknown_request_id') != replaces_unknown_request_id):
                    raise OutcomeUnknown('Pending or changed prior T048 request; do not issue a replacement or retry')
                end = ends[start['request_id']]
                if end.get('outcome') != 'received':
                    raise OutcomeUnknown('Prior same logical request is unknown; no retry is authorized')
                return read_wire(end['response']), end, True
            if any(end.get('outcome') == 'unknown' for end in ends.values()):
                raise OutcomeUnknown('A T048 request is unknown; no further reservation is authorized')
            if any(end.get('outcome') == 'received' and end.get('status_code', 0) >= 500 for end in ends.values()):
                raise ServiceFailure('A T048 request received HTTP5xx; no further reservation is authorized')
            try:
                require_deadline(self.plan)
            except RuntimeError as exc:
                raise StudyBudgetExceeded(str(exc)) from exc
            if self.plan['original_generation_physical_calls'] + len(starts) >= 9000 or len(starts) >= self.plan['limits']['generation_http']:
                raise StudyBudgetExceeded('Original 9000 global physical bound, including original unknown requests, reached')
            new_case_calls = sum(start['arm'] == arm and start['sample_id'] == public['sample_id'] for start in starts.values())
            if original_calls + new_case_calls >= 64:
                raise BudgetExceeded('Original 64 per-case physical bound, including old unknown and replacement, reached')
            if transport is None:
                require_server_identity(self.plan)
            rid = uuid.uuid4().hex
            location = self.art / 'wire' / arm / public['sample_id'] / rid
            images = inspect_images(payload)
            start = dict(event='start', request_id=rid, arm=arm, sample_id=public['sample_id'], split=public['split'],
                stage=str(stage), attempt=attempt, logical_step=logical_step,
                step=original_calls + new_case_calls + 1, plan_sha256=self.ph,
                payload_sha256=digest(payload), request=wire(location.with_suffix('.request.json.gz'), payload),
                unix=time.time(), n=payload.get('n', 1), image_count=len(images), images=images,
                temperature=payload.get('temperature'), top_p=payload.get('top_p'), max_tokens=16384,
                enable_thinking=False, seed=public['seed'], sdk_max_retries=0,
                replaces_unknown_request_id=replaces_unknown_request_id,
                technical_replacement=replaces_unknown_request_id is not None)
            self._append_unlocked(start, starts)
        begun = time.monotonic()
        try:
            if transport is None:
                import httpx
                remaining = self.plan['deadline_unix'] - time.time()
                if remaining <= 0:
                    raise TimeoutError('Deadline passed before dispatch')
                async with httpx.AsyncClient(timeout=httpx.Timeout(min(1800, remaining), connect=min(30, remaining)), trust_env=False) as client:
                    response = await client.post(self.plan['endpoint'] + '/chat/completions', json=payload)
                status_code = response.status_code
                try:
                    body = response.json()
                except ValueError:
                    body = {'non_json_body': response.text}
            else:
                status_code, body = await transport(payload)
            if not isinstance(body, dict):
                body = {'invalid_json_body': body}
            choices = body.get('choices', [])
            if not isinstance(choices, list):
                choices = []
            end = dict(start, event='end', unix=time.time(), seconds=time.monotonic() - begun,
                status_code=status_code, response=wire(location.with_suffix('.response.json.gz'), body),
                usage=body.get('usage'), finish_reasons=[choice.get('finish_reason') for choice in choices if isinstance(choice, dict)],
                choices_count=len(choices), outcome='received')
            self._end(end)
            return body, end, False
        except BaseException as exc:
            # Persistence exceptions are not permission to send another call.
            starts, ends = self.snapshot()
            if rid not in ends:
                self._end(dict(start, event='end', unix=time.time(), seconds=time.monotonic() - begun,
                    outcome='unknown', error_type=type(exc).__name__, usage=None))
            raise OutcomeUnknown('New T048 request outcome unknown; stop this client without zero filling') from exc

    def _end(self, end):
        with (self.out / '.request.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            starts, ends = self._load_unlocked()
            if end['request_id'] not in starts or end['request_id'] in ends:
                raise OutcomeUnknown('Duplicate/unmatched T048 terminal receipt')
            self._append_unlocked(end, starts)


class Recorder:
    def __init__(self, plan, ph, public, arm, journal, replay=None, transport=None):
        self.plan, self.ph, self.public, self.arm, self.journal = plan, ph, public, arm, journal
        self.replay = replay
        self.pairs = replay['pairs'] if replay else []
        self.reference_cost = replay['reference_cost'] if replay else empty_cost()
        self.logical_step, self.replayed, self.new_response_replays = 0, [], 0
        self.logical_request_ids = []
        self.transport = transport

    async def complete(self, payload, stage='generation', attempt=1):
        payload = normalize_payload(payload, self.public['seed'])
        self.logical_step += 1
        replacement = None
        if self.logical_step <= len(self.pairs):
            start, end = self.pairs[self.logical_step - 1]
            expected = read_wire(start['request'])
            if (self.logical_step != start['step'] or str(stage) != start['stage'] or attempt != start['attempt']
                    or digest(payload) != start['payload_sha256'] or encoded(payload) != encoded(expected)):
                raise ReplayMismatch('Frozen adapter did not reconstruct the exact original payload/stage/attempt')
            if end['outcome'] == 'received':
                self.replayed.append(start['request_id'])
                self.logical_request_ids.append(start['request_id'])
                return read_wire(end['response'])
            if self.logical_step != len(self.pairs) or start['request_id'] != self.replay['unknown_request_id']:
                raise ReplayMismatch('Only the last explicitly declared old unknown can receive one technical replacement')
            replacement = start['request_id']
        body, end, replayed = await self.journal.complete(self.public, self.arm, payload, stage, attempt,
            self.logical_step, self.reference_cost['calls'], replacement, self.transport)
        self.new_response_replays += int(replayed)
        if end['status_code'] >= 500:
            raise ServiceFailure('Replacement generation service HTTP5xx; no zero or ordinary retry')
        if end['status_code'] != 200 or len(body.get('choices', [])) != payload.get('n', 1):
            raise PhysicalRequestFailure('Observed HTTP failure or completion count mismatch')
        self.logical_request_ids.append(end['request_id'])
        return body

    def cost(self):
        starts, ends = self.journal.snapshot()
        selected = [end for rid, end in ends.items() if starts[rid]['arm'] == self.arm and
                    starts[rid]['sample_id'] == self.public['sample_id']]
        if any(end['outcome'] != 'received' for end in selected):
            raise OutcomeUnknown('Current sample has an unknown physical request')
        if any(start['request_id'] not in ends for start in starts.values() if
               start['arm'] == self.arm and start['sample_id'] == self.public['sample_id']):
            raise OutcomeUnknown('Current sample has a pending physical request')
        return sum_cost([event_cost(end) for end in sorted(selected, key=lambda value: value['step'])])


def identity(public, arm, ph):
    return dict(sample_id=public['sample_id'], split=public['split'], arm=arm,
        pdf_sha256=public['pdf_sha256'], input_sha256=public['input_sha256'], plan_sha256=ph)


def reused_result(public, arm, reference, ph):
    generation = reference['generation']
    if (reference['sample_id'] != public['sample_id'] or reference['arm'] != arm
            or reference['projection_sha256'] != digest(generation)
            or public['source_status'][arm] != 'reference_reuse' or generation['arm'] != arm
            or generation['sample_id'] != public['sample_id'] or generation['split'] != public['split']
            or generation['pdf_sha256'] != public['pdf_sha256'] or generation['execution_status'] not in ('success', 'failed')):
        raise ReplayMismatch('Frozen completed-output public projection differs')
    cost = reference['reference_cost']
    return dict({key: deepcopy(generation[key]) for key in OUTCOME_FIELDS if key in generation},
        **identity(public, arm, ph), **cost, reference_cost=deepcopy(cost), new_cost=empty_cost(),
        generation_source='reference_reuse', outcome_known=True, known_execution_failure=generation['execution_status'] == 'failed',
        new_http_calls=0, reused_http_calls=cost['calls'], prior_unknown_http_calls=0, replayed_http_calls=0,
        new_request_ids=[], reference_request_ids=cost['request_ids'],
        reference_public_sha256=reference['projection_sha256'], elapsed_seconds=0,
        logical_request_ids=reference['logical_request_ids'], old_unknown_request_ids=[])


def interface_gate(results, receipt, cases, ph):
    expected = {(arm, case['sample_id']) for arm in ARMS for case in cases if case['split'] == 'interface'}
    values = [result for result in results if result['split'] == 'interface']
    by_key = {(result['arm'], result['sample_id']): result for result in values}
    entries = receipt.get('entries', [])
    labels = {(entry['arm'], entry['sample_id']): entry for entry in entries}
    if (len(values) != len(by_key) or len(entries) != len(labels) or len(expected) != 12
            or by_key.keys() != expected or labels.keys() != expected or receipt.get('count') != 12
            or receipt.get('settled') is not True or receipt.get('plan_sha256') != ph
            or receipt.get('generation_results_sha256') != digest(sorted(values, key=lambda row: (row['sample_id'], row['arm'])))):
        raise ReplayMismatch('Formal continuation requires twelve bound interface results and settled labels')
    for key, result in by_key.items():
        entry = labels[key]
        if (set(entry) != {'sample_id', 'arm', 'result_sha256', 'settled'} or entry['settled'] is not True
                or entry['result_sha256'] != digest(result)):
            raise ReplayMismatch('Interface gate exposes private labels or lacks exact result binding')


def require_namespace(plan, namespace_spec):
    if namespace_spec is None or sha(namespace_spec) != plan['namespace_spec']['sha256']:
        raise ReplayMismatch('DocPilot must run in the explicitly frozen private IO namespace')
    spec = json.loads(Path(namespace_spec).read_text())
    for host_key, clone_key in (('host_workspaces', 'clone_workspaces'), ('host_cache', 'clone_cache')):
        a, b = Path(spec[host_key]).stat(), Path(spec[clone_key]).stat()
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            raise ReplayMismatch('Old logical write path does not map to the approved private T048 copy')


async def worker(arm, split, *, namespace_child=False, namespace_spec=None):
    plan, ph, cases = load_frozen(public_only=True)
    require_server_identity(plan)
    if arm == 'D_docpilot':
        if not namespace_child:
            raise ReplayMismatch('DocPilot continuation requires the reviewed namespace launcher')
        require_namespace(plan, namespace_spec)
    references = {(value['arm'], value['sample_id']): value for value in rows(plan['artifacts']['reference_public_generations']['path'])}
    interrupted = {(value['arm'], value['sample_id']): value for value in rows(plan['artifacts']['interrupted_replay']['path'])}
    directory = OUT / 'arms' / arm
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph)
        starts, ends = journal.snapshot()
        if any(end['outcome'] == 'unknown' for end in ends.values()):
            raise OutcomeUnknown('A previous T048 request is unknown; recovery cannot automatically resume')
        if any(end.get('status_code', 0) >= 500 for end in ends.values() if end['outcome'] == 'received'):
            raise ServiceFailure('A previous T048 request received HTTP5xx; recovery cannot automatically resume')
        if any(start['request_id'] not in ends for start in starts.values() if start['arm'] == arm):
            raise OutcomeUnknown('Prior same-arm request is pending; no ordinary retry')
        prior = rows(directory / 'results.jsonl')
        done = {row['sample_id'] for row in prior}
        if len(done) != len(prior) or any(row['plan_sha256'] != ph or row['arm'] != arm for row in prior):
            raise ReplayMismatch('Duplicate/foreign recovery results')
        if split == 'formal':
            all_interface = [row for method in ARMS for row in rows(OUT / 'arms' / method / 'results.jsonl') if row['split'] == 'interface']
            interface_gate(all_interface, json.loads((OUT / 'interface_gate.json').read_text()), cases, ph)
        for public in [case for case in cases if case['split'] == split]:
            sid = public['sample_id']
            if sid in done:
                continue
            source = public['source_status'][arm]
            if source == 'reference_reuse':
                result = reused_result(public, arm, references[arm, sid], ph)
            else:
                begun = time.monotonic()
                recorder = Recorder(plan, ph, public, arm, journal, interrupted.get((arm, sid)))
                error = None
                try:
                    workspace = ORIGINAL_ART / 'docpilot_workspaces' / sid if arm == 'D_docpilot' else None
                    actual = await run_adapter(public, arm, plan, recorder, workspace)
                except (OutcomeUnknown, StudyBudgetExceeded, ServiceFailure, ReplayMismatch):
                    raise
                except BaseException as exc:
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    error = traceback.format_exc()
                    actual = dict(predicted_answer='', execution_status='failed', pages_for_qa=[],
                        error_type=type(exc).__name__, error=str(exc))
                trace_path = ART / 'traces' / arm / f'{sid}.json'
                save(trace_path, dict(actual, error_traceback=error))
                new_cost = recorder.cost()
                reference_cost = recorder.reference_cost
                total = sum_cost([reference_cost, new_cost])
                result = dict({key: actual[key] for key in OUTCOME_FIELDS if key in actual},
                    **identity(public, arm, ph), **total, reference_cost=reference_cost, new_cost=new_cost,
                    generation_source='technical_continuation' if source == 'replay_unknown' else 'new_http',
                    outcome_known=True, known_execution_failure=actual['execution_status'] == 'failed',
                    new_http_calls=new_cost['calls'], reused_http_calls=reference_cost['calls'],
                    prior_unknown_http_calls=int(source == 'replay_unknown'), replayed_http_calls=len(recorder.replayed),
                    new_response_replays=recorder.new_response_replays,
                    logical_request_ids=recorder.logical_request_ids,
                    old_unknown_request_ids=[recorder.replay['unknown_request_id']] if recorder.replay else [],
                    new_request_ids=new_cost['request_ids'], reference_request_ids=reference_cost['request_ids'],
                    trace_path=str(trace_path), trace_sha256=sha(trace_path), elapsed_seconds=time.monotonic() - begun)
            append(directory / 'results.jsonl', result)
            done.add(sid)
            print(json.dumps({key: result[key] for key in ('sample_id', 'arm', 'split', 'execution_status', 'generation_source', 'new_http_calls')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--split', choices=('interface', 'formal'), required=True)
    parser.add_argument('--namespace-child', action='store_true')
    parser.add_argument('--namespace-spec', type=Path)
    args = parser.parse_args()
    try:
        asyncio.run(worker(args.arm, args.split, namespace_child=args.namespace_child, namespace_spec=args.namespace_spec))
    except BaseException as exc:
        save(OUT / f'client_abort_{args.arm}.json', dict(arm=args.arm, split=args.split, unix=time.time(),
            error_type=type(exc).__name__, message=str(exc), zero_fill=False,
            original_unknowns_preserved=True, scope='T048 client only; no model service management'))
        raise


if __name__ == '__main__':
    main()
