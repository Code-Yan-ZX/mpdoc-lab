"""Bounded T050 client: public frozen payloads only, no service management.

Both arms always receive one fresh QA per case, even when the candidates agree.
There is no request retry. A transport-unknown outcome or HTTP5xx stops T050.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import fcntl
import hashlib
import json
from pathlib import Path
import time
import uuid

from src.t050.common import (ART, OUT, ARMS, COST_FIELDS, OUTCOME_FIELDS, append,
    digest, rows, save, sha, wire, read_wire, load_frozen, require_deadline,
    require_server_identity, usage_cost)
from src.t021_revision.response import extract_final


class OutcomeUnknown(RuntimeError):
    pass


class SharedServiceFailure(RuntimeError):
    pass


def inspect_images(payload):
    images = []
    for message in payload['messages']:
        if not isinstance(message.get('content'), list):
            continue
        for part in message['content']:
            if part.get('type') == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/png;base64,'):
                    raise ValueError('Only frozen inline PNG pages are permitted')
                body = base64.b64decode(url.split(',', 1)[1], validate=True)
                images.append(dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body)))
    return images


def validate_payload(payload, public, arm):
    if (arm not in ARMS or digest(payload) != public['target_payloads'][arm]['sha256']
            or payload.get('seed') != public['seed'] or payload.get('model') != 'docmemo-model'
            or payload.get('max_tokens') != 16384 or payload.get('stream') is not False
            or payload.get('temperature') != .1 or payload.get('top_p') != .001
            or payload.get('repetition_penalty') != 1.05 or payload.get('n') != 1
            or payload.get('chat_template_kwargs') != {'enable_thinking': False}):
        raise ValueError('Frozen target payload or generation settings differ')
    messages = payload.get('messages')
    if not isinstance(messages, list) or len(messages) != 1 or messages[0].get('role') != 'user':
        raise ValueError('Frozen message shape differs')
    content = messages[0].get('content')
    pages = public['selected_reader_pages']
    if (not isinstance(content, list) or len(content) != 1 + 2 * len(pages)
            or content[0].get('type') != 'text' or pages != sorted(set(pages)) or len(pages) > 30):
        raise ValueError('Physical page/image layout differs')
    for index, page in enumerate(pages):
        if (content[1 + 2 * index] != {'type': 'text', 'text': f'Physical PDF page {page}'}
                or content[2 + 2 * index].get('type') != 'image_url'
                or content[2 + 2 * index]['image_url'].get('detail') != 'high'):
            raise ValueError('Explicit physical page caption/image order changed')
    actual = inspect_images(payload)
    if len(actual) != len(pages) or any(image['sha256'] != public['page_image_sha256'][str(page)]
                                      for page, image in zip(pages, actual)):
        raise ValueError('Frozen actual physical-page PNG bytes differ')


def known_result(body, status_code, pages):
    """Only observed, known HTTP/response failures become execution failures."""
    if status_code >= 500:
        raise SharedServiceFailure('Generation service HTTP5xx; retain receipt and stop T050 without assigning zero')
    choices = body.get('choices') if isinstance(body, dict) else None
    if status_code != 200 or not isinstance(choices, list) or len(choices) != 1:
        return dict(predicted_answer='', execution_status='failed', pages_for_qa=pages,
            outcome_known=True, known_execution_failure=True,
            error_type='ObservedHTTPFailure', error=f'HTTP {status_code}; invalid completion count/body')
    try:
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get('message'), dict):
            raise ValueError('Invalid completion/message object')
        raw = choice['message'].get('content') or ''
        if not isinstance(raw, str):
            raise ValueError('Non-string model response')
        final = extract_final(raw, finish_reason=choice.get('finish_reason'))
        return dict(predicted_answer=final['answer'], execution_status='success' if final['status'] == 'success' else 'failed',
            final_extraction=final, final_finish_reason=choice.get('finish_reason'), pages_for_qa=pages,
            outcome_known=True, known_execution_failure=final['status'] != 'success')
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return dict(predicted_answer='', execution_status='failed', pages_for_qa=pages,
            outcome_known=True, known_execution_failure=True, error_type='ObservedResponseFailure', error=str(exc))


def attributed_cost(event):
    return dict(calls=1, **usage_cost(event.get('usage')), image_exposures=event['image_count'] * event['n'],
        model_http_seconds=event['seconds'], length_choices=sum(reason == 'length' for reason in event['finish_reasons']),
        request_ids=[event['request_id']], requested_candidates=event['n'],
        generated_candidates=event['choices_count'], image_blocks_sent=event['image_count'])


def total_cost(reference, new):
    if (set(reference) != set(COST_FIELDS) or set(new) != set(COST_FIELDS)
            or reference['calls'] != 3 or new['calls'] != 1
            or len(reference['request_ids']) != 3 or len(new['request_ids']) != 1
            or len(set(reference['request_ids'] + new['request_ids'])) != 4):
        raise ValueError('Both methods must attribute three actual reference calls and one new call')
    return {key: reference[key] + new[key] for key in COST_FIELDS}


def identity(public, arm, ph):
    return dict(sample_id=public['sample_id'], split=public['split'], arm=arm,
        pdf_sha256=public['pdf_sha256'], input_sha256=public['input_sha256'], plan_sha256=ph,
        target_payload_sha256=public['target_payloads'][arm]['sha256'])


def materialized_result(public, arm, ph, end):
    if (end['sample_id'] != public['sample_id'] or end['split'] != public['split'] or end['arm'] != arm
            or end['payload_sha256'] != public['target_payloads'][arm]['sha256'] or end['plan_sha256'] != ph):
        raise ValueError('Actual response identity differs from the frozen target')
    new = attributed_cost(end)
    reference = public['reference_cost']
    return dict(known_result(read_wire(end['response']), end['status_code'], public['selected_reader_pages']),
        **identity(public, arm, ph), **total_cost(reference, new), new_cost=new, reference_cost=reference,
        generation_source='new_http', new_http_calls=1, reused_http_calls=3,
        new_request_ids=new['request_ids'], reference_request_ids=reference['request_ids'],
        reference_public_sha256=public['reference_public_sha256'])


class Journal:
    """One process owns this cumulative ledger; at most one call per arm/case."""
    def __init__(self, plan, ph, *, art=ART, out=OUT):
        self.plan, self.ph, self.art, self.out = plan, ph, Path(art), Path(out)
        self.path, self.anchor = self.out / 'generation_requests.jsonl', self.out / 'generation_budget.json'
        self.starts, self.ends = {}, {}
        events = rows(self.path)
        if events and not self.anchor.exists():
            raise OutcomeUnknown('Missing generation budget anchor')
        if self.anchor.exists():
            anchor = json.loads(self.anchor.read_text())
            if (not self.path.exists() or anchor['plan_sha256'] != ph or anchor['journal_sha256'] != sha(self.path)
                    or anchor['reserved'] != sum(event['event'] == 'start' for event in events)):
                raise OutcomeUnknown('Generation journal/anchor changed or interrupted')
        for event in events:
            if event.get('plan_sha256') != ph or event.get('arm') not in ARMS or event.get('event') not in ('start', 'end'):
                raise ValueError('Foreign or malformed T050 generation journal')
            target = self.starts if event['event'] == 'start' else self.ends
            if event['request_id'] in target:
                raise ValueError('Duplicate physical journal event')
            target[event['request_id']] = event
        if self.starts.keys() != self.ends.keys() or any(end['outcome'] != 'received' for end in self.ends.values()):
            raise OutcomeUnknown('Prior request pending/unknown; no automatic retry')
        keys = [(start['arm'], start['sample_id']) for start in self.starts.values()]
        if len(keys) != len(set(keys)) or len(keys) > 332:
            raise ValueError('Per-arm/case one-call or cumulative 332 limit violated')
        for rid, start in self.starts.items():
            end = self.ends[rid]
            if any(end.get(key) != value for key, value in start.items() if key not in ('event', 'unix')):
                raise ValueError('Physical end changed start identity')
            read_wire(start['request'])
            read_wire(end['response'])

    def _event(self, event):
        append(self.path, event)
        target = self.starts if event['event'] == 'start' else self.ends
        target[event['request_id']] = event
        save(self.anchor, dict(plan_sha256=self.ph, reserved=len(self.starts), journal_sha256=sha(self.path)))

    async def complete(self, public, arm, payload, transport=None):
        validate_payload(payload, public, arm)
        existing = [start for start in self.starts.values() if start['arm'] == arm and start['sample_id'] == public['sample_id']]
        if existing:
            start = existing[0]
            end = self.ends[start['request_id']]
            if start['payload_sha256'] != digest(payload):
                raise ValueError('Prior request payload changed')
            return read_wire(end['response']), end
        require_deadline(self.plan)
        if transport is None:
            require_server_identity(self.plan)
        cap = self.plan['limits']['generation_http']
        if type(cap) is not int or not 1 <= cap <= 332 or len(self.starts) >= cap:
            raise RuntimeError('T050 cumulative physical generation limit reached')
        rid = uuid.uuid4().hex
        location = self.art / 'wire' / arm / public['sample_id'] / rid
        images = inspect_images(payload)
        start = dict(event='start', request_id=rid, sample_id=public['sample_id'], split=public['split'], arm=arm,
            stage='qa', attempt=1, step=1, plan_sha256=self.ph, payload_sha256=digest(payload),
            request=wire(location.with_suffix('.request.json.gz'), payload), unix=time.time(),
            n=1, image_count=len(images), images=images, temperature=.1, top_p=.001,
            max_tokens=16384, enable_thinking=False, seed=public['seed'], sdk_max_retries=0)
        self._event(start)
        begun = time.monotonic()
        try:
            if transport is None:
                import httpx
                remaining = self.plan['deadline_unix'] - time.time()
                if remaining <= 0:
                    raise TimeoutError('T050 deadline passed before HTTP dispatch')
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
            self._event(end)
            return body, end
        except BaseException as exc:
            if rid not in self.ends:
                self._event(dict(start, event='end', unix=time.time(), seconds=time.monotonic() - begun,
                    outcome='unknown', error_type=type(exc).__name__, usage=None))
            raise OutcomeUnknown('T050 outcome unknown; preserve receipts and stop this client only') from exc


def interface_gate(results, receipt, cases, ph):
    expected = {(arm, case['sample_id']) for arm in ARMS for case in cases if case['split'] == 'interface'}
    values = [result for result in results if result['split'] == 'interface']
    by_key = {(result['arm'], result['sample_id']): result for result in values}
    entries = receipt.get('entries', [])
    labels = {(entry['arm'], entry['sample_id']): entry for entry in entries}
    if (len(values) != len(by_key) or len(entries) != len(labels) or len(expected) != 12
            or by_key.keys() != expected or labels.keys() != expected or receipt.get('count') != 12
            or receipt.get('settled') is not True or receipt.get('plan_sha256') != ph):
        raise ValueError('Formal generation requires all twelve interface results and settled bound labels')
    ordered = sorted(values, key=lambda result: (result['sample_id'], result['arm']))
    if receipt.get('generation_results_sha256') != digest(ordered):
        raise ValueError('Interface result collection differs from settlement receipt')
    for key, result in by_key.items():
        entry = labels[key]
        if (set(entry) != {'sample_id', 'arm', 'result_sha256', 'settled'} or entry['settled'] is not True
                or entry['result_sha256'] != digest(result)):
            raise ValueError('Interface receipt contains private labels or lacks exact result binding')


async def worker(split):
    plan, ph, cases = load_frozen(public_only=True)
    require_server_identity(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph)
        public_index = {case['sample_id']: case for case in cases}
        all_prior, per_arm_done = [], {}
        for arm in ARMS:
            prior = rows(OUT / 'arms' / arm / 'results.jsonl')
            done = set()
            for result in prior:
                sid = result['sample_id']
                if sid in done or sid not in public_index or result['plan_sha256'] != ph or result['arm'] != arm:
                    raise ValueError('Duplicate/foreign T050 result')
                ends = [end for end in journal.ends.values() if end['sample_id'] == sid and end['arm'] == arm]
                if len(ends) != 1:
                    raise ValueError('Saved result lacks its unique original physical response')
                expected = materialized_result(public_index[sid], arm, ph, ends[0])
                if any(result.get(key) != value for key, value in expected.items()):
                    raise ValueError('Saved result differs from its actual response or cost')
                done.add(sid)
            per_arm_done[arm] = done
            all_prior.extend(prior)
        if split == 'formal':
            interface_gate(all_prior, json.loads((OUT / 'interface_gate.json').read_text()), cases, ph)

        async def run_arm(arm):
            for public in [case for case in cases if case['split'] == split]:
                if public['sample_id'] in per_arm_done[arm]:
                    continue
                begun = time.monotonic()
                payload = read_wire(public['target_payloads'][arm]['spec'])
                _, end = await journal.complete(public, arm, payload)
                result = dict(materialized_result(public, arm, ph, end), elapsed_seconds=time.monotonic() - begun)
                append(OUT / 'arms' / arm / 'results.jsonl', result)
                per_arm_done[arm].add(public['sample_id'])
                print(json.dumps({key: result[key] for key in ('sample_id', 'split', 'arm', 'execution_status', 'new_http_calls')}), flush=True)

        tasks = [asyncio.create_task(run_arm(arm)) for arm in ARMS]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('interface', 'formal'), required=True)
    args = parser.parse_args()
    try:
        asyncio.run(worker(args.split))
    except BaseException as exc:
        save(OUT / 'client_abort.json', dict(split=args.split, unix=time.time(),
            error_type=type(exc).__name__, message=str(exc), zero_fill=False,
            scope='T050 client only; no shared service management'))
        raise


if __name__ == '__main__':
    main()
