"""Independent T046 client: frozen payloads only, one physical attempt per case.

Does not import T045 modules, read truth, or manage the shared model server.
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
import uuid

from src.t046.common import (ART, OUT, ARM, append, digest, rows, save, sha, wire,
                            read_wire, load_frozen, require_deadline, require_server_identity,
                            COST_FIELDS, OUTCOME_FIELDS, PUBLIC_GENERATION_FIELDS, FINAL_EXTRACTION_FIELDS)
from src.t021_revision.response import extract_final

class OutcomeUnknown(RuntimeError):
    pass

class SharedServiceFailure(RuntimeError):
    pass


def inspect_images(payload):
    found = []
    for message in payload['messages']:
        if not isinstance(message.get('content'), list):
            continue
        for part in message['content']:
            if part.get('type') == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/png;base64,'):
                    raise ValueError('Only frozen inline PNG pages permitted')
                data = base64.b64decode(url.split(',', 1)[1], validate=True)
                found.append(dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
    return found


def validate_payload(payload, public):
    if (digest(payload) != public['target_payload_sha256'] or payload.get('seed') != public['seed']
            or payload.get('model') != 'docmemo-model' or payload.get('max_tokens') != 16384
            or payload.get('stream') is not False or payload.get('temperature') != .1
            or payload.get('top_p') != .001 or payload.get('repetition_penalty') != 1.05
            or payload.get('chat_template_kwargs') != {'enable_thinking': False}
            or payload.get('n', 1) != 1):
        raise ValueError('Frozen target payload or decode settings differ')
    if len(inspect_images(payload)) != len(public['selected_reader_pages']):
        raise ValueError('Frozen selected-page/image count differs')


def known_result(body, status_code, pages):
    """An observed HTTP/parse failure is known; transport failures never enter."""
    if status_code >= 500:
        raise SharedServiceFailure('Shared generation service HTTP 5xx; retain receipt and stop T046 without a zero label')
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
                    outcome_known=True, known_execution_failure=True,
                    error_type='ObservedResponseFailure', error=str(exc))


def attributed_cost(event):
    usage = event.get('usage')
    known = usage if isinstance(usage, dict) else {}
    return dict(calls=1, prompt_tokens=known.get('prompt_tokens', 0),
        completion_tokens=known.get('completion_tokens', 0),
        unknown_usage_calls=int(not isinstance(usage, dict)), image_exposures=event['image_count'],
        model_http_seconds=event['seconds'], length_choices=sum(f == 'length' for f in event['finish_reasons']),
        request_ids=[event['request_id']])


def reused_result(public, reference, ph):
    old = reference['generation']
    full_sha = reference.get('original_generation_sha256')
    if (not isinstance(full_sha, str) or len(full_sha) != 64
            or any(c not in '0123456789abcdef' for c in full_sha)
            or reference['reference_provenance'].get('original_generation_sha256') != full_sha
            or reference.get('projection_sha256') != digest(old)
            or not set(old) <= set(PUBLIC_GENERATION_FIELDS)
            or (isinstance(old.get('final_extraction'), dict)
                and not set(old['final_extraction']) <= set(FINAL_EXTRACTION_FIELDS))):
        raise ValueError('Public reference projection or original full result SHA binding differs')
    if (reference['sample_id'] != public['sample_id'] or reference['split'] != public['split']
            or not public['reuse_generation'] or public['pages_changed']
            or reference['reference_payload_sha256'] != public['target_payload_sha256']
            or public['reference_payload_sha256'] != public['target_payload_sha256']
            or old['input_sha256'] != public['input_sha256'] or old['pdf_sha256'] != public['pdf_sha256']
            or old['pages_for_qa'] != public['selected_reader_pages']
            or old['execution_status'] not in ('success', 'failed')):
        raise ValueError('Reference reuse identity/full-payload/page binding differs')
    actual = read_wire(reference['reference_provenance']['request'])
    if digest(actual) != public['target_payload_sha256']:
        raise ValueError('Actual original request does not equal frozen target')
    row = {k: deepcopy(old[k]) for k in OUTCOME_FIELDS + COST_FIELDS if k in old}
    row.update(identity(public, ph), generation_source='reference_reuse', outcome_known=True,
        known_execution_failure=old['execution_status'] == 'failed', new_http_calls=0,
        reused_http_calls=old['calls'], new_request_ids=[], reference_request_ids=old['request_ids'],
        reference_generation_sha256=full_sha, elapsed_seconds=0)
    return row


def identity(public, ph):
    return dict(sample_id=public['sample_id'], split=public['split'], arm=ARM,
                pdf_sha256=public['pdf_sha256'], input_sha256=public['input_sha256'], plan_sha256=ph,
                target_payload_sha256=public['target_payload_sha256'])


class Journal:
    """Exclusive-run ledger with durable no-retry semantics and deletion anchor."""
    def __init__(self, plan, ph, *, art=ART, out=OUT):
        self.plan, self.ph, self.art, self.out = plan, ph, Path(art), Path(out)
        self.path = self.out / 'generation_requests.jsonl'; self.anchor = self.out / 'generation_budget.json'
        self.starts, self.ends = {}, {}
        events = rows(self.path)
        if events and not self.anchor.exists():
            raise OutcomeUnknown('Missing generation budget anchor')
        if self.anchor.exists():
            anchor = json.loads(self.anchor.read_text())
            if (not self.path.exists() or anchor['plan_sha256'] != ph
                or anchor['journal_sha256'] != sha(self.path)
                or anchor['reserved'] != sum(e['event'] == 'start' for e in events)):
                raise OutcomeUnknown('Generation journal/anchor changed or interrupted')
        for event in events:
            if event.get('plan_sha256') != ph or event.get('arm') != ARM:
                raise ValueError('Foreign generation journal')
            if event['event'] not in ('start', 'end'):
                raise ValueError('Unknown journal event')
            target = self.starts if event['event'] == 'start' else self.ends
            if event['request_id'] in target:
                raise ValueError('Duplicate physical event')
            target[event['request_id']] = event
        if self.starts.keys() != self.ends.keys() or any(e['outcome'] != 'received' for e in self.ends.values()):
            raise OutcomeUnknown('Prior request pending/unknown; no automatic retry')
        ids = [s['sample_id'] for s in self.starts.values()]
        if len(ids) != len(set(ids)) or len(ids) > 166:
            raise ValueError('Per-case one-call or total 166 bound violated')
        for rid, start in self.starts.items():
            end = self.ends[rid]
            if any(start[k] != end[k] for k in start if k not in ('event', 'unix')):
                raise ValueError('Physical end changed start identity')
            read_wire(start['request']); read_wire(end['response'])

    def _event(self, event):
        append(self.path, event)
        if event['event'] == 'start':
            self.starts[event['request_id']] = event
        else:
            self.ends[event['request_id']] = event
        save(self.anchor, dict(plan_sha256=self.ph, reserved=len(self.starts), journal_sha256=sha(self.path)))

    async def complete(self, public, payload, transport=None):
        validate_payload(payload, public)
        existing = [s for s in self.starts.values() if s['sample_id'] == public['sample_id']]
        if existing:
            start = existing[0]; end = self.ends[start['request_id']]
            if start['payload_sha256'] != digest(payload):
                raise ValueError('Prior request payload changed')
            return read_wire(end['response']), end
        require_deadline(self.plan)
        if transport is None:
            require_server_identity(self.plan)
        cap = self.plan['limits']['generation_http']
        if type(cap) is not int or not 1 <= cap <= 166 or len(self.starts) >= cap:
            raise RuntimeError('T046 generation HTTP cap reached')
        if public['reuse_generation']:
            raise ValueError('Unchanged case forbidden from new HTTP')
        rid = uuid.uuid4().hex; location = self.art / 'wire' / public['sample_id'] / rid
        images = inspect_images(payload)
        start = dict(event='start', request_id=rid, sample_id=public['sample_id'], arm=ARM,
            split=public['split'], stage='qa', attempt=1, step=1, plan_sha256=self.ph,
            payload_sha256=digest(payload), request=wire(location.with_suffix('.request.json.gz'), payload),
            unix=time.time(), n=1, image_count=len(images), images=images, temperature=.1,
            top_p=.001, max_tokens=16384, enable_thinking=False, seed=public['seed'], sdk_max_retries=0)
        self._event(start); begun = time.monotonic()
        try:
            if transport is None:
                import httpx
                async with httpx.AsyncClient(timeout=httpx.Timeout(1800, connect=30), trust_env=False) as client:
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
                usage=body.get('usage'), finish_reasons=[c.get('finish_reason') for c in choices if isinstance(c, dict)],
                choices_count=len(choices), outcome='received')
            self._event(end)
            return body, end
        except BaseException as exc:
            # A failed append after a received reply may already have an end: leave
            # the inconsistent ledger blocked rather than append a second end.
            if rid not in self.ends:
                self._event(dict(start, event='end', unix=time.time(), seconds=time.monotonic() - begun,
                    outcome='unknown', error_type=type(exc).__name__, usage=None))
            raise OutcomeUnknown('T046 outcome unknown; preserve journal and stop this client only') from exc


def interface_gate(results, receipt, cases, ph):
    expected = {c['sample_id'] for c in cases if c['split'] == 'interface'}
    rs = {r['sample_id']: r for r in results if r['split'] == 'interface'}
    entries = receipt.get('entries', [])
    js = {j['sample_id']: j for j in entries}
    if len(rs) != sum(r['split'] == 'interface' for r in results) or len(js) != len(entries):
        raise ValueError('Duplicate interface result or label')
    if (receipt.get('plan_sha256') != ph or receipt.get('settled') is not True or receipt.get('count') != 6
        or len(expected) != 6 or rs.keys() != expected or js.keys() != expected):
        raise ValueError('Formal generation requires all six interface results and settled bound labels')
    if receipt.get('generation_results_sha256') != digest(sorted(rs.values(), key=lambda r: r['sample_id'])):
        raise ValueError('Interface result collection differs from public settlement receipt')
    for sid in expected:
        r, j = rs[sid], js[sid]
        if (j.get('result_sha256') != digest(r) or j.get('split') != 'interface'
            or j.get('predicted_answer') != r['predicted_answer'] or j.get('arm') != ARM
            or not isinstance(j.get('label_sha256'), str) or len(j['label_sha256']) != 64):
            raise ValueError('Interface label/result binding incomplete; no score-based design change')


def validate_prior_generation(result, public, reference, journal, ph):
    if public['reuse_generation']:
        expected = reused_result(public, reference, ph)
    else:
        matches = [e for e in journal.ends.values() if e['sample_id'] == public['sample_id']]
        if len(matches) != 1:
            raise ValueError('Saved result lacks its unique original T046 response')
        end = matches[0]
        if end['payload_sha256'] != public['target_payload_sha256']:
            raise ValueError('Saved response payload binding changed')
        expected = dict(known_result(read_wire(end['response']), end['status_code'], public['selected_reader_pages']),
            **identity(public, ph), **attributed_cost(end), generation_source='new_http',
            new_http_calls=1, reused_http_calls=0, new_request_ids=[end['request_id']], reference_request_ids=[])
    if any(result.get(key) != value for key, value in expected.items() if key != 'elapsed_seconds'):
        raise ValueError('Saved result differs from its frozen reference or actual HTTP response')


async def worker(split):
    plan, ph, cases = load_frozen(public_only=True)
    require_server_identity(plan)
    # This file contains only prior predictions/costs; it has no truth annotations.
    references = {r['sample_id']: r for r in rows(plan['artifacts']['reference_public_generations']['path'])}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = rows(OUT / 'results.jsonl'); done = {r['sample_id'] for r in prior}
        if len(done) != len(prior) or any(r['plan_sha256'] != ph or r['arm'] != ARM for r in prior):
            raise ValueError('Duplicate/foreign T046 result')
        if split == 'formal':
            # Full judgments contain GT. Only the separately emitted public
            # settlement receipt may be read by the generation process.
            interface_gate(prior, json.loads((OUT / 'interface_gate.json').read_text()), cases, ph)
        journal = Journal(plan, ph)
        public_index = {c['sample_id']: c for c in cases}
        for result in prior:
            if result['sample_id'] not in public_index:
                raise ValueError('Foreign sample in prior T046 results')
            validate_prior_generation(result, public_index[result['sample_id']], references[result['sample_id']], journal, ph)
        for public in [c for c in cases if c['split'] == split]:
            if public['sample_id'] in done:
                continue
            require_deadline(plan)
            begin = time.monotonic()
            payload = read_wire(public['target_payload_spec']); validate_payload(payload, public)
            if public['reuse_generation']:
                row = reused_result(public, references[public['sample_id']], ph)
            else:
                body, end = await journal.complete(public, payload)
                row = dict(known_result(body, end['status_code'], public['selected_reader_pages']),
                    **identity(public, ph), **attributed_cost(end), generation_source='new_http',
                    new_http_calls=1, reused_http_calls=0, new_request_ids=[end['request_id']], reference_request_ids=[],
                    elapsed_seconds=time.monotonic() - begin)
            append(OUT / 'results.jsonl', row); done.add(public['sample_id'])
            print(json.dumps({k: row[k] for k in ('sample_id', 'split', 'generation_source', 'execution_status', 'new_http_calls')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('interface', 'formal'), required=True)
    args = parser.parse_args(); asyncio.run(worker(args.split))

if __name__ == '__main__':
    main()
