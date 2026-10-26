"""Durable, sequential inference; historical navigation and final parser stay fixed.

Each physical request is reserved before dispatch. A received response is saved
before interpretation. Unknown transport outcomes block automatic resumption.
No labels, historical answers or evidence annotations enter this module.
"""
from __future__ import annotations

import argparse
import base64
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time

from src.t021_revision.response import extract_final
from src.t042.mechanism import PAGE_INSTRUCTIONS, parse_page

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T042_repair'
ART = Path('/home/yzx/doct/artifacts/T042_repair')
ARMS = ('A', 'B', 'C')
NOTES_INSTRUCTION = (
    'Additional page reading notes follow. These are fallible observations from '
    'the same document pages, not independently verified facts. Use the question, '
    'document context and available original images to check them. All page notes '
    'are included, including notes for pages whose images are omitted. '
    'Do not interpret an omitted image as evidence that the document lacks an answer. '
    'Keep the final response format required above.\n'
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rows(path):
    p = Path(path)
    if not p.exists():
        return []
    b = p.read_bytes()
    if b and not b.endswith(b'\n'):
        raise ValueError(f'Truncated JSONL: {p}')
    return [json.loads(s) for s in b.splitlines() if s.strip()]


def save(path, body):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(body, bytes):
        body = encoded(body) + b'\n'
    if p.exists():
        if p.read_bytes() != body:
            raise ValueError(f'Immutable artifact differs: {p}')
        return
    with p.open('xb') as f:
        f.write(body); f.flush(); os.fsync(f.fileno())


def append(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('ab') as f:
        f.write(encoded(obj) + b'\n'); f.flush(); os.fsync(f.fileno())


def load_plan(path, verify_images=True):
    path = Path(path)
    p = json.loads(path.read_bytes())
    if p['experiment'] != 'T042_repair' or p['arms'] != list(ARMS) or p['seed'] != 42001:
        raise ValueError('Foreign study/configuration')
    if Path(p['output_dir']).resolve() != OUT.resolve():
        raise ValueError('Repair outputs must stay separate from the original run')
    original_plan_path = ROOT / 'research/results/T042/plan.json'
    original_plan = json.loads(original_plan_path.read_bytes())
    original_freeze = json.loads(original_plan_path.with_name('freeze.json').read_bytes())
    if original_freeze['plan_sha256'] != sha(original_plan_path):
        raise ValueError('Original plan changed after freeze')
    if p.get('original_plan_sha256', sha(original_plan_path)) != sha(original_plan_path):
        raise ValueError('Original plan binding differs')
    for file, expected in original_plan['source_sha256'].items():
        if sha(file) != expected:
            raise ValueError(f'Original frozen source changed: {file}')
    if sha(original_plan['cases_path']) != original_plan['cases_sha256']:
        raise ValueError('Original frozen cases changed')
    if (p['gpu_id'] != original_plan['gpu_id'] or p['port'] != original_plan['port']
            or p['endpoint'] != original_plan['endpoint']
            or p['deadline_unix'] != original_plan['deadline_unix']
            or not 0 < p['gpu_limit_seconds'] <= 14400 - 5853.19642984774):
        raise ValueError('Repair must retain the original endpoint/deadline and remaining GPU budget')
    for field in ('cases', 'analysis_cases'):
        if sha(p[field + '_path']) != p[field + '_sha256']:
            raise ValueError(f'Frozen {field} changed')
    for file, expected in p['source_sha256'].items():
        if sha(file) != expected:
            raise ValueError(f'Frozen source changed: {file}')
    required_sources = {str(Path(__file__).resolve()), str(Path(__file__).with_name('runtime.py').resolve())}
    if not required_sources.issubset(p['source_sha256']):
        raise ValueError('Repair runner/runtime are missing from the new freeze')
    frozen = json.loads(path.with_name('freeze.json').read_bytes())
    if frozen['plan_sha256'] != sha(path):
        raise ValueError('Plan changed after freeze')
    cases = rows(p['cases_path'])
    if len(cases) != 18 or len({c['sample_id'] for c in cases}) != 18:
        raise ValueError('Require the fixed eighteen cases')
    if cases != rows(original_plan['cases_path'])[:18]:
        raise ValueError('Repair cases must equal the original fixed first eighteen cases')
    if [c['split'] for c in cases] != ['interface'] * 2 + ['formal'] * 16:
        raise ValueError('Wrong split counts')
    expected = 54 + 2 * sum(len(c['images']) for c in cases)
    if expected != 204 or p['max_generation_requests'] != expected:
        raise ValueError('Physical request cap differs')
    for c in cases:
        if sha(c['source_qa_payload_path']) != c['source_qa_payload_sha256']:
            raise ValueError('Original QA payload changed')
        if [i['page'] for i in c['images']] != c['pages_for_qa']:
            raise ValueError('Page/image order mismatch')
        if verify_images:
            for im in c['images']:
                if sha(im['path']) != im['sha256']:
                    raise ValueError('Original image changed')
    return p, sha(path), cases


def original(c):
    p = json.loads(Path(c['source_qa_payload_path']).read_bytes())
    if (p['max_tokens'] != 16384 or p['temperature'] != .1 or p['top_p'] != .001
            or p['chat_template_kwargs'] != {'enable_thinking': False}
            or p['seed'] != c['seed']):
        raise ValueError('Historical QA settings differ')
    return p


def page_payload(c, arm, im):
    p = original(c)
    p['max_tokens'] = 2048
    p['seed'] = 42001
    p['messages'] = [dict(role='user', content=[
        dict(type='text', text=PAGE_INSTRUCTIONS[arm] +
             f"\nPhysical PDF page: {im['page']}\nQuestion: {c['input']['question']}"),
        dict(type='image_url', image_url=dict(url='data:image/png;base64,' +
             base64.b64encode(Path(im['path']).read_bytes()).decode(), detail='high'))])]
    return p


def final_payload(c, arm, page_notes):
    p = original(c)
    if arm == 'A':
        if page_notes:
            raise ValueError('Baseline cannot consume new notes')
        return p
    if [n['page'] for n in page_notes] != c['pages_for_qa']:
        raise ValueError('Every selected page must contribute notes')
    kept = [n['page'] for n in page_notes if n['keep_image']]
    content = p['messages'][0]['content']
    if len(p['messages']) != 1 or content[0].get('type') != 'text':
        raise ValueError('Unexpected baseline conversation')
    image_parts = [part for part in content if part.get('type') == 'image_url']
    if len(image_parts) != len(c['images']) or len(content) != 1 + len(image_parts):
        raise ValueError('Unexpected baseline image layout')
    first = deepcopy(content[0])
    first['text'], substitutions = re.subn(
        r'(<retrieved_pages>\s*)[^<]*(</retrieved_pages>)',
        lambda m: m[1] + ', '.join(map(str, kept)) + '\n' + m[2], first['text'])
    if substitutions != 1:
        raise ValueError('Missing unique baseline page declaration')
    notes = NOTES_INSTRUCTION + '\nOriginal navigation pages: ' + str(c['pages_for_qa'])
    notes += '\nAttached original image pages: ' + str(kept) + '\n\n'
    notes += '\n\n'.join(n['notes'] for n in page_notes)
    parts = [first, dict(type='text', text=notes)]
    for im, image_part, n in zip(c['images'], image_parts, page_notes):
        if n['keep_image']:
            parts.extend([dict(type='text', text=f"Physical PDF page {im['page']}."), image_part])
    p['messages'][0]['content'] = parts
    return p


def response_text(body, status):
    try:
        response = json.loads(body)
        if status != 200:
            return '', None, {}, False
        choice = response['choices'][0]
        text = choice['message'].get('content') or ''
        if not isinstance(text, str):
            raise ValueError('Non-text response')
        return text, choice.get('finish_reason'), response.get('usage') or {}, True
    except (ValueError, KeyError, IndexError, TypeError):
        return '', None, {}, False


class Journal:
    def __init__(self, plan, plan_hash):
        self.plan, self.plan_hash = plan, plan_hash
        self.path = Path(plan['output_dir']) / 'generation_requests.jsonl'
        self.starts, self.ends = {}, {}
        for r in rows(self.path):
            if r.get('event') not in ('start', 'end'):
                raise ValueError('Unknown physical journal event')
            target = self.starts if r['event'] == 'start' else self.ends
            if r['job_id'] in target or r['plan_sha256'] != plan_hash:
                raise ValueError('Duplicate/foreign physical request')
            target[r['job_id']] = r
        if self.starts.keys() != self.ends.keys() or any(e.get('unknown_transport') for e in self.ends.values()):
            raise RuntimeError('Unresolved generation transport: no automatic resumption')
        for jid, end in self.ends.items():
            if sha(end['response_path']) != end['response_sha256']:
                raise ValueError('Durable response changed')
            if end['request_sha256'] != self.starts[jid]['request_sha256']:
                raise ValueError('Response/request binding differs')
        if any(e.get('status_code') == 500 for e in self.ends.values()):
            raise RuntimeError('HTTP 500 infrastructure failure: no automatic resumption')

    def call(self, job_id, payload, metadata):
        # Generic 500 responses can hide the observed P0/P1 cache drift. Halt on
        # every 500, after preserving its raw response and settled journal pair.
        if any(e.get('status_code') == 500 for e in self.ends.values()):
            raise RuntimeError('HTTP 500 infrastructure failure: no automatic resumption')
        body = encoded(payload)
        digest = hashlib.sha256(body).hexdigest()
        if job_id in self.ends:
            end = self.ends[job_id]
            if digest != end['request_sha256']:
                raise ValueError('Reconstructed request differs; cannot silently reuse')
            raw = Path(end['response_path']).read_bytes()
            return (*response_text(raw, end['status_code']), end)
        if len(self.starts) >= self.plan['max_generation_requests']:
            raise RuntimeError('Physical generation cap reached')
        if time.time() >= self.plan['deadline_unix']:
            raise RuntimeError('Study deadline reached')
        folder = ART / 'wire' / job_id
        request_path, response_path = folder / 'request.json', folder / 'response.bin'
        save(request_path, body)
        start = dict(event='start', job_id=job_id, plan_sha256=self.plan_hash,
                     unix=time.time(), request_sha256=digest, request_path=str(request_path),
                     sdk_max_retries=0, **metadata)
        append(self.path, start); self.starts[job_id] = start
        import requests
        began = time.monotonic()
        try:
            # No proxy, no SDK, no retries. A fresh Session has zero HTTP retries.
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(self.plan['endpoint'] + '/chat/completions', data=body,
                                        headers={'Content-Type': 'application/json'},
                                        timeout=(15, min(1200, self.plan['deadline_unix'] - time.time())))
            raw, status = response.content, response.status_code
            save(response_path, raw)
        except BaseException as exc:
            end = dict(event='end', job_id=job_id, plan_sha256=self.plan_hash, unix=time.time(),
                       request_sha256=digest, unknown_transport=True, error_type=type(exc).__name__,
                       seconds=time.monotonic() - began, **metadata)
            append(self.path, end)
            raise RuntimeError('Unknown generation outcome; stop without retry') from exc
        text, finish, usage, ok = response_text(raw, status)
        end = dict(event='end', job_id=job_id, plan_sha256=self.plan_hash, unix=time.time(),
                   request_sha256=digest, response_path=str(response_path), response_sha256=sha(response_path),
                   status_code=status, unknown_transport=False, seconds=time.monotonic() - began,
                   finish_reason=finish, usage=usage, response_valid=ok, **metadata)
        append(self.path, end); self.ends[job_id] = end
        if status == 500:
            raise RuntimeError('HTTP 500 infrastructure failure; stop without retry')
        return text, finish, usage, ok, end


def execute(plan_path):
    plan, ph, cases = load_plan(plan_path)
    output = Path(plan['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'runner.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph)
        existing = {(r['sample_id'], r['arm']): r for r in rows(output / 'results.jsonl')}
        if len(existing) != len(rows(output / 'results.jsonl')):
            raise ValueError('Duplicate result')
        if any(r['plan_sha256'] != ph for r in existing.values()):
            raise ValueError('Foreign result')
        for case_index, c in enumerate(cases):
            # Deterministic Latin rotation balances the temporal execution order.
            order = ARMS[case_index % 3:] + ARMS[:case_index % 3]
            for arm in order:
                key = c['sample_id'], arm
                if key in existing:
                    continue
                notes, calls = [], []
                metadata = dict(sample_id=c['sample_id'], split=c['split'], arm=arm)
                if arm != 'A':
                    for im in c['images']:
                        jid = f"{c['sample_id']}/{arm}/page_{im['page']}"
                        text, finish, usage, ok, end = journal.call(
                            jid, page_payload(c, arm, im), dict(**metadata, stage='page', page=im['page']))
                        note = parse_page(arm, text, im['page'], finish if ok else None)
                        note.update(page=im['page'], response_valid=ok, source_job_id=jid)
                        notes.append(note); calls.append(end)
                    save(output / 'notes' / f"{c['sample_id']}_{arm}.json", notes)
                payload = final_payload(c, arm, notes)
                text, finish, usage, ok, end = journal.call(
                    f"{c['sample_id']}/{arm}/final", payload, dict(**metadata, stage='final', page=None))
                calls.append(end)
                extracted = extract_final(text, finish_reason=finish)
                success = ok and extracted['status'] == 'success'
                result = dict(**metadata, plan_sha256=ph, pdf_sha256=c['pdf_sha256'],
                              predicted_answer=extracted['answer'] if success else '',
                              execution_status='success' if success else 'failed',
                              finish_reason=finish, final_extraction=extracted,
                              final_response_path=end['response_path'],
                              final_response_sha256=end['response_sha256'],
                              selected_pages=c['pages_for_qa'],
                              retained_image_pages=[n['page'] for n in notes if n['keep_image']] if arm != 'A' else c['pages_for_qa'],
                              physical_calls=len(calls),
                              prompt_tokens=sum(x['usage'].get('prompt_tokens', 0) for x in calls),
                              completion_tokens=sum(x['usage'].get('completion_tokens', 0) for x in calls),
                              unknown_usage_calls=sum(not x['usage'] for x in calls),
                              elapsed_seconds=sum(x['seconds'] for x in calls))
                append(output / 'results.jsonl', result); existing[key] = result
                print(json.dumps(dict(completed=len(existing), case=c['sample_id'], split=c['split'], arm=arm,
                                      execution_status=result['execution_status'], calls=len(journal.starts))), flush=True)
            if c['split'] == 'interface' and (case_index + 1 == len(cases) or cases[case_index+1]['split'] != 'interface'):
                save(output / 'interface_complete.json', dict(plan_sha256=ph, cases=2, results=6,
                     note='Technical receipt only; no answer scoring or prompt tuning. Known output failures stay in denominator.'))
        if len(existing) != 54:
            raise ValueError('Incomplete fixed generation')
        save(output / 'generation_complete.json', dict(plan_sha256=ph, results=54,
             physical_requests=len(journal.starts), expected_physical_requests=plan['max_generation_requests'],
             unresolved=0, results_sha256=sha(output / 'results.jsonl')))
    return dict(results=54, physical_requests=len(journal.starts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['check', 'run'])
    p.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    a = p.parse_args()
    if a.action == 'run':
        print(json.dumps(execute(a.plan)))
    else:
        plan, ph, cases = load_plan(a.plan)
        for c in cases:
            original(c)
        print(json.dumps(dict(plan_sha256=ph, cases=len(cases), max_requests=plan['max_generation_requests'])))


if __name__ == '__main__':
    main()
