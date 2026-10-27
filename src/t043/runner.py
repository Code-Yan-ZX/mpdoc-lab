"""Plan-bound, durable two-stage generation for T043/T044.

Methods return OpenAI messages from a strictly public case projection.  An
``image_ref`` part names a physical page in the frozen case.  Returning None
from build_final makes the initial response the final response.  No network
request is retried; settled wire responses can be replayed after interruption.
"""
from __future__ import annotations

import argparse
import base64
from copy import deepcopy
import fcntl
import hashlib
import importlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlparse

from src.t021_revision.response import extract_final

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T043'
WRITE_LOCK = threading.RLock()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    body = path.read_bytes()
    if body and not body.endswith(b'\n'):
        raise ValueError(f'Truncated JSONL: {path}')
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def save(path, value):
    """Immutable, fsynced artifact; an interrupted existing write is rejected."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = value if isinstance(value, bytes) else encoded(value) + b'\n'
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f'Immutable artifact differs: {path}')
        return
    with path.open('xb') as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, path.open('ab') as handle:
        handle.write(encoded(value) + b'\n')
        handle.flush()
        os.fsync(handle.fileno())


def _bindings(bindings):
    return bindings.items() if isinstance(bindings, dict) else (
        (item['path'], item['sha256']) for item in bindings)


def load_plan(path, verify_images=True):
    path = absolute(path)
    ph = sha(path)
    plan = json.loads(path.read_bytes())
    if plan.get('experiment') not in ('T043', 'T044'):
        raise ValueError('Unsupported experiment')
    arms = plan.get('arms', [])
    if (not arms or len(set(arms)) != len(arms)
            or any(not isinstance(a, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', a) for a in arms)):
        raise ValueError('Require distinct safe arm names')
    if type(plan.get('seed')) is not int:
        raise ValueError('Require a frozen integer seed')
    for field in ('deadline_unix', 'gpu_limit_seconds'):
        if type(plan.get(field)) not in (int, float) or not math.isfinite(plan[field]) or plan[field] <= 0:
            raise ValueError(f'Invalid {field}')
    for field in ('max_generation_requests', 'max_judge_requests'):
        if type(plan.get(field)) is not int or plan[field] <= 0:
            raise ValueError(f'Require a positive {field}')
    freeze_path = path.with_name('freeze.json')
    freeze = json.loads(freeze_path.read_bytes())
    if freeze.get('plan_sha256') != ph:
        raise ValueError('Plan changed after freeze')
    for source in (plan, freeze):
        for field in ('source_sha256', 'sources', 'resources'):
            for name, expected in _bindings(source.get(field, {})):
                expected = expected.get('sha256') if isinstance(expected, dict) else expected
                if sha(absolute(name)) != expected:
                    raise ValueError(f'Frozen source changed: {name}')
    case_path = absolute(plan['cases_path'])
    if sha(case_path) != plan['cases_sha256']:
        raise ValueError('Frozen cases changed')
    cases = rows(case_path)
    if not cases or len({c['sample_id'] for c in cases}) != len(cases):
        raise ValueError('Missing or duplicate cases')
    for case in cases:
        if not all(k in case.get('input', {}) for k in ('doc_id', 'question', 'answer', 'evidence_pages')):
            raise ValueError('Case lacks original ground-truth identity')
        if not isinstance(case.get('split'), str) or not re.fullmatch(r'[0-9a-f]{64}', case.get('pdf_sha256', '')):
            raise ValueError('Case lacks split or physical PDF SHA256')
        images = case.get('images', [])
        if not images or len({im['page'] for im in images}) != len(images):
            raise ValueError('Missing or duplicate case images')
        for arm, selected in case.get('images_by_arm', {}).items():
            if arm not in arms or not selected or len({im['page'] for im in selected}) != len(selected):
                raise ValueError('Invalid arm-specific image selection')
        bound_images = images + [im for selected in case.get('images_by_arm', {}).values() for im in selected]
        for im in bound_images:
            if type(im['page']) is not int or im['page'] <= 0 or not re.fullmatch(r'[0-9a-f]{64}', im['sha256']):
                raise ValueError('Invalid image binding')
            if verify_images and sha(absolute(im['path'])) != im['sha256']:
                raise ValueError('Frozen image changed')
        if case.get('source_qa_payload_path'):
            if sha(absolute(case['source_qa_payload_path'])) != case.get('source_qa_payload_sha256'):
                raise ValueError('Frozen source QA payload changed')
    plan = deepcopy(plan)
    for field in ('output_dir', 'artifact_dir'):
        plan[field] = str(absolute(plan[field]))
    plan.setdefault('gpu_id', 0)
    plan.setdefault('port', 8043)
    plan.setdefault('endpoint', f"http://127.0.0.1:{plan['port']}/v1")
    address = urlparse(plan['endpoint'])
    if (address.scheme != 'http' or address.hostname != '127.0.0.1'
            or address.port != plan['port'] or address.path.rstrip('/') != '/v1'
            or address.username or address.password or address.query or address.fragment):
        raise ValueError('Generation endpoint must name the owned local service')
    plan.setdefault('model', 'docmemo-model')
    plan.setdefault('method_module', 'src.' + plan['experiment'].lower() + '.method')
    if plan['method_module'] not in ('src.t043.method', 'src.t044.method'):
        raise ValueError('Unexpected method module')
    plan.setdefault('stage_config', {})
    plan.setdefault('max_output_tokens', 16384)
    for key, expected in (('temperature', .1), ('top_p', .001), ('enable_thinking', False)):
        if plan.get(key, expected) != expected:
            raise ValueError(f'Frozen common sampling differs: {key}')
    return plan, ph, cases


def public_case(case, arm=None):
    """GT, certification, old predictions and scores never reach method code."""
    result = {key: deepcopy(case[key]) for key in
              ('sample_id', 'split', 'pdf_sha256', 'images', 'method_context', 'native_pages', 'seed',
               'source_qa_payload_path', 'source_qa_payload_sha256') if key in case}
    if arm in case.get('images_by_arm', {}):
        result['images'] = deepcopy(case['images_by_arm'][arm])
    result['input'] = {key: deepcopy(case['input'][key]) for key in ('doc_id', 'question')}
    return result


def hydrate_messages(messages, case):
    if not isinstance(messages, list) or not messages:
        raise ValueError('Method must return a nonempty messages list')
    by_page = {im['page']: im for im in case['images']}
    allowed_hashes = {im['sha256'] for im in case['images']}
    result = deepcopy(messages)
    for message in result:
        if message.get('role') not in ('system', 'user', 'assistant'):
            raise ValueError('Unsupported message role')
        content = message.get('content')
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError('Message content must be text or parts')
        for index, part in enumerate(content):
            if part.get('type') == 'image_ref':
                image = by_page.get(part.get('page'))
                if image is None:
                    raise ValueError('Method requested an unselected image')
                path = absolute(image['path'])
                if sha(path) != image['sha256']:
                    raise ValueError('Image changed while constructing payload')
                mime = mimetypes.guess_type(str(path))[0] or 'image/png'
                content[index] = {'type': 'image_url', 'image_url': {
                    'url': f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode(), 'detail': 'high'}}
            elif part.get('type') == 'image_url':
                url = part.get('image_url', {}).get('url', '')
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('Only frozen case image data URLs are allowed')
                body = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                if hashlib.sha256(body).hexdigest() not in allowed_hashes:
                    raise ValueError('Image data URL is not a frozen case image')
            elif part.get('type') != 'text' or not isinstance(part.get('text'), str):
                raise ValueError('Unsupported message part')
    return result


def payload(plan, case, arm, stage, messages):
    config = plan.get('stage_config', {}).get(stage, {})
    tokens = config.get('max_output_tokens_by_arm', {}).get(
        arm, config.get('max_output_tokens', plan.get('max_output_tokens', 16384)))
    if type(tokens) is not int or tokens <= 0 or tokens > plan.get('max_output_tokens', 16384):
        raise ValueError('Invalid frozen stage output budget')
    preserve = plan.get('preserve_case_seed', plan.get('config', {}).get('preserve_case_seed', False))
    seed = case.get('seed', plan['seed']) if preserve else plan['seed']
    if type(seed) is not int:
        raise ValueError('Invalid generation seed')
    result = {}
    if case.get('source_qa_payload_path'):
        source = absolute(case['source_qa_payload_path'])
        if sha(source) != case.get('source_qa_payload_sha256'):
            raise ValueError('Frozen source QA payload changed')
        result = json.loads(source.read_bytes())
        for key in ('endpoint', 'base_url', 'api_key', 'headers', 'authorization'):
            result.pop(key, None)
        if result.get('stream', False) is not False:
            raise ValueError('Streaming is not supported by the durable runner')
    result.update(model=plan.get('model', 'docmemo-model'), messages=hydrate_messages(messages, case),
                  max_tokens=tokens, seed=seed, temperature=.1, top_p=.001,
                  chat_template_kwargs={'enable_thinking': False})
    return result


def response_text(body, status):
    try:
        response = json.loads(body)
        if status != 200:
            return '', None, response.get('usage') or {}, False
        choice = response['choices'][0]
        content = choice['message'].get('content')
        if not isinstance(content, str):
            raise ValueError('Non-text model response')
        usage = response.get('usage') or {}
        if not isinstance(usage, dict):
            raise ValueError('Invalid usage')
        return content, choice.get('finish_reason'), usage, True
    except (ValueError, KeyError, IndexError, TypeError):
        return '', None, {}, False


class Journal:
    def __init__(self, plan, plan_hash):
        self.plan, self.plan_hash = plan, plan_hash
        self.path = Path(plan['output_dir']) / 'generation_requests.jsonl'
        self.starts, self.ends = {}, {}
        for row in rows(self.path):
            target = self.starts if row.get('event') == 'pending' else self.ends if row.get('event') == 'end' else None
            if target is None or row.get('plan_sha256') != plan_hash or row['job_id'] in target:
                raise ValueError('Duplicate or foreign generation journal event')
            target[row['job_id']] = row
        if self.ends.keys() - self.starts.keys():
            raise ValueError('Generation end lacks reservation')
        for jid, start in self.starts.items():
            if sha(start['request_path']) != start['request_sha256']:
                raise ValueError('Durable generation request changed')
            if jid not in self.ends:
                receipt = Path(start['wire_dir']) / 'response_receipt.json'
                if not receipt.exists():
                    raise RuntimeError('Unknown generation outcome; no automatic resumption')
                end = json.loads(receipt.read_bytes())
                self._verify_end(start, end)
                append(self.path, end)
                self.ends[jid] = end
            self._verify_end(start, self.ends[jid])
        if any(end.get('unknown_transport') for end in self.ends.values()):
            raise RuntimeError('Unknown generation transport; no automatic resumption')
        if any(end.get('status_code', 0) >= 500 for end in self.ends.values()):
            raise RuntimeError('Generation infrastructure failure; no automatic resumption')
        if len(self.starts) > plan['max_generation_requests']:
            raise ValueError('Generation cap already exceeded')

    def _verify_end(self, start, end):
        if (end.get('job_id') != start['job_id'] or end.get('plan_sha256') != self.plan_hash
                or end.get('request_sha256') != start['request_sha256']):
            raise ValueError('Generation response/request binding differs')
        if not end.get('unknown_transport') and sha(end['response_path']) != end['response_sha256']:
            raise ValueError('Durable generation response changed')

    def call(self, job_id, request, metadata):
        request_hash = digest(request)
        if job_id in self.ends:
            end = self.ends[job_id]
            if request_hash != end['request_sha256']:
                raise ValueError('Reconstructed generation request differs')
            return (*response_text(Path(end['response_path']).read_bytes(), end['status_code']), end)
        if len(self.starts) >= self.plan['max_generation_requests'] or time.time() >= self.plan['deadline_unix']:
            raise RuntimeError('Generation request budget or deadline reached')
        if any(end.get('unknown_transport') or end.get('status_code', 0) >= 500 for end in self.ends.values()):
            raise RuntimeError('Generation infrastructure failure; no automatic retry')
        wire = Path(self.plan['artifact_dir']) / 'wire' / digest({'job_id': job_id})
        request_path, response_path = wire / 'request.json', wire / 'response.bin'
        save(request_path, encoded(request))
        start = dict(event='pending', job_id=job_id, request_id=len(self.starts) + 1,
                     plan_sha256=self.plan_hash, unix=time.time(), wire_dir=str(wire),
                     request_path=str(request_path), request_sha256=request_hash,
                     sdk_max_retries=0, **metadata)
        append(self.path, start)
        self.starts[job_id] = start
        began = time.monotonic()
        import requests
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(self.plan['endpoint'] + '/chat/completions', data=encoded(request),
                                        headers={'Content-Type': 'application/json'},
                                        timeout=(15, max(.01, min(1200, self.plan['deadline_unix'] - time.time()))))
            raw, status = response.content, response.status_code
            save(response_path, raw)
        except BaseException as exc:
            end = dict(event='end', job_id=job_id, request_id=start['request_id'], plan_sha256=self.plan_hash,
                       request_sha256=request_hash, unix=time.time(), unknown_transport=True,
                       seconds=time.monotonic() - began, error_type=type(exc).__name__,
                       status_code=None, usage={}, **metadata)
            append(self.path, end)
            self.ends[job_id] = end
            raise RuntimeError('Unknown generation outcome; stop without retry') from None
        text, finish, usage, valid = response_text(raw, status)
        end = dict(event='end', job_id=job_id, request_id=start['request_id'], plan_sha256=self.plan_hash,
                   request_sha256=request_hash, response_path=str(response_path), response_sha256=sha(response_path),
                   unix=time.time(), unknown_transport=False, status_code=status, finish_reason=finish,
                   usage=usage, response_valid=valid, seconds=time.monotonic() - began, **metadata)
        save(wire / 'response_receipt.json', end)
        append(self.path, end)
        self.ends[job_id] = end
        if status >= 500:
            raise RuntimeError('Generation infrastructure failure; stop without retry')
        return text, finish, usage, valid, end


def arm_order(plan, case):
    return sorted(plan['arms'], key=lambda arm: digest(dict(seed=plan['seed'], sample_id=case['sample_id'], arm=arm)))


def collect_results(plan, ph, cases):
    known = {c['sample_id']: c for c in cases}
    result = {}
    for row in rows(Path(plan['output_dir']) / 'results.jsonl'):
        key = row.get('sample_id'), row.get('arm')
        if key in result or key[0] not in known or key[1] not in plan['arms']:
            raise ValueError('Duplicate or foreign generation result')
        if (row.get('plan_sha256') != ph or row.get('case_sha256') != digest(known[key[0]])
                or row.get('input') != known[key[0]]['input'] or row.get('split') != known[key[0]]['split']):
            raise ValueError('Generation result identity changed')
        if row.get('execution_status') not in ('success', 'failed') or not isinstance(row.get('predicted_answer'), str):
            raise ValueError('Invalid generation result')
        if row['execution_status'] == 'success' and not row['predicted_answer'].strip():
            raise ValueError('Empty successful answer')
        for field in ('final_response',):
            if row.get(field + '_path') and sha(row[field + '_path']) != row[field + '_sha256']:
                raise ValueError('Result response artifact changed')
        result[key] = row
    return result


def execute(plan_path):
    plan, ph, cases = load_plan(plan_path)
    output = Path(plan['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(plan['method_module'])
    with (output / 'runner.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(plan, ph)
        existing = collect_results(plan, ph, cases)
        execution_cases = [c for c in cases if c['split'] == 'interface'] + [c for c in cases if c['split'] != 'interface']
        strict_interface = plan.get('strict_interface', plan.get('config', {}).get('strict_interface', False))
        for case in execution_cases:
            if case['split'] != 'interface' and strict_interface:
                interface = [c for c in cases if c['split'] == 'interface']
                if not interface:
                    raise ValueError('strict_interface requires preregistered interface cases')
                keys = {(c['sample_id'], arm) for c in interface for arm in plan['arms']}
                valid = keys <= existing.keys() and all(existing[key]['execution_status'] == 'success' for key in keys)
                save(output / 'interface_complete.json', dict(plan_sha256=ph, cases=len(interface),
                     results=len(keys & existing.keys()), technical_valid=valid,
                     note='Schema/HTTP/stop checks only; no answer scoring or tuning.'))
                if not valid:
                    raise RuntimeError('Interface technical failure; formal generation prohibited')
            for arm in arm_order(plan, case):
                if (case['sample_id'], arm) in existing:
                    continue
                safe = public_case(case, arm)
                meta = dict(sample_id=case['sample_id'], split=case['split'], arm=arm)
                request = payload(plan, safe, arm, 'initial', module.build_initial(deepcopy(safe), arm, deepcopy(plan['stage_config'])))
                initial = journal.call(f"{case['sample_id']}/{arm}/initial", request, dict(**meta, stage='initial'))
                calls, final = [initial[-1]], initial
                if initial[3] and initial[1] == 'stop':
                    messages = module.build_final(deepcopy(safe), arm, initial[0], deepcopy(plan['stage_config']))
                    if messages is not None:
                        final = journal.call(f"{case['sample_id']}/{arm}/final",
                                             payload(plan, safe, arm, 'final', messages), dict(**meta, stage='final'))
                        calls.append(final[-1])
                parser = plan.get('answer_parser', 'extract_final')
                if parser == 'extract_final':
                    extracted = extract_final(final[0], finish_reason=final[1])
                elif parser == 'text':
                    extracted = dict(answer=final[0].strip(), status='success' if final[0].strip() and final[1] == 'stop' else 'failed')
                else:
                    raise ValueError('Unknown frozen final parser')
                success = final[3] and final[1] == 'stop' and extracted['status'] == 'success'
                result = dict(**meta, plan_sha256=ph, case_sha256=digest(case), input=deepcopy(case['input']),
                              pdf_sha256=case['pdf_sha256'], predicted_answer=extracted['answer'] if success else '',
                              execution_status='success' if success else 'failed', final_extraction=extracted,
                              final_response_path=final[-1].get('response_path'),
                              final_response_sha256=final[-1].get('response_sha256'),
                              request_ids=[end['request_id'] for end in calls],
                              job_ids=[end['job_id'] for end in calls], physical_calls=len(calls),
                              prompt_tokens=sum(end['usage'].get('prompt_tokens', 0) for end in calls),
                              completion_tokens=sum(end['usage'].get('completion_tokens', 0) for end in calls),
                              unknown_usage_calls=sum(not end['usage'] for end in calls),
                              elapsed_seconds=sum(end['seconds'] for end in calls))
                append(output / 'results.jsonl', result)
                existing[case['sample_id'], arm] = result
                print(json.dumps(dict(event='generation_complete', completed=len(existing), **meta,
                                      execution_status=result['execution_status'])), flush=True)
        expected = len(cases) * len(plan['arms'])
        if len(existing) != expected:
            raise RuntimeError('Incomplete generation')
        receipt = dict(plan_sha256=ph, results=expected, physical_requests=len(journal.starts), unresolved=0,
                       results_sha256=sha(output / 'results.jsonl'))
        save(output / 'generation_complete.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'run'))
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'run':
        print(json.dumps(execute(args.plan)))
    else:
        plan, ph, cases = load_plan(args.plan)
        method = importlib.import_module(plan['method_module'])
        for case in cases:
            for arm in plan['arms']:
                safe = public_case(case, arm)
                payload(plan, safe, arm, 'initial', method.build_initial(deepcopy(safe), arm, deepcopy(plan['stage_config'])))
        print(json.dumps(dict(plan_sha256=ph, cases=len(cases), arms=plan['arms'],
                              max_generation_requests=plan['max_generation_requests'])))


if __name__ == '__main__':
    main()
