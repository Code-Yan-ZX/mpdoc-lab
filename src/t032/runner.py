"""Single-attempt, resumable T032 QA on frozen SimpleDoc navigation outputs.

No model is loaded or server started here. ``check`` is CPU/read-only; ``run``
performs only the explicitly prepared per-case/arm requests. Unknown HTTP outcomes
halt resumption rather than issuing an unrecorded duplicate.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T032'
ART = Path('/home/yzx/doct/artifacts/T032')
ARMS = ('A', 'I', 'G', 'J')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        data = handle.read()
    if data and not data.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL: {path}')
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as handle:
        handle.write(encoded(value) + b'\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(encoded(value).decode() + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def wire(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'xb') as handle:
        handle.write(body)
    return dict(path=str(path), sha256=hashlib.sha256(body).hexdigest(), stored_sha256=sha(path))


def read_wire(spec):
    path = Path(spec['path'])
    if sha(path) != spec['stored_sha256']:
        raise ValueError(f'Wire changed: {path}')
    value = gzip.decompress(path.read_bytes())
    if hashlib.sha256(value).hexdigest() != spec['sha256']:
        raise ValueError(f'Wire content changed: {path}')
    return value


def load_plan(path, verify_images=True):
    path = Path(path)
    plan = json.loads(path.read_text())
    freeze = json.loads(path.with_name('freeze.json').read_text())
    if freeze.get('plan_sha256') != sha(path):
        raise ValueError('Plan freeze mismatch')
    for category in ('sources', 'resources'):
        for name, expected in freeze.get(category, {}).items():
            source = Path(name)
            source = source if source.is_absolute() else ROOT / source
            if sha(source) != (expected.get('sha256') if isinstance(expected, dict) else expected):
                raise ValueError(f'Frozen {category} changed: {source}')
    if plan['arms'] != list(ARMS):
        raise ValueError('Unexpected arm contract')
    cases = plan['cases']
    if len({c['sample_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate cases')
    split_docs = {split: {c['input']['doc_id'] for c in cases if c['split'] == split} for split in ('dev', 'confirm')}
    if split_docs['dev'] & split_docs['confirm']:
        raise ValueError('Development and confirmation share documents')
    if verify_images:
        for c in cases:
            if not c['pages_for_qa']:
                raise ValueError('Missing frozen selected pages')
            for arm in ARMS:
                spec = c['visuals'][arm]
                if not spec['images']:
                    raise ValueError(f'No images: {c["sample_id"]}/{arm}')
                for im in spec['images']:
                    if sha(im['path']) != im['sha256']:
                        raise ValueError(f'Prepared image changed: {im["path"]}')
                if arm != 'A' and spec['actual_visual_tokens'] > c['budget_tokens']:
                    raise ValueError('Prepared image processor budget exceeded')
    return plan, sha(path)


def build_request(case, arm, config):
    """Keep A's exact historical QA payload; change only visual inputs for I/G/J."""
    payload = copy.deepcopy(case['qa_payload_template'])
    content = payload['messages'][0]['content']
    if arm == 'A':
        for image in case['visuals'][arm]['images']:
            content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(Path(image['path']).read_bytes()).decode(), detail='high')))
    else:
        # This identical template uses only physical location metadata, with no
        # extracted text, query-dependent explanation, or dependency labels.
        content.append(dict(type='text', text='The following images are views of the retrieved pages. A page overview shows the complete page; a detail view magnifies a rectangular part of that page. Coordinates below are fractions of the page width and height, measured from the top-left corner. Use the original page numbers when citing evidence.'))
        for image in case['visuals'][arm]['images']:
            bbox = image.get('bbox_normalized')
            label = f"Page {image['page']}: {'page overview' if image.get('kind') in ('thumbnail', 'overview') else 'detail view'}"
            if bbox is not None and image.get('kind') not in ('thumbnail', 'overview'):
                label += '; rectangle (' + ', '.join(f'{v:.3f}' for v in bbox) + ')'
            content_box = image.get('content_box_pixels', [0, 0, image['width'], image['height']])
            label += '; visible content in image pixels (' + ', '.join(str(int(v)) for v in content_box) + ')'
            label += f" within image size ({image['width']}, {image['height']})"
            content.append(dict(type='text', text=label + '.'))
            content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(Path(image['path']).read_bytes()).decode(), detail='high')))
    expected = dict(model='docmemo-model', max_tokens=16384, temperature=0.1, top_p=0.001, seed=case['seed'])
    for k, value in expected.items():
        if payload.get(k) != value:
            raise ValueError(f'Frozen QA setting changed: {k}')
    if payload.get('chat_template_kwargs', {}).get('enable_thinking') is not False:
        raise ValueError('Native thinking must remain disabled')
    return payload


def result_key(row):
    return row['sample_id'], row['arm']


def collect_results(output, plan, plan_hash):
    cases = {c['sample_id']: c for c in plan['cases']}
    found = {}
    for arm in ARMS:
        for r in rows(Path(output) / 'arms' / arm / 'results.jsonl'):
            key = result_key(r)
            if key in found or key[0] not in cases or key[1] != arm:
                raise ValueError(f'Duplicate or unexpected generation: {key}')
            if r['plan_sha256'] != plan_hash or r['input'] != cases[key[0]]['input']:
                raise ValueError(f'Generation input/plan changed: {key}')
            if sha(r['trace_path']) != r['trace_sha256']:
                raise ValueError(f'Generation trace changed: {key}')
            if r['execution_status'] not in ('success', 'failed') or not isinstance(r['predicted_answer'], str):
                raise ValueError(f'Invalid generation: {key}')
            found[key] = r
    return found


def execute(args):
    import httpx
    from src.t021_revision.response import extract_final
    plan, ph = load_plan(args.plan)
    output = args.plan.parent
    wanted = [c for c in plan['cases'] if args.split in ('all', c['split']) and (not args.sample_ids or c['sample_id'] in args.sample_ids)]
    arms = args.arms or list(ARMS)
    if len(set(arms)) != len(arms):
        raise ValueError('Duplicate requested arms')
    if args.sample_ids and set(args.sample_ids) - {c['sample_id'] for c in plan['cases']}:
        raise ValueError('Unknown selected sample identities')
    existing = collect_results(output, plan, ph)
    starts = {r['job_id']: r for r in rows(output / 'requests.jsonl') if r['event'] == 'start'}
    ends = {r['job_id']: r for r in rows(output / 'requests.jsonl') if r['event'] == 'end'}
    prior_path = output / 'prior_attempts.json'
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {'attempts': []}
    prior_calls = sum(item['physical_qa_starts'] for item in prior['attempts'])
    calibration_calls = len({(r.get('id'), r.get('request_sha256'))
                             for stage in output.glob('calibration*') if stage.is_dir()
                             for path in stage.glob('*.requests.jsonl') for r in rows(path)
                             if r.get('event') == 'request_start'})
    if prior_calls + calibration_calls + len(plan['cases']) * len(ARMS) > 448:
        raise ValueError('Cumulative generation budget cannot cover the frozen plan')
    if len(starts) > len(plan['cases']) * len(ARMS):
        raise ValueError('Formal QA physical request limit exceeded')
    if starts.keys() != ends.keys() or any(r['outcome'] == 'unknown' for r in ends.values()):
        raise RuntimeError('Unsettled physical QA request; inspect before resumption')
    payload_responses = {(r['sample_id'], r['request_sha256']): r for r in ends.values()}
    aliases = {}
    for alias in rows(output / 'logical_aliases.jsonl'):
        if alias['job_id'] in aliases or alias['plan_sha256'] != ph or alias['source_job_id'] not in ends:
            raise ValueError('Invalid or duplicate logical response alias')
        source = ends[alias['source_job_id']]
        if alias['sample_id'] != source['sample_id'] or alias['request_sha256'] != source['request_sha256'] or alias['request_id'] != source['request_id']:
            raise ValueError('Logical alias physical source differs')
        aliases[alias['job_id']] = alias
    jobs = [(c, arm) for c in wanted for arm in arms if (c['sample_id'], arm) not in existing]
    if args.mode == 'check':
        return dict(plan_sha256=ph, cases=len(wanted), jobs_remaining=len(jobs), existing_results=len(existing), api_allowed=False,
                    prior_physical_qa_requests=prior_calls, calibration_requests=calibration_calls,
                    worst_case_total_generation=prior_calls + calibration_calls + len(plan['cases']) * len(ARMS))
    endpoint = plan['config']['endpoint'].rstrip('/')
    if args.endpoint and args.endpoint.rstrip('/') != endpoint:
        raise ValueError('Endpoint differs from frozen plan')

    def run(job):
        case, arm = job
        sid = case['sample_id']
        jobid = f'{arm}:{sid}'
        attempt_art = ART / f"run_v{plan['version']}" if plan.get('version', 1) >= 3 else ART
        art = attempt_art / 'arms' / arm / 'traces'
        payload = build_request(case, arm, plan['config'])
        body = encoded(payload)
        request_hash = hashlib.sha256(body).hexdigest()
        cache_key = sid, request_hash
        physical = True
        source_job_id = jobid
        if jobid in ends:
            # Interrupted after durable HTTP completion: reconstruct the result
            # from its response, never send the completion request again.
            event = ends[jobid]
            if event['request_sha256'] != request_hash:
                raise ValueError('Completed request identity changed')
            response_body = read_wire(event['response_wire'])
        elif cache_key in payload_responses:
            # Reuse only an exactly identical request from this fresh plan and
            # same case, including pixels, order, seed and decoding settings.
            source = payload_responses[cache_key]
            if source['plan_sha256'] != ph or read_wire(source['request_wire']) != body:
                raise ValueError('Identical-payload physical response binding differs')
            source_job_id = source['job_id']
            event = dict(source, job_id=jobid, arm=arm, physical_request=False,
                         source_job_id=source_job_id, logical_images=case['visuals'][arm]['images'])
            physical = False
            response_body = read_wire(source['response_wire'])
            if jobid not in aliases:
                alias = dict(event, event='logical_alias', unix=time.time())
                append(output / 'logical_aliases.jsonl', alias)
                aliases[jobid] = alias
            elif aliases[jobid]['request_sha256'] != request_hash:
                raise ValueError('Resumed logical alias request differs')
        else:
            rid = 't032-' + uuid.uuid4().hex
            request_spec = wire(art / (sid + '.request.json.gz'), body)
            event = dict(job_id=jobid, sample_id=sid, arm=arm, split=case['split'], request_id=rid, plan_sha256=ph,
                         endpoint=endpoint, request_sha256=request_hash, request_wire=request_spec,
                         image_count=len(case['visuals'][arm]['images']), images=case['visuals'][arm]['images'],
                         visual_tokens=case['visuals'][arm]['actual_visual_tokens'], seed=case['seed'], automatic_retries=0,
                         physical_request=True, source_job_id=jobid)
            append(output / 'requests.jsonl', dict(event, event='start', unix=time.time()))
            began = time.monotonic()
            try:
                with httpx.Client(trust_env=False, timeout=args.timeout, follow_redirects=False) as client:
                    response = client.post(endpoint + '/chat/completions', content=body, headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
                response_body = response.content
                event.update(outcome='response_received', status_code=response.status_code,
                             response_wire=wire(art / (sid + '.response.json.gz'), response_body), seconds=time.monotonic() - began)
            except BaseException as exc:
                append(output / 'requests.jsonl', dict(event, event='end', unix=time.time(), outcome='unknown', error_type=type(exc).__name__, seconds=time.monotonic() - began))
                raise RuntimeError('Unknown QA HTTP outcome; no automatic retry') from exc
            append(output / 'requests.jsonl', dict(event, event='end', unix=time.time()))
            ends[jobid] = dict(event)
            payload_responses[cache_key] = dict(event)
        try:
            raw = json.loads(response_body)
        except ValueError:
            raw = {}
        choice = (raw.get('choices') or [{}])[0]
        finish = choice.get('finish_reason')
        text = (choice.get('message') or {}).get('content') or ''
        final = extract_final(text, finish_reason=finish)
        okay = event['status_code'] == 200 and final['status'] == 'success'
        trace = dict(event, input=case['input'], pages_for_qa=case['pages_for_qa'], document_summary=case['document_summary'],
                     visual_manifest=case['visuals'][arm], raw_response=raw, final_extraction=final, terminal_parser='t021_terminal_v2')
        trace_path = art / (sid + '.json')
        save(trace_path, trace)
        result = dict(sample_id=sid, arm=arm, split=case['split'], input=case['input'], dataset_index=case['dataset_index'],
                      pages_for_qa=case['pages_for_qa'], plan_sha256=ph, seed=case['seed'], endpoint=endpoint,
                      predicted_answer=final['answer'] if okay else '', execution_status='success' if okay else 'failed',
                      final_extraction=final, final_finish_reason=finish, final_truncated=finish == 'length',
                      usage=raw.get('usage'), elapsed_seconds=event['seconds'], visual_tokens=case['visuals'][arm]['actual_visual_tokens'],
                      physical_request=physical, source_job_id=source_job_id,
                      physical_elapsed_seconds=event['seconds'] if physical else 0.,
                      request_id=event['request_id'], request_sha256=event['request_sha256'], request_wire=event['request_wire'],
                      trace_path=str(trace_path), trace_sha256=sha(trace_path), preparation_status=case['visuals'][arm].get('status', 'prepared'))
        append(output / 'arms' / arm / 'results.jsonl', result)
        return dict(sample_id=sid, arm=arm, execution_status=result['execution_status'], finish_reason=finish, seconds=event['seconds'])

    # Shuffle arm order per case independently of correctness and keep each
    # case on a single worker, reducing systematic arm/service-time effects.
    by_case = {}
    for c, arm in jobs:
        by_case.setdefault(c['sample_id'], []).append((c, arm))
    def run_case(group):
        ordered = sorted(group, key=lambda j: digest(dict(seed=j[0]['seed'], arm=j[1])))
        return [run(j) for j in ordered]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_case, group) for group in by_case.values()]):
            for row in future.result():
                print(json.dumps(row), flush=True)
    return dict(completed=True, split=args.split, results=len(collect_results(output, plan, ph)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('check', 'run'), nargs='?', default='check')
    p.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    p.add_argument('--split', choices=('dev', 'confirm', 'all'), default='dev')
    p.add_argument('--sample-ids', nargs='+')
    p.add_argument('--arms', nargs='+', choices=ARMS)
    p.add_argument('--endpoint')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--timeout', type=float, default=1200)
    args = p.parse_args()
    if not 1 <= args.workers <= 2 or args.timeout <= 0:
        raise ValueError('QA worker count must be 1 or 2; timeout must be positive')
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    with (args.plan.parent / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
