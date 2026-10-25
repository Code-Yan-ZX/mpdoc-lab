"""Capped, single-attempt T033 QA; ``check`` never sends model requests."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid

from src.t032.runner import encoded, digest, sha, rows, save, append, wire, read_wire

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T033'
ART = Path('/home/yzx/doct/artifacts/T033')
ARMS = ('A', 'P', 'R', 'X')
GENERATION_HARD_CAP = 160


def study_root(output):
    output = Path(output).resolve()
    return OUT if output == OUT.resolve() or OUT.resolve() in output.parents else output


def study_qa_counts(output):
    starts, ends = {}, {}
    for path in study_root(output).rglob('requests.jsonl'):
        for row in rows(path):
            target = starts if row.get('event') == 'start' else ends if row.get('event') == 'end' else None
            if target is None:
                raise ValueError('Invalid study QA journal event')
            rid = row['request_id']
            if rid in target and target[rid] != row:
                raise ValueError('Conflicting archived study request identity')
            target[rid] = row
    if starts.keys() != ends.keys() or any(row.get('outcome') != 'response_received' for row in ends.values()):
        raise RuntimeError('A study QA request has an unknown outcome; no automatic restart')
    return len(starts)


def limits(plan):
    config = plan['config']
    total = config.get('generation_hard_cap', GENERATION_HARD_CAP)
    authorized = config.get('authorized_qa_limit', 32)
    if not isinstance(total, int) or not isinstance(authorized, int) or not 0 < authorized <= total <= GENERATION_HARD_CAP:
        raise ValueError('Invalid frozen QA authorization/cap')
    return total, authorized


def load_plan(path, verify_images=True):
    path = Path(path)
    plan = json.loads(path.read_text())
    freeze = json.loads(path.with_name('freeze.json').read_text())
    ph = sha(path)
    if freeze.get('plan_sha256') != ph:
        raise ValueError('Plan freeze mismatch')
    for category in ('sources', 'resources'):
        for name, expected in freeze.get(category, {}).items():
            source = Path(name)
            source = source if source.is_absolute() else ROOT / source
            if sha(source) != (expected.get('sha256') if isinstance(expected, dict) else expected):
                raise ValueError(f'Frozen {category} changed: {source}')
    if plan['arms'] != list(ARMS):
        raise ValueError('Expected T033 A/P/R/X arms')
    if plan.get('experiment') != 'T033':
        raise ValueError('This runner only accepts T033 plans')
    _, authorized = limits(plan)
    cases = plan['cases']
    if len(cases) * len(ARMS) > authorized or len({c['sample_id'] for c in cases}) != len(cases):
        raise ValueError('Case count exceeds authorization or contains duplicates')
    hashes = {'dev': set(), 'confirm': set()}
    for case in cases:
        if case['split'] not in hashes or not case['pages_for_qa']:
            raise ValueError('Invalid split or missing frozen pages')
        if not isinstance(case.get('presentation_text'), str) or not case['presentation_text']:
            raise ValueError('Missing common P/R/X presentation text')
        pdf_hash = case.get('pdf_sha256') or case['visuals']['A'].get('pdf_sha256')
        if pdf_hash:
            hashes[case['split']].add(pdf_hash)
        signatures = []
        for arm in ARMS:
            spec = case['visuals'][arm]
            if not spec['images'] or not isinstance(spec['actual_visual_tokens'], int) or spec['actual_visual_tokens'] <= 0:
                raise ValueError('Invalid image manifest/visual token count')
            if verify_images:
                for image in spec['images']:
                    if sha(image['path']) != image['sha256']:
                        raise ValueError(f'Prepared image changed: {image["path"]}')
                    if arm != 'A':
                        from PIL import Image
                        with Image.open(image['path']) as opened:
                            if opened.size != (image['width'], image['height']):
                                raise ValueError('Prepared image dimensions differ from manifest')
            if arm != 'A':
                signatures.append((spec['actual_visual_tokens'],
                                   [(im['width'], im['height'], im.get('label', '')) for im in spec['images']]))
        if signatures[0] != signatures[1] or signatures[0] != signatures[2]:
            raise ValueError('P/R/X must share image geometry, count, labels and visual tokens')
    if hashes['dev'] & hashes['confirm']:
        raise ValueError('Development and confirmation share physical PDF content')
    return plan, ph


def build_request(case, arm, config):
    """A is byte-identical to the baseline; P/R/X differ only in atlas pixels."""
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    payload = copy.deepcopy(case['qa_payload_template'])
    content = payload['messages'][0]['content']
    if any(part.get('type') == 'image_url' for message in payload['messages'] for part in message.get('content', []) if isinstance(part, dict)):
        raise ValueError('QA template already includes images')
    if arm != 'A':
        content.append(dict(type='text', text=case['presentation_text']))
    for image in case['visuals'][arm]['images']:
        if arm != 'A' and image.get('label'):
            content.append(dict(type='text', text=image['label']))
        content.append(dict(type='image_url', image_url=dict(
            url='data:image/png;base64,' + base64.b64encode(Path(image['path']).read_bytes()).decode(), detail='high')))
    expected = dict(model='docmemo-model', max_tokens=16384, temperature=0.1, top_p=0.001, seed=case['seed'])
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f'Frozen QA setting changed: {key}')
    if payload.get('chat_template_kwargs', {}).get('enable_thinking') is not False:
        raise ValueError('Native thinking must remain disabled')
    if arm == 'A' and digest(payload) != case['source_request_sha256']:
        raise ValueError('A differs from the frozen original baseline payload')
    return payload


def collect_results(output, plan, ph):
    cases = {c['sample_id']: c for c in plan['cases']}
    found = {}
    for arm in ARMS:
        for row in rows(Path(output) / 'arms' / arm / 'results.jsonl'):
            key = row['sample_id'], row['arm']
            if key in found or key[0] not in cases or key[1] != arm:
                raise ValueError('Duplicate or unexpected generation')
            if row['plan_sha256'] != ph or row['input'] != cases[key[0]]['input']:
                raise ValueError('Generation input/plan differs')
            if sha(row['trace_path']) != row['trace_sha256']:
                raise ValueError('Generation trace differs')
            if row['execution_status'] not in ('success', 'failed') or not isinstance(row['predicted_answer'], str):
                raise ValueError('Invalid generation result')
            found[key] = row
    return found


def execute(args):
    plan, ph = load_plan(args.plan)
    output = args.plan.parent
    existing = collect_results(output, plan, ph)
    events = rows(output / 'requests.jsonl')
    starts, ends = {}, {}
    for row in events:
        target = starts if row['event'] == 'start' else ends if row['event'] == 'end' else None
        if target is None or row['job_id'] in target or row['plan_sha256'] != ph:
            raise ValueError('Invalid, duplicate or foreign physical QA journal event')
        target[row['job_id']] = row
    if starts.keys() != ends.keys() or any(r.get('outcome') != 'response_received' for r in ends.values()):
        raise RuntimeError('Unsettled physical QA request; no automatic retry')
    for row in existing.values():
        if row.get('physical_request') is True:
            job_id = f"{row['arm']}:{row['sample_id']}"
            if job_id not in ends or any(row[key] != ends[job_id][key] for key in ('request_id', 'request_sha256')):
                raise ValueError('Existing physical result has no matching durable response')
    hard_cap, authorized = limits(plan)
    study_starts = study_qa_counts(output)
    prior_starts = study_starts - len(starts)
    if len(starts) > authorized or study_starts > hard_cap or prior_starts + len(plan['cases']) * len(ARMS) > hard_cap:
        raise ValueError('Physical QA authorization exhausted')
    wanted = [c for c in plan['cases'] if args.split in ('all', c['split']) and
              (not args.sample_ids or c['sample_id'] in args.sample_ids)]
    if args.sample_ids and set(args.sample_ids) - {c['sample_id'] for c in plan['cases']}:
        raise ValueError('Unknown selected identities')
    arms = args.arms or list(ARMS)
    if len(set(arms)) != len(arms):
        raise ValueError('Duplicate requested arms')
    jobs = [(case, arm) for case in wanted for arm in arms if (case['sample_id'], arm) not in existing]
    if args.mode == 'check':
        return dict(plan_sha256=ph, cases=len(wanted), jobs_remaining=len(jobs), existing_results=len(existing),
                    physical_QA_starts=len(starts), authorized_qa_limit=authorized, generation_hard_cap=hard_cap, api_allowed=False)
    endpoint = plan['config']['endpoint'].rstrip('/')
    if endpoint != 'http://127.0.0.1:8033/v1':
        raise ValueError('T033 endpoint differs from the dedicated frozen service')
    # Imports that can initiate transport remain below the read-only check exit.
    import httpx
    from src.t021_revision.response import extract_final
    received = {(r['sample_id'], r['request_sha256']): r for r in ends.values()}
    abort = threading.Event()
    aliases = {}
    for row in rows(output / 'logical_aliases.jsonl'):
        if row['job_id'] in aliases or row['plan_sha256'] != ph or row['source_job_id'] not in ends:
            raise ValueError('Invalid response alias')
        source = ends[row['source_job_id']]
        if any(row[k] != source[k] for k in ('sample_id', 'request_sha256', 'request_id')):
            raise ValueError('Alias identity differs')
        aliases[row['job_id']] = row

    def run(case, arm):
        sid = case['sample_id']
        job_id = f'{arm}:{sid}'
        art = ART / 'arms' / arm / 'traces'
        body = encoded(build_request(case, arm, plan['config']))
        request_hash = hashlib.sha256(body).hexdigest()
        key = sid, request_hash
        physical, source_job_id = True, job_id
        if job_id in ends:
            event = ends[job_id]
            if event['request_sha256'] != request_hash:
                raise ValueError('Durable QA request identity differs')
            response_body = read_wire(event['response_wire'])
        elif key in received:
            source = received[key]
            if read_wire(source['request_wire']) != body:
                raise ValueError('Aliased request bytes differ')
            physical, source_job_id = False, source['job_id']
            event = dict(source, job_id=job_id, arm=arm, physical_request=False, source_job_id=source_job_id,
                         logical_images=case['visuals'][arm]['images'])
            response_body = read_wire(source['response_wire'])
            if job_id not in aliases:
                alias = dict(event, event='logical_alias', unix=time.time())
                append(output / 'logical_aliases.jsonl', alias)
                aliases[job_id] = alias
        else:
            request_id = 't033-' + uuid.uuid4().hex
            request_spec = wire(art / (sid + '.request.json.gz'), body)
            event = dict(job_id=job_id, sample_id=sid, arm=arm, split=case['split'], request_id=request_id,
                         plan_sha256=ph, endpoint=endpoint, request_sha256=request_hash, request_wire=request_spec,
                         image_count=len(case['visuals'][arm]['images']), images=case['visuals'][arm]['images'],
                         visual_tokens=case['visuals'][arm]['actual_visual_tokens'], seed=case['seed'],
                         automatic_retries=0, physical_request=True, source_job_id=job_id)
            append(output / 'requests.jsonl', dict(event, event='start', unix=time.time()))
            began = time.monotonic()
            try:
                with httpx.Client(trust_env=False, timeout=args.timeout, follow_redirects=False) as client:
                    response = client.post(endpoint + '/chat/completions', content=body,
                                           headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
                response_body = response.content
                event.update(outcome='response_received', status_code=response.status_code,
                             response_wire=wire(art / (sid + '.response.json.gz'), response_body), seconds=time.monotonic() - began)
            except BaseException as exc:
                abort.set()
                append(output / 'requests.jsonl', dict(event, event='end', unix=time.time(), outcome='unknown',
                                                      error_type=type(exc).__name__, seconds=time.monotonic() - began))
                raise RuntimeError('Unknown QA outcome; no automatic retry') from exc
            append(output / 'requests.jsonl', dict(event, event='end', unix=time.time()))
            ends[job_id] = dict(event)
            received[key] = dict(event)
        try:
            raw = json.loads(response_body)
        except ValueError:
            raw = {}
        choice = (raw.get('choices') or [{}])[0]
        finish = choice.get('finish_reason')
        final = extract_final((choice.get('message') or {}).get('content') or '', finish_reason=finish)
        okay = event['status_code'] == 200 and final['status'] == 'success'
        trace_path = art / (sid + '.json')
        save(trace_path, dict(event, input=case['input'], pages_for_qa=case['pages_for_qa'],
                              visual_manifest=case['visuals'][arm], raw_response=raw,
                              final_extraction=final, terminal_parser='t021_terminal_v2'))
        result = dict(sample_id=sid, arm=arm, split=case['split'], input=case['input'],
                      pages_for_qa=case['pages_for_qa'], plan_sha256=ph, seed=case['seed'], endpoint=endpoint,
                      predicted_answer=final['answer'] if okay else '', execution_status='success' if okay else 'failed',
                      final_extraction=final, final_finish_reason=finish, final_truncated=finish == 'length',
                      usage=raw.get('usage'), elapsed_seconds=event['seconds'],
                      visual_tokens=case['visuals'][arm]['actual_visual_tokens'], physical_request=physical,
                      source_job_id=source_job_id, physical_elapsed_seconds=event['seconds'] if physical else 0.,
                      request_id=event['request_id'], request_sha256=request_hash, request_wire=event['request_wire'],
                      trace_path=str(trace_path), trace_sha256=sha(trace_path),
                      preparation_status=case['visuals'][arm].get('status', 'prepared'))
        if 'dataset_index' in case:
            result['dataset_index'] = case['dataset_index']
        append(output / 'arms' / arm / 'results.jsonl', result)
        return dict(sample_id=sid, arm=arm, execution_status=result['execution_status'], finish_reason=finish,
                    physical_request=physical, seconds=event['seconds'])

    grouped = {}
    for case, arm in jobs:
        grouped.setdefault(case['sample_id'], []).append((case, arm))
    def run_case(group):
        completed = []
        for case, arm in sorted(group, key=lambda job: digest(dict(seed=job[0]['seed'], arm=job[1]))):
            if abort.is_set():
                raise RuntimeError('Another QA outcome failed; stop issuing new requests')
            completed.append(run(case, arm))
        return completed
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, group) for group in grouped.values()]
        try:
            for future in as_completed(futures):
                for row in future.result():
                    print(json.dumps(row), flush=True)
        except BaseException:
            abort.set()
            for future in futures:
                future.cancel()
            raise
    return dict(completed=True, split=args.split, results=len(collect_results(output, plan, ph)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'), nargs='?', default='check')
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--split', choices=('dev', 'confirm', 'all'), default='dev')
    parser.add_argument('--sample-ids', nargs='+')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=float, default=1200)
    args = parser.parse_args()
    if not 1 <= args.workers <= 2 or args.timeout <= 0:
        raise ValueError('QA allows one or two case workers and a positive timeout')
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    with (study_root(args.plan.parent) / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
