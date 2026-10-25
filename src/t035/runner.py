"""Four frozen, one-call T035 QA arms; durable single-attempt inference.

``check`` never calls an API. Identical requests within one case share the exact
response. Unknown outcomes stop the study rather than being silently retried.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import uuid

from src.t032.runner import encoded, digest, sha, rows, save, append, wire, read_wire

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T035'
ART = Path('/home/yzx/doct/artifacts/T035')
ARMS = ('A', 'B', 'C', 'D')
FINAL_INSTRUCTION = '''Answer the question using the supplied document material. The navigation overview is a search aid, not independently verified evidence. Images are complete pages or rectangular views of those pages. Any accompanying local transcription preserves document wording and may need interpretation in its surrounding context. Establish the relevant entity, condition, metric, time, unit and scope before calculating. Cite physical PDF page numbers briefly. Give one concise final response inside <answer>...</answer>. If the supplied evidence cannot support an answer, give <not_answerable>Not answerable</not_answerable>. Do not request more pages. Do not output JSON, a scratchpad, or a long reasoning trace.'''


def study_root(output):
    return Path(output).resolve()


def _frozen_hash(expected):
    return expected['sha256'] if isinstance(expected, dict) else expected


def _path(name):
    name = Path(name)
    return name if name.is_absolute() else ROOT / name


def prior_request_count(output):
    path = Path(output) / 'prior_attempts.json'
    attempts = json.loads(path.read_text())['attempts'] if path.exists() else []
    counts = [a['physical_generation_requests'] for a in attempts]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('Invalid prior request count')
    return sum(counts)


def validate_case(case, config, verify_images=True):
    if (not isinstance(case.get('sample_id'), str) or not case['sample_id'] or
            type(case.get('seed')) is not int or not isinstance(case.get('input'), dict)):
        raise ValueError('Missing case identity, seed, or public input')
    if not all(isinstance(case['input'].get(k), str) and case['input'][k] for k in ('question', 'doc_id')):
        raise ValueError('Missing public question/document identity')
    pages = case.get('pages_for_qa')
    if not pages or len(set(pages)) != len(pages) or any(type(p) is not int or p <= 0 for p in pages):
        raise ValueError('Invalid physical page mapping')
    if set(case.get('arm_inputs', {})) != set(ARMS):
        raise ValueError('Missing four-arm input material')
    budget = case.get('budget_tokens')
    if type(budget) is not int or budget <= 0 or budget > config['max_visual_tokens']:
        raise ValueError('Invalid shared visual-token ceiling')
    for arm in ARMS:
        spec = case['arm_inputs'][arm]
        if not isinstance(spec.get('text'), str) or len(spec['text']) > config['max_aux_text_chars']:
            raise ValueError('Auxiliary text exceeds the common ceiling')
        images = spec.get('images')
        if not isinstance(images, list) or not images or len(images) > config.get('max_images', 128):
            raise ValueError('Invalid image count')
        total = 0
        for image in images:
            if image.get('page') not in pages:
                raise ValueError('An image has an unprovided physical page')
            if any(type(image.get(k)) is not int or image[k] <= 0 for k in ('width', 'height', 'visual_tokens')):
                raise ValueError('Invalid image dimensions/token measurement')
            total += image['visual_tokens']
            bbox = image.get('bbox_normalized')
            if bbox is not None and (not isinstance(bbox, list) or len(bbox) != 4 or
                    any(type(v) not in (int, float) or not 0 <= v <= 1 for v in bbox) or
                    not (bbox[0] < bbox[2] and bbox[1] < bbox[3])):
                raise ValueError('Invalid physical-page crop coordinates')
            if verify_images:
                from PIL import Image
                if sha(image['path']) != image['sha256']:
                    raise ValueError('Frozen image changed')
                with Image.open(image['path']) as opened:
                    if opened.size != (image['width'], image['height']):
                        raise ValueError('Frozen image dimensions changed')
        if total > budget:
            raise ValueError('Arm exceeds its common visual-token ceiling')
        if spec.get('visual_tokens', total) != total:
            raise ValueError('Arm visual-token total differs from its images')
    # A and C differ only by the local text intervention. Paths may differ, but
    # original bytes and physical-page order must be identical.
    identity = lambda im: (im.get('sha256'), im['page'], im['width'], im['height'],
                           im['visual_tokens'], im.get('bbox_normalized'))
    if ([identity(im) for im in case['arm_inputs']['A']['images']] !=
            [identity(im) for im in case['arm_inputs']['C']['images']]):
        raise ValueError('A/C original pixels or page order differ')
    if [im['page'] for im in case['arm_inputs']['A']['images']] != pages:
        raise ValueError('A original page order differs from frozen QA pages')
    if sum(im['visual_tokens'] for im in case['arm_inputs']['A']['images']) != budget:
        raise ValueError('Shared visual ceiling must equal original A token consumption')
    overview_count = len(pages)
    overviews = {arm: case['arm_inputs'][arm]['images'][:overview_count] for arm in ('B', 'D')}
    if any([im['page'] for im in images] != pages for images in overviews.values()):
        raise ValueError('B/D overviews must preserve the original QA page order')
    if [identity(im) for im in overviews['B']] != [identity(im) for im in overviews['D']]:
        raise ValueError('B/D common overview pixels or page order differ')


def load_plan(path, verify_images=True):
    path = Path(path)
    plan = json.loads(path.read_text())
    freeze = json.loads(path.with_name('freeze.json').read_text())
    if (plan.get('experiment') != 'T035' or plan.get('arms') != list(ARMS) or
            freeze.get('plan_sha256') != sha(path)):
        raise ValueError('Plan identity/freeze mismatch')
    for category in ('sources', 'resources'):
        for name, expected in freeze.get(category, {}).items():
            if sha(_path(name)) != _frozen_hash(expected):
                raise ValueError(f'Frozen {category} changed: {name}')
    cases = plan['cases']
    if len(cases) != 32 or len({c['sample_id'] for c in cases}) != 32:
        raise ValueError('Expected exactly 32 unique identities')
    cfg = plan['config']
    if (cfg.get('final_max_tokens') != 8192 or cfg.get('generation_hard_cap') != 128 or
            cfg.get('study_generation_hard_cap') != 144):
        raise ValueError('Frozen one-call output/study budget changed')
    if (type(cfg.get('max_visual_tokens')) is not int or cfg['max_visual_tokens'] <= 0 or
            type(cfg.get('max_aux_text_chars')) is not int or cfg['max_aux_text_chars'] < 0):
        raise ValueError('Missing shared input ceilings')
    deadline = cfg.get('deadline_unix')
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError('Missing absolute one-day experiment deadline')
    if prior_request_count(path.parent) + cfg['generation_hard_cap'] > cfg['study_generation_hard_cap']:
        raise ValueError('Prior attempts exhaust the cumulative study cap')
    for case in cases:
        validate_case(case, cfg, verify_images)
    return plan, sha(path)


def public_context(case):
    return dict(question=case['input']['question'], doc_id=case['input']['doc_id'],
                physical_pages=case['pages_for_qa'], navigation_overview=case['document_summary'])


def build_request(case, arm, config):
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    material = case['arm_inputs'][arm]
    instruction = FINAL_INSTRUCTION + '\nINPUT:\n' + encoded(public_context(case)).decode()
    # This field exists in every arm, including when it is empty. No arm name,
    # intervention label, historical answer, or evaluation-only annotation enters.
    instruction += '\nLOCAL_DOCUMENT_TEXT:\n' + material['text']
    content = [dict(type='text', text=instruction)]
    for image in material['images']:
        label = f"Physical PDF page {image['page']}; image size ({image['width']}, {image['height']})"
        bbox = image.get('bbox_normalized')
        if bbox is not None:
            label += '; rectangular page view (' + ', '.join(f'{v:.6f}' for v in bbox) + ')'
        content.append(dict(type='text', text=label + '.'))
        content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,' +
                       base64.b64encode(Path(image['path']).read_bytes()).decode(), detail='high')))
    return dict(model='docmemo-model', messages=[dict(role='user', content=content)],
                max_tokens=config['final_max_tokens'], temperature=0.1, top_p=0.001,
                seed=case['seed'], chat_template_kwargs=dict(enable_thinking=False))


def collect_results(output, plan, plan_hash):
    cases = {c['sample_id']: c for c in plan['cases']}
    found = {}
    for arm in ARMS:
        for row in rows(Path(output) / 'arms' / arm / 'results.jsonl'):
            key = row['sample_id'], arm
            if key in found or key[0] not in cases or row['arm'] != arm or row['plan_sha256'] != plan_hash:
                raise ValueError('Duplicate or foreign result')
            case = cases[key[0]]
            if (row['input'] != case['input'] or row.get('seed') != case['seed'] or
                    row.get('request_sha256') != digest(build_request(case, arm, plan['config'])) or
                    sha(row['trace_path']) != row['trace_sha256']):
                raise ValueError('Result input/seed/payload/trace binding mismatch')
            if row['execution_status'] not in ('success', 'failed') or not isinstance(row['predicted_answer'], str):
                raise ValueError('Invalid result status/answer')
            if row['execution_status'] == 'success' and not row['predicted_answer'].strip():
                raise ValueError('Successful result has no answer')
            found[key] = row
    return found


def checked_journal(output, plan_hash, plan=None):
    journal = rows(Path(output) / 'requests.jsonl')
    starts, ends = {}, {}
    for row in journal:
        target = starts if row.get('event') == 'start' else ends if row.get('event') == 'end' else None
        if target is None or row.get('job_id') in target or row.get('plan_sha256') != plan_hash:
            raise ValueError('Duplicate, foreign or malformed generation event')
        target[row['job_id']] = row
    if starts.keys() != ends.keys():
        raise RuntimeError('Unsettled generation outcome; no automatic retry')
    cases = {c['sample_id']: c for c in plan['cases']} if plan else {}
    for job, event in ends.items():
        if (event.get('outcome') != 'response_received' or event.get('status_code') != 200 or
                any(event.get(k) != starts[job].get(k) for k in
                    ('request_id', 'request_sha256', 'sample_id', 'seed', 'stage'))):
            raise RuntimeError('Failed/unknown or mismatched generation outcome; no automatic retry')
        if plan:
            case = cases.get(event.get('sample_id'))
            arm = event.get('stage')
            if (case is None or arm not in ARMS or job != f'{arm}:{case["sample_id"]}' or
                    event.get('seed') != case['seed'] or
                    event['request_sha256'] != digest(build_request(case, arm, plan['config']))):
                raise ValueError('Journal case/arm/seed/payload differs from frozen plan')
        if (hashlib.sha256(read_wire(event['request_wire'])).hexdigest() != event['request_sha256'] or
                not isinstance(json.loads(read_wire(event['response_wire'])), dict)):
            raise ValueError('Invalid durable request/response')
    return starts, ends


def execute(args):
    from src.t021_revision.response import extract_final
    plan, ph = load_plan(args.plan)
    output = args.plan.parent
    selected = [c for c in plan['cases'] if (args.split in ('all', c.get('split')) and
                (not args.sample_ids or c['sample_id'] in args.sample_ids))]
    if args.sample_ids and set(args.sample_ids) - {c['sample_id'] for c in plan['cases']}:
        raise ValueError('Unknown sample requested')
    existing = collect_results(output, plan, ph)
    starts, ends = checked_journal(output, ph, plan)
    prior = prior_request_count(output)
    if len(starts) > plan['config']['generation_hard_cap'] or prior + len(starts) > plan['config']['study_generation_hard_cap']:
        raise ValueError('Cumulative generation hard cap exceeded')
    if args.mode == 'check':
        return dict(cases=len(selected), remaining_finals=sum((c['sample_id'], a) not in existing for c in selected for a in ARMS),
                    completed_finals=len(existing), physical_requests=len(starts), prior_physical_requests=prior, api_allowed=False)
    import httpx
    endpoint = plan['config']['endpoint'].rstrip('/')
    lock, abort = threading.RLock(), threading.Event()
    cache = {(e['sample_id'], e['request_sha256']): e for e in ends.values()}
    alias_rows = rows(output / 'logical_aliases.jsonl')
    aliases = {r['job_id']: r for r in alias_rows}
    if len(aliases) != len(alias_rows):
        raise ValueError('Duplicate logical alias')

    def request(case, arm, payload):
        sid, job = case['sample_id'], f'{arm}:{case["sample_id"]}'
        body, request_sha = encoded(payload), digest(payload)
        with lock:
            if abort.is_set():
                raise RuntimeError('Another request failed; no new request issued')
            event = ends.get(job) or cache.get((sid, request_sha))
            if event:
                if event['request_sha256'] != request_sha or read_wire(event['request_wire']) != body:
                    raise ValueError('Durable request payload differs')
                reused = event['job_id'] != job
                if reused:
                    alias = dict(job_id=job, source_job_id=event['job_id'], request_id=event['request_id'],
                                 sample_id=sid, stage=arm, plan_sha256=ph, request_sha256=request_sha)
                    if job in aliases and aliases[job] != alias:
                        raise ValueError('Durable logical alias differs')
                    if job not in aliases:
                        append(output / 'logical_aliases.jsonl', alias)
                        aliases[job] = alias
                return json.loads(read_wire(event['response_wire'])), event, reused
            if (len(starts) >= plan['config']['generation_hard_cap'] or
                    prior + len(starts) >= plan['config']['study_generation_hard_cap']):
                raise RuntimeError('Frozen generation hard cap exhausted')
            if time.time() >= plan['config']['deadline_unix']:
                abort.set()
                raise RuntimeError('Absolute one-day deadline reached; no new request issued')
            art = ART / f"run_v{plan.get('version', 1)}" / 'wire' / sid
            event = dict(job_id=job, sample_id=sid, stage=arm, split=case.get('split', 'confirm'),
                         request_id='t035-' + uuid.uuid4().hex, plan_sha256=ph, request_sha256=request_sha,
                         request_wire=wire(art / f'{arm}.request.json.gz', body), endpoint=endpoint,
                         seed=case['seed'], automatic_retries=0,
                         image_count=len(case['arm_inputs'][arm]['images']))
            append(output / 'requests.jsonl', dict(event, event='start', unix=time.time()))
            starts[job] = event
        began = time.monotonic()
        try:
            with httpx.Client(timeout=args.timeout, trust_env=False, follow_redirects=False) as client:
                response = client.post(endpoint + '/chat/completions', content=body, headers={'Content-Type': 'application/json'})
            event.update(outcome='response_received', status_code=response.status_code,
                         seconds=time.monotonic() - began,
                         response_wire=wire(art / f'{arm}.response.json.gz', response.content))
        except BaseException as exc:
            abort.set()
            append(output / 'requests.jsonl', dict(event, event='end', unix=time.time(), outcome='unknown',
                                                   error_type=type(exc).__name__, seconds=time.monotonic() - began))
            raise RuntimeError('Unknown HTTP outcome; inspect before recovery') from exc
        append(output / 'requests.jsonl', dict(event, event='end', unix=time.time()))
        with lock:
            ends[job], cache[sid, request_sha] = event, event
        if response.status_code != 200:
            abort.set()
            raise RuntimeError(f'HTTP {response.status_code}; no automatic retry')
        try:
            raw = json.loads(response.content)
            if not isinstance(raw, dict):
                raise ValueError('Response is not an object')
        except ValueError:
            abort.set()
            raise RuntimeError('HTTP response is not valid JSON; inspect before recovery')
        return raw, event, False

    def run_case(case):
        completed = []
        sid = case['sample_id']
        for arm in sorted(ARMS, key=lambda a: digest(dict(seed=case['seed'], arm=a))):
            if (sid, arm) in existing:
                continue
            raw, event, alias = request(case, arm, build_request(case, arm, plan['config']))
            choice = (raw.get('choices') or [{}])[0]
            response_text = (choice.get('message') or {}).get('content') or ''
            finish = choice.get('finish_reason')
            final = extract_final(response_text, finish_reason=finish)
            okay = final['status'] == 'success'
            trace = dict(sample_id=sid, arm=arm, input=case['input'], seed=case['seed'], plan_sha256=ph,
                         arm_input=case['arm_inputs'][arm], raw_response=raw, final_extraction=final,
                         request=event, pages_for_qa=case['pages_for_qa'])
            trace_path = ART / f"run_v{plan.get('version', 1)}" / 'traces' / arm / (sid + '.json')
            save(trace_path, trace)
            result = dict(sample_id=sid, arm=arm, split=case.get('split', 'confirm'), input=case['input'],
                          dataset_index=case['dataset_index'], plan_sha256=ph, pages_for_qa=case['pages_for_qa'],
                          predicted_answer=final['answer'] if okay else '', execution_status='success' if okay else 'failed',
                          final_extraction=final, final_finish_reason=finish, final_truncated=finish == 'length',
                          usage=raw.get('usage'), request_id=event['request_id'], request_sha256=event['request_sha256'],
                          request_wire=event['request_wire'], physical_request=not alias, source_job_id=event['job_id'],
                          elapsed_seconds=event['seconds'],
                          visual_tokens=sum(im['visual_tokens'] for im in case['arm_inputs'][arm]['images']),
                          seed=case['seed'], trace_path=str(trace_path), trace_sha256=sha(trace_path))
            append(output / 'arms' / arm / 'results.jsonl', result)
            completed.append(dict(sample_id=sid, arm=arm, status=result['execution_status'], seconds=event['seconds']))
        return completed

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, case) for case in selected]
        for future in as_completed(futures):
            try:
                for result in future.result():
                    print(json.dumps(result), flush=True)
            except BaseException:
                abort.set()
                for pending in futures:
                    pending.cancel()
                raise
    found = collect_results(output, plan, ph)
    if len(found) == 128:
        save(output / 'generation_complete.json', dict(plan_sha256=ph, results=len(found), physical_requests=len(starts), unix=time.time()))
    return dict(completed=True, results=len(found), physical_requests=len(starts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--split', default='all')
    parser.add_argument('--sample-ids', nargs='+')
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    parser.add_argument('--timeout', type=float, default=1200)
    args = parser.parse_args()
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    with (args.plan.parent / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(args), ensure_ascii=False))


if __name__ == '__main__':
    main()
