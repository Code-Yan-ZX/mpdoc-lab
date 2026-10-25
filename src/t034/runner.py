"""Frozen, resumable shared visual reading and controlled evidence selection."""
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
OUT = ROOT / 'research/results/T034'
ART = Path('/home/yzx/doct/artifacts/T034')
ARMS = ('U', 'I', 'J')
FINAL_INSTRUCTION = '''Answer the original question using the original page images and the shared candidate evidence below. The navigation overview is a search aid, not independently verified evidence. Candidate values and their labels may be mistaken: check their visual source, entity, condition, metric, time and unit. The selection lists preferred candidate IDs for each operand and uncertain fallback IDs; selected does not certify truth. Unselected candidates remain alternatives if direct page evidence contradicts a preferred candidate. A missing match means uncertain evidence, not that the whole document has no answer. Use the same question meaning and scope. Perform any required calculation only after establishing the appropriate operands. Cite physical page numbers briefly. Give one concise final response inside <answer>...</answer>. If the supplied evidence cannot support an answer, give <not_answerable>Not answerable</not_answerable>. Do not request more pages. Do not output JSON, a scratchpad, or a long reasoning trace.'''


def study_root(output):
    output = Path(output).resolve()
    return OUT if output == OUT.resolve() or OUT.resolve() in output.parents else output


def load_plan(path, verify_images=True):
    path = Path(path)
    plan = json.loads(path.read_text())
    freeze = json.loads(path.with_name('freeze.json').read_text())
    if plan.get('experiment') != 'T034' or plan.get('arms') != list(ARMS) or freeze['plan_sha256'] != sha(path):
        raise ValueError('Plan identity/freeze mismatch')
    for category in ('sources', 'resources'):
        for name, expected in freeze.get(category, {}).items():
            if sha(name) != expected:
                raise ValueError(f'Frozen {category} changed: {name}')
    cases = plan['cases']
    if not 40 <= len(cases) <= 60 or len({c['sample_id'] for c in cases}) != len(cases):
        raise ValueError('Expected 40–60 unique identities')
    split_hashes = {s: {c['pdf_sha256'] for c in cases if c['split'] == s} for s in ('dev', 'confirm')}
    if split_hashes['dev'] & split_hashes['confirm']:
        raise ValueError('Physical PDF leakage between dev and confirm')
    cfg = plan['config']
    if cfg['reader_max_tokens'] + cfg['final_max_tokens'] != 16384 or cfg['generation_hard_cap'] != len(cases) * 4:
        raise ValueError('Two-stage output/call budget changed')
    prior_path = path.parent / 'prior_attempts.json'
    prior_calls = sum(a['physical_generation_requests'] for a in json.loads(prior_path.read_text())['attempts']) if prior_path.exists() else 0
    if prior_calls + cfg['generation_hard_cap'] > cfg.get('study_generation_hard_cap', cfg['generation_hard_cap']):
        raise ValueError('Cumulative generation budget cannot cover this frozen stage')
    for c in cases:
        if not c['images'] or [im['page'] for im in c['images']] != c['pages_for_qa']:
            raise ValueError('Image/page order mismatch')
        if verify_images:
            for im in c['images']:
                if sha(im['path']) != im['sha256']:
                    raise ValueError('Frozen image changed')
    return plan, sha(path)


def image_content(case):
    out = []
    for im in case['images']:
        out.append(dict(type='text', text=f"Physical PDF page {im['page']}."))
        out.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(Path(im['path']).read_bytes()).decode(), detail='high')))
    return out


def public_context(case):
    return dict(question=case['input']['question'], doc_id=case['input']['doc_id'],
                physical_pages=case['pages_for_qa'], navigation_overview=case['document_summary'])


def build_request(case, stage, config, extraction=None, selection=None):
    from src.t034.binding import READER_INSTRUCTION
    if stage == 'reader':
        instruction = READER_INSTRUCTION + '\nINPUT:\n' + encoded(public_context(case)).decode()
        max_tokens = config['reader_max_tokens']
    else:
        # Expose only the actual selector decision, never the arm name, method
        # description or extra per-arm explanatory reasoning.
        public_selection = dict(selected_ids=selection['selected_ids'], fallback_ids=selection['fallback_ids'],
                                operands=[{k: operand[k] for k in ('operand_id', 'selected_ids', 'fallback_ids')}
                                          for operand in selection['operands']], answerability='not_determined')
        instruction = FINAL_INSTRUCTION + '\nINPUT:\n' + encoded(public_context(case)).decode()
        instruction += '\nSHARED_CANDIDATE_EVIDENCE:\n' + encoded(extraction).decode()
        instruction += '\nSELECTION:\n' + encoded(public_selection).decode()
        max_tokens = config['final_max_tokens']
    return dict(model='docmemo-model', messages=[dict(role='user', content=[dict(type='text', text=instruction)] + image_content(case))],
                max_tokens=max_tokens, temperature=0.1, top_p=0.001, seed=case['seed'], chat_template_kwargs=dict(enable_thinking=False))


def collect_results(output, plan, plan_hash):
    cases = {c['sample_id']: c for c in plan['cases']}
    found = {}
    for arm in ARMS:
        for row in rows(Path(output) / 'arms' / arm / 'results.jsonl'):
            key = row['sample_id'], arm
            if key in found or key[0] not in cases or row['arm'] != arm or row['plan_sha256'] != plan_hash:
                raise ValueError('Duplicate or foreign result')
            if row['input'] != cases[key[0]]['input'] or sha(row['trace_path']) != row['trace_sha256']:
                raise ValueError('Result input/trace binding mismatch')
            if row['execution_status'] not in ('success', 'failed') or not isinstance(row['predicted_answer'], str):
                raise ValueError('Invalid result status/answer')
            if row['execution_status'] == 'success' and not row['predicted_answer'].strip():
                raise ValueError('Successful result has no answer')
            found[key] = row
    return found


def execute(args):
    import httpx
    from src.t021_revision.response import extract_final
    from src.t034.binding import parse_extraction, select_evidence
    plan, ph = load_plan(args.plan)
    output = args.plan.parent
    selected = [c for c in plan['cases'] if args.split in ('all', c['split']) and (not args.sample_ids or c['sample_id'] in args.sample_ids)]
    if args.sample_ids and set(args.sample_ids) - {c['sample_id'] for c in plan['cases']}:
        raise ValueError('Unknown sample requested')
    existing = collect_results(output, plan, ph)
    journal = rows(output / 'requests.jsonl')
    starts = {r['job_id']: r for r in journal if r['event'] == 'start'}
    ends = {r['job_id']: r for r in journal if r['event'] == 'end'}
    if len(starts) + len(ends) != len(journal) or starts.keys() != ends.keys() or any(r['outcome'] != 'response_received' for r in ends.values()):
        raise RuntimeError('Unsettled/unknown generation outcome; no automatic retry')
    if len(starts) > plan['config']['generation_hard_cap']:
        raise ValueError('Generation hard cap exceeded')
    prior_path = output / 'prior_attempts.json'
    prior_calls = sum(a['physical_generation_requests'] for a in json.loads(prior_path.read_text())['attempts']) if prior_path.exists() else 0
    if args.mode == 'check':
        return dict(cases=len(selected), remaining_finals=sum((c['sample_id'], a) not in existing for c in selected for a in ARMS),
                    completed_finals=len(existing), physical_requests=len(starts), prior_physical_requests=prior_calls, api_allowed=False)
    endpoint = plan['config']['endpoint'].rstrip('/')
    lock = threading.RLock()
    abort = threading.Event()
    cache = {(e['sample_id'], e['request_sha256']): e for e in ends.values()}

    def request(case, stage, payload):
        if abort.is_set():
            raise RuntimeError('Another request failed; no new request issued')
        sid = case['sample_id']
        job = f'{stage}:{sid}'
        body = encoded(payload)
        request_sha = hashlib.sha256(body).hexdigest()
        with lock:
            event = ends.get(job) or cache.get((sid, request_sha))
            if event:
                if event['request_sha256'] != request_sha or read_wire(event['request_wire']) != body:
                    raise ValueError('Durable request payload differs')
                if event.get('outcome') != 'response_received' or event.get('status_code') != 200:
                    abort.set()
                    raise RuntimeError('Prior HTTP response failed; no automatic replay as successful output')
                reused = event['job_id'] != job
                if reused:
                    append(output / 'logical_aliases.jsonl', dict(job_id=job, source_job_id=event['job_id'], request_id=event['request_id'],
                                                                 sample_id=sid, stage=stage, plan_sha256=ph, request_sha256=request_sha))
                try:
                    raw = json.loads(read_wire(event['response_wire']))
                except ValueError:
                    abort.set()
                    raise RuntimeError('Prior response is not valid JSON; inspect before recovery')
                return raw, event, reused
            if (len(starts) >= plan['config']['generation_hard_cap'] or
                    prior_calls + len(starts) >= plan['config'].get('study_generation_hard_cap', plan['config']['generation_hard_cap'])):
                raise RuntimeError('Frozen generation hard cap exhausted')
            art = ART / f"run_v{plan['version']}" / 'wire' / sid
            event = dict(job_id=job, sample_id=sid, stage=stage, split=case['split'], request_id='t034-' + uuid.uuid4().hex,
                         plan_sha256=ph, request_sha256=request_sha, request_wire=wire(art / f'{stage}.request.json.gz', body),
                         endpoint=endpoint, seed=case['seed'], automatic_retries=0, image_count=len(case['images']))
            append(output / 'requests.jsonl', dict(event, event='start', unix=time.time()))
            starts[job] = event
        began = time.monotonic()
        try:
            with httpx.Client(timeout=args.timeout, trust_env=False, follow_redirects=False) as client:
                response = client.post(endpoint + '/chat/completions', content=body, headers={'Content-Type': 'application/json'})
            event.update(outcome='response_received', status_code=response.status_code, seconds=time.monotonic() - began,
                         response_wire=wire(art / f'{stage}.response.json.gz', response.content))
        except BaseException as exc:
            abort.set()
            append(output / 'requests.jsonl', dict(event, event='end', unix=time.time(), outcome='unknown', error_type=type(exc).__name__, seconds=time.monotonic() - began))
            raise RuntimeError('Unknown HTTP outcome; inspect before recovery') from exc
        append(output / 'requests.jsonl', dict(event, event='end', unix=time.time()))
        with lock:
            ends[job] = event
            cache[sid, request_sha] = event
        if response.status_code != 200:
            abort.set()
            raise RuntimeError(f'HTTP {response.status_code}; no automatic retry')
        try:
            raw = json.loads(response.content)
        except ValueError:
            abort.set()
            raise RuntimeError('HTTP response is not valid JSON; inspect before recovery')
        return raw, event, False

    def text(raw):
        choice = (raw.get('choices') or [{}])[0]
        return (choice.get('message') or {}).get('content') or '', choice.get('finish_reason')

    def run_case(case):
        sid = case['sample_id']
        if all((sid, a) in existing for a in ARMS):
            return []
        reader_raw, reader_event, _ = request(case, 'reader', build_request(case, 'reader', plan['config']))
        reader_text, reader_finish = text(reader_raw)
        try:
            if reader_finish != 'stop':
                raise ValueError('Reader did not finish normally')
            extraction = parse_extraction(reader_text, allowed_pages=case['pages_for_qa'])
            reader_status, reader_error = 'valid', None
        except (ValueError, TypeError, KeyError) as exc:
            extraction = dict(operands=[dict(id='uncertain', requirements=[dict(id='scope', type='scope',
                                                                                 value=case['input']['question'])])], candidates=[])
            reader_status, reader_error = 'invalid_common_fallback', str(exc)
        reader_record = dict(sample_id=sid, plan_sha256=ph, extraction=extraction, status=reader_status, error=reader_error,
                             finish_reason=reader_finish, usage=reader_raw.get('usage'), request_id=reader_event['request_id'],
                             request_sha256=reader_event['request_sha256'], raw_text=reader_text)
        save(output / 'readers' / (sid + '.json'), reader_record)
        completed = []
        for arm in sorted(ARMS, key=lambda a: digest(dict(seed=case['seed'], arm=a))):
            if (sid, arm) in existing:
                continue
            selection = select_evidence(extraction, arm=arm)
            raw, event, alias = request(case, arm, build_request(case, 'final', plan['config'], extraction, selection))
            response_text, finish = text(raw)
            final = extract_final(response_text, finish_reason=finish)
            okay = final['status'] == 'success'
            trace = dict(sample_id=sid, arm=arm, input=case['input'], plan_sha256=ph, reader=reader_record,
                         selection=selection, raw_response=raw, final_extraction=final, request=event,
                         images=case['images'], pages_for_qa=case['pages_for_qa'])
            trace_path = ART / f"run_v{plan['version']}" / 'traces' / arm / (sid + '.json')
            save(trace_path, trace)
            result = dict(sample_id=sid, arm=arm, split=case['split'], input=case['input'], dataset_index=case['dataset_index'],
                          plan_sha256=ph, pages_for_qa=case['pages_for_qa'], predicted_answer=final['answer'] if okay else '',
                          execution_status='success' if okay else 'failed', final_extraction=final, final_finish_reason=finish,
                          final_truncated=finish == 'length', usage=raw.get('usage'), reader_usage=reader_raw.get('usage'),
                          reader_status=reader_status, reader_request_id=reader_event['request_id'], reader_sha256=digest(reader_record),
                          selection_sha256=digest(selection), request_id=event['request_id'], request_sha256=event['request_sha256'],
                          request_wire=event['request_wire'], physical_request=not alias, source_job_id=event['job_id'],
                          elapsed_seconds=event['seconds'], visual_tokens=case['visual_tokens'], seed=case['seed'],
                          trace_path=str(trace_path), trace_sha256=sha(trace_path))
            append(output / 'arms' / arm / 'results.jsonl', result)
            completed.append(dict(sample_id=sid, arm=arm, status=result['execution_status'], reader_status=reader_status, seconds=event['seconds']))
        return completed

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_case, c) for c in selected]):
            for result in future.result():
                print(json.dumps(result), flush=True)
    found = collect_results(output, plan, ph)
    if len(found) == len(plan['cases']) * len(ARMS):
        save(output / 'generation_complete.json', dict(plan_sha256=ph, results=len(found), physical_requests=len(starts), unix=time.time()))
    return dict(completed=True, results=len(found), physical_requests=len(starts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--split', choices=('dev', 'confirm', 'all'), default='dev')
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
