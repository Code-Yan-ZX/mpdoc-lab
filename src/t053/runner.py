"""Fixed full-cohort reader; public inputs only, persistent physical-call ledger."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import fcntl
import gzip
import json
from pathlib import Path
import time
import uuid

from src.t053.common import ART, OUT, ROOT, append, digest, encoded, rows, save, sha, wire


class UnsettledRequest(RuntimeError):
    pass


def load_plan():
    path = OUT / 'plan.json'
    plan = json.loads(path.read_text())
    ph = sha(path)
    for filename, expected in plan['manifest'].items():
        if sha(filename) != expected:
            raise ValueError('Frozen source or resource differs: ' + filename)
    return plan, ph


def freeze(deadline_unix):
    if (OUT / 'plan.json').exists():
        raise ValueError('Existing frozen plan is immutable')
    if not time.time() + 600 < deadline_unix <= time.time() + 48 * 3600:
        raise ValueError('Need a finite deadline within 48 hours')
    selection = json.loads((OUT / 'selection.json').read_text())
    public = rows(ART / 'public_cases.jsonl')
    rankings = rows(OUT / 'retrieval.jsonl')
    by_id = {row['sample_id']: row for row in rankings}
    if len(by_id) != 1091 or len(rankings) != 1091:
        raise ValueError('Retrieval must contain all 1091 identities exactly once')
    for case in public:
        ranking = by_id[case['sample_id']]
        inp = case['input']
        if ranking['doc_id'] != inp['doc_id'] or ranking['question'] != inp['question']:
            raise ValueError('Retrieval identity mismatch')
        for arm in ('fixed10', 'visar10'):
            pages = ranking['arms'][arm]['pages']
            if not 1 <= len(pages) <= min(10, case['total_pages']):
                raise ValueError('Invalid retrieval page budget')
            if len(set(pages)) != len(pages) or any(type(p) is not int or not 1 <= p <= case['total_pages'] for p in pages):
                raise ValueError('Invalid physical page identity')
    sources = list((ROOT / 'src/t053').rglob('*.py')) + list((ROOT / 'scripts').glob('t053*.py'))
    sources += [ROOT / 'src/t029/bridge.py', ROOT / 'src/t021_revision/response.py',
                ROOT / 'prompts/doc_qa_prompt.txt', ROOT / 'evaluation/evaluate_responses.py',
                ROOT / 'research/protocols/T053_visar_full.md', OUT / 'retrieval.jsonl',
                ART / 'public_cases.jsonl', OUT / 'selection.json']
    # A service identity fixes deployment and weights before the first scientific request.
    ready_path = ART / 'server_ready.json'
    ready = json.loads(ready_path.read_text())
    service_identity = dict(pid=ready['pid'], proc_start_ticks=ready['proc_start_ticks'],
                            service_ready_sha256=sha(ready_path))
    plan = dict(experiment='T053', created_unix=time.time(), deadline_unix=deadline_unix,
                arms=['fixed10', 'visar10'], n=1091, endpoint='http://127.0.0.1:8053/v1',
                cases_path=str(ART / 'cases.jsonl'), public_cases_path=str(ART / 'public_cases.jsonl'),
                retrieval_path=str(OUT / 'retrieval.jsonl'), smoke_ids=selection['smoke_ids'],
                max_generation_requests=2400, max_judge_requests=3000,
                limits=dict(judge_http=3000),
                model='Qwen3.5-9B', model_alias='docmemo-model', max_tokens=16384,
                service_identity=service_identity,
                generation=dict(temperature=.1, top_p=.001, repetition_penalty=1.05,
                                chat_template_kwargs=dict(enable_thinking=False), stream=False, n=1),
                reader=dict(bridge_arm='c0n0o0q0', dpi=150, overview='', page_order='physical_ascending'),
                judge=dict(model='gpt-6-luna', max_tokens=512, temperature=0, add_notanswerable=True),
                manifest={str(path): sha(path) for path in sorted(set(sources))},
                private_manifest={str(ART / 'cases.jsonl'): sha(ART / 'cases.jsonl')},
                resource_manifest=selection['resources'],
                reuse='same_sample_seed_complete_payload_and_received_response_only_including_failures',
                independent_confirmation=False)
    save(OUT / 'plan.json', plan)
    print(json.dumps(dict(status='frozen', plan_sha256=sha(OUT / 'plan.json'), n=1091,
                          deadline_unix=deadline_unix, source_count=len(sources))))


def payload_for(case, ranking, arm, plan):
    from src.t029.bridge import build_qa
    if sha(case['pdf_path']) != case['pdf_sha256']:
        raise ValueError('PDF changed')
    text_path = Path(case['text_path'])
    actual = sha(text_path) if text_path.exists() else None
    if actual != case['text_sha256']:
        raise ValueError('PDF text cache changed')
    pages = sorted(ranking['arms'][arm]['pages'])
    qa = build_qa(case['input'], pages, '', 'c0n0o0q0', {})
    if qa['pages'] != pages or len(qa['image_sha256']) != len(pages):
        raise ValueError('Reader page/image alignment differs')
    payload = dict(model=plan['model_alias'], messages=[dict(role='user', content=qa['content'])],
                   seed=case['seed'], max_tokens=plan['max_tokens'], **plan['generation'])
    info = {key: qa[key] for key in ('pages', 'image_sha256', 'pixel_signatures', 'text_source', 'image_pipeline')}
    info['text_lengths'] = list(map(len, qa['texts']))
    return payload, info


def physical_events(expected_ph=None):
    records = rows(OUT / 'generation_requests.jsonl')
    starts = {row['request_id']: row for row in records if row['event'] == 'start'}
    ends = {row['request_id']: row for row in records if row['event'] == 'end'}
    if starts.keys() != ends.keys() or any(row.get('outcome') == 'unknown' or
                                          row.get('status_code', 0) >= 500 for row in ends.values()):
        raise UnsettledRequest('Unsettled physical request; preserve and inspect before resume')
    if len(starts) != sum(row['event'] == 'start' for row in records):
        raise ValueError('Repeated physical request IDs')
    if len(ends) != sum(row['event'] == 'end' for row in records):
        raise ValueError('Repeated physical response IDs')
    for request_id, start in starts.items():
        end = ends[request_id]
        if any(start[key] != end[key] for key in ('request_id', 'sample_id', 'arm', 'plan_sha256',
                                                 'payload_sha256', 'request', 'seed', 'pages', 'image_sha256')):
            raise ValueError('Physical request/response identity differs')
        if expected_ph is not None and start['plan_sha256'] != expected_ph:
            raise ValueError('Foreign request plan')
        for spec in (start['request'], end['response']):
            if sha(spec['path']) != spec['sha256']:
                raise ValueError('Frozen physical wire changed')
            with gzip.open(spec['path'], 'rt') as stream:
                value = json.load(stream)
            if digest(value) != spec['decoded_sha256']:
                raise ValueError('Decoded wire differs')
        with gzip.open(start['request']['path'], 'rt') as stream:
            if digest(json.load(stream)) != start['payload_sha256']:
                raise ValueError('Payload fingerprint differs from actual request')
    return starts, ends


def materialize(case, arm, plan, ph, info, fingerprint, end, *, reused_from=None):
    from src.t021_revision.response import extract_final
    with gzip.open(end['response']['path'], 'rt') as stream:
        raw = json.load(stream)
    if sha(end['response']['path']) != end['response']['sha256']:
        raise ValueError('Raw response changed')
    choice = raw.get('choices', [{}])[0] if raw.get('choices') else {}
    text = choice.get('message', {}).get('content') or ''
    finish = choice.get('finish_reason')
    final = extract_final(text, finish_reason=finish)
    valid = end['status_code'] == 200 and len(raw.get('choices', [])) == 1 and final['status'] == 'success'
    usage = raw.get('usage')
    result = dict(sample_id=case['sample_id'], arm=arm, split='formal', input=deepcopy(case['input']),
                  pdf_sha256=case['pdf_sha256'], plan_sha256=ph, seed=case['seed'],
                  predicted_answer=final['answer'] if valid else '',
                  execution_status='success' if valid else 'failed', outcome_known=True,
                  final_extraction=final, raw_final_response=text, final_finish_reason=finish,
                  pages_for_qa=info['pages'], image_sha256=info['image_sha256'], reader=info,
                  payload_sha256=fingerprint, request_id=end['request_id'], response=end['response'],
                  status_code=end['status_code'], usage=usage, unknown_usage=not isinstance(usage, dict),
                  logical_calls=1, new_physical_calls=0 if reused_from else 1,
                  image_exposures=len(info['pages']), model_http_seconds=end['seconds'],
                  same_payload_reuse_from=reused_from, unix=time.time())
    append(OUT / 'arms' / arm / 'results.jsonl', result)
    return result


def verify_service(plan):
    from src.t053.runtime import listener_owned
    identity = plan['service_identity']
    ready_path = ART / 'server_ready.json'
    if sha(ready_path) != identity['service_ready_sha256']:
        raise UnsettledRequest('Model-service readiness identity changed')
    pid = identity['pid']
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text()
        start_ticks = int(stat.rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError) as exc:
        raise UnsettledRequest('Frozen model service is no longer alive') from exc
    if start_ticks != identity['proc_start_ticks'] or not listener_owned(pid, 8053):
        raise UnsettledRequest('Frozen process no longer owns the model endpoint')


async def run(mode):
    import httpx
    plan, ph = load_plan()
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('Frozen deadline passed')
    starts, ends = physical_events(ph)
    cases = rows(plan['public_cases_path'])  # Deliberately do not open private cases or answers.
    case_index = {case['sample_id']: case for case in cases}
    rankings = {row['sample_id']: row for row in rows(plan['retrieval_path'])}
    done = {}
    for arm in plan['arms']:
        for row in rows(OUT / 'arms' / arm / 'results.jsonl'):
            key = row['sample_id'], arm
            if key in done or row['plan_sha256'] != ph:
                raise ValueError('Duplicate or changed result')
            case = case_index.get(row['sample_id'])
            event = ends.get(row['request_id'])
            if (case is None or event is None or row['input'] != case['input'] or
                    row['pdf_sha256'] != case['pdf_sha256'] or row['seed'] != case['seed'] or
                    row['response'] != event['response'] or row['payload_sha256'] != event['payload_sha256'] or
                    event['sample_id'] != row['sample_id'] or
                    row['pages_for_qa'] != sorted(rankings[row['sample_id']]['arms'][arm]['pages']) or
                    row['pages_for_qa'] != event['pages'] or row['image_sha256'] != event['image_sha256']):
                raise ValueError('Existing result no longer matches source and physical request')
            from src.t021_revision.response import extract_final
            with gzip.open(event['response']['path'], 'rt') as stream:
                raw = json.load(stream)
            choice = raw.get('choices', [{}])[0] if raw.get('choices') else {}
            text = choice.get('message', {}).get('content') or ''
            final = extract_final(text, finish_reason=choice.get('finish_reason'))
            valid = event['status_code'] == 200 and len(raw.get('choices', [])) == 1 and final['status'] == 'success'
            if (row.get('arm') != arm or row.get('outcome_known') is not True or
                    row['execution_status'] != ('success' if valid else 'failed') or
                    row['predicted_answer'] != (final['answer'] if valid else '') or
                    row['raw_final_response'] != text or row['final_extraction'] != final):
                raise ValueError('Saved final answer differs from actual response extraction')
            done[key] = row
    if mode == 'smoke':
        chosen = [case for case in cases if case['sample_id'] in plan['smoke_ids']]
    else:
        gate = json.loads((OUT / 'smoke_gate.json').read_text())
        if gate['plan_sha256'] != ph or not gate['passed']:
            raise ValueError('Complete technical smoke before full cohort')
        chosen = sorted(cases, key=lambda case: digest([20261105, case['sample_id']]))
    save(OUT / 'workflow_started.json', dict(plan_sha256=ph, unix=time.time(),
         service_identity=plan['service_identity'], mode=mode))
    semaphore = asyncio.Semaphore(2)
    budget_lock = asyncio.Lock()
    render_lock = asyncio.Lock()
    stopping = asyncio.Event()
    physical_count = len(starts)

    async with httpx.AsyncClient(timeout=httpx.Timeout(1800, connect=30), trust_env=False) as client:
        async def work(case):
            nonlocal physical_count
            async with semaphore:
                for arm in plan['arms']:
                    if stopping.is_set():
                        return
                    key = case['sample_id'], arm
                    if key in done:
                        continue
                    # PyMuPDF calls are serialized while HTTP remains concurrent.
                    async with render_lock:
                        payload, info = await asyncio.to_thread(payload_for, case, rankings[case['sample_id']], arm, plan)
                    fingerprint = digest(payload)
                    # Replay a received response after a crash before result materialization.
                    matching = [end for end in ends.values() if end['sample_id'] == case['sample_id']
                                and end['payload_sha256'] == fingerprint]
                    if matching:
                        if len(matching) != 1:
                            raise ValueError('Multiple received responses for a frozen payload')
                        end = matching[0]
                        result = materialize(case, arm, plan, ph, info, fingerprint, end,
                                             reused_from=end['arm'] if end['arm'] != arm else None)
                        done[key] = result
                        continue
                    if time.time() >= plan['deadline_unix']:
                        raise RuntimeError('Global deadline reached; remaining cases unrun')
                    request_id = uuid.uuid4().hex
                    location = ART / 'wire' / arm / case['sample_id'] / request_id
                    request = await asyncio.to_thread(wire, location.with_suffix('.request.json.gz'), payload)
                    start = dict(event='start', request_id=request_id, sample_id=case['sample_id'],
                                 arm=arm, plan_sha256=ph, payload_sha256=fingerprint, request=request,
                                 pages=info['pages'], image_sha256=info['image_sha256'],
                                 seed=case['seed'], unix=time.time())
                    async with budget_lock:
                        if stopping.is_set():
                            return
                        if physical_count >= plan['max_generation_requests']:
                            raise RuntimeError('Generation physical-call cap reached')
                        await asyncio.to_thread(verify_service, plan)
                        physical_count += 1
                        append(OUT / 'generation_requests.jsonl', start)
                    began = time.monotonic()
                    try:
                        response = await client.post(plan['endpoint'] + '/chat/completions', json=payload)
                        try:
                            body = response.json()
                        except ValueError:
                            body = dict(non_json_body=response.text)
                        spec = await asyncio.to_thread(wire, location.with_suffix('.response.json.gz'), body)
                    except Exception as exc:
                        append(OUT / 'generation_requests.jsonl', dict(start, event='end', outcome='unknown',
                               unix=time.time(), seconds=time.monotonic()-began,
                               error_type=type(exc).__name__, usage=None))
                        raise UnsettledRequest('Unknown generation outcome; no automatic retry') from exc
                    end = dict(start, event='end', outcome='received', response=spec,
                               status_code=response.status_code, usage=body.get('usage'),
                               unix=time.time(), seconds=time.monotonic()-began)
                    append(OUT / 'generation_requests.jsonl', end)
                    if response.status_code >= 500:
                        raise UnsettledRequest('Shared service failure; stop new requests')
                    ends[request_id] = end
                    result = materialize(case, arm, plan, ph, info, fingerprint, end)
                    done[key] = result
                    print(json.dumps(dict(sample_id=case['sample_id'], arm=arm, status=result['execution_status'],
                         pages=len(info['pages']), physical_requests=physical_count)), flush=True)
        # A bounded queue prevents failure in one worker from dispatching the full cohort.
        queue = asyncio.Queue()
        for case in chosen:
            queue.put_nowait(case)
        async def worker():
            try:
                while not stopping.is_set() and not queue.empty():
                    case = queue.get_nowait()
                    await work(case)
            except BaseException:
                stopping.set()
                raise
        tasks = [asyncio.create_task(worker()) for _ in range(2)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # Settle already dispatched calls before closing their client. No new case is queued.
            for task in tasks:
                if not task.done():
                    await task
            raise
    if mode == 'smoke':
        records = [done[(sid, arm)] for sid in plan['smoke_ids'] for arm in plan['arms']]
        count = Counter(row['arm'] for row in records if row['execution_status'] == 'success')
        passed = all(count[arm] >= 5 for arm in plan['arms']) and all(row['status_code'] == 200 for row in records)
        save(OUT / 'smoke_gate.json', dict(plan_sha256=ph, passed=passed, n=len(records),
             successes=dict(count), standing_scores_not_consulted=True, unix=time.time()))
        if not passed:
            raise RuntimeError('Technical smoke failed; retain all results and inspect')
    else:
        if len(done) != plan['n'] * len(plan['arms']):
            raise RuntimeError('Incomplete full-cohort result set')
        save(OUT / 'generation_finished.json', dict(plan_sha256=ph, unix=time.time(),
             logical_results=len(done), physical_requests=physical_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'smoke', 'run'])
    parser.add_argument('--deadline-unix', type=float)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'freeze':
            freeze(args.deadline_unix)
        else:
            asyncio.run(run(args.action))


if __name__ == '__main__':
    main()
