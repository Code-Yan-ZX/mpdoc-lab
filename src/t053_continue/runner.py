"""Continue the original complete T053 cohort without changing scientific inputs.

Differences from the frozen reader are confined to control and provenance: an
explicit reviewed continuation replaces the failed smoke admission gate, the new
service is bound honestly, and old append-only journal bytes remain protected.
Payload construction, received-response replay, answer parsing and result
materialization are the original frozen functions. There are no model retries.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import time
import uuid

from src.t053 import runner as original
from src.t053.common import ART, OUT, append, digest, rows, save, sha, wire

COUT = OUT / 'continuation'
CART = ART / 'continuation'
UnsettledRequest = original.UnsettledRequest


def _read(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_prefixes(receipt):
    """Protect old bytes while permitting strictly appended journal/results."""
    specs = receipt['protected_prefixes']
    required = [OUT / 'plan.json', OUT / 'smoke_gate.json',
                OUT / 'workflow_started.json', OUT / 'supervisor_stopped.json',
                ART / 'server_released.json', OUT / 'generation_requests.jsonl']
    required += [OUT / 'arms' / arm / 'results.jsonl' for arm in ('fixed10', 'visar10')]
    _require(all(str(path) in specs for path in required), 'Missing original-byte protection')
    immutable = {str(path) for path in required if path.name != 'results.jsonl'
                 and path.name != 'generation_requests.jsonl'}
    for filename, spec in specs.items():
        path = Path(filename)
        _require(path.is_absolute(), 'Protected path must be absolute')
        size = spec['bytes']
        _require(type(size) is int and size > 0, 'Invalid original prefix length')
        with path.open('rb') as stream:
            prefix = stream.read(size)
            extra = stream.read(1)
        _require(len(prefix) == size and hashlib.sha256(prefix).hexdigest() == spec['sha256'],
                 'Protected original bytes changed: ' + filename)
        _require(filename not in immutable or not extra, 'Immutable original file was extended: ' + filename)
    ledger_path = OUT / 'generation_requests.jsonl'
    with ledger_path.open('rb') as stream:
        prefix = stream.read(specs[str(ledger_path)]['bytes'])
    _require(prefix.endswith(b'\n'), 'Original physical journal prefix is incomplete')
    prior = [json.loads(line) for line in prefix.splitlines() if line.strip()]
    return {row['request_id'] for row in prior if row['event'] == 'start'}


def _static_service(receipt, plan):
    """Compare deployment and weight evidence; never load or rehash weights."""
    ready_path = Path(receipt['service_ready_path'])
    _require(ready_path == CART / 'server_ready.json', 'Unexpected continuation ready path')
    identity = receipt['service_identity']
    _require(sha(ready_path) == identity['service_ready_sha256'], 'New ready SHA differs')
    ready = _read(ready_path)
    old_ready_path = ART / 'server_ready.json'
    _require(sha(old_ready_path) == plan['service_identity']['service_ready_sha256'],
             'Original service evidence changed')
    old_ready = _read(old_ready_path)
    _require(ready['pid'] == identity['pid'] and
             ready['proc_start_ticks'] == identity['proc_start_ticks'], 'New ready process differs')
    _require(ready['command'] == old_ready['command'], 'Scientific deployment command changed')
    for key in ('port', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens',
                'memory', 'reserve_mib'):
        _require(ready['config'][key] == old_ready['config'][key], 'Deployment setting changed: ' + key)
    _require(ready['deadline_unix'] == plan['deadline_unix'] and
             ready['config']['deadline_unix'] == plan['deadline_unix'], 'Service deadline changed')
    _require(ready.get('health_status') == 200 and ready.get('quantization') is None and
             ready.get('gpu_memory_utilization') == .47, 'New service health/precision differs')
    old_verification_path = ART / 'model_verification.json'
    new_verification_path = CART / 'model_verification.json'
    _require(sha(old_verification_path) == old_ready['model_verification_sha256'] and
             sha(new_verification_path) == ready['model_verification_sha256'],
             'Model-verification evidence changed')
    old_weights, new_weights = _read(old_verification_path), _read(new_verification_path)
    _require(old_weights['status'] == new_weights['status'] == 'PASS' and
             len(old_weights['checks']) == len(new_weights['checks']) == 17 and
             old_weights['checks'] == new_weights['checks'] and
             old_weights['manifest'] == new_weights['manifest'] and
             old_weights['manifest_sha256'] == new_weights['manifest_sha256'] == sha(new_weights['manifest']),
             'Canonical seventeen-file model manifest differs')


def load_continuation(plan, ph):
    """Validate the independent source review and exact live-binding receipts.

    The caller must first use original.load_plan(). The prelaunch review covers
    the full new source manifest; the controller's mechanical runtime check is
    labelled separately and cannot impersonate a human review of a live PID.
    """
    path = COUT / 'continuation.json'
    receipt, ch = _read(path), sha(path)
    gate_path = OUT / 'smoke_gate.json'
    gate = _read(gate_path)
    _require(receipt['parent_plan_sha256'] == ph and gate['plan_sha256'] == ph and
             receipt['parent_smoke_gate_sha256'] == sha(gate_path) and gate['passed'] is False,
             'Original scientific plan or failed gate identity differs')
    for source_key, target_key in [('scientific_deadline_unix', 'deadline_unix'),
                                   ('max_generation_requests', 'max_generation_requests'),
                                   ('max_judge_requests', 'max_judge_requests')]:
        _require(receipt[source_key] == plan[target_key], 'Continuation resets original ' + target_key)
    _require(receipt['allow_known_navigation_only'] is True and
             receipt['reuse_all_prior_results'] is True and receipt['original_gate_passed'] is False,
             'Known failures and failed gate must be retained')
    manifest = receipt['manifest']
    _require(str(Path(__file__).resolve()) in manifest, 'Continuation runner is not frozen')
    for filename, expected in manifest.items():
        _require(Path(filename).is_absolute() and sha(filename) == expected,
                 'Continuation source changed: ' + filename)
    smoke_path = COUT / 'smoke_review.json'
    smoke = _read(smoke_path)
    _require(sha(smoke_path) == receipt['smoke_review_sha256'] and
             smoke.get('technical_wire_integrity_passed') is True and
             smoke.get('original_smoke_gate_passed') is False and
             smoke.get('original_plan_sha256') == ph and
             smoke.get('original_gate_sha256') == sha(gate_path) and
             smoke.get('unknown_generation_outcomes') == 0 and
             smoke.get('model_calls_by_reviewer') == 0 and
             smoke.get('standing_judge_calls_by_reviewer') == 0,
             'Independent settled-smoke review does not match')
    review_path = Path(receipt['prelaunch_cpu_review_path'])
    _require(review_path == COUT / 'prelaunch_cpu_review.json', 'Unexpected independent review path')
    review = _read(review_path)
    _require(sha(review_path) == receipt['prelaunch_cpu_review_sha256'] and
             review.get('passed') is True and review.get('approved_dynamic_service_binding') is True and
             review.get('parent_plan_sha256') == ph and
             review.get('parent_smoke_gate_sha256') == sha(gate_path) and
             review.get('smoke_review_sha256') == receipt['smoke_review_sha256'] and
             review.get('source_sha256') == manifest,
             'Independent prelaunch review does not match frozen continuation sources')
    binding_path = COUT / 'plan.json'
    binding, bh = _read(binding_path), sha(binding_path)
    _require(receipt['service_binding_plan_sha256'] == bh and
             binding['parent_plan_sha256'] == ph and binding['deadline_unix'] == plan['deadline_unix'] and
             binding['service_identity'] == receipt['service_identity'], 'Deployment binding differs')
    check_path = Path(receipt['runtime_binding_check_path'])
    _require(check_path == COUT / 'runtime_binding_check.json', 'Unexpected runtime check path')
    check = _read(check_path)
    _require(sha(check_path) == receipt['runtime_binding_check_sha256'] and check.get('passed') is True and
             check.get('parent_plan_sha256') == ph and check.get('service_binding_plan_sha256') == bh and
             check.get('prelaunch_cpu_review_sha256') == receipt['prelaunch_cpu_review_sha256'] and
             check.get('service_ready_path') == receipt['service_ready_path'] and
             check.get('service_ready_sha256') == receipt['service_identity']['service_ready_sha256'] and
             check.get('service_identity') == receipt['service_identity'] and
             check.get('source_sha256') == manifest, 'Mechanical live-binding evidence differs')
    original_ids = verify_prefixes(receipt)
    _static_service(receipt, plan)
    return dict(receipt=receipt, continuation_sha256=ch, deployment_plan_sha256=bh,
                original_request_ids=original_ids)


def verify_service(context):
    """Recheck the new immutable receipt and live PID/start/socket per dispatch."""
    from src.t053.runtime import listener_owned, process_start_ticks
    receipt = context['receipt']
    identity = receipt['service_identity']
    try:
        if (sha(COUT / 'continuation.json') != context['continuation_sha256'] or
                sha(COUT / 'plan.json') != context['deployment_plan_sha256'] or
                sha(receipt['service_ready_path']) != identity['service_ready_sha256'] or
                process_start_ticks(identity['pid']) != identity['proc_start_ticks'] or
                not listener_owned(identity['pid'], 8053)):
            raise UnsettledRequest('Continuation service or receipt identity changed')
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise UnsettledRequest('Continuation service is no longer verifiably owned') from exc


def _events(context, ph):
    starts, ends = original.physical_events(ph)
    receipt = context['receipt']
    for request_id, start in starts.items():
        end = ends[request_id]
        if request_id in context['original_request_ids']:
            _require('continuation_sha256' not in start and 'continuation_sha256' not in end,
                     'Original event was relabelled as continuation')
            continue
        for event in (start, end):
            _require(event.get('continuation_sha256') == context['continuation_sha256'] and
                     event.get('deployment_plan_sha256') == context['deployment_plan_sha256'] and
                     event.get('service_identity') == receipt['service_identity'],
                     'New event has foreign continuation/service provenance')
    return starts, ends


def _restore_results(plan, ph, cases, rankings, ends):
    """Replay the frozen parser against actual received wire, including failures."""
    from src.t021_revision.response import extract_final
    case_index = {case['sample_id']: case for case in cases}
    _require(len(case_index) == len(cases) == plan['n'] and
             set(case_index) == set(rankings), 'Full cohort identities differ')
    done = {}
    for arm in plan['arms']:
        for row in rows(OUT / 'arms' / arm / 'results.jsonl'):
            key = row['sample_id'], arm
            _require(key not in done and row['plan_sha256'] == ph, 'Duplicate or changed result')
            case, event = case_index.get(row['sample_id']), ends.get(row['request_id'])
            _require(case is not None and event is not None and row['input'] == case['input'] and
                     row['pdf_sha256'] == case['pdf_sha256'] and row['seed'] == case['seed'] and
                     row['response'] == event['response'] and row['payload_sha256'] == event['payload_sha256'] and
                     event['sample_id'] == row['sample_id'] and
                     row['pages_for_qa'] == sorted(rankings[row['sample_id']]['arms'][arm]['pages']) and
                     row['pages_for_qa'] == event['pages'] and row['image_sha256'] == event['image_sha256'],
                     'Existing result no longer matches source and physical request')
            with gzip.open(event['response']['path'], 'rt') as stream:
                raw = json.load(stream)
            choice = raw.get('choices', [{}])[0] if raw.get('choices') else {}
            text = choice.get('message', {}).get('content') or ''
            final = extract_final(text, finish_reason=choice.get('finish_reason'))
            valid = event['status_code'] == 200 and len(raw.get('choices', [])) == 1 and final['status'] == 'success'
            _require(row.get('arm') == arm and row.get('outcome_known') is True and
                     row['execution_status'] == ('success' if valid else 'failed') and
                     row['predicted_answer'] == (final['answer'] if valid else '') and
                     row['raw_final_response'] == text and row['final_extraction'] == final,
                     'Saved final answer differs from actual response extraction')
            done[key] = row
    return done


async def run():
    import httpx
    plan, ph = original.load_plan()  # All original frozen scientific resources first.
    context = load_continuation(plan, ph)
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('Original scientific deadline passed')
    starts, ends = _events(context, ph)
    cases = rows(plan['public_cases_path'])  # Never open the private truth file.
    ranking_rows = rows(plan['retrieval_path'])
    rankings = {row['sample_id']: row for row in ranking_rows}
    _require(len(rankings) == len(ranking_rows), 'Duplicate retrieval identity')
    done = _restore_results(plan, ph, cases, rankings, ends)
    chosen = sorted(cases, key=lambda case: digest([20261105, case['sample_id']]))
    # The controller owns deployment workflow_started; the original is immutable.
    save(COUT / 'reader_started.json', dict(plan_sha256=ph, parent_plan_sha256=ph,
         deployment_plan_sha256=context['deployment_plan_sha256'],
         continuation_sha256=context['continuation_sha256'], unix=time.time(),
         service_identity=context['receipt']['service_identity'], mode='explicit_full_continuation'))
    semaphore = asyncio.Semaphore(2)
    budget_lock, render_lock = asyncio.Lock(), asyncio.Lock()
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
                    async with render_lock:
                        payload, info = await asyncio.to_thread(original.payload_for, case,
                                                               rankings[case['sample_id']], arm, plan)
                    if stopping.is_set():
                        return
                    fingerprint = digest(payload)
                    matching = [end for end in ends.values() if end['sample_id'] == case['sample_id']
                                and end['payload_sha256'] == fingerprint]
                    if matching:
                        _require(len(matching) == 1, 'Multiple received responses for frozen payload')
                        end = matching[0]
                        done[key] = original.materialize(case, arm, plan, ph, info, fingerprint, end,
                                                        reused_from=end['arm'] if end['arm'] != arm else None)
                        continue
                    if time.time() >= plan['deadline_unix']:
                        raise RuntimeError('Original global deadline reached; remaining cases unrun')
                    request_id = uuid.uuid4().hex
                    location = ART / 'wire' / arm / case['sample_id'] / request_id
                    request = await asyncio.to_thread(wire, location.with_suffix('.request.json.gz'), payload)
                    start = dict(event='start', request_id=request_id, sample_id=case['sample_id'],
                                 arm=arm, plan_sha256=ph, payload_sha256=fingerprint, request=request,
                                 pages=info['pages'], image_sha256=info['image_sha256'], seed=case['seed'],
                                 continuation_sha256=context['continuation_sha256'],
                                 deployment_plan_sha256=context['deployment_plan_sha256'],
                                 service_identity=context['receipt']['service_identity'], unix=time.time())
                    async with budget_lock:
                        if stopping.is_set():
                            return
                        if physical_count >= plan['max_generation_requests']:
                            raise RuntimeError('Original cumulative generation physical-call cap reached')
                        await asyncio.to_thread(verify_service, context)
                        # Another worker may fail while the identity check yields.
                        if stopping.is_set():
                            return
                        if time.time() >= plan['deadline_unix']:
                            raise RuntimeError('Original deadline reached before physical dispatch')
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
                        stopping.set()
                        append(OUT / 'generation_requests.jsonl', dict(start, event='end', outcome='unknown',
                               unix=time.time(), seconds=time.monotonic()-began,
                               error_type=type(exc).__name__, usage=None))
                        raise UnsettledRequest('Unknown generation outcome; no automatic retry') from exc
                    end = dict(start, event='end', outcome='received', response=spec,
                               status_code=response.status_code, usage=body.get('usage'),
                               unix=time.time(), seconds=time.monotonic()-began)
                    append(OUT / 'generation_requests.jsonl', end)
                    if response.status_code >= 500:
                        stopping.set()
                        raise UnsettledRequest('Shared service failure; stop new requests')
                    ends[request_id] = end
                    result = original.materialize(case, arm, plan, ph, info, fingerprint, end)
                    done[key] = result
                    print(json.dumps(dict(sample_id=case['sample_id'], arm=arm, status=result['execution_status'],
                         pages=len(info['pages']), physical_requests=physical_count)), flush=True)
        queue = asyncio.Queue()
        for case in chosen:
            queue.put_nowait(case)
        async def worker():
            try:
                while not stopping.is_set() and not queue.empty():
                    await work(queue.get_nowait())
            except BaseException:
                stopping.set()
                raise
        tasks = [asyncio.create_task(worker()) for _ in range(2)]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        # All already-issued requests have settled before the client is closed.
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
    _require(len(done) == plan['n'] * len(plan['arms']), 'Incomplete full-cohort result set')
    verify_prefixes(context['receipt'])
    terminal = dict(plan_sha256=ph, parent_plan_sha256=ph, unix=time.time(),
                    continuation_sha256=context['continuation_sha256'],
                    deployment_plan_sha256=context['deployment_plan_sha256'],
                    logical_results=len(done), physical_requests=physical_count, status='complete',
                    original_smoke_gate_passed=False)
    save(OUT / 'generation_finished.json', terminal)
    save(COUT / 'generation_terminal.json', terminal)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            asyncio.run(run())
        except BaseException as exc:
            save(COUT / 'generation_terminal.json', dict(status='stopped', unix=time.time(),
                 error_type=type(exc).__name__, error=str(exc)))
            raise


if __name__ == '__main__':
    main()
