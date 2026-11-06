"""Fixed reader restarted after user shutdown; scientific functions stay frozen.

The async driver is a readable copy of the reviewed continuation driver with
explicit restart admission, new service metadata and two exact replacements.
Payload construction, parsing and materialization are the original functions.
"""
from __future__ import annotations
import argparse
import asyncio
import fcntl
import json
import time
import uuid
from src.t053 import runner as original
from src.t053_continue import runner as previous
from src.t053.common import ART, OUT, append, digest, rows, save, wire
from .state import (CONTROL, load_recovery, physical_events, replacement_for,
                    require as _require, verify_prefixes, verify_service)
UnsettledRequest = original.UnsettledRequest

async def run():
    import httpx
    plan, ph = original.load_plan()  # All original frozen scientific resources first.
    context = load_recovery(plan, ph)
    if time.time() >= plan['deadline_unix']:
        raise RuntimeError('Original scientific deadline passed')
    starts, ends = physical_events(ph, require_replacements=False)
    cases = rows(plan['public_cases_path'])  # Never open the private truth file.
    ranking_rows = rows(plan['retrieval_path'])
    rankings = {row['sample_id']: row for row in ranking_rows}
    _require(len(rankings) == len(ranking_rows), 'Duplicate retrieval identity')
    done = previous._restore_results(plan, ph, cases, rankings, ends)
    pending = {row['sample_id'] for row in context['receipt']['old_unknown_starts'].values()}
    chosen = sorted(cases, key=lambda case: (case['sample_id'] not in pending, digest([20261105, case['sample_id']])))
    # The controller owns deployment workflow_started; the original is immutable.
    save(CONTROL / 'reader_started.json', dict(plan_sha256=ph, parent_plan_sha256=ph,
         deployment_plan_sha256=context['deployment_plan_sha256'],
         recovery_sha256=context['recovery_sha256'], unix=time.time(),
         service_identity=context['receipt']['service_identity'], mode='user_authorized_restart'))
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
                    replaced = replacement_for(context, case, arm, fingerprint, info)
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
                                 recovery_sha256=context['recovery_sha256'],
                                 deployment_plan_sha256=context['deployment_plan_sha256'],
                                 service_identity=context['receipt']['service_identity'],
                                 replaces_unknown_request_id=replaced, unix=time.time())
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
                        if replaced is not None:
                            _require(not any(r.get('replaces_unknown_request_id') == replaced for r in starts.values()),
                                     'Registered replacement has already been issued')
                        append(OUT / 'generation_requests.jsonl', start)
                        starts[request_id] = start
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
    physical_events(ph, require_replacements=True)
    terminal = dict(plan_sha256=ph, parent_plan_sha256=ph, unix=time.time(),
                    recovery_sha256=context['recovery_sha256'],
                    deployment_plan_sha256=context['deployment_plan_sha256'],
                    logical_results=len(done), physical_requests=physical_count, status='complete',
                    original_smoke_gate_passed=False)
    save(OUT / 'generation_finished.json', terminal)
    save(CONTROL / 'generation_terminal.json', terminal)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with (OUT/'.generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            asyncio.run(run())
        except BaseException as exc:
            save(CONTROL/'generation_terminal.json',dict(status='stopped',unix=time.time(),
                 error_type=type(exc).__name__,error=str(exc)))
            raise


if __name__=='__main__':
    main()
