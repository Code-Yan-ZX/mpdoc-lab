"""Real shared-prefix, two-round exploration and synthesis on frozen public cases."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import threading
import time

from .client import API, UnknownOutcome
from .common import OUT, append, digest, load_plan, rows, save
from .explore import run, shared


def study(split):
    plan, ph = load_plan()
    cases = [c for c in rows(plan['public_cases_path']) if c['split']==split]
    previous = {(r['sample_id'],r['arm']):r for r in rows(OUT/'results.jsonl')}
    api = API(plan, ph)
    lock = threading.Lock()
    def one(case):
        if all((case['sample_id'],a) in previous for a in plan['arms']):
            return
        prefix_api = api.scoped(case, 'shared')
        try:
            initial = shared(case, prefix_api)
        except Exception as exc:
            for arm in plan['arms']:
                if (case['sample_id'],arm) in previous:
                    continue
                known=not isinstance(exc,UnknownOutcome)
                result=dict(sample_id=case['sample_id'],arm=arm,split=case['split'],doc_id=case['doc_id'],
                    pdf_sha256=case['pdf_sha256'],case_sha256=digest(case),plan_sha256=ph,
                    predicted_answer='',answer='',valid=False,outcome_known=known,
                    known_execution_failure=known,execution_status='failed',
                    error=dict(type=type(exc).__name__,message=str(exc),stage='shared_prefix'),
                    logical_calls=prefix_api.calls,shared_plan=dict(valid=False),unix=time.time())
                with lock:append(OUT/'results.jsonl',result)
            return
        for arm in plan['arms']:
            key = (case['sample_id'],arm)
            if key in previous:
                continue
            scoped = api.scoped(case, arm)
            scoped.calls = [dict(c, shared_reference=True) for c in prefix_api.calls]
            started = time.time()
            known = True
            try:
                result = run(case, scoped, arm, initial)
            except UnknownOutcome as exc:
                known = False
                result = dict(answer='',valid=False,error=dict(type=type(exc).__name__,message=str(exc)))
            except Exception as exc:
                result = dict(answer='',valid=False,error=dict(type=type(exc).__name__,message=str(exc)))
            result.update(sample_id=case['sample_id'],arm=arm,split=case['split'],doc_id=case['doc_id'],
                pdf_sha256=case['pdf_sha256'],case_sha256=digest(case),plan_sha256=ph,
                predicted_answer=result.get('answer',''),outcome_known=known,
                known_execution_failure=known and not result.get('valid'),
                execution_status='success' if result.get('valid') else 'failed',
                logical_calls=scoped.calls,shared_plan=initial['plan'],
                seconds=time.time()-started,unix=time.time())
            with lock:
                append(OUT/'results.jsonl',result)
            print(json.dumps(dict(split=split,sample_id=case['sample_id'],arm=arm,valid=result['valid'],
                                  calls=len(scoped.calls),early_merge=result.get('mechanism',{}).get('early_merge'))),flush=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(one,c) for c in cases]):
                future.result()
    finally:
        api.close()
    current=[r for r in rows(OUT/'results.jsonl') if r['split']==split]
    if split=='smoke':
        # Interface gate only: no correctness labels are consulted.
        gate = dict(expected=len(cases)*len(plan['arms']),generated=len(current),
            all_known=all(r['outcome_known'] for r in current),
            valid_per_arm={a:sum(r['arm']==a and r['valid'] for r in current) for a in plan['arms']},
            valid_plans=all(r['shared_plan']['valid'] for r in current),
            anchored_records=sum(len(r.get('mechanism',{}).get('observations',[])) for r in current))
        gate['pass']=(gate['generated']==gate['expected'] and gate['all_known'] and gate['valid_plans']
                      and all(gate['valid_per_arm'].values()) and gate['anchored_records']>0
                      and not any('error' in r for r in current))
        save(OUT/'smoke_gate.json',gate)
        if not gate['pass']:
            raise RuntimeError('Frozen smoke interface gate failed; do not start formal')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['smoke','formal'],required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        raise SystemExit('--execute is required')
    study(args.split)
