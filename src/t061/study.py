"""Resumable execution of every registered condition with physical call journals."""
from __future__ import annotations
import argparse
import time
import traceback
from .common import ART,OUT,append,rows,load_plan,digest,save
from .client import API,UnknownOutcome


def dispatch(case, api, arm):
    if arm.startswith('b_'): from .baselines import run
    elif arm.startswith(('r1_','r2_','r3_','r4_','r5_')): from .retrieval import run
    else: from .reasoning import run
    directory=ART/'work'/case['sample_id'];directory.mkdir(parents=True,exist_ok=True)
    return run(case,api,arm,directory)


def run(split):
    plan,ph=load_plan()
    cases=[c for c in rows(plan['public_cases_path']) if c['split']==split]
    prior={(r['sample_id'],r['arm']):r for r in rows(OUT/'results.jsonl')}
    api=API(plan,ph)
    try:
        # Each arm visits the entire cohort before the next arm. Interface smoke
        # exercises all modules before formal starts; no score-based dispatch.
        for arm in plan['arms']:
            for case in cases:
                key=(case['sample_id'],arm)
                if key in prior:
                    if prior[key]['case_sha256']!=digest(case) or prior[key]['plan_sha256']!=ph: raise ValueError('Resume identity changed')
                    continue
                if time.time()>=plan['deadline_unix']: raise RuntimeError('Frozen deadline reached')
                scoped=api.scoped(case,arm);begun=time.monotonic();known=True
                try:
                    result=dispatch(case,scoped,arm)
                    if not isinstance(result,dict) or type(result.get('valid')) is not bool: raise ValueError('Result protocol')
                    if not isinstance(result.get('answer'),str) or not result['answer'].strip(): result.update(answer='',valid=False)
                except Exception as exc:
                    known=not isinstance(exc,UnknownOutcome)
                    result=dict(answer='',valid=False,mechanism={},trace=[],error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
                result.update(sample_id=key[0],arm=arm,split=split,doc_id=case['doc_id'],pdf_sha256=case['pdf_sha256'],
                    case_sha256=digest(case),plan_sha256=ph,predicted_answer=result['answer'],
                    execution_status='success' if result['valid'] else 'failed',outcome_known=known,
                    known_execution_failure=not result['valid'] and known,logical_calls=scoped.calls,
                    seconds=time.monotonic()-begun,unix=time.time())
                append(OUT/'results.jsonl',result)
                print(key, result['execution_status'],len(scoped.calls),flush=True)
                if not known: raise UnknownOutcome('Stop on unknown physical generation; manual reconciliation required')
                if result.get('error',{}).get('type')=='HTTPFailure':
                    raise RuntimeError('Stop on structural HTTP backend failure; preserve diagnostic, do not score whole arms as zero')
    finally: api.close()
    if split=='smoke':
        results=[r for r in rows(OUT/'results.jsonl') if r['split']=='smoke']
        errors=[r for r in results if r.get('error')]
        # Individual model/schema failure is measured; implementation errors must
        # not silently turn an entire experiment into a zero-scoring method.
        model_errors=('Incomplete baseline response:', 'Expected baseline JSON object',
                      'No valid navigation pages returned','DocLens candidate missing prediction',
                      'Expected JSON','incomplete_model_response','expected_json_object')
        fatal=[r for r in errors if not (r['error']['type']=='ValueError' and
                any(r['error']['message'].startswith(m) for m in model_errors))]
        save(OUT/'smoke_gate.json',dict(expected=len(cases)*len(plan['arms']),actual=len(results),
            execution_errors=[dict(sample_id=r['sample_id'],arm=r['arm'],error=r['error']) for r in errors],
            passed=len(results)==len(cases)*len(plan['arms']) and not fatal))
        if fatal: raise RuntimeError('Structural smoke error; inspect before formal dispatch')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['smoke','formal'],required=True)
    run(p.parse_args().split)
