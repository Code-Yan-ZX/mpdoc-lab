"""Run controlled T060 arms; cases are parallel, arms within each case serial."""
from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .client import API, UnknownOutcome
from .common import ART, OUT, PLAN, answer_result, append, digest, load_plan, rows, save, sha


def dispatch(case,api,arm,workdir):
    if arm=='b_direct':
        result=api.ask(case,'b_direct','Read the supplied pages and answer the question. '
                       'Return JSON {"answer":"concise answer"}.',case['candidate_pages'][:3])
        return answer_result(result,mechanism={'method':'direct_top3'})
    if arm.startswith(('i1_','i2_','i4_')):
        from .inference import run
    elif arm.startswith('i3_'):
        from .vision import run
    else:
        from .navigation import run
    return run(case,api,arm,workdir)


def run(split, selected_arms=None):
    plan,ph=load_plan()
    cases=[c for c in rows(plan['public_cases_path']) if c['split']==split]
    arms=selected_arms or plan['arms']
    if not set(arms)<=set(plan['arms']):
        raise ValueError('Unregistered study arms')
    previous={(r['sample_id'],r['arm']):r for r in rows(OUT/'results.jsonl')}
    api=API(plan,ph)
    lock=threading.Lock()
    def one_case(case):
        workdir=ART/'work'/case['sample_id'];workdir.mkdir(parents=True,exist_ok=True)
        for arm in arms:
            if (case['sample_id'],arm) in previous:
                old=previous[(case['sample_id'],arm)]
                if old.get('plan_sha256')!=ph or old.get('case_sha256')!=digest(case):
                    raise ValueError('Saved result identity changed')
                continue
            if time.time()>=plan['deadline_unix']:
                raise RuntimeError('Study deadline reached')
            scoped=api.scoped(case,arm)
            begun=time.monotonic()
            outcome_known=True
            try:
                result=dispatch(case,scoped,arm,workdir)
                if not isinstance(result,dict) or type(result.get('valid')) is not bool:
                    raise ValueError('Module violated result contract')
                if not isinstance(result.get('answer'),str) or not result['answer'].strip():
                    result.update(answer='',valid=False)
            except Exception as exc:
                outcome_known=not isinstance(exc,UnknownOutcome)
                result=dict(answer='',valid=False,trace=[],mechanism={},
                            error={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            result.update(sample_id=case['sample_id'],arm=arm,split=split,doc_id=case['doc_id'],
                          pdf_sha256=case['pdf_sha256'],case_sha256=digest(case),plan_sha256=ph,
                          predicted_answer=result['answer'],execution_status='success' if result['valid'] else 'failed',
                          outcome_known=outcome_known,known_execution_failure=not result['valid'] and outcome_known,
                          logical_calls=scoped.calls,seconds=time.monotonic()-begun,unix=time.time())
            with lock:
                append(OUT/'results.jsonl',result)
                print(json.dumps({'sample_id':case['sample_id'],'arm':arm,'split':split,
                                  'valid':result['valid'],'logical_calls':len(scoped.calls),
                                  'error':result.get('error',{}).get('type')}),flush=True)
    try:
        with ThreadPoolExecutor(max_workers=plan['limits']['workers']) as pool:
            futures=[pool.submit(one_case,c) for c in cases]
            for future in as_completed(futures):
                future.result()
    finally:
        api.close()
    if split=='smoke':
        result=rows(OUT/'results.jsonl')
        gate={arm:{'attempted':sum(r['split']=='smoke' and r['arm']==arm for r in result),
                   'valid':sum(r['split']=='smoke' and r['arm']==arm and r['valid'] for r in result),
                   'errors':[r.get('error') for r in result if r['split']=='smoke' and r['arm']==arm and r.get('error')]}
              for arm in arms}
        save(OUT/'smoke_gate.json',{'arms':gate,'all_attempted':all(v['attempted']==len(cases) for v in gate.values()),
             'scientific_note':'Schema/candidate unavailability remains a measured failure; no outcome-based sample replacement.'})


def calibrate():
    plan,ph=load_plan(private=True)
    truth={r['sample_id']:r for r in rows(plan['calibration_truth_path'])}
    public=[c for c in rows(plan['public_cases_path']) if c['split']=='calibration']
    api=API(plan,ph)
    cases=[]
    for case in public:
        cases.append(dict(case,evidence_pages=truth[case['sample_id']]['input']['evidence_pages']))
    from .navigation import fit
    try:
        config=fit(cases,api,ART/'work')
        save(OUT/'navigation_calibration.json',config)
        save(OUT/'calibration_receipt.json',{'status':'complete','config_sha256':sha(ART/'work/navigation_calibration.json'),
             'split':'calibration','cases':len(cases),'plan_sha256':ph})
    finally:
        api.close()


def import_training():
    plan,ph=load_plan()
    public={c['sample_id']:c for c in rows(plan['public_cases_path'])}
    previous={(r['sample_id'],r['arm']) for r in rows(OUT/'results.jsonl')}
    imported=0
    for result in rows(ART/'vision/results.jsonl'):
        if result.get('arm') not in plan['training_arms']:
            raise ValueError('Unexpected training eval arm')
        case=public.get(result['sample_id'])
        if case is None or case['split'] not in ('formal','smoke'):
            raise ValueError('Unexpected training natural evaluation identity')
        if (result.get('vision_binding',{}).get('plan_sha256')!=ph
                or result.get('split')!=case['split']):
            raise ValueError('Training result belongs to another plan/split')
        if (case['sample_id'],result['arm']) in previous:
            continue
        row=dict(result,sample_id=case['sample_id'],split=case['split'],doc_id=case['doc_id'],
                 pdf_sha256=case['pdf_sha256'],case_sha256=digest(case),plan_sha256=ph,
                 predicted_answer=result.get('answer',''),execution_status='success' if result.get('valid') else 'failed',
                 outcome_known=True,known_execution_failure=not result.get('valid'),
                 imported_from=str(ART/'vision/results.jsonl'),imported_source_sha256=digest(result),unix=time.time())
        append(OUT/'results.jsonl',row);previous.add((case['sample_id'],row['arm']));imported+=1
    print(json.dumps({'imported_training_results':imported}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','calibrate','import-training'])
    parser.add_argument('--split',choices=['smoke','formal'],default='formal')
    args=parser.parse_args()
    if args.action=='run':run(args.split)
    elif args.action=='calibrate':calibrate()
    else:import_training()


if __name__=='__main__':main()
