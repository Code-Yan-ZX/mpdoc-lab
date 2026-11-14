"""Standing evaluator, exact-identity replay; never substitute a local judge."""
from __future__ import annotations

import argparse
import json
import time
import os

from .common import ART, OUT, append, digest, load_plan, rows
from src.t053 import judge as standing
from src.t059.judge import Journal, Wrapper, valid_label


def grade():
    import httpx
    from openai import OpenAI
    from pathlib import Path
    plan,ph=load_plan(private=True)
    truth={r['sample_id']:r for r in rows(plan['truth_path'])}
    journal=Journal(ph,plan,out=OUT,art=ART)
    labels=rows(OUT/'judgments.jsonl')
    previous={(r['sample_id'],r['arm']):r for r in labels}
    cache={r['cache_identity']:r for r in labels if r.get('unresolved_judge') is False
           and r.get('raw_judgment') and not r.get('execution_failure')}
    clients=[]
    def factory():
        if not clients:
            clients.append(OpenAI(api_key=Path(os.environ.get('T061_JUDGE_KEY_FILE','/home/yzx/doct/artifacts/secrets/gpt41_key')).read_text().strip(),
                base_url='https://llm-api.net/v1',max_retries=0,timeout=600,
                http_client=httpx.Client(trust_env=False,timeout=600)))
        return clients[0]
    try:
        for result in rows(OUT/'results.jsonl'):
            key=(result['sample_id'],result['arm'])
            if key in previous:
                if previous[key]['generation_sha256']!=digest(result):
                    raise ValueError('Existing label generation identity changed')
                continue
            case=truth[result['sample_id']]
            if result['pdf_sha256']!=case['pdf_sha256'] or result['split']!=case['split']:
                raise ValueError('Generation/private identity mismatch')
            identity=standing.cache_identity(case,result['predicted_answer'])
            label=dict(sample_id=key[0],arm=key[1],split=result['split'],pdf_sha256=case['pdf_sha256'],
                       plan_sha256=ph,generation_sha256=digest(result),cache_identity=identity,
                       predicted_answer=result['predicted_answer'],contract=standing.CONTRACT,unix=time.time())
            if not result.get('outcome_known',True):
                label.update(score=None,unresolved_judge=True,execution_failure=True,
                             judgment_source='generation_unknown')
            elif result['execution_status']=='failed':
                label.update(score=0,unresolved_judge=False,execution_failure=True,
                             judgment_source='known_execution_failure_zero')
            elif identity in cache:
                old=cache[identity]
                label.update(score=old['score'],unresolved_judge=False,execution_failure=False,
                             judgment_source='same_identity_answer_cache',raw_judgment=old['raw_judgment'])
            else:
                raw=standing.evaluate(case,result['predicted_answer'],Wrapper(factory,journal,identity))
                if not valid_label(raw):
                    label.update(score=None,unresolved_judge=True,execution_failure=False,
                                 judgment_source='standing_unknown',raw_judgment=raw)
                else:
                    label.update(score=int(raw['score']),unresolved_judge=False,execution_failure=False,
                                 judgment_source='standing_evaluator',raw_judgment=raw)
                    cache[identity]=label
            label['judge_request_ids']=[journal.by_label[identity]['request_id']] if identity in journal.by_label else []
            append(OUT/'judgments.jsonl',label);previous[key]=label
            print(json.dumps({'sample_id':key[0],'arm':key[1],'settled':not label['unresolved_judge'],
                              'source':label['judgment_source']}),flush=True)
    finally:
        for client in clients:client.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:raise SystemExit('Judge requires --execute')
    grade()


if __name__=='__main__':main()
