#!/usr/bin/env python3
"""Freeze T059 source identities and an outcome-blind fixed cohort before launch."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research/results/T059'
ART=Path('/home/yzx/doct/artifacts/T059')
PUBLIC=Path('/home/yzx/doct/artifacts/T057/public_cases.jsonl')
PRIVATE=Path('/home/yzx/doct/artifacts/T057/private/private_truth.jsonl')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True); ART.mkdir(parents=True,exist_ok=True)
    if any((OUT/name).exists() for name in ('plan.json','generation_requests.jsonl','results.jsonl','interface_gate.json')):
        raise RuntimeError('Existing plan or scientific output; never overwrite')
    cases=[json.loads(line) for line in PUBLIC.read_text().splitlines()]
    interfaces=[c for c in cases if c['split']=='interface']; formal=[c for c in cases if c['split']=='formal']
    if len(interfaces)!=2 or len(formal)!=24 or len({c['sample_id'] for c in cases})!=26:
        raise ValueError('Original T057 cohort differs')
    fi={c['pdf_sha256'] for c in formal}; ii={c['pdf_sha256'] for c in interfaces}
    if len(fi)!=24 or len(ii)!=2 or fi & ii: raise ValueError('PDF split is not independent within this development cohort')
    files=[
        ROOT/'research/protocols/T059_source_verification.md', ROOT/'scripts/t059_freeze.py',
        ROOT/'scripts/t059_gate.py', ROOT/'scripts/t059_study.py',
        ROOT/'src/t059/source.py',ROOT/'src/t059/study.py',ROOT/'src/t059/runtime.py',
        ROOT/'src/t059/judge.py',ROOT/'src/t059/analyze.py',ROOT/'src/t057/service.py',
        ROOT/'src/t053/runtime.py',ROOT/'src/t053/judge.py',ROOT/'src/t021_revision/response.py',
        ROOT/'evaluation/evaluate_responses.py',ROOT/'research/results/T057/plan.json',
        ROOT/'research/results/T057/arms/L/results.jsonl',ROOT/'research/results/T057/generation_requests.jsonl',
        ROOT/'research/results/T059/preparation/cohort_feasibility.py',
        ROOT/'research/results/T059/preparation/cohort_feasibility.json',
        PUBLIC,Path('/home/yzx/doct/artifacts/T057/reader_verification.json'),
    ]
    now=time.time()
    service=dict(python='/home/yzx/doct/artifacts/T057/venv/bin/python',
        model_path='/home/yzx/doct/artifacts/models/Qwen3.5-9B', model_alias='docmemo-model',
        host='127.0.0.1',port=8059,gpu=1,max_model_len=131072,memory=0.54,max_num_seqs=8,
        max_num_batched_tokens=2048,max_images=256,startup_seconds=3600,service_seconds=18000,
        verification_path='/home/yzx/doct/artifacts/T057/reader_verification.json',
        cuda_home='/usr/local/cuda-12.9',flashinfer_workspace_base=str(ART/'compiler'),
        dependencies_path='/home/yzx/doct/artifacts/T057/extractor_deps')
    plan=dict(schema='t059-v1',experiment='T059',created_utc=datetime.now(timezone.utc).isoformat(),
        deadline_unix=now+21600,judge_deadline_unix=now+25200,endpoint='http://127.0.0.1:8059/v1/chat/completions',
        model_alias='docmemo-model',service=service,arms=['B','C','D'],max_judge_requests=78,
        limits=dict(generation_http=130,max_images=256,planner_max_tokens=1024,final_max_tokens=4096),
        generation_contract=dict(n=1,temperature=0,stream=False,enable_thinking=False,
            seed='T057 per-case public seed',top_p='omitted; server default',repetition_penalty='omitted; server default'),
        samples={'interface':[x['sample_id'] for x in interfaces], 'formal':[x['sample_id'] for x in formal]},
        protocol='research/protocols/T059_source_verification.md',
        manifest={str(p):sha(p) for p in files},
        private_manifest={str(p):sha(p) for p in [PRIVATE,ROOT/'research/results/T057/judgments.jsonl']},
        evaluation=dict(model='gpt-6-luna',max_tokens=512,temperature=0,add_notanswerable=True),
        historic_exposure='All 26 cases are exposed development data; no selection by score or reference.',
        primary_investment_gate='D-C net >= 2 and D >= B and D >= A; full formal completion; not SOTA or significance.')
    raw=(json.dumps(plan,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
    with (OUT/'plan.json').open('xb') as f: f.write(raw); f.flush(); os.fsync(f.fileno())
    print(json.dumps({'plan_sha256':hashlib.sha256(raw).hexdigest(),'interface':len(interfaces),'formal':len(formal),
                      'generation_budget':130,'judge_budget':78,'deadline_utc':datetime.fromtimestamp(plan['deadline_unix'],timezone.utc).isoformat()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute: raise SystemExit('freeze requires --execute')
    main()
