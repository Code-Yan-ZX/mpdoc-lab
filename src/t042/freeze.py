"""Create the once-only pre-inference plan and verify local reader resources."""
import json
import math
from pathlib import Path
import time

from src.t042.runner import ROOT, OUT, sha, rows, save
from src.t042.runtime import MODEL, snapshot


def main():
    if (OUT / 'plan.json').exists():
        raise RuntimeError('Plan already exists; never reset study budgets')
    if (OUT / 'generation_requests.jsonl').exists():
        raise RuntimeError('Cannot freeze after inference')
    receipt = json.loads((OUT / 'data_receipt.json').read_bytes())
    if receipt['status'] != 'PASS' or receipt['images'] != 241:
        raise ValueError('Data preparation incomplete')
    cases = rows(OUT / 'cases.jsonl')
    model_inventory = json.loads((ROOT / 'research/results/T039/headroom/model_inventory.json').read_bytes())
    model_files = [r for r in model_inventory['files'] if Path(r['path']).is_relative_to(MODEL)]
    for item in model_files:
        if sha(item['path']) != item['sha256']:
            raise ValueError('Local model resource differs from prior verified inventory')
    if not (OUT / 'model_verification.json').exists():
        save(OUT / 'model_verification.json', dict(model=MODEL, files=model_files,
             total_bytes=sum(r['bytes'] for r in model_files), verified_unix=time.time()))
    elif json.loads((OUT / 'model_verification.json').read_bytes())['files'] != model_files:
        raise ValueError('Earlier model verification inventory differs')
    files = {ROOT / 'research/protocols/T042_sleuth_fusion.md',
             ROOT / 'evaluation/evaluate_responses.py',
             ROOT / 'research/results/T021/judge_probes.json'}
    for folder in ('src/t042', 'src/t021', 'src/t021_revision', 'src/t024'):
        files.update((ROOT / folder).glob('*.py'))
    files.update((ROOT / 'tests').glob('test_t042*.py'))
    source_sha = {str(p):sha(p) for p in sorted(files)}
    gpus = snapshot()
    eligible = [g for g in gpus if g['free'] >= math.ceil(g['total'] * .55) + 4096]
    if not eligible:
        raise RuntimeError('No GPU currently meets the shared-memory reserve')
    gpu = min(eligible, key=lambda g:g['index'])['index']
    started = time.time()
    plan = dict(experiment='T042', schema_version=1, seed=42001, arms=['A','B','C'],
         cases_path=str(OUT/'cases.jsonl'), cases_sha256=sha(OUT/'cases.jsonl'),
         analysis_cases_path=str(OUT/'analysis_cases.jsonl'), analysis_cases_sha256=sha(OUT/'analysis_cases.jsonl'),
         output_dir=str(OUT), source_sha256=source_sha,
         started_unix=started, deadline_unix=started+8*3600, gpu_limit_seconds=14400,
         gpu_id=gpu, port=8043, endpoint='http://127.0.0.1:8043/v1',
         max_generation_requests=150+2*sum(len(c['images']) for c in cases),
         max_judge_requests=150, judge=dict(model='gpt-6-luna',max_tokens=512,temperature=0,add_notanswerable=True),
         data_receipt_sha256=sha(OUT/'data_receipt.json'),
         model_verification_sha256=sha(OUT/'model_verification.json'), initial_gpu_snapshot=gpus)
    save(OUT/'plan.json', plan)
    save(OUT/'freeze.json', dict(plan_sha256=sha(OUT/'plan.json'),
         source_sha256=source_sha, frozen_unix=started, new_generation_requests=0,
         data_receipt_sha256=sha(OUT/'data_receipt.json'), model_files=len(model_files)))
    print(json.dumps(dict(plan_sha256=sha(OUT/'plan.json'),gpu_id=gpu,
                         model_files=len(model_files),max_generation_requests=plan['max_generation_requests'])))


if __name__ == '__main__':
    main()
