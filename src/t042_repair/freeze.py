"""Freeze an independent repair while retaining the original cumulative limits."""
import json
from pathlib import Path
import time

from src.t042.runner import ROOT, sha, rows, save
from src.t042.runtime import MODEL, snapshot

OUT = ROOT / 'research/results/T042_repair'
OLD = ROOT / 'research/results/T042'


def main():
    if (OUT / 'plan.json').exists() or (OUT / 'generation_requests.jsonl').exists():
        raise RuntimeError('Never overwrite a repair freeze or restart its budget')
    original = json.loads((OLD / 'plan.json').read_bytes())
    original_freeze = json.loads((OLD / 'freeze.json').read_bytes())
    if sha(OLD / 'plan.json') != original_freeze['plan_sha256']:
        raise ValueError('Original plan changed')
    for file, expected in original['source_sha256'].items():
        if sha(file) != expected:
            raise ValueError(f'Original source changed: {file}')
    for name in ('cases.jsonl', 'analysis_cases.jsonl'):
        if rows(OUT / name) != rows(OLD / name)[:18]:
            raise ValueError('Repair selection must be the unchanged fixed prefix')
    cases = rows(OUT / 'cases.jsonl')
    if len(cases) != 18 or sum(len(c['images']) for c in cases) != 75:
        raise ValueError('Wrong repair cases/pages')
    sessions = rows(OLD / 'gpu_sessions.jsonl')
    starts = [r for r in sessions if r['event'] == 'start']
    ends = [r for r in sessions if r['event'] == 'end']
    if len(starts) != len(ends) or not ends:
        raise ValueError('Original GPU occupancy is unsettled')
    if any(not r['process_released'] or r['port_still_listening'] or r['remaining_group_members'] for r in ends):
        raise ValueError('Original service not released')
    used = sum(r['seconds'] for r in ends)
    journal = rows(OLD / 'generation_requests.jsonl')
    js = {r['job_id']: r for r in journal if r['event'] == 'start'}
    je = {r['job_id']: r for r in journal if r['event'] == 'end'}
    if js.keys() != je.keys() or len(js) != 217 or any(r.get('unknown_transport') for r in je.values()):
        raise ValueError('Original requests not fully settled')
    for jid, end in je.items():
        if sha(end['response_path']) != end['response_sha256'] or js[jid]['request_sha256'] != end['request_sha256']:
            raise ValueError('Original durable response/binding changed')
    if (OLD / 'judgments.jsonl').exists() or (OLD / 'judge_requests.jsonl').exists():
        raise ValueError('Repair must be frozen before seeing old accuracy')
    model = json.loads((OLD / 'model_verification.json').read_bytes())
    if sha(OLD / 'model_verification.json') != original['model_verification_sha256']:
        raise ValueError('Original model verification changed')
    for item in model['files']:
        if sha(item['path']) != item['sha256']:
            raise ValueError('Model resources changed')
    save(OUT / 'model_verification.json', dict(model=MODEL, files=model['files'],
         total_bytes=model['total_bytes'], verified_unix=time.time()))
    sources = dict(original['source_sha256'])
    files = set((ROOT / 'src/t042_repair').glob('*.py'))
    files.update((ROOT / 'tests').glob('test_t042_repair*.py'))
    files.update({ROOT / 'research/protocols/T042_cache_repair.md',
                  OUT / 'selection_receipt.json', OLD / 'plan.json', OLD / 'freeze.json',
                  OLD / 'generation_requests.jsonl', OLD / 'results.jsonl',
                  OLD / 'gpu_sessions.jsonl', OLD / 'technical_stop.json',
                  OLD / 'infrastructure_cache_failure_review.json'})
    sources.update({str(p): sha(p) for p in sorted(files)})
    frozen = time.time()
    plan = dict(experiment='T042_repair', schema_version=1, seed=42001, arms=['A','B','C'],
         original_plan_path=str(OLD / 'plan.json'), original_plan_sha256=sha(OLD / 'plan.json'),
         original_generation_requests=len(js), original_gpu_seconds=used,
         total_gpu_limit_seconds=original['gpu_limit_seconds'],
         cases_path=str(OUT / 'cases.jsonl'), cases_sha256=sha(OUT / 'cases.jsonl'),
         analysis_cases_path=str(OUT / 'analysis_cases.jsonl'), analysis_cases_sha256=sha(OUT / 'analysis_cases.jsonl'),
         output_dir=str(OUT), source_sha256=sources, started_unix=frozen,
         deadline_unix=original['deadline_unix'], gpu_limit_seconds=original['gpu_limit_seconds']-used,
         gpu_id=original['gpu_id'], port=8043, endpoint='http://127.0.0.1:8043/v1',
         max_generation_requests=204, max_judge_requests=54, judge=original['judge'],
         selection_receipt_sha256=sha(OUT / 'selection_receipt.json'),
         model_verification_sha256=sha(OUT / 'model_verification.json'),
         initial_gpu_snapshot=snapshot(), multimodal_processor_cache_gb=0,
         max_images_per_prompt=30, no_old_generation_reuse=True)
    if plan['gpu_limit_seconds'] <= 180 or plan['deadline_unix'] <= frozen:
        raise RuntimeError('No remaining original budget')
    if plan['original_generation_requests'] + plan['max_generation_requests'] > original['max_generation_requests']:
        raise ValueError('Combined physical request budget exceeded')
    save(OUT / 'plan.json', plan)
    save(OUT / 'freeze.json', dict(plan_sha256=sha(OUT / 'plan.json'), source_sha256=sources,
         frozen_unix=frozen, new_generation_requests=0, original_generation_reuse=0,
         model_files=len(model['files'])))
    print(json.dumps(dict(plan_sha256=sha(OUT / 'plan.json'), cases=18, formal=16,
         max_generation_requests=204, remaining_gpu_seconds=plan['gpu_limit_seconds'])))


if __name__ == '__main__':
    main()
