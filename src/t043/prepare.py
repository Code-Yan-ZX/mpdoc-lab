"""Freeze reviewed pilot inputs, budgets and implementation before inference."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import time

from .runner import ROOT, digest, hydrate_messages, public_case, rows, save, sha

COMMON = ROOT/'research/results/T043_T044'
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')


def freeze(experiment, cases_path, phase='conditional'):
    artifact=Path('/home/yzx/doct/artifacts')/experiment
    public=ROOT/'research/results'/experiment
    public.mkdir(parents=True,exist_ok=True)
    budget=json.loads((COMMON/'study_budget.json').read_text())
    if time.time()>=budget['deadline_unix']:
        raise RuntimeError('Original study deadline reached')
    original=rows(cases_path)
    if any('answer' not in c.get('input',{}) for c in original):
        labels={r['sample_id']:r for r in rows(artifact/'labels.jsonl')}
        cases=[]
        for c in original:
            label=labels[c['sample_id']]
            if any(c['input'][k]!=label['input'][k] for k in ('doc_id','question')):
                raise ValueError('Label join identity differs')
            c=dict(c,input=label['input']);cases.append(c)
        cases_path=artifact/'run_cases.jsonl'
        save(cases_path,b''.join(json.dumps(c,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n' for c in cases))
    else:
        cases=original
    if len({c['sample_id'] for c in cases})!=len(cases):
        raise ValueError('Duplicate cases')
    if experiment=='T043':
        arms=['A','O','B','C'];calls_per_case=6
    elif experiment=='T044':
        arms=['A','B','C','D'];calls_per_case=7
    else:
        raise ValueError('Foreign experiment')
    sources=set((ROOT/'src/t043').glob('*.py'))
    if experiment=='T044':sources.update((ROOT/'src/t044').glob('*.py'))
    sources.update([ROOT/'evaluation/evaluate_responses.py',ROOT/'src/t021_revision/response.py',
        ROOT/'src/t024/grade.py',ROOT/'src/t021/judge.py',ROOT/'src/t039/headroom_prepare.py',
        ROOT/'research/protocols/T043_T044_evidence_pilots.md',COMMON/'baseline_snapshot.json',COMMON/'study_budget.json',
        ROOT/'research/baselines/sd_docmemo_summary_v1.json'])
    resources={str(p):sha(p) for p in MODEL.iterdir() if p.is_file() and p.suffix in ('.json','.jinja')}
    for item in json.loads((COMMON/'baseline_snapshot.json').read_text()):
        if sha(item['absolute_path'])!=item['sha256']:
            raise ValueError('Protected baseline changed')
    module=importlib.import_module('src.'+experiment.lower()+'.method')
    checks=[]
    for case in cases:
        for arm in arms:
            safe=public_case(case,arm)
            initial=module.build_initial(safe,arm,{})
            hydrate_messages(initial,safe)
            final=module.build_final(safe,arm,'CPU interface placeholder notes',{})
            if final is not None:hydrate_messages(final,safe)
            checks.append(dict(sample_id=case['sample_id'],arm=arm,initial=digest(initial),final=digest(final)))
    plan=dict(experiment=experiment,phase=phase,seed=43001,arms=arms,
        cases_path=str(Path(cases_path).resolve()),cases_sha256=sha(cases_path),
        output_dir=str(artifact/'run'),artifact_dir=str(artifact/'run'),public_output_dir=str(public),
        method_module='src.'+experiment.lower()+'.method',preserve_case_seed=True,
        deadline_unix=budget['deadline_unix'],gpu_limit_seconds=budget['gpu_limit_seconds'],
        gpu_id=0,port=8043,endpoint='http://127.0.0.1:8043/v1',model='docmemo-model',
        max_output_tokens=16384,temperature=.1,top_p=.001,enable_thinking=False,strict_interface=True,
        stage_config=dict(initial=dict(max_output_tokens=3072,max_output_tokens_by_arm=dict(A=16384,O=16384)),
                          final=dict(max_output_tokens=16384)),
        max_generation_requests=len(cases)*calls_per_case,max_judge_requests=len(cases)*len(arms)*2,
        judge=dict(model='gpt-6-luna',max_tokens=512,temperature=0,add_notanswerable=True),
        judge_retry_policy=dict(max_explicit_retries=1,eligible_error_types=['APIConnectionError','APITimeoutError']),
        runtime=dict(max_model_len=131072,gpu_memory_utilization=.55,max_num_batched_tokens=2048,
                     max_images=32,mm_processor_cache_gb=0),
        source_sha256={str(p):sha(p) for p in sorted(sources)},resources=resources,
        prepared_unix=time.time(),preflight_message_checks=len(checks))
    save(public/'plan.json',plan)
    save(public/'freeze.json',dict(plan_sha256=sha(public/'plan.json'),frozen_unix=time.time(),
                                  source_sha256=plan['source_sha256'],resources=resources))
    save(public/'cpu_interface.json',dict(status='PASS',checks=checks,source_images='hash_checked_by_runner_before_dispatch'))
    return dict(experiment=experiment,cases=len(cases),arms=arms,plan_sha256=sha(public/'plan.json'),
                max_generation_requests=plan['max_generation_requests'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['T043','T044'],required=True)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--phase',default='conditional')
    a=p.parse_args();print(json.dumps(freeze(a.experiment,a.cases,a.phase)))


if __name__=='__main__':main()
