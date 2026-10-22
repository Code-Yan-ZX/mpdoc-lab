"""Seal the interrupted parent and freeze an isolated, whole-cohort restart.

No model API is used and no existing T029 output is moved, edited, or reused.
The only plan changes reserve the remaining global budgets and isolate paths.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

from src.t029.runner import rows, save

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT/'research/results/T029'
OUT = ROOT/'research/results/T029_r2'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    if (OUT/'plan.json').exists() or (OUT/'freeze.json').exists():
        raise ValueError('Recovery inputs already exist; no silent revision')
    plan = json.loads((PARENT/'plan.json').read_text())
    freeze = json.loads((PARENT/'freeze.json').read_text())
    if sha(PARENT/'plan.json')!=freeze['plan_sha256']: raise ValueError('Parent plan changed')
    for name,expected in freeze['sources'].items():
        if sha(name)!=expected: raise ValueError('Frozen generation source changed: '+name)
    generation = rows(PARENT/'physical_requests.jsonl'); judge = rows(PARENT/'judge_requests.jsonl')
    gs = {r['request_id']:r for r in generation if r['event']=='start'}
    ge = {r['request_id']:r for r in generation if r['event']=='end'}
    js = {r['request_id']:r for r in judge if r['event']=='request_start'}
    je = {r['request_id']:r for r in judge if r['event']=='request_end'}
    assert len(gs)==len(ge)==525 and gs.keys()==ge.keys()
    assert len(js)==len(je)==280 and js.keys()==je.keys() and all(r['success']for r in je.values())
    unknown = [r for r in ge.values() if r.get('outcome')=='unknown']
    aborted = [r for r in ge.values() if any(c.get('finish_reason')=='abort'for c in(r.get('choices')or[]))]
    assert len(unknown)==2 and all("ConnectError('[Errno 111] Connection refused')"==r['error']for r in unknown)
    assert len(aborted)==3 and json.loads((PARENT/'generation_abort.json').read_text())['aborted'] is True
    used = {}; completions = {}
    for gpu in (1,2):
        path = PARENT/f'runtime_completion_gpu{gpu}.json'; value=json.loads(path.read_text())
        assert value['live'] is False and value['session']['state']=='released'
        assert not value['session']['residual_group_members']
        used[str(gpu)] = value['cumulative_seconds']; completions[str(gpu)] = dict(path=str(path),sha256=sha(path))
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'logs').mkdir(exist_ok=True)
    carry = dict(version='T029_interrupted_parent_carryover_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        parent_output=str(PARENT),parent_plan_sha256=sha(PARENT/'plan.json'),parent_freeze_sha256=sha(PARENT/'freeze.json'),
        parent_physical_requests_sha256=sha(PARENT/'physical_requests.jsonl'),parent_judge_requests_sha256=sha(PARENT/'judge_requests.jsonl'),
        parent_judgments_sha256=sha(PARENT/'judgments.jsonl'),parent_generation_abort_sha256=sha(PARENT/'generation_abort.json'),
        spent_gen=len(gs),spent_judge=len(js),parent_terminal_results=1007,parent_resolved_scores=928,
        gpu_seconds_by_gpu=used,parent_runtime_completions=completions,
        total_gen_limit=40000,total_judge_limit=32000,total_gpu_seconds_by_gpu={'1':172800,'2':172800},
        remaining_gen=40000-len(gs),remaining_judge=32000-len(js),
        remaining_gpu_seconds_by_gpu={g:math.floor(172800-v)for g,v in used.items()},
        parent_connection_refused_request_ids=[r['request_id']for r in unknown],
        parent_aborted_response_request_ids=[r['request_id']for r in aborted],
        exclusion_reason='External SIGTERM interrupted service; exclude the entire parent segment independent of scores, preserve all raw records and costs.',
        signal_sender='Not established by retained logs',no_parent_generations_reused=True,no_parent_judgments_reused=True,
        no_new_method=True,unchanged_core_generation_sources=True,unchanged_full_cohort_and_arm_definitions=True)
    save(OUT/'carryover.json',carry)
    plan['recovery']=dict(carryover_path=str(OUT/'carryover.json'),carryover_sha256=sha(OUT/'carryover.json'))
    plan['config'].update(artifact_dir='/home/yzx/doct/artifacts/T029_r2',max_physical_calls=carry['remaining_gen'],
        new_judge_limit=carry['remaining_judge'],max_new_judge_requests=carry['remaining_judge'],
        single_gpu_seconds_by_gpu=carry['remaining_gpu_seconds_by_gpu'])
    # Every question, arm, alias, seed, sampler, input and analysis rule remains byte-for-byte equal as a value.
    original=json.loads((PARENT/'plan.json').read_text())
    assert plan['cases']==original['cases'] and plan['analysis']==original['analysis'] and plan['cubes']==original['cubes']
    changed={k for k in plan['config'] if plan['config'][k]!=original['config'].get(k)}
    assert changed=={'artifact_dir','max_physical_calls','new_judge_limit','max_new_judge_requests','single_gpu_seconds_by_gpu'}
    save(OUT/'plan.json',plan)
    for name in ('cohort.jsonl','baseline_snapshot.json'):
        shutil.copyfile(PARENT/name,OUT/name)
    freeze['plan_sha256']=sha(OUT/'plan.json')
    freeze['created_utc']=datetime.now(timezone.utc).isoformat()
    freeze['recovery_parent_freeze_sha256']=sha(PARENT/'freeze.json')
    for name in ('prepare_recovery.py','recovery_runtime.py','recovery_drive.py'):
        path=ROOT/'src/t029'/name; freeze['sources'][str(path)]=sha(path)
    freeze['resources'][str(OUT/'carryover.json')]=sha(OUT/'carryover.json')
    save(OUT/'freeze.json',freeze)
    return dict(plan_sha256=sha(OUT/'plan.json'),freeze_sha256=sha(OUT/'freeze.json'),
                carryover_sha256=sha(OUT/'carryover.json'),changed_config_keys=sorted(changed),
                old_segment_effects_excluded=True,parent_generation_reuse=False,parent_judgment_reuse=False,
                new_generation_calls=0,new_judge_calls=0)


if __name__=='__main__': print(json.dumps(prepare()))
