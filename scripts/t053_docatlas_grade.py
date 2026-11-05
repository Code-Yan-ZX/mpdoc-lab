"""Score a complete T054 formal cohort with the unchanged standing evaluator."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053.common import ART, encoded, digest, rows, save, sha
from src.t053.judge import grade_available


def main():
    source_out = ROOT / 'research/results/T054'
    originals = [row for row in rows(source_out / 'results.jsonl') if row['split'] == 'formal']
    if len(originals) != 160 or len({row['sample_id'] for row in originals}) != 160:
        raise RuntimeError('T054 scoring requires the complete fixed160 formal cohort')
    truths = {row['sample_id']: row for row in rows('/home/yzx/doct/artifacts/T045/cases.jsonl')
              if row['split'] == 'formal'}
    public = {row['sample_id']: row for row in rows('/home/yzx/doct/artifacts/T054/public_cases.jsonl')}
    if set(truths) != {row['sample_id'] for row in originals}:
        raise ValueError('T054 changed the original fixed160 identities')
    out = source_out / 'standing_evaluation'
    art = Path('/home/yzx/doct/artifacts/T054/standing_evaluation')
    art.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    truth_path = art / 'cases.jsonl'
    body = b''.join(encoded(truths[sid])+b'\n' for sid in sorted(truths))
    if truth_path.exists() and truth_path.read_bytes() != body:
        raise ValueError('Existing evaluation truth changed')
    truth_path.write_bytes(body)
    plan_path = out / 'plan.json'
    if not plan_path.exists():
        sources = [Path(__file__).resolve(), ROOT / 'src/t053/judge.py', ROOT / 'src/t053/runtime.py',
                   ROOT / 'evaluation/evaluate_responses.py', source_out / 'plan.json',
                   source_out / 'freeze.json', source_out / 'results.jsonl', source_out / 'generation_requests.jsonl']
        save(plan_path, dict(experiment='T054_standing_evaluation', arms=['T054_DocAtlas'], n=160,
             deadline_unix=time.time()+12*3600, max_judge_requests=500, cases_path=str(truth_path),
             manifest={str(path): sha(path) for path in sources},
             private_manifest={str(truth_path): sha(truth_path)}, parent_generation_plan_sha256=sha(source_out / 'plan.json')))
    ph = sha(plan_path)
    normalized = []
    for old in sorted(originals, key=lambda row: row['sample_id']):
        if old['plan_sha256'] != sha(source_out / 'plan.json') or old['arm'] != 'T054_DocAtlas':
            raise ValueError('T054 result belongs to another method or generation plan')
        sid = old['sample_id']; truth = truths[sid]; public_input = public[sid]['input']
        if public_input != {key: truth['input'][key] for key in ('doc_id', 'question')}:
            raise ValueError('T054 public input and private identity differ')
        if old['input_sha256'] != digest(public_input) or old['pdf_sha256'] != truth['pdf_sha256']:
            raise ValueError('T054 result provenance changed')
        if old['execution_status'] not in ('success', 'known_failure'):
            raise ValueError('Unresolved T054 result cannot become a scientific zero')
        normalized.append(dict(old, execution_status='success' if old['execution_status']=='success' else 'failed',
             outcome_known=True, plan_sha256=ph, original_generation_result_sha256=digest(old),
             original_plan_sha256=old['plan_sha256']))
    path = out / 'arms/T054_DocAtlas/results.jsonl'
    body = b''.join(encoded(row)+b'\n' for row in normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != body:
        raise ValueError('Normalized evaluation generations changed')
    path.write_bytes(body)
    grade_available('formal', out=out, art=art, min_interval=2)
    labels = rows(out / 'judgments.jsonl')
    if len(labels) != 160:
        raise RuntimeError('Complete160 labels required')
    correct = sum(row['score'] for row in labels)
    summary = dict(status='complete', n=160, correct=correct, accuracy=correct/160,
         model='Qwen3.5-9B', judge='gpt-6-luna', independent_confirmation=False,
         external_sota_claim=False, generation_plan_sha256=sha(source_out / 'plan.json'),
         execution_failures=sum(row['execution_status']!='success' for row in normalized),
         physical_generation_calls=len([row for row in rows(source_out / 'generation_requests.jsonl') if row['event']=='start']),
         groups={group:dict(n=len(ids), correct=sum(row['score'] for row in labels if row['sample_id'] in ids))
                 for group in sorted({row['group'] for row in truths.values()})
                 for ids in [[sid for sid,row in truths.items() if row['group']==group]]}, unix=time.time())
    save(source_out / 'standing_summary.json', summary)
    report = ROOT / 'research/reports/T054_report.md'
    with report.open('a') as stream:
        stream.write(f'\n\n## 全160题standing结果\n\n同Qwen3.5-9B原权重、全部生成角色同模型，固定160题已结清：{correct}/160（{100*correct/160:.2f}%），已知执行失败{summary["execution_failures"]}。完整分母含不可答，原gpt-6-luna判分；详见`research/results/T054/standing_summary.json`与`standing_evaluation/`。历史DocLens为112/160，但服务上下文和资源限额不同，不能据此称等预算因果比较或外部SOTA。线上/建树调用均由同一真实账本记录。\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
