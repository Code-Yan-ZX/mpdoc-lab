"""Reproduce the P<4 stop, experimental cost ledger and protected assets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from src.t039 import headroom_runtime as runtime

ROOT, OUT, ART = runtime.ROOT, runtime.RUNTIME_DIR, runtime.ARTIFACT_DIR


def read(path):
    return json.loads(Path(path).read_text())


def collect(as_of):
    study_path = OUT / 'study_start.json'
    study = read(study_path)
    summary_path = OUT / 'result_summary.json'
    result = read(summary_path)
    worker_path = OUT / 'worker.json'
    worker = read(worker_path)
    ledger_path = OUT / 'gpu_sessions.jsonl'
    totals = runtime.session_totals(ledger_path)
    assert result['status'] == 'SOURCE_SWAP_OPPORTUNITY_INSUFFICIENT'
    assert result['source_swap_opportunities'] < 4 and result['qa_effects_measured'] is False
    assert worker['state'] == 'released' and worker['success'] is True and worker['kind'] == 'encoder'
    assert not totals['unresolved_sessions'] and totals['occupied_seconds'] < study['gpu_limit_seconds']
    assert not runtime.owned(worker['child_pid'], worker['child_identity'])
    assert not runtime.owned(worker['wrapper_pid'], worker['wrapper_identity'])
    assert study['started_unix'] <= as_of <= study['deadline_unix']
    index_path = ART / 'retrieval/retrieval_index.json'
    index = read(index_path)
    invocation_paths = sorted((ART / 'retrieval/invocations').glob('*.json'))
    invocations = [read(p) for p in invocation_paths]
    assert len(invocations) == 1 and invocations[0]['status'] == 'complete'
    assert invocations[0]['session_id'] == worker['session_id']
    assert index['case_count'] == 50 and index['formal_cases'] == 48 and index['interface_cases'] == 2
    forbidden = [ART / p for p in ('reader/prepared_manifest.json', 'reader/requests.jsonl',
        'reader/logical_results.jsonl', 'grading/judge_requests.jsonl')]
    assert not any(p.exists() for p in forbidden)
    calls = {k: sum(v[k] for v in invocations) for k in ('encoder_model_load_attempts',
        'page_scoring_attempts', 'query_scoring_attempts', 'qa_calls', 'judge_calls', 'training_calls')}
    assert calls['page_scoring_attempts'] == index['physical_pages'] == 4263
    assert calls['query_scoring_attempts'] == 50
    assert calls['qa_calls'] == calls['judge_calls'] == calls['training_calls'] == 0
    paths = [study_path, summary_path, worker_path, ledger_path, index_path, *invocation_paths]
    source_costs = {}
    for reviewer in ('external_data', 'runtime_runner'):
        p = ART / 'oracle_reviews' / (reviewer + '.receipt.json')
        receipt = read(p)
        paths.append(p)
        if reviewer == 'external_data':
            keys = ('actual_new_confirmation_interval_seconds', 'actual_overall_wall_seconds',
                'unique_physical_pages_used', 'unique_new_whole_original_pages', 'unique_reused_whole_original_pages')
        else:
            keys = ('actual_case_confirmation_seconds', 'global_wall_seconds',
                'actual_unique_whole_physical_pages', 'actual_new_whole_physical_pages', 'actual_reused_whole_physical_pages')
        values = [receipt[k] for k in keys]
        source_costs[reviewer] = dict(zip(('case_confirmation_seconds', 'reviewer_wall_seconds',
            'whole_pages_used', 'new_whole_pages', 'reused_whole_pages'), values))
    protection_path = ROOT / 'research/results/T039/baseline_protection.json'
    protection = read(protection_path)
    paths.append(protection_path)
    protected = []
    for asset in protection['assets']:
        p = ROOT / asset['path']
        protected.append(dict(path=asset['path'], unchanged=p.is_file() and
            p.stat().st_size == asset['bytes'] and runtime.sha(p) == asset['sha256']))
    assert protection['asset_count'] == len(protected) == 22 and all(p['unchanged'] for p in protected)
    return dict(experiment='T039_HEADROOM', status=result['status'], as_of_unix=as_of,
        formal_cases=48, source_certified_cases=result['source_certified_cases'],
        source_swap_opportunities=result['source_swap_opportunities'],
        experimental_calls=calls, gpu_sessions=len(invocations),
        occupied_gpu_seconds=totals['occupied_seconds'], occupied_gpu_minutes=totals['occupied_seconds']/60,
        phase_wall_seconds_to_encoder_release=worker['stopped_unix']-study['started_unix'],
        phase_wall_seconds_to_this_receipt=as_of-study['started_unix'],
        phase_deadline_satisfied=True, all_owned_processes_released=True,
        prepared_reader_manifest=False, qa_effects_measured=False,
        positive_source_review_costs=source_costs,
        source_confirmation_interval_sum_seconds=sum(v['case_confirmation_seconds'] for v in source_costs.values()),
        source_cost_limits='Recorded review intervals only; prior viewing is charged separately. Agent tokens, monetary cost and full development cost are unknown, not zero.',
        protected_asset_count=22, protected_assets=protected,
        input_sha256={str(p):runtime.sha(p) for p in paths},
        source_sha256={str(Path(__file__).resolve()):runtime.sha(__file__)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', type=float)
    parser.add_argument('--output', type=Path, default=OUT/'execution_closeout.json')
    args = parser.parse_args()
    report = collect(time.time() if args.as_of is None else args.as_of)
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','occupied_gpu_seconds','source_swap_opportunities',
        'source_confirmation_interval_sum_seconds','all_owned_processes_released')}))


if __name__ == '__main__':
    main()
